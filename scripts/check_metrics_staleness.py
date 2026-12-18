#!/usr/bin/env python3
"""A stale record must FAIL. This is the check that can see one (gpu-sim-96l8).

WHY IT EXISTS: the gate's jeb.2 stage re-executes `bash experiments/<id>/run.sh` with NO ARGS and
compares metrics.json before/after. Under this repo's `--measure`/`--verify` convention the default mode
writes nothing, so the two are equal BY CONSTRUCTION and the stage reports "metrics.json bytes match
fresh run.sh re-execution" for an artifact whose committed numbers are measured on someone else's tree.
Measured: gpu-sim-yq4z at 7c05acfb committed "110 shards" while the tree had 112 and no commit of the
branch ever had 110; `run.sh --measure` rewrote both files, and the stage passed anyway. pt0n, en2g and
64tp use the same convention, so the hole was general.

WHAT THIS CHECKS: the artifact's MEASURING mode, declared by the artifact itself in
`experiments/<id>/measure.json`:

    {"command": ["bash", "run.sh", "--measure"], "gpu": false, "wall_bound_s": 300}

`command` runs with cwd = a COPY of the artifact directory (gpu-sim-c55k). After it runs, the copy's
`metrics.json` (and every other declared output, see below) must equal the COMMITTED bytes; a
difference means the record was not produced by this tree, which is exactly the stale-number class
this repo keeps paying for. The real tree is never written by the measurement, so the check leaves
it as it found it BY CONSTRUCTION rather than by restoring committed bytes over it: a checker that
restores is indistinguishable from a reverter when the tree holds uncommitted work, so a commit
made right after a failing check could silently carry the OLD record (measured: d1745fd0).

THE COPY SITS AT <root>/experiments/.c55k-<id>-<pid>/ -- the same depth as a real artifact because
191 artifact scripts derive the repo root as $(dirname "$0")/../.. and only a few honour
GPU_SIM_ROOT. It is dot-prefixed so `experiments/*` never matches it, swept if a SIGKILL leaves one
behind, and removed in a finally.

GENERATOR-OWNED OUTPUTS (gpu-sim-yesa, PI ruling 2026-12-02): a declaration may list the other files its
command rewrites --

    {"command": ["bash", "run.sh"], "gpu": false, "wall_bound_s": 600,
     "outputs": ["metrics.json", "output.log"]}

-- and then this stage is BOTH the check that they are generated and the licence for gpu-sim-qf7c's
deletes-landed guard to skip them. Every declared OUTPUT is deleted IN THE COPY before the command
runs and the command must recreate it, then it is byte-compared against the committed bytes: a
declaration that claims a hand-written file is generated is itself a defect, and this is where it
fails. A declared TRANSCRIPT (gpu-sim-nhsm) is a record whose bytes are free: it stays in place in
the copy, must exist and be tracked, must survive the run in the artifact file set, and is not
required to be rewritten. Paths must stay inside the artifact directory.

NO DECLARATION IS NOT A PASS: an artifact whose RECORD a branch changes but which declares no measuring mode
FAILS with the remedy, because "there is nothing to re-run" is the vacuous case this bead is about.

WHICH ARTIFACTS: the ones whose RECORD the branch changes -- not every artifact whose files it touches (PI
ruling, gpu-sim-qfgy). A record is a file that carries a run's numbers: metrics.json, measure.json (it
governs them), job.json / RUN.json / manifest.json (what the numbers are evidence FOR and what they were
measured ON), any `*.jsonl` / `*.csv` row file, and anything a declaration lists as an output. Code --
run.sh, gen_metrics.py, a shared measurer under another artifact's directory -- is NOT a record: a branch
that only edits code claims no numbers, so there is no staleness to detect. Demanding a declaration for
such an edit is worse than useless: for an artifact whose record cites external queue state (gpqueue job
ids, states, timestamps) a generator could only reproduce it by INVENTING that state, which is the exact
failure this stage exists to prevent, inverted. `--paths` still checks any artifact named explicitly.

DECLARED DERIVATION DEPENDENCIES (gpu-sim-0yve): a record can also be a function of shared files OUTSIDE its
own directory (the contract experiments/gpu-sim-8zqr/measure.py is the measured case: fl42 changed it and
qfgy's record went stale with this stage green because no qfgy path had changed). A measure.json may declare
its derivation inputs explicitly:

    {"command": ["bash", "run.sh", "--measure"], "gpu": false, "wall_bound_s": 900,
     "outputs": ["metrics.json"], "transcripts": ["output.log"],
     "depends_on": ["experiments/gpu-sim-8zqr/measure.py"]}

Every `depends_on` entry is a normalized, repo-root-relative path to a TRACKED file (its own outputs need not
be listed: record names already select them). When the branch changes ANY declared dependency vs --base, the
artifact is selected for re-measurement even if nothing under its own directory changed -- exactly as if its
record had changed -- and a stale record FAILS naming both the artifact and the dependency file(s) that
triggered it. A dependency edit whose fresh measurement still matches the committed bytes PASSes (the stage
detects staleness, not edits); a missing, untracked, absolute, or `..`-escaping dependency declaration is a
FAIL, never ignored. A branch that edits a shared file nobody declares stays code-only, so artifacts whose
records cite external queue state are still not forced to fabricate a declaration (gpu-sim-qfgy / a71c).

CURRENT DECLARATIONS: experiments/gpu-sim-qfgy -> experiments/gpu-sim-8zqr/measure.py (the contract it
imports and pins as contract.measure_py_sha256_12). To opt another record in, add `depends_on` to its
measure.json listing the shared file(s) its generator reads or pins; keep the list truthful and minimal
(a dependency the record is not actually derived from would re-measure it needlessly, never falsely fail).
This is option (a) of gpu-sim-0yve: explicit declared inputs, not an always-run sweep of every artifact's
verify command (71 artifacts with wall bounds up to 1800s would turn every gate into a full re-measurement).
"""
import argparse
import errno
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from pathlib import PurePosixPath

PINS = {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
}

# A RECORD is a file that carries a run's numbers. The reason strings are part of the rule: a name that
# cannot say why it is a record is not one (gpu-sim-qfgy, PI ruling 2026-12-02).
RECORD_NAMES = {
    "metrics.json": "the numbers this stage compares",
    "measure.json": "the declaration that governs how those numbers are produced",
    "job.json": "the queue record the artifact's evidence cites",
    "RUN.json": "the gate-run record a claim cites (gpu-sim-hkro)",
    "manifest.json": "the corpus/build definition the numbers were measured on",
}
RECORD_SUFFIXES = {
    ".jsonl": "journal/row data -- one line per measured row",
    ".csv": "tabular row data",
}


def is_record(name, declared_outputs=()):
    """Is this filename part of an artifact's record (as opposed to code or prose)?"""
    if name in RECORD_NAMES or name in declared_outputs:
        return True
    return any(name.endswith(sfx) for sfx in RECORD_SUFFIXES)


def record_reason(name):
    if name in RECORD_NAMES:
        return RECORD_NAMES[name]
    for sfx, why in RECORD_SUFFIXES.items():
        if name.endswith(sfx):
            return why
    return "listed by the artifact's own measure.json as an output"


def _trunk(root):
    try:
        # gpu-sim-c55k: do NOT let an inherited relative PYTHONPYCACHEPREFIX create
        # .lab/tmp/pycache inside the tree being inspected: resolve_trunk.py runs with
        # cwd=root, so the checker itself would dirty a clean --root tree before any
        # check runs (measured under the gate's tests.command, PYTHONPYCACHEPREFIX=
        # .lab/tmp/pycache: tests/test_c55k asserted 'the check dirtied the tree it
        # inspected: ?? .lab/'). Bytecode writing is unnecessary here.
        env = dict(os.environ)
        env.pop("PYTHONPYCACHEPREFIX", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        out = subprocess.run([sys.executable, str(root / "scripts" / "resolve_trunk.py")],
                             capture_output=True, text=True, cwd=str(root), timeout=60,
                             env=env)
        name = out.stdout.strip().splitlines()[-1].strip() if out.stdout.strip() else ""
    except Exception:                                   # noqa: BLE001 - fall back, never crash
        name = ""
    return name or "main"


def _changed_paths(root, base):
    """[(artifact_name, relative path inside it)] for every experiments/<id>/ file this branch changes."""
    out = subprocess.run(["git", "-C", str(root), "diff", "--name-only", "%s...HEAD" % base],
                         capture_output=True, text=True, timeout=300)
    if out.returncode != 0:                              # shallow clone or no base commit
        return None, out.stderr.strip()
    changed = []
    for line in out.stdout.splitlines():
        parts = line.split("/")
        if len(parts) >= 3 and parts[0] == "experiments":
            changed.append((parts[1], "/".join(parts[2:])))
    return changed, ""


def _declared_outputs(exp):
    """Every declared generated path (outputs + transcripts) -- records by definition."""
    try:
        decl = json.loads((exp / "measure.json").read_text())
        outs = list(decl.get("outputs") or [])
        trans = list(decl.get("transcripts") or [])
        return {str(o) for o in outs + trans if isinstance(o, str)}
    except Exception:                                    # noqa: BLE001 - a bad declaration is check()'s job
        return set()


def _tracked(root, rel):
    """True when git tracks rel -- git status is blind to ignored paths, this is not."""
    r = subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", "--", rel],
                       capture_output=True, text=True, timeout=120)
    return r.returncode == 0


def _artifact_files(exp):
    """The complete file set under the artifact directory (ignored files INCLUDED)."""
    out = set()
    for path in exp.rglob("*"):
        if path.is_file():
            out.add(path.relative_to(exp).as_posix())
    return out


def _snapshot_artifact(exp):
    """Every file under the artifact directory (relpath -> bytes).

    Any read failure is raised (OSError) so the caller refuses to run a check whose restore can
    no longer be guaranteed (gpu-sim-nhsm rework 3: a snapshot failure must be loud).
    """
    snapshot = {}
    for path in sorted(exp.rglob("*")):
        if path.is_file():
            rel = path.relative_to(exp).as_posix()
            try:
                snapshot[rel] = path.read_bytes()
            except OSError as exc:
                raise OSError("cannot snapshot %s: %s" % (rel, exc)) from exc
    return snapshot


def _restore_artifact_snapshot(exp, snapshot):
    """Put the artifact directory back byte-for-byte: remove new files, restore old bytes.

    Every failed removal/restore/rmdir is collected and raised (OSError): a restore that could not
    finish must never be reported as a normal PASS/FAIL verdict (gpu-sim-nhsm rework 3).
    """
    errors = []
    current = _artifact_files(exp)
    for rel in sorted(current - set(snapshot)):
        try:
            (exp / rel).unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            errors.append("cannot remove %s: %s" % (rel, exc))
    for rel, blob in snapshot.items():
        path = exp / rel
        try:
            if path.exists() and path.read_bytes() == blob:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
        except OSError as exc:
            errors.append("cannot restore %s: %s" % (rel, exc))
    for path in sorted(exp.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()
            except FileNotFoundError:
                pass
            except OSError as exc:
                # A pre-existing directory that still holds restored files is normal; any other
                # failure (permissions, I/O) leaves the tree in an unknown state and is loud.
                if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    errors.append("cannot remove directory %s: %s"
                                  % (path.relative_to(exp).as_posix(), exc))
    if errors:
        raise OSError("; ".join(errors))


HISTORICAL_DECLARATION = "historical_record.json"


def _historical_declaration(exp):
    """(declaration, problem): an artifact may declare its record HISTORICAL and append-only.

    Contract (PI, 2026-12-11; RECORD-SET pin per the rework revision): `measured_at <commit>` + a
    sha256 per record file + `why`.  A historical record is VERIFIED, never re-derived -- the commit
    must exist, the artifact's RECORD SET at that commit (RECORD_NAMES, RECORD_SUFFIXES, and every
    output measure.json declares) must still be the set on disk with matching bytes, and the record
    files must be untouched by the branch.  Code under the artifact (a checker, a script, a probe)
    may move: a historical record is a claim about the NUMBERS, not a freeze on the code that reads
    them (gpu-sim-yc8k rewrites ae2v's check.py).  A record that is correct as history cannot
    reproduce on a later tree, and demanding that it do so forces a fabrication
    (gpu-sim-ae2v -> gpu-sim-bbx5).
    """
    p = exp / HISTORICAL_DECLARATION
    if not p.exists():
        return None, ""
    try:
        d = json.loads(p.read_text())
    except Exception as e:                               # noqa: BLE001 - a bad declaration is reported
        return None, "unreadable (%s)" % e
    if not isinstance(d, dict):
        return None, "not a JSON object"
    missing = [k for k in ("measured_at", "record_sha256", "why") if k not in d]
    if missing:
        return None, "missing %s" % ", ".join(missing)
    hashes = d.get("record_sha256")
    if not isinstance(hashes, dict) or not hashes:
        return None, "record_sha256 must be a non-empty map of record file -> sha256"
    return d, ""


def _git_blob_sha256(root, commit, rel):
    """sha256 of commit:rel's exact bytes, or None when it cannot be read."""
    out = subprocess.run(["git", "-C", str(root), "show", "%s:%s" % (commit, rel)],
                         capture_output=True, timeout=120)
    if out.returncode != 0:
        return None
    return hashlib.sha256(out.stdout).hexdigest()


def _verify_historical(root, exp, decl, changed_records=None, base=None):
    """(ok, sentence) for an artifact that declares its record historical.

    PI ruling (gpu-sim-a71c rework revision, 2026-12-11): pin the artifact's
    RECORD SET, not one file and not the whole directory.  Record-class changes
    -- RECORD_NAMES, RECORD_SUFFIXES, or anything measure.json declares as an
    output -- fail by name whether they were modified, added (tracked OR
    untracked), renamed or deleted, so a changed job.json, a new .jsonl and a
    rewritten metrics.json cannot hide behind the banner.  Code-class changes
    under the artifact are ALLOWED and reported: a historical record is a claim
    about the numbers, not a freeze on the checker (gpu-sim-yc8k's whole change
    is ae2v's check.py, and a directory pin would have blocked it).

    Whitespace counts (the pin is bytes, not JSON semantics) and a rename of a
    record counts (both names are reported).  The declaration file itself is the
    one path excluded: it is the audit record, not the record.  record_sha256
    stays as the readable receipt, never as the only check.
    """
    problems = []
    allowed = []
    at = str(decl["measured_at"]).strip()
    exists = subprocess.run(["git", "-C", str(root), "cat-file", "-e", at + "^{commit}"],
                            capture_output=True, text=True, timeout=120)
    migrated_measure = False
    if exists.returncode != 0:
        problems.append("measured_at %s is not a commit in this repository" % at)
    else:
        if base is not None:
            anc = subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", at, base],
                                 capture_output=True, text=True, timeout=120)
            if anc.returncode != 0:
                problems.append("measured_at %s is not an ancestor of base %s (a historical anchor "
                                "may not be re-pinned to a branch commit)" % (at, base))
        # gpu-sim-nhsm rework 2: a declaration-only outputs/transcripts migration of measure.json
        # is allowed against the ORIGINAL measured_at anchor, never by re-pinning measured_at to
        # a branch commit; every other record file still has to be byte-identical to measured_at.
        migrated_measure = _declaration_migration_only(root, at, exp.name, exp)
        spec = "experiments/%s" % exp.name
        decl_rel = "%s/%s" % (spec, HISTORICAL_DECLARATION)
        outputs = _declared_outputs(exp)
        diff = subprocess.run(
            ["git", "-C", str(root), "diff", "--name-status", at, "--",
             spec, ":(exclude)%s" % decl_rel],
            capture_output=True, text=True, timeout=300)
        if diff.returncode != 0:
            problems.append("cannot diff the artifact against measured_at %s: %s"
                            % (at[:12], (diff.stderr or "").strip()[:200]))
        for line in (diff.stdout or "").splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            status = parts[0]
            if status[:1] in ("R", "C") and len(parts) >= 3:
                moved = [parts[1], parts[2]]
                if any(is_record(Path(p).name, outputs) for p in moved):
                    problems.append("%s was renamed to %s since measured_at %s (a RECORD moved: the "
                                    "pin is path-level, so the record set changed; file a NEW record)"
                                    % (parts[1], parts[2], at[:12]))
                else:
                    allowed.append("%s -> %s (code, renamed)" % (parts[1], parts[2]))
                continue
            rel = parts[1]
            if is_record(Path(rel).name, outputs):
                if Path(rel).name == "measure.json" and migrated_measure:
                    continue          # accepted; record_sha256 below still checks the declared hash
                problems.append("%s differs from measured_at %s (%s): it is part of the artifact's "
                                "RECORD set (file a NEW record)"
                                % (rel, at[:12], status.strip()))
            else:
                allowed.append("%s (code, %s)" % (rel, status.strip()))
        untracked = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "--", spec],
            capture_output=True, text=True, timeout=120)
        if untracked.returncode != 0:
            problems.append("cannot list untracked files under %s" % spec)
        for rel in (untracked.stdout or "").splitlines():
            rel = rel.strip()
            if not rel or rel == decl_rel:
                continue
            if is_record(Path(rel).name, outputs):
                problems.append("%s is new under the artifact since measured_at %s (untracked RECORD; "
                                "file a NEW record)" % (rel, at[:12]))
            else:
                allowed.append("%s (code, new)" % rel)
    for rel, want in sorted(decl["record_sha256"].items()):
        path = exp / rel
        if not path.exists():
            problems.append("%s is declared but absent" % rel)
            continue
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            original = None
            if rel == "measure.json":
                original = _git_blob_sha256(root, at, "experiments/%s/%s" % (exp.name, rel))
            if (rel == "measure.json" and migrated_measure
                    and original is not None and want == original):
                continue          # declared hash is the ORIGINAL bytes at measured_at (not re-pinned)
            problems.append("%s hashes to %s, declared %s (a historical record may not be rewritten; "
                            "file a NEW record)" % (rel, got[:12], str(want)[:12]))
    touched = sorted(set(changed_records or []) & set(decl["record_sha256"]))
    if migrated_measure and "measure.json" in touched:
        touched.remove("measure.json")
    if touched:
        problems.append("this branch changes the historical record itself: %s (file a NEW record)"
                        % ", ".join(touched))
    if problems:
        return False, "%s: historical record NOT verified: %s" % (exp.name, "; ".join(problems))
    allowed_note = ("" if not allowed else
                    "; code changed under the artifact (allowed, not a record): "
                    + ", ".join(sorted(allowed)))
    migration_note = ("" if not migrated_measure else
                      "; measure.json differs from measured_at only by the outputs/transcripts "
                      "declaration migration (verified against %s)" % at[:12])
    return True, ("%s: HISTORICAL record verified (%s): measured_at %s exists, record set identical, "
                  "bytes unchanged%s%s; %s"
                  % (exp.name, ", ".join(sorted(decl["record_sha256"])), at[:12],
                     allowed_note, migration_note, decl["why"]))


def _declaration_migration_only(root, base, name, exp):
    """True when only the outputs/transcripts SPLIT changed and the declared set did not (nhsm).

    A migration moves a second path from outputs to transcripts while its command, inputs and
    declared set stay identical.  It makes no new numerical claim, so re-executing every migrated
    artifact (including GPU-bound records) would be busywork, not staleness detection; any change
    to the command, note, or declared path set keeps the record in scope.
    """
    try:
        old_raw = subprocess.run(["git", "-C", str(root), "show",
                                  "%s:experiments/%s/measure.json" % (base, name)],
                                 capture_output=True, text=True, timeout=120)
        if old_raw.returncode != 0:
            return False
        old = json.loads(old_raw.stdout)
        new = json.loads((exp / "measure.json").read_text())
    except Exception:                                    # noqa: BLE001 - default to checking
        return False
    if not isinstance(old, dict) or not isinstance(new, dict):
        return False
    if "transcripts" in old or not isinstance(old.get("outputs"), list):
        return False
    old_rest = {k: v for k, v in old.items() if k not in ("outputs", "transcripts")}
    new_rest = {k: v for k, v in new.items() if k not in ("outputs", "transcripts")}
    if old_rest != new_rest:
        return False
    old_outs, new_outs, new_trans = old["outputs"], new.get("outputs"), new.get("transcripts")
    if new_outs != ["metrics.json"] or not isinstance(new_trans, list):
        return False
    if not all(isinstance(p, str) for p in old_outs + new_trans):
        return False
    return ("metrics.json" in old_outs
            and set(old_outs) == {"metrics.json"} | set(new_trans)
            and not (set(new_outs) & set(new_trans)))


def _changed_records(root, base):
    """({artifact: [changed records]}, {artifact: [changed code]}) or (None, error).

    PI ruling (gpu-sim-qfgy): scope the stage to artifacts whose RECORD the branch changes. A branch that
    only edits shared measurement code claims no numbers, so it has no staleness to detect -- and demanding
    a declaration for an artifact whose record cites external queue state would force a fabrication.
    """
    changed, err = _changed_paths(root, base)
    if changed is None:
        return None, err
    records, code_only = {}, {}
    for name, rel in changed:
        exp = root / "experiments" / name
        if is_record(Path(rel).name, _declared_outputs(exp)):
            if rel == "measure.json" and _declaration_migration_only(root, base, name, exp):
                code_only.setdefault(name, []).append(rel)
            else:
                records.setdefault(name, []).append(rel)
        else:
            code_only.setdefault(name, []).append(rel)
    return (records, code_only), ""


def _changed_repo_paths(root, base):
    """Repo-relative paths this branch changes vs base, or (None, error)."""
    out = subprocess.run(["git", "-C", str(root), "diff", "--name-only", "%s...HEAD" % base],
                         capture_output=True, text=True, timeout=300)
    if out.returncode != 0:
        return None, out.stderr.strip()
    return [line for line in out.stdout.splitlines() if line.strip()], ""


def _dependency_problems(root, exp, raw):
    """Problems with a measure.json 'depends_on' declaration (empty list == valid, fail-closed).

    A dependency is a normalized repo-root-relative path to a TRACKED regular file; anything else is
    refused by name rather than silently ignored (gpu-sim-0yve).
    """
    if not isinstance(raw, list):
        return ["'depends_on' must be a list of repo-root-relative file paths"]
    problems = []
    seen = set()
    for item in raw:
        if not isinstance(item, str) or not item:
            problems.append("depends_on entry %r is not a non-empty string" % (item,))
            continue
        posix = PurePosixPath(item)
        if (item.startswith("/") or "\\" in item
                or any(part in ("", ".", "..") for part in posix.parts)
                or posix.as_posix() != item):
            problems.append("depends_on entry %r is not a normalized repo-root-relative path" % item)
            continue
        if item in seen:
            problems.append("depends_on lists %s more than once" % item)
            continue
        seen.add(item)
        path = root / item
        if not path.exists():
            problems.append("depends_on entry %s is missing from the tree" % item)
            continue
        if not path.is_file():
            problems.append("depends_on entry %s is not a regular file" % item)
            continue
        if not _tracked(root, item):
            problems.append(
                "depends_on entry %s is not tracked in git (git ls-files --error-unmatch failed); "
                "a clone cannot check it" % item)
    return problems


def _dependency_scan(root, changed_repo):
    """({artifact: [changed declared dependencies]}, [(artifact, declaration problem)]).

    Reads every experiments/<id>/measure.json that declares `depends_on`, validates the declaration
    fail-closed, and selects the artifact when any declared dependency changed on this branch vs base
    (gpu-sim-0yve). An artifact that declares nothing is NOT selected: a shared code edit remains
    code-only, preserving the PI's scope ruling (gpu-sim-a71c/qfgy).
    """
    triggers, problems = {}, []
    experiments = root / "experiments"
    if not experiments.is_dir():
        return triggers, problems
    changed = set(changed_repo or ())
    for exp in sorted(experiments.iterdir()):
        if not exp.is_dir() or exp.name.startswith("."):
            continue
        measure = exp / "measure.json"
        if not measure.is_file():
            continue
        try:
            decl = json.loads(measure.read_text())
        except Exception:                                    # noqa: BLE001 - check()'s job if selected
            continue
        if not isinstance(decl, dict) or "depends_on" not in decl:
            continue
        probs = _dependency_problems(root, exp, decl.get("depends_on"))
        if probs:
            problems.extend((exp.name, p) for p in probs)
            continue
        hit = sorted(d for d in decl["depends_on"] if d in changed)
        if hit:
            triggers[exp.name] = hit
    return triggers, problems


def _sweep_stale_copies(scratch, max_age_s=3600):
    """Remove .c55k-* copies a SIGKILL left behind. A copy is scratch, never evidence, and a leftover
    inside experiments/ would show up as an untracked directory -- visible, but noise a checker should
    not leave in the tree it inspects."""
    try:
        now = time.time()
        for p in Path(scratch).glob(".c55k-*"):
            if p.is_dir() and now - p.stat().st_mtime > max_age_s:
                shutil.rmtree(p, ignore_errors=True)
    except OSError:
        pass


def _committed(root, rel):
    out = subprocess.run(["git", "-C", str(root), "show", "HEAD:%s" % rel],
                         capture_output=True, timeout=120)
    return out.stdout if out.returncode == 0 else None


def _outside_status(root, artifact_rel):
    """Tracked paths outside the artifact that differ from HEAD, plus untracked files.

    The measuring mode runs in a copy, so a well-behaved command writes nothing in the real tree.
    A command that escapes the copy (e.g. ../../outside.txt) must still be caught and put back:
    that is nhsm's contract, and it never touches the artifact directory/record itself -- those
    bytes belong to the caller and are never restored (gpu-sim-c55k).
    """
    out = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
                         capture_output=True, text=True, timeout=300)
    seen = {}
    prefix = artifact_rel.rstrip("/") + "/"
    for line in out.stdout.splitlines():
        code, _, path = line[:2], line[2:3], line[3:]
        # scratch and interpreter caches are not the measuring mode's product (gpu-sim-u6j5 puts scratch
        # in .lab/tmp by policy; a PYTHONPYCACHEPREFIX makes the CHILD python write .pyc there when it runs
        # with a different cwd). Counting them as "the run rewrote ..." made the report wrong.
        if "/.lab/tmp/" in path or "/pycache/" in path or "__pycache__" in path:
            continue
        if path == artifact_rel or path.startswith(prefix):
            continue
        if "/.c55k-" in path or path.startswith(".c55k-"):
            continue
        seen[path] = code
    return seen


def _restore_outside_side_effects(root, before, artifact_rel):
    """Put back paths OUTSIDE the artifact that an escaping command changed (nhsm).

    Never touches the artifact directory: the artifact was checked in a copy and its record must
    keep whatever bytes the caller had on disk (gpu-sim-c55k).
    """
    after = _outside_status(root, artifact_rel)
    touched = sorted(set(after) - set(before))
    restored, removed = [], []
    for rel in touched:
        path = root / rel
        blob = _committed(root, rel)
        if blob is None:
            try:
                path.unlink()
                removed.append(rel)
            except FileNotFoundError:
                pass
        else:
            path.write_bytes(blob)
            restored.append(rel)
    return restored, removed


def _pinned_to_own_land(root, exp, base=None, changed_records=None):
    """gpu-sim-j27s: a CLOSED record (no measure.json) is judged against its OWN land, not HEAD.

    The stage scopes itself to every experiments/<id>/ a branch touches.  When the file a branch
    edits is a sibling the artifact merely CONTAINS -- the ibverbs shim lives in
    experiments/gpu-sim-7q3w.3/ and every later shim bead edits it -- HEAD's tree stops matching a
    record that is still exactly the record its own land produced.  A closed bead's record describes
    the tree at ITS land; re-measuring it against HEAD asks a finished bead to answer for someone
    else's edit.

    Return the PASS message when metrics.json is unchanged since the commit that last changed it
    (its own land), else None so the caller keeps the old "declares no measuring mode" refusal: a
    branch that edits the RECORD itself still has to declare how to reproduce it.
    """
    if changed_records:
        # gpu-sim-qfgy: "record" is the artifact's whole record set (metrics.json AND row journals).
        # If any of them moved, the artifact IS claiming new numbers and the pin must not exempt it.
        return None
    rel = str(Path(exp).relative_to(root) / "metrics.json")
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args],
                              capture_output=True, text=True, timeout=120).stdout.strip()
    # The record's LAND is the last commit that touched it on the TRUNK (base), never a commit the
    # branch itself made -- otherwise a branch that rewrites the record would name its own rewrite the
    # land and pin itself green (the arm B failure this comment exists for).
    land = git("log", "-1", "--format=%H", *( (base,) if base else () ), "--", rel)
    if not land:
        return None
    if git("diff", "--name-only", "%s..HEAD" % land, "--", rel):
        return None                      # the record itself moved: the old refusal is correct
    return ("%s: closed record with no measuring mode -- UNCHANGED since its own land %s, so it is "
            "not re-measured against HEAD (a later edit to a sibling file, e.g. the shared shim, is "
            "not evidence about this record; gpu-sim-j27s)" % (Path(exp).name, land[:12]))


def check(root, exp, verbose=False, base=None, changed_records=None):
    """Return (ok, messages) for one artifact directory."""
    root = Path(root)
    msgs = []
    measure = exp / "measure.json"
    metrics = exp / "metrics.json"
    if not metrics.exists():
        return True, ["skip (no metrics.json)"]           # nothing to stale
    if not measure.exists():
        pinned = _pinned_to_own_land(root, exp, base, changed_records)
        if pinned:
            return True, [pinned]
        return False, [
            "%s: declares no measuring mode (%s/measure.json), so a stale record cannot be seen. "
            "Declare the artifact's own measuring invocation, e.g. "
            '{"command": ["bash", "run.sh", "--measure"], "gpu": false, "wall_bound_s": 300}'
            % (exp.name, exp.relative_to(root))]
    try:
        decl = json.loads(measure.read_text())
        if not isinstance(decl, dict):
            raise ValueError("not a JSON object")
        if "depends_on" in decl:
            dep_problems = _dependency_problems(root, exp, decl.get("depends_on"))
            if dep_problems:
                return False, ["%s: measure.json 'depends_on' is unusable: %s"
                               % (exp.name, p) for p in dep_problems]
        if decl.get("gpu", False):
            flat = " ".join(decl.get("command") or [])
            if "scripts/gpu_run.sh" not in flat:
                return False, [
                    "%s: measure.json declares gpu:true but its command does not go through "
                    "scripts/gpu_run.sh, so the pre-submit would spawn a GPU binary outside the queue. "
                    "Declare the submission (e.g. [\"bash\", \"scripts/gpu_run.sh\", ...]) or set "
                    "gpu:false if the mode is CPU-only." % exp.name]
        cmd = decl["command"]
        if isinstance(cmd, str):
            cmd = ["bash", "-lc", cmd]
        bound = float(decl.get("wall_bound_s", 600))
        declared_outputs = decl.get("outputs") or ["metrics.json"]
        if not isinstance(declared_outputs, list) or not all(isinstance(o, str) for o in declared_outputs):
            return False, ["%s: measure.json 'outputs' must be a list of paths" % exp.name]
        declared_transcripts = decl.get("transcripts") or []
        if (not isinstance(declared_transcripts, list)
                or not all(isinstance(t, str) for t in declared_transcripts)):
            return False, ["%s: measure.json 'transcripts' must be a list of paths" % exp.name]
        for label, paths in (("output", declared_outputs), ("transcript", declared_transcripts)):
            for path in paths:
                if path.startswith("/") or ".." in Path(path).parts:
                    return False, ["%s: measure.json declares %s %r, which is outside the artifact "
                                   "directory; a generated output is declared in place"
                                   % (exp.name, label, path)]
        overlap = [p for p in declared_transcripts if p in declared_outputs]
        if overlap:
            return False, ["%s: measure.json declares %s as both an output and a transcript"
                           % (exp.name, ", ".join(overlap))]
        if "metrics.json" not in declared_outputs:
            return False, ["%s: measure.json must list metrics.json among its outputs -- that is the "
                           "record this stage compares" % exp.name]
        # gpu-sim-c55k: the command runs with cwd = a COPY of the artifact, so a token that reaches
        # outside it cannot resolve. It could not have resolved IN PLACE either (cwd was the artifact
        # then too), so this is not a regression the copy introduced -- it is a declaration that never
        # worked, which used to surface as a bare 'measuring mode exited 2'. Name it instead, and name
        # the offending token, so the author is told what to fix (measured: gpu-sim-tbc7 declares
        # 'python3 experiments/gpu-sim-tbc7/gen_metrics.py --check').
        if not decl.get("gpu", False):
            escaping = [t for t in cmd if isinstance(t, str) and "experiments/" in t
                        and not t.startswith("--")]
            if escaping:
                return False, [
                    "%s: measure.json's command names %s, which is REPO-ROOT-relative, but this stage runs "
                    "the command with cwd = the artifact directory (copied to scratch), so it can only "
                    "resolve artifact-relative paths. Declare it artifact-relative (e.g. ['python3', "
                    "'gen_metrics.py'])." % (exp.name, ", ".join(repr(t) for t in escaping))]
    except Exception as exc:                             # noqa: BLE001
        return False, ["%s: measure.json is unusable (%s)" % (exp.name, exc)]

    declared_all = list(declared_outputs) + [t for t in declared_transcripts
                                             if t not in declared_outputs]
    # Every named path must be committed/tracked: git status is blind to ignored
    # paths, and a declared transcript that does not exist is not a record.
    for out in declared_outputs:
        path = exp / out
        rel = "%s/%s" % (exp.relative_to(root), out)
        if path.exists() and not _tracked(root, rel):
            return False, ["%s: measure.json declares output %s, but it is not tracked in git "
                           "(git ls-files --error-unmatch failed); a generated output must be committed"
                           % (exp.name, out)]
    for tr in declared_transcripts:
        path = exp / tr
        rel = "%s/%s" % (exp.relative_to(root), tr)
        if not path.exists():
            return False, ["%s: measure.json declares transcript %s, but it is missing from the tree"
                           % (exp.name, tr)]
        if not _tracked(root, rel):
            return False, ["%s: measure.json declares transcript %s, but it is not tracked in git "
                           "(git ls-files --error-unmatch failed); a clone cannot check it"
                           % (exp.name, tr)]

    committed_outputs = {}
    for out in declared_outputs:
        rel = "%s/%s" % (exp.relative_to(root), out)
        blob = _committed(root, rel)
        if blob is None:
            if out == "metrics.json":
                return False, ["%s: metrics.json is not committed; there is nothing to compare against" % exp.name]
            # A missing extra output is reported below: not produced, or produced untracked.
            committed_outputs[out] = None
        else:
            committed_outputs[out] = blob
    committed = committed_outputs.get("metrics.json")

    artifact_rel = str(exp.relative_to(root))
    before_status = _outside_status(root, artifact_rel)
    try:
        before_snapshot = _snapshot_artifact(exp)
    except OSError as exc:
        return False, ["%s: cannot snapshot the artifact directory before the measuring mode: %s -- "
                       "refusing to run a check whose restore cannot be guaranteed"
                       % (exp.name, exc)]
    before_files = set(before_snapshot)
    # gpu-sim-c55k: THE CHECK MUST NOT REPAIR THE TREE IT INSPECTS.
    #
    # The measuring mode runs in a COPY of the artifact directory and the real tree is never written,
    # so 'the tree is unchanged after the check' holds BY CONSTRUCTION rather than by restoring the
    # committed bytes over whatever the caller had. The copy sits at <root>/experiments/.c55k-<id>-<pid>
    # (the same depth as a real artifact: 191 scripts derive the repo root as $(dirname "$0")/../..).
    scratch = Path(root) / "experiments"
    env = dict(os.environ, **PINS)
    env["PYTHONDONTWRITEBYTECODE"] = "1"              # child python must not litter __pycache__ in the artifact
    env["GPU_SIM_ROOT"] = str(root)                   # the copy's dirname-derived ROOT, made explicit
    if not decl.get("gpu", False):
        env["CUDA_VISIBLE_DEVICES"] = ""                 # a CPU-declared artifact must not touch a device

    run_dir = None
    copy_note = ""
    timed_out = False
    run = None
    after_files = set()
    not_produced = []
    output_after = {}
    untracked_produced = []
    restored, removed = [], []
    restore_errors = []
    try:
        _sweep_stale_copies(scratch)
        run_dir = Path(tempfile.mkdtemp(prefix=".c55k-%s-" % exp.name, dir=str(scratch)))
        shutil.rmtree(run_dir)                        # mkdtemp's empty dir; copytree wants the name free
        shutil.copytree(exp, run_dir, symlinks=True)
        copy_note = str(run_dir.relative_to(root))
        # PI (d): the declaration has to be TRUE. Delete every declared OUTPUT IN THE COPY and require
        # the command to recreate it; a hand-written file declared as generated fails here, by name.
        # Transcripts stay in place: their bytes are free and they are records the command may read
        # (gpu-sim-nhsm accepts 28 such declarations); the file-set check below still refuses a
        # command that deletes one.
        for rel in declared_outputs:
            path = run_dir / rel
            if path.exists():
                path.unlink()
        try:
            run = subprocess.run(cmd, cwd=str(run_dir), env=env, capture_output=True, text=True, timeout=bound)
        except subprocess.TimeoutExpired:
            timed_out = True
        after_files = _artifact_files(run_dir)
        not_produced = [p for p in declared_outputs if not (run_dir / p).exists()]
        for out in declared_outputs:
            path = run_dir / out
            output_after[out] = path.read_bytes() if path.exists() else None
        for out in declared_outputs:
            if (run_dir / out).exists():
                rel = "%s/%s" % (exp.relative_to(root), out)
                if not _tracked(root, rel):
                    untracked_produced.append(out)
        metrics_copy = run_dir / "metrics.json"
        after = metrics_copy.read_bytes() if metrics_copy.exists() else b""
        same = after == committed
    finally:
        try:
            restored, removed = _restore_outside_side_effects(root, before_status, artifact_rel)
        except OSError as exc:
            restore_errors.append("cannot restore tracked paths: %s" % exc)
        if run_dir is not None:
            try:
                _restore_artifact_snapshot(run_dir, before_snapshot)
            except OSError as exc:
                restore_errors.append("cannot restore the artifact directory: %s" % exc)
            shutil.rmtree(run_dir, ignore_errors=True)
    if restore_errors:
        return False, ["%s: RESTORE FAILED after the measuring mode: %s -- the tree could not be put "
                       "back as it was found; refusing a normal PASS/FAIL verdict"
                       % (exp.name, "; ".join(restore_errors))]

    if timed_out:
        return False, ["%s: measuring mode exceeded its declared wall bound (%ss)" % (exp.name, bound)]
    if run is not None and run.returncode != 0:
        tail = ((run.stdout or "") + (run.stderr or ""))[-800:].strip()
        return False, ["%s: measuring mode exited %d: %s" % (exp.name, run.returncode, tail)]
    if not_produced:
        return False, [
            "%s: measure.json declares %s as generated, but the declared command does not produce %s. A "
            "declaration that claims a hand-written file is generated is a defect (gpu-sim-yesa): either "
            "make the command write it or stop declaring it -- the deletes-landed guard skips declared "
            "outputs precisely because this stage re-derives them."
            % (exp.name, ", ".join(declared_outputs), ", ".join(not_produced))]
    mismatches = []
    for out in declared_outputs:
        after_out = output_after.get(out)
        want = committed_outputs.get(out)
        if after_out is None or want is None or after_out == want:
            continue
        if out == "metrics.json":
            if same:
                continue
            before_lines = want.decode("utf-8", "replace").splitlines()
            after_lines = after_out.decode("utf-8", "replace").splitlines()
            diffs = [l for l in after_lines if l not in before_lines][:6]
            mismatches.append(
                "%s: the COMMITTED metrics.json is not what this tree measures. Re-run the measuring mode "
                "and commit the regenerated file. First lines only in the fresh measurement: %s"
                % (exp.name, diffs))
        else:
            mismatches.append(
                "%s: the COMMITTED output %s is not what this tree measures. Re-run the measuring mode "
                "and commit the regenerated file." % (exp.name, out))
    if mismatches:
        return False, [m + (" (Measured in a COPY at %s; this tree was NOT modified, so committing now "
                            "commits exactly the bytes on disk.)" % copy_note) for m in mismatches]
    uncommitted_produced = [out for out in declared_outputs
                            if committed_outputs.get(out) is None and output_after.get(out) is not None]
    if uncommitted_produced:
        return False, ["%s: measure.json declares output %s, but it is not committed in HEAD; there is "
                       "nothing to compare against" % (exp.name, ", ".join(uncommitted_produced))]
    if untracked_produced:
        return False, ["%s: measure.json declares %s as generated, but the declared command produced it "
                       "untracked in git (git ls-files --error-unmatch failed); a clone cannot check it"
                       % (exp.name, ", ".join(untracked_produced))]
    added = sorted(after_files - before_files)
    removed_files = sorted(before_files - after_files)
    if added or removed_files:
        parts = []
        if added:
            parts.append("added %s" % ", ".join(added))
        if removed_files:
            parts.append("removed %s" % ", ".join(removed_files))
        return False, ["%s: the declared command changed the artifact directory's file set (%s); a "
                       "measuring mode may recreate only its declared outputs/transcripts and must not "
                       "leave an untracked or ignored path behind" % (exp.name, "; ".join(parts))]
    # a DECLARED output/transcript being rewritten is the point, not a side effect
    # (gpu-sim-yesa): only report what the declaration does not cover.
    declared_rel = {str((exp / p).relative_to(root)) for p in declared_all}
    unexpected = [r for r in (restored + removed) if r not in declared_rel]
    if unexpected:
        msgs.append("%s: the measuring mode also rewrote %s; restored from HEAD"
                    % (exp.name, ", ".join(unexpected)))
    if verbose:
        msgs.append("%s: metrics.json matches a fresh measurement of this tree (measured in a copy; "
                    "the tree was not modified)" % exp.name)
    return True, msgs or ["%s: metrics.json matches a fresh measurement of this tree (measured in a copy; "
                          "the tree was not modified)" % exp.name]


def _resolve_explicit(path_arg, root):
    """Resolve a caller-supplied artifact path against --root, never against the script's tree.

    THE DEFECT THIS CLOSES (gpu-sim-f2wn): `--root <tree> experiments/<id>` resolved the PATH against
    the tree the script lives in, so a caller asking about another worktree got "is not a directory",
    a zero-artifact pass, and the reassuring OK line -- indistinguishable from a tree whose records all
    match. A relative path is therefore joined onto --root (the same root every git read already uses),
    and an absolute path is accepted only if it is inside that root: an artifact is checkable only in
    the tree that holds it, because the committed bytes it is compared with come from `git -C root`.
    """
    resolved = (Path(path_arg) if Path(path_arg).is_absolute() else root / path_arg).resolve()
    inside = resolved == root or root in resolved.parents
    return resolved, inside


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--base", default=None, help="git base ref (default: the resolved trunk)")
    ap.add_argument("paths", nargs="*", help="artifact directories to check (default: changed by the branch)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    base = a.base or _trunk(root)
    records = None                 # only the default (diff-scoped) mode knows the changed record set
    explicit = bool(a.paths)
    dep_triggers = {}
    if explicit:
        resolved = [_resolve_explicit(p, root) for p in a.paths]
        for path, inside in resolved:
            if not inside:
                print("SKIP %s: outside --root %s (its committed bytes cannot be read from this tree)" % (path, root))
        exps = [path for path, inside in resolved if inside]
        if not any(exp.is_dir() for exp in exps):
            # A PASS OVER ZERO ARTIFACTS IS NOT A PASS. Name the root that was actually used, every
            # path that was tried, and exit non-zero -- never the OK line (gpu-sim-f2wn).
            print("nothing was checked: %d path(s) given, none found under %s" % (len(a.paths), root))
            for path, inside in resolved:
                print("  %s%s" % (path, "" if path.is_dir() else " (not a directory)"))
            return 2
    else:
        scoped, err = _changed_records(root, base)
        if scoped is None:
            print("UNVERIFIABLE: cannot diff against %r (%s); refusing to pass" % (base, err))
            return 2
        records, code_only = scoped
        changed_repo, changed_err = _changed_repo_paths(root, base)
        if changed_repo is None:
            print("UNVERIFIABLE: cannot diff declared dependencies against %r (%s); refusing to pass"
                  % (base, changed_err))
            return 2
        dep_triggers, dep_problems = _dependency_scan(root, changed_repo)
        if dep_problems:
            for name, why in dep_problems:
                print("FAIL: %s: measure.json 'depends_on' is unusable: %s" % (name, why))
            print("metrics staleness: %d artifact(s) declare an unusable derivation dependency"
                  % len({name for name, _ in dep_problems}))
            return 1
        # An artifact that DECLARES its record historical stays in scope even when the branch only
        # touches its code: the declaration is a positive claim to verify (measured_at, bytes, the
        # branch's own hands off the record), not a way to be skipped.
        declared_hist = {n for n in set(records) | set(code_only)
                         if (root / "experiments" / n / HISTORICAL_DECLARATION).exists()}
        declared_hist |= {n for n in dep_triggers
                          if (root / "experiments" / n / HISTORICAL_DECLARATION).exists()}
        for name in sorted(code_only):
            if name in records or name in declared_hist:
                continue
            if name in dep_triggers:
                continue
            print("code-only: %s/%s changes no record (%s), so there is nothing to re-measure"
                  % (("experiments"), name, ", ".join(code_only[name][:4])))
        for name in sorted(dep_triggers):
            if name not in records and name not in declared_hist:
                print("dependency scope: %s re-measured because declared dependency %s changed vs %s"
                      % (name, ", ".join(dep_triggers[name]), base))
        exps = [root / "experiments" / n
                for n in sorted(set(records) | declared_hist)]
        exps = sorted(exps + [root / "experiments" / n for n in sorted(dep_triggers)
                              if n not in records and n not in declared_hist],
                      key=lambda p: p.name)
        if not exps:
            # The landed f2wn pin asserts "no artifact is changed by this branch"; a71c narrows
            # the scope to RECORDS, so the sentence keeps the pinned phrase in front and adds
            # the new scope, rather than replacing a landed pin's words.
            print("OK: no artifact is changed by this branch, so no record is being claimed "
                  "(the stage is scoped to artifacts whose RECORD changes)")
            return 0
    checked = 0
    bad = 0
    historical = 0
    for exp in exps:
        if not exp.is_dir():
            print("skip: %s is not a directory" % exp)
            continue
        checked += 1
        decl, why = _historical_declaration(exp)
        if decl is not None:
            ok, msg = _verify_historical(root, exp, decl, (records or {}).get(exp.name), base=base)
            print(("PASS: " if ok else "FAIL: ") + msg)
            bad += 0 if ok else 1
            historical += 1
            continue
        if why:
            print("FAIL: %s: %s is not a valid declaration (%s)"
                  % (exp.name, HISTORICAL_DECLARATION, why))
            bad += 1
            continue
        ok, msgs = check(root, exp, a.verbose, base, (records or {}).get(exp.name))
        for m in msgs:
            print(("PASS: " if ok else "FAIL: ") + m)
        dep_hit = dep_triggers.get(exp.name)
        if dep_hit:
            if ok:
                print("PASS: %s: re-measured because declared dependency %s changed vs %s; the committed "
                      "record still matches this tree" % (exp.name, ", ".join(dep_hit), base))
            else:
                print("FAIL: %s: the committed record is stale after declared derivation dependency %s "
                      "changed vs %s -- re-measure and commit the record, or fix the declaration"
                      % (exp.name, ", ".join(dep_hit), base))
        bad += 0 if ok else 1
    if bad:
        print("metrics staleness: %d of %d artifact(s) carry a record this tree does not produce"
              % (bad, checked))
        return 1
    # THE COUNT IS IN THE PASS, so a zero is visible in the sentence itself rather than inferred from
    # the absence of a skip line (gpu-sim-f2wn).
    if historical:
        print("OK: %d artifact(s) checked, 0 stale (%d historical record(s) verified as unchanged, "
              "%d re-measured)" % (checked, historical, checked - historical))
    else:
        print("OK: %d artifact(s) checked, 0 stale" % checked)
    return 0


if __name__ == "__main__":
    sys.exit(main())
