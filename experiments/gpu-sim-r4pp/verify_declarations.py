#!/usr/bin/env python3
"""gpu-sim-r4pp: nine measure.json declarations, checked against what their artifacts can do.

THE DEFECT (gpu-sim-injp's corpus audit, 2026-12-12, experiments/gpu-sim-injp/output.log): the
copy-based staleness stage deletes an artifact's DECLARED outputs in a copy and requires the
declared command to produce them again. Nine declarations could not, for reasons that are NOT
path defects:

  legacy schema (tbc7)          a string command and tree-relative output paths
  declaration/semantics         a command whose mode is a VERIFIER, not a record generator
  a later rule (hc4w)           TMPDIR inside the tree, refused by the 89mu guard by name
  drift, not defect (the rest)  the tree moved: a retired price, a new compiler warning,
                                a deliberate stale fixture, an edited doc

THE FIX SHAPE, per artifact, decided by MEASUREMENT (see run.sh/output.log):
  * a GENERATOR declaration is true: the command is an argv list, `metrics.json` is among the
    in-artifact outputs, and running it in the stage's COPY re-produces the committed bytes
    without touching the real tree;
  * a HISTORICAL record is declared as one (`historical_record.json`: measured_at + sha256 per
    record + why) and the landed checker verifies the record set instead of re-deriving it --
    the sanctioned form for a record that is correct as history (gpu-sim-a71c).

TWO HALVES, ONE IMPLEMENTATION. This module is BOTH:
  * the CHEAP structural audit (`audit`) that the test imports, so the doc, the record and the
    pin cannot drift;
  * the MEASURED copy-run stage (`copy_run`, the gpu-sim-c55k mechanics: copy the artifact to
    `<root>/experiments/.c55k-<id>-<pid>/`, delete the declared outputs there, run the declared
    command with cwd = the copy) that run.sh executes and make_metrics.py records.
Historically-claimed records are verified through the LANDED checker itself (never a copy of its
logic), so this artifact cannot pass by agreeing with itself.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# What each declaration must be after the fix, and why (the bead's nine).
EXPECTED = {
    "gpu-sim-tbc7": ("generator", "legacy schema migrated: gen_metrics.py IS the generator (it derives "
                                  "the record from the committed control log) and the schema now lists "
                                  "metrics.json among in-artifact outputs"),
    "gpu-sim-hc4w": ("generator", "the child scratch comes from scripts/gate_tmpdir.py, proven outside "
                                  "every work tree, so the 89mu guard no longer refuses the run; the "
                                  "record is written in the artifact directory (the copy)"),
    "gpu-sim-96l8": ("generator", "negative fixture, kept as one: its own run proves the checker refuses "
                                  "a stale record, and its --measure mode really writes the record it "
                                  "declares (relative paths now resolve against --root, f2wn)"),
    "gpu-sim-kme7": ("generator", "the budget measurement runs the slow-marked walk (the fast lane "
                                  "deselected it), takes a TMPDIR outside every tree, and its record "
                                  "keeps the row floor instead of the row count the corpus moves"),
    "gpu-sim-vqjw": ("generator", "already reproduced, but its writer targeted the REAL artifact from a "
                                  "copy; it now writes the artifact directory it runs in"),
    "gpu-sim-8kjd": ("historical", "a drift VERIFIER, not a generator, and the tree's facts drifted "
                                   "further since; the record is correct as history"),
    "gpu-sim-gj6k": ("historical", "asserts the pre-bbx5 price 0.503; the tree measures 0.5191 and the "
                                   "tracked mutation no longer moves the contrast at all"),
    "gpu-sim-ugo9": ("historical", "the -Werror compile that produced the record now reports "
                                   "-Wsign-compare, so the record cannot be re-derived here"),
    "gpu-sim-oui0": ("historical", "the cold/warm build lifecycle exits 1 on its own mutation "
                                   "expectations; the record is correct as history"),
}

PINS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_MAX_THREADS": "1"}


def inputs_digest(root=None):
    """sha256 over what the transcript is a FUNCTION OF -- committed bytes only (gpu-sim-r4pp rework).

    The gate gives run.sh --check 180s; the full replay takes 642s because it re-executes nine
    artifacts' measuring modes in copies.  So --check cannot be a second world-replay, and it must
    not silently become a weaker check either.  What it CAN be is the content-addressed form of the
    same claim: the transcript is printed by THIS file from THESE declarations, so it carries the
    digest of exactly those inputs, and a replay is only owed when one of them moved.  The digest
    covers the checker itself and make_metrics.py (so editing either forces a fresh transcript), and
    for each declaration its measure.json plus every file in the artifact that is not a declared
    output (so regenerating an artifact, or editing the code its command runs, is a mismatch).
    What it does NOT see is the ENVIRONMENT (a new compiler, a different shim): that is what
    --check-full re-derives, and why both modes exist.
    """
    root = Path(root or ROOT).resolve()
    h = hashlib.sha256()
    for name in ("verify_declarations.py", "make_metrics.py"):
        p = HERE / name
        if p.is_file():
            h.update(name.encode() + b"\0" + p.read_bytes())
    # THIS artifact's own code: editing run.sh or a helper must force a fresh transcript too.  Its
    # two PRODUCTS are excluded -- output.log is the transcript the digest is printed INTO (covering
    # it would be circular, and a tampered transcript is caught by make_metrics.py --check re-deriving
    # the record from it) and metrics.json is the record, compared separately by the same call.
    for f in sorted(HERE.iterdir()):
        if f.is_file() and f.name not in ("output.log", "metrics.json"):
            h.update(b"self\0" + f.name.encode() + b"\0" + f.read_bytes())
    for aid in sorted(EXPECTED):
        exp = root / "experiments" / aid
        decl_p = exp / "measure.json"
        h.update(aid.encode() + b"\0")
        if not decl_p.is_file():
            h.update(b"missing-measure.json\n")
            continue
        h.update(decl_p.read_bytes())
        try:
            outs = set(json.loads(decl_p.read_text()).get("outputs") or ["metrics.json"])
        except Exception:                                  # noqa: BLE001 - audit() names the defect
            outs = {"metrics.json"}
        for f in sorted(exp.iterdir()):
            if f.is_file() and f.name not in outs:
                h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()

RECORD_NAMES = {"metrics.json", "measure.json", "job.json", "RUN.json", "manifest.json"}
RECORD_SUFFIXES = (".jsonl", ".csv")


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                          timeout=300)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _blob_sha256(root, commit, rel):
    r = subprocess.run(["git", "-C", str(root), "show", "%s:%s" % (commit, rel)],
                       capture_output=True, timeout=120)
    if r.returncode != 0:
        return None
    return hashlib.sha256(r.stdout).hexdigest()


def _landed_migration_only(root, at, aid, exp):
    """Ask the LANDED staleness checker whether measure.json differs from `at` only by the
    outputs/transcripts declaration split (gpu-sim-nhsm rework 2)."""
    import importlib.util
    script = Path(root) / "scripts" / "check_metrics_staleness.py"
    try:
        spec = importlib.util.spec_from_file_location("_landed_check_metrics_staleness", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return bool(mod._declaration_migration_only(Path(root), at, aid, Path(exp)))
    except Exception:                                  # noqa: BLE001 - no rule, no exemption
        return False


# ---------------------------------------------------------------- structural half (cheap, in the test)

def validate_historical(decl, exp, root):
    """Problems with a historical_record.json, named the way the landed stage names them."""
    problems = []
    if not isinstance(decl, dict):
        return ["historical_record.json is not a JSON object"]
    missing = [k for k in ("measured_at", "record_sha256", "why") if k not in decl]
    if missing:
        problems.append("historical_record.json is missing %s" % ", ".join(missing))
        return problems
    at = str(decl["measured_at"]).strip()
    if not at:
        problems.append("historical_record.json names no measured_at commit")
    elif git(root, "cat-file", "-e", at + "^{commit}").returncode != 0:
        problems.append("measured_at %s is not a commit in this repository" % at)
    hashes = decl.get("record_sha256")
    if not isinstance(hashes, dict) or not hashes:
        problems.append("record_sha256 must be a non-empty map of record file -> sha256")
        return problems
    for rel, want in sorted(hashes.items()):
        path = exp / rel
        if not path.exists():
            problems.append("%s is declared but absent" % rel)
            continue
        got = _sha(path)
        if got != want:
            original = None
            if rel == "measure.json":
                original = _blob_sha256(root, at, "experiments/%s/%s" % (exp.name, rel))
            if (rel == "measure.json" and original is not None and want == original
                    and _landed_migration_only(root, at, exp.name, exp)):
                continue          # declaration-only migration; the ORIGINAL bytes hash is pinned
            problems.append("%s hashes to %s, declared %s (a historical record may not be rewritten; "
                            "file a NEW record)" % (rel, got[:12], str(want)[:12]))
    return problems


def validate_generator(decl, exp, root):
    """Problems with a measure.json that claims to reproduce its own record."""
    problems = []
    if not isinstance(decl, dict):
        return ["measure.json is not a JSON object"]
    cmd = decl.get("command")
    if isinstance(cmd, str):
        problems.append("legacy schema: the command is a STRING (%r); declare an argv list so the "
                        "stage can run it without a shell" % cmd[:60])
        return problems
    if not isinstance(cmd, list) or not cmd or not all(isinstance(c, str) for c in cmd):
        problems.append("command must be a non-empty argv list")
        return problems
    outs = decl.get("outputs") or ["metrics.json"]
    if not isinstance(outs, list) or not all(isinstance(o, str) for o in outs):
        problems.append("outputs must be a list of paths")
        return problems
    for o in outs:
        if o.startswith("/") or ".." in Path(o).parts:
            problems.append("declared output %r is outside the artifact directory" % o)
    if "metrics.json" not in outs:
        problems.append("must list metrics.json among its outputs -- that is the record the stage "
                        "compares")
    for o in outs:
        if not (exp / o).exists():
            problems.append("declares %r as generated, but it is not present in the artifact" % o)
    # the declared command must name a file that EXISTS in the artifact: the legacy declaration
    # pointed at a repo-root-relative experiments/<id>/metrics.json and nothing in the copy.
    named = [c for c in cmd if not c.startswith("-") and (exp / c).exists()]
    if not named:
        problems.append("the command names no file that exists in the artifact directory: %r" % cmd)
    if decl.get("gpu", False) and "scripts/gpu_run.sh" not in " ".join(cmd):
        problems.append("gpu:true but the command does not go through scripts/gpu_run.sh")
    return problems


def audit(root, targets=None):
    """(rows, problems) for every declaration in `targets` under `root`/experiments."""
    root = Path(root)
    targets = list(targets or EXPECTED)
    rows, problems = [], []
    for aid in targets:
        exp = root / "experiments" / aid
        if not exp.is_dir():
            problems.append("%s: no such artifact directory" % aid)
            continue
        hist = exp / "historical_record.json"
        if hist.exists():
            try:
                decl = json.loads(hist.read_text())
            except Exception as exc:                            # noqa: BLE001
                problems.append("%s: historical_record.json does not parse (%s)" % (aid, exc))
                continue
            bad = validate_historical(decl, exp, root)
            kind = "historical"
        else:
            try:
                decl = json.loads((exp / "measure.json").read_text())
            except Exception as exc:                            # noqa: BLE001
                problems.append("%s: measure.json does not parse (%s)" % (aid, exc))
                continue
            bad = validate_generator(decl, exp, root)
            kind = "generator"
        rows.append({"id": aid, "kind": kind, "problems": bad})
        for b in bad:
            problems.append("%s: %s" % (aid, b))
    return rows, problems


# ------------------------------------------------------------------- measured half (copy-run stage)

def _snapshot(d):
    return {p.relative_to(d).as_posix(): _sha(p) for p in sorted(Path(d).rglob("*")) if p.is_file()}


def _tree_state(root):
    r = git(root, "status", "--porcelain", "--untracked-files=normal")
    return {ln for ln in (r.stdout or "").splitlines() if ln.strip()}


def _outside_tmp(root):
    r = subprocess.run([sys.executable, str(Path(root) / "scripts" / "gate_tmpdir.py")],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not (r.stdout or "").strip():
        raise SystemExit("r4pp: no TMPDIR outside every work tree: " + (r.stderr or "").strip()[-300:])
    return r.stdout.strip()


def copy_run(root, aid, verbose=False):
    """(ok, detail): run one declared measuring mode in the stage's own COPY (gpu-sim-c55k).

    Mechanics mirrored from the landed checker's copy stage (and the c55k branch it came from):
    the copy sits at `<root>/experiments/.c55k-<id>-<pid>/` -- the same depth as a real artifact,
    so a run script's `dirname/../..` still reaches src/ and include/ -- the declared outputs are
    deleted THERE, the command runs with cwd = the copy, rc must be 0, every declared output must
    reappear, metrics.json must equal the committed bytes, and the REAL tree must be untouched.
    The copy is scratch and is removed on every exit path.
    """
    root = Path(root).resolve()
    exp = root / "experiments" / aid
    try:
        decl = json.loads((exp / "measure.json").read_text())
    except Exception as exc:                                    # noqa: BLE001
        return False, "measure.json does not parse (%s)" % exc
    cmd = decl.get("command")
    if isinstance(cmd, str):
        return False, "legacy schema: string command %r" % cmd[:60]
    outs = decl.get("outputs") or ["metrics.json"]
    if not (exp / "metrics.json").exists():
        return False, "metrics.json is not present to compare against"
    committed = (exp / "metrics.json").read_bytes()
    bound = float(decl.get("wall_bound_s", 600))
    scratch = root / "experiments"
    run_dir = None
    before_tree = _tree_state(root)
    try:
        run_dir = Path(tempfile.mkdtemp(prefix=".c55k-%s-" % aid, dir=str(scratch)))
        shutil.rmtree(run_dir)
        shutil.copytree(exp, run_dir, symlinks=True)
        for o in outs:
            p = run_dir / o
            if p.exists():
                p.unlink()
        before = _snapshot(run_dir)
        env = dict(os.environ, **PINS)
        tmp = _outside_tmp(root)
        env.update({"TMPDIR": tmp, "TEMP": tmp, "TMP": tmp, "GPU_SIM_ROOT": str(root),
                    "CUDA_VISIBLE_DEVICES": ""})
        try:
            run = subprocess.run(cmd, cwd=str(run_dir), env=env, capture_output=True, text=True,
                                 timeout=bound)
        except subprocess.TimeoutExpired:
            return False, "exceeded its declared wall bound (%ss)" % bound
        after = _snapshot(run_dir)
        copy_metrics = run_dir / "metrics.json"
        same = copy_metrics.exists() and copy_metrics.read_bytes() == committed
        missing = [o for o in outs if not (run_dir / o).exists()]
        rewrote = sorted([r for r, h in after.items() if before.get(r) != h]
                         + [r for r in before if r not in after])
        unexpected = [r for r in rewrote if r not in set(outs)]
    finally:
        if run_dir is not None:
            shutil.rmtree(run_dir, ignore_errors=True)
    after_tree = _tree_state(root)
    wrote_tree = sorted(after_tree - before_tree)
    if wrote_tree:
        return False, ("the copy run MODIFIED THE REAL TREE: %s (a measuring mode resolved the tree "
                       "through git/root from inside the copy)" % ", ".join(wrote_tree[:6]))
    where = "in a copy"
    if run.returncode != 0:
        tail = ((run.stdout or "") + (run.stderr or ""))[-500:].strip()
        return False, "measuring mode exited %d %s: %s" % (run.returncode, where, tail)
    if missing:
        return False, ("declares %s as generated, but the declared command does not produce %s %s"
                       % (", ".join(outs), ", ".join(missing), where))
    if not same:
        return False, "the COMMITTED metrics.json is not what this tree measures %s" % where
    note = (" [%s; the tree was not modified%s]" % (where, "; also rewrote " + ", ".join(unexpected)
                                                    if unexpected else ""))
    # NOTHING IN `detail` MAY VARY BETWEEN RUNS (gpu-sim-r4pp): it is written into the committed
    # record and the transcript, and run.sh --check byte-compares both on a replay. A wall clock here
    # made every replay differ -- the record would have been a function of the host, not the code.
    return True, (("%s %s %s" % (" ".join(cmd), where, "reproduced metrics.json byte-for-byte"))
                  if not verbose else
                  ("%s %s reproduced metrics.json byte-for-byte%s" % (aid, " ".join(cmd), note)))


def verify_historical(aid, root):
    """Delegate to the LANDED checker; never re-implement its verdict here."""
    root = Path(root).resolve()
    r = subprocess.run([sys.executable, str(root / "scripts" / "check_metrics_staleness.py"),
                        "--root", str(root), "experiments/%s" % aid],
                       capture_output=True, text=True, timeout=300)
    out = (r.stdout or "") + (r.stderr or "")
    ok = r.returncode == 0 and "HISTORICAL record verified" in out
    first = next((ln for ln in out.splitlines() if "HISTORICAL" in ln or ln.startswith("FAIL")), out[-200:])
    return ok, first.strip()


def run_all(root=None):
    """Every declaration, verified: (rows, controls, problems). Prints one marker per row."""
    root = Path(root or ROOT).resolve()
    rows, problems = audit(root)
    ctl = {}
    # CONTROL, negative: a declaration whose command does not write its declared record must FAIL
    # by name (the stage's own rule, reproduced in a copy of a synthetic artifact).
    tmp = Path(tempfile.mkdtemp(prefix="r4pp-ctl-", dir=_outside_tmp(root)))
    try:
        neg = tmp / "neg"
        neg.mkdir()
        (neg / "measure.json").write_text(json.dumps({"command": ["bash", "run.sh"],
                                                      "gpu": False, "wall_bound_s": 60,
                                                      "outputs": ["metrics.json"]}))
        (neg / "run.sh").write_text("#!/usr/bin/env bash\necho 'I write nothing'\n")
        (neg / "metrics.json").write_text("{}\n")
        ok, detail = copy_run_dir(neg, root, tmp)
        said = "does not produce" in detail
        ctl["negative"] = {"must": "refuse a declared output the command does not write",
                           "refused": (not ok) and said, "detail": detail}
        # CONTROL, positive: the same artifact WITH a writer must pass, or the negative control
        # would be satisfied by a stage that refuses everything.
        pos = tmp / "pos"
        pos.mkdir()
        (pos / "measure.json").write_text(json.dumps({"command": ["bash", "run.sh"],
                                                      "gpu": False, "wall_bound_s": 60,
                                                      "outputs": ["metrics.json"]}))
        (pos / "run.sh").write_text("#!/usr/bin/env bash\nprintf '{}\\n' > metrics.json\n")
        (pos / "metrics.json").write_text("{}\n")
        ok, detail = copy_run_dir(pos, root, tmp)
        ctl["positive"] = {"must": "accept the same declaration once the command writes the record",
                           "accepted": ok, "detail": detail}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("R4PPCTL name=negative status=%s" % ("ok" if ctl["negative"]["refused"] else "fail"))
    print("R4PPCTL name=positive status=%s" % ("ok" if ctl["positive"]["accepted"] else "fail"))
    if not ctl["negative"]["refused"]:
        problems.append("negative control: a command that writes nothing was NOT refused")
    if not ctl["positive"]["accepted"]:
        problems.append("positive control: a command that DOES write the record was refused")
    for r in rows:
        aid = r["id"]
        if r["problems"]:
            ok, detail = False, "; ".join(r["problems"])
        elif r["kind"] == "historical":
            ok, detail = verify_historical(aid, root)
        else:
            ok, detail = copy_run(root, aid, verbose=True)
        r["status"] = "ok" if ok else "fail"
        r["detail"] = detail
        # the FULL detail, not a slice: a 400-char cut made json.loads fail on the longer rows, and
        # the record then carried half a sentence -- a citation cut before its claim (gpu-sim-r4pp)
        print("R4PPDECL id=%s kind=%s status=%s detail=%s"
              % (aid, r["kind"], r["status"], json.dumps(detail)))
        if not ok:
            problems.append("%s: %s" % (aid, detail))
    return rows, ctl, problems


def copy_run_dir(exp, root, scratch_parent):
    """copy_run for a SYNTHETIC artifact directory (the controls), same mechanics."""
    root = Path(root)
    outs = json.loads((exp / "measure.json").read_text()).get("outputs") or ["metrics.json"]
    committed = (exp / "metrics.json").read_bytes()
    run_dir = Path(tempfile.mkdtemp(prefix=".c55k-%s-" % exp.name, dir=str(root / "experiments")))
    shutil.rmtree(run_dir)
    try:
        shutil.copytree(exp, run_dir)
        for o in outs:
            (run_dir / o).unlink(missing_ok=True)
        env = dict(os.environ, **PINS)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["TMPDIR"] = env["TEMP"] = env["TMP"] = _outside_tmp(root)
        run = subprocess.run(json.loads((exp / "measure.json").read_text())["command"],
                             cwd=str(run_dir), env=env, capture_output=True, text=True, timeout=120)
        missing = [o for o in outs if not (run_dir / o).exists()]
        same = (run_dir / "metrics.json").exists() and \
            (run_dir / "metrics.json").read_bytes() == committed
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
    if run.returncode != 0:
        return False, "control command exited %d" % run.returncode
    if missing:
        return False, ("declares %s as generated, but the declared command does not produce %s in a "
                       "copy" % (", ".join(outs), ", ".join(missing)))
    if not same:
        return False, "control record mismatch"
    return True, "reproduced in a copy"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--digest" in argv:
        print(inputs_digest(ROOT))
        return 0
    if "--audit-only" in argv:
        rows, problems = audit(ROOT)
        for r in rows:
            print("R4PP id=%s kind=%s problems=%d" % (r["id"], r["kind"], len(r["problems"])))
            for b in r["problems"]:
                print("  PROBLEM %s" % b)
        print("R4PP declarations=%d generator=%d historical=%d"
              % (len(rows), sum(r["kind"] == "generator" for r in rows),
                 sum(r["kind"] == "historical" for r in rows)))
        if problems:
            print("R4PP AUDIT FAILED: %d problem(s)" % len(problems))
            return 1
        print("R4PP AUDIT OK")
        return 0
    # FIRST line: the digest of what this transcript is a function of.  run.sh --check compares it
    # with the one the COMMITTED transcript carries, which is how a 180s gate can witness a 642s
    # replay without pretending it ran one.
    print("R4PPDIGEST inputs=%s" % inputs_digest(ROOT))
    rows, ctl, problems = run_all(ROOT)
    # make_metrics.py derives the record from THIS transcript; these totals are its operands.
    print("R4PP declarations=%d generator=%d historical=%d ok=%d"
          % (len(rows), sum(r["kind"] == "generator" for r in rows),
             sum(r["kind"] == "historical" for r in rows),
             sum(r["status"] == "ok" for r in rows)))
    print("R4PP controls=2 ok=%d" % (int(ctl["negative"]["refused"]) + int(ctl["positive"]["accepted"])))
    if problems:
        print("R4PP RUN FAILED: %d problem(s)" % len(problems))
        for p in problems[:12]:
            print("  PROBLEM %s" % p)
        return 1
    print("R4PP RUN OK: nine declarations hold; two controls refused/accepted as required")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
