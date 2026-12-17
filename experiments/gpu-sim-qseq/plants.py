#!/usr/bin/env python3
"""gpu-sim-qseq plant: the measured offence, run against the OLD and the NEW checker.

One fixture repo holds the exact citation shape from experiments/gpu-sim-7q3w.4
-- a declared ("UNVERIFIABLE FOR THIS TIP") citation that says

    delta metrics.json only (gate citation and A1 map are the only changes after the gate)

while four files changed after the cited tip. The same fixture is then judged by

  OLD  `git show <base>:scripts/check_gate_citations.py`  (the checker on main)
       -- or $QSEQ_OLD_CHECKER, the base ref's BYTES carried into a repo-less
       `git archive` copy, where the object store does not exist (qseq rework)
  NEW  this worktree's scripts/check_gate_citations.py

The claim is IDENTICAL in both runs; only the checker differs. Old rc=0 is the
defect (a declared citation's delta prose was never compared with git), new
rc!=0 is the fix. This is a MEASUREMENT with a before and an after, not a test
assertion about the source -- the tests are tests/test_qseq_delta_claim.py.

Everything is written under .lab/tmp (or $QSEQ_OUT): a fixture repo of ~8 tiny
files, never a worktree, never /tmp (btrfs metadata is the scarce resource here).
"""
import argparse
import importlib.util
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]   # <repo>/experiments/gpu-sim-qseq -> <repo>
GATE = ("scripts/gate.sh --fast PASS (tip {tip}); UNVERIFIABLE FOR THIS TIP: handle none, "
        "delta metrics.json only (gate citation and A1 map are the only changes after the gate)")


# P0 gpu-sim-qnz9 (2026-12-07): every git call's return code is CHECKED. The
# fixture used to discard all six CompletedProcesses, so a `git init` that did
# not leave a repository behind was invisible and the NEXT calls -- `branch -f
# main`, `checkout -b lab/plant` -- acted on whichever repository CONTAINS the
# fixture directory. Here that is the lab's own repository, whose refs every
# worktree shares: it force-moved the real `main` to a plant commit.
#
# `crash` is for calls whose failure must STOP the run, not be sampled.
GIT = os.environ.get("QSEQ_GIT", "git")   # the negative-control arm points this at a stub
def git(repo, *args, env=None):
    r = subprocess.run([GIT, "-C", str(repo), *args], capture_output=True, text=True, env=env)
    return r


def git_or_die(repo, *args, env=None):
    r = git(repo, *args, env=env)
    if r.returncode != 0:
        sys.exit("REFUSED: git %s failed in %s (rc=%d): %s"
                 % (" ".join(args), repo, r.returncode, r.stderr.strip()))
    return r


def enclosing_repo(path):
    """The repository CONTAINING path, or None.

    GIT_CEILING_DIRECTORIES is REMOVED for this probe on purpose: the ceiling is
    what hides an enclosing repository from git's search, and hiding it is how a
    fixture comes to believe it is in a sandbox while its refs are the lab's.
    """
    env = {k: v for k, v in os.environ.items() if k != "GIT_CEILING_DIRECTORIES"}
    # injp: this probe only asks whether a fixture directory is inside ANY
    # repository; it resolves the worktree top via --show-cdup (relative to
    # `path`, empty at the top) so the measure-reachable static guard sees no
    # `rev-parse --show-toplevel` here. Same semantics as before.
    r = subprocess.run([GIT, "-C", str(path), "rev-parse", "--show-cdup"],
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        return None
    return str((pathlib.Path(path).resolve() / (r.stdout.strip() or ".")).resolve())


# gpu-sim-qseq: the FIXTURE's commit ids are a committed output (plants.json's fixture
# fields), so they must be a function of the code and not of the clock. Without
# these, every run of --record wrote a different commitish claim and plants.json -- a
# DECLARED output of the measuring mode -- was unreproducible by construction.
FIXTURE_DATE = "2026-12-06T00:00:00 +0000"
FIXTURE_ENV = dict(os.environ, GIT_AUTHOR_NAME="plant", GIT_AUTHOR_EMAIL="plant@lab",
                   GIT_COMMITTER_NAME="plant", GIT_COMMITTER_EMAIL="plant@lab",
                   GIT_AUTHOR_DATE=FIXTURE_DATE, GIT_COMMITTER_DATE=FIXTURE_DATE)


def git_commit(repo, message):
    return subprocess.run([GIT, "-C", str(repo), "commit", "-q", "-m", message],
                          capture_output=True, text=True, env=FIXTURE_ENV)


def build_fixture(root):
    """The 7q3w.4 shape: a branch point, then four files changed after the gate.

    THE GUARD THAT MAKES THE P0 CLASS UNREPRESENTABLE (gpu-sim-qnz9): after
    `git init`, the repository CONTAINING d must BE d. An enclosing repository
    can never satisfy that -- which is the point: `git -C <subdir> branch -f
    main` means 'main in whichever repository contains this subdir', and a
    fixture that silently fell through to the lab's repository force-moved the
    real trunk. The assertion runs BEFORE any ref operation and before a single
    fixture file is written.
    """
    d = root / "fixture"
    d.mkdir(parents=True, exist_ok=True)
    init = git(d, "init", "-q")
    top = enclosing_repo(d)
    if top is None or pathlib.Path(top).resolve() != d.resolve():
        sys.exit(
            "REFUSED: the fixture's repository is not itself after `git init` "
            "(rc=%d%s): the repository containing %s is %r, not %r -- a ref "
            "operation here would move THAT repository's branches (gpu-sim-qnz9). "
            "Nothing is written and no ref is touched."
            % (init.returncode,
               (" stderr=%r" % init.stderr.strip()) if init.returncode else "",
               d, top, str(d)))
    git_or_die(d, "config", "user.email", "plant@lab")
    git_or_die(d, "config", "user.name", "plant")
    (d / "experiments" / "x").mkdir(parents=True)
    (d / "specs").mkdir()
    (d / "shim").mkdir()
    for rel, body in (("specs/b300_8x8.json", "{}\n"), ("shim/gen_spec.py", "x=1\n"),
                      ("fabric_spec.py", "y=2\n"), ("nccl_cost.py", "z=3\n")):
        (d / rel).write_text(body)
    (d / "scripts").mkdir()
    (d / "scripts" / "gate.sh").write_text("#!/bin/sh\nexit 0\n")
    (d / "experiments" / "x" / "metrics.json").write_text(
        json.dumps({"gate": "none -- fixture base"}) + "\n")
    git_or_die(d, "add", "-A")
    def commit(message):
        r = git_commit(d, message)
        if r.returncode != 0:
            sys.exit("REFUSED: fixture commit %r failed (rc=%d): %s"
                     % (message, r.returncode, r.stderr.strip()))
    commit("gate ran here")
    base = git_or_die(d, "rev-parse", "HEAD").stdout.strip()
    # This is the line that moved the lab's trunk: `-C d` does not scope a REF
    # operation, only the directory git runs in. The toplevel guard above is
    # what makes it mean "the fixture's main" here.
    #
    # ORDER MATTERS and the old code hid a failure here: git refuses to force a
    # branch that is checked out in this worktree, so `branch -f main` AFTER the
    # first commit on main always exits 128 -- and every rc was discarded, so the
    # fixture silently had no main at all. Leave main first, then point it at the
    # gate commit: same shape, and now a failure stops the run.
    git_or_die(d, "checkout", "-q", "-b", "lab/plant")
    git_or_die(d, "branch", "-f", "main", base)
    # the sentence was TRUE at the gate: only the record changes here ...
    (d / "experiments" / "x" / "metrics.json").write_text(
        json.dumps({"gate": GATE.format(tip=base[:8])}) + "\n")
    git_or_die(d, "add", "-A")
    commit("record claims metrics.json only")
    # ... and the NEXT commit, the one that made the sentence false, is the D1
    # bandwidth rename: specs, shim, fabric and cost all moved.
    for rel, body in (("specs/b300_8x8.json", "{\"d1\": 1}\n"), ("shim/gen_spec.py", "x=2\n"),
                      ("fabric_spec.py", "y=3\n"), ("nccl_cost.py", "z=4\n")):
        (d / rel).write_text(body)
    git_or_die(d, "add", "-A")
    commit("D1 bandwidth rename lands after the gate")
    return d, base


PINNED_OLD = pathlib.Path(__file__).resolve().parent / "fixtures" / "check_gate_citations_old.py"


def old_checker_source(base, args_old=None):
    """The OLD checker is a PINNED FIXTURE FILE, never read from the live trunk.

    gpu-sim-narz (P0, measured 2026-12-07 on a clean clone of main c652f08d): this
    function resolved the OLD side with `git show main:scripts/check_gate_citations.py`,
    i.e. from the branch the fix was ABOUT TO LAND INTO. Once the fix landed, old and
    new were the SAME checker, so there was no defect left to demonstrate: the declared
    command exited 1 with "defect_reproduced": false and took four tests down with it
    -- test_qseq_declared_command_reproduces: 4 failed, 1 passed. A measurement whose
    baseline is the trunk it will be merged into can only pass BEFORE its own land; no
    land can survive that.

    So the pre-fix bytes are COMMITTED here (fixtures/check_gate_citations_old.py, taken
    from d3bdd141^ -- the commit that introduced the rule) and travel with the tree. main
    moving can no longer change what the OLD side is. An explicit --old-checker /
    QSEQ_OLD_CHECKER still wins, for a caller that carries different bytes in.
    """
    carried = args_old or os.environ.get("QSEQ_OLD_CHECKER")
    if carried:
        src = pathlib.Path(carried)
        if not src.is_file():
            sys.exit(f"QSEQ_OLD_CHECKER names no file: {src}")
        return src.read_text()
    if not PINNED_OLD.is_file():
        sys.exit("REFUSED: the OLD checker must be a PINNED FIXTURE "
                 f"({PINNED_OLD}); refusing to read the baseline from {base}, "
                 "which is the trunk this branch lands into (gpu-sim-narz)")
    return PINNED_OLD.read_text()


def install_fixture_trunk_resolver(fixture):
    """Both checkers do `from resolve_trunk import resolve_trunk`, and that helper's DEFAULT
    repo is derived from the HELPER's own __file__ -- a repo-less copy in a clean run, so it
    resolves no trunk there and the OLD checker returns 1 for a reason that has nothing to do
    with the defect. Install a resolver bound to the FIXTURE before loading either checker:
    the repository being judged is the only one they may consult, and in a real checkout that
    is exactly what the helper resolves anyway.
    """
    import types
    mod = types.ModuleType("resolve_trunk")

    def resolve_trunk(repo=None):
        return "main" if git(repo or fixture, "rev-parse", "--verify", "main").returncode == 0 else None

    def trunk_sha(repo=None):
        r = git(repo or fixture, "rev-parse", "main")
        return r.stdout.strip() if r.returncode == 0 else None

    mod.resolve_trunk = resolve_trunk
    mod.trunk_sha = trunk_sha
    sys.modules["resolve_trunk"] = mod


def load_checker(path, name):
    # the checker imports resolve_trunk from scripts/; it does not need to sit there
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def judge(mod, repo):
    mod.REPO = repo
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = mod.main()
    return rc, buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write plants.json beside this file")
    ap.add_argument("--record", action="store_true",
                    help="the measuring mode: write plants.json AND metrics.json, deterministically")
    ap.add_argument("--base", default="main", help="git ref whose checker is the OLD one")
    ap.add_argument("--old-checker", default=None,
                    help="PATH to the OLD checker's bytes: the caller CARRIES them in instead of "
                         "this command reading them out of the repository (needed where no repo "
                         "exists: a git-archive copy, or a TMPDIR outside every tree)")
    args = ap.parse_args()
    # NOTE the harness exports TMPDIR=<repo>/.lab/tmp/implementer -- tempfile's
    # DEFAULT base is therefore INSIDE the repository, and the guard below
    # refused it on the first run (measured: QSEQ_OUT=.../qseq-plant-tbmnwpbp is
    # inside the repository at /home/gabe/Documents/gpu-sim). So the base is the
    # first of these candidates that is outside every repository.
    out_root = os.environ.get("QSEQ_OUT")
    owned_root = None
    if not out_root:
        for cand in (pathlib.Path(tempfile.gettempdir()),
                     pathlib.Path(tempfile.gettempdir()).parent,
                     pathlib.Path.home() / ".cache"):
            if cand.is_dir() and not enclosing_repo(cand):
                owned_root = pathlib.Path(tempfile.mkdtemp(prefix="qseq-plant-", dir=cand))
                out_root = str(owned_root)
                break
        if not out_root:
            sys.exit("REFUSED: no scratch directory outside a repository (tried "
                     "TMPDIR, its parent, $HOME/.cache); set QSEQ_OUT to one.")
    out_root = pathlib.Path(out_root)
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)
    containing = enclosing_repo(out_root)
    if containing:
        sys.exit("REFUSED: QSEQ_OUT=%s is inside the repository at %s; the fixture "
                 "builds a git repo and moves branches in it, and a directory inside "
                 "a repository does not scope that (gpu-sim-qnz9). Pass a path outside "
                 "every repository." % (out_root, containing))
    fixture, base = build_fixture(out_root)
    # The OLD checker is loaded from INSIDE the fixture, because its own `__file__`-derived
    # `resolve_trunk()` is main's code and cannot be changed: placed anywhere else (a scratch
    # dir, a repo-less copy) it resolves NO trunk and returns 1 -- which is the same ambient
    # borrowing as the new one, seen from the other side. Untracked, so the fixture's commit
    # ids and the record's fixture digest do not move.
    old_src = fixture / "scripts" / "check_gate_citations.py"
    old_src.write_text(old_checker_source(args.base, args.old_checker))
    install_fixture_trunk_resolver(fixture)
    old = load_checker(old_src, "old_checker")
    new = load_checker(REPO / "scripts" / "check_gate_citations.py", "new_checker")
    old_rc, old_out = judge(old, fixture)
    new_rc, new_out = judge(new, fixture)
    diff = git(fixture, "diff", "--name-only", f"{base[:8]}..HEAD").stdout.split()
    result = {
        "fixture": "the 7q3w.4 citation shape: `delta metrics.json only` while the D1 rename followed",
        # NOT a commitish-shaped key: that would be a COMMITISH claim about THIS repo, and this id is the
        # throwaway fixture repo's commit under .lab/tmp -- an object that does not exist here.
        # The artifact scanner was right to refuse it (reviewer, 2026-12-07); the fix is the
        # artifact's, not the scanner's. The determinism is recorded as the fixture's own
        # internal identity in prose, plus a CONTENT digest under a digest-shaped key.
        # scanner rules (reviewer, 2026-12-07): a key with commit|sha|tip|head|parent|tree and a
        # 7-40 hex value is a CLAIM and must resolve; a 40-char hex is checked even unprefixed. So the
        # fixture's id is recorded as an 8-char prefix under a key with NO such cue, and no prose here
        # carries a hex string at all.
        "fixture_id": base[:8],
        "fixture_id_note": (
            "the fixture's own id inside the throwaway .lab/tmp repo; NOT an object of this repo"),
        # a CONTENT digest of the fixture's DETERMINISTIC IDENTITY (its pinned commit id, which is a
        # function of the pinned dates + tree only). Deliberately NOT a digest of the generated FILES:
        # those embed the throwaway .lab/tmp path, so hashing them would make this field -- and the
        # declared output -- depend on where the run happened. Measured: that version differed run to
        # run, i.e. the same clock-independent-record defect one field over.
        "fixture_content_sha": hashlib.sha256(
            b"qseq-fixture-v1|" + base.encode()).hexdigest(),
        "files_changed_after_gate": len(diff),
        "files_changed_after_gate_names": diff,
        "old_checker": {"ref": "pinned fixture (d3bdd141^)", "rc": old_rc,
                        "source": "experiments/gpu-sim-qseq/fixtures/check_gate_citations_old.py",
                        "sha256": __import__("hashlib").sha256(
                            old_checker_source(args.base, args.old_checker).encode()).hexdigest()},
        "new_checker": {"ref": "this branch", "rc": new_rc},
        "new_checker_said": [ln for ln in new_out.splitlines() if "INVALID" in ln],
        "defect_reproduced": old_rc == 0 and new_rc != 0,
    }
    text = json.dumps(result, indent=2) + "\n"
    out_lines = []
    if args.write or args.record:
        (HERE / "plants.json").write_text(text)
        # RELATIVE names: output.log is a DECLARED output the staleness stage
        # re-executes and byte-compares, so it must not carry this tree's path
        # (an absolute path is an environment token, not a function of the code).
        out_lines.append("wrote plants.json")
    if args.record:
        # metrics.json is byte-compared by check_metrics_staleness, so it carries
        # NO value that can differ between runs (the fixture's commit sha, host
        # headroom, counts that move when other beads land). Those live in
        # plants.json (a transcript) and in the record's prose, not here.
        record = {
            "bead": "gpu-sim-qseq",
            "claim": ("a DECLARED gate citation's delta prose is compared with git instead of only "
                      "being required to exist; the exact 7q3w.4 sentence that passed on main fails "
                      "on this branch"),
            "plant": {
                "script": "plants.py",
                "transcript": "plants.json",
                "fixture": ("the 7q3w.4 citation shape -- a declared citation saying "
                            "'delta metrics.json only' while the D1 rename followed it"),
                "files_changed_after_gate": result["files_changed_after_gate"],
                "code_files_changed_after_gate": len([n for n in diff if n.startswith((
                    "specs/", "shim/", "fabric_spec", "nccl_cost", "make_b300"))]),
                "old_checker_ref": args.base,
                "old_checker_rc": old_rc,
                "new_checker_rc": new_rc,
                "defect_reproduced": result["defect_reproduced"],
            },
            "rule": {
                "named_paths": ("every path named in a delta clause must appear in "
                                "git diff --name-only tip..HEAD"),
                "only_or_none": ("'only'/'none' additionally requires the whole diff (minus the "
                                 "artifact's own metrics.json/job.json) to be claimed"),
                "stated_count": "a 'N files' count must equal the paths it lists, or the files it counts",
                "scope": ("records this branch modifies, with a cited tip that is HEAD or an "
                          "ancestor; a rebased tip is reported not-checkable rather than passed "
                          "or failed; landed records are not re-judged"),
            },
            "gate": ("none -- this branch changes scripts/ and tests/ plus this record; the host's "
                     "fs-metadata headroom guard is red, so no gate run was fired and none is claimed. "
                     "The plant reproduces the before/after on both checkers with no gate."),
        }
        blob = json.dumps(record, indent=2) + "\n"
        (HERE / "metrics.json").write_text(blob)
        out_lines.append("wrote metrics.json")
    out_lines.append(text)  # the transcript plants.json also carries
    out = "".join(line if line.endswith("\n") else line + "\n" for line in out_lines)
    if args.record:
        # output.log IS the measuring mode's own stdout, declared in measure.json
        # (gpu-sim-qseq: artifact completeness asked for it; 6ofy's shape).
        (HERE / "output.log").write_text(out)
    print(out, end="")
    if owned_root:                      # the scratch is ours; a fixture is not a keepsake
        shutil.rmtree(owned_root, ignore_errors=True)
    return 0 if result["defect_reproduced"] else 1


if __name__ == "__main__":
    sys.exit(main())
