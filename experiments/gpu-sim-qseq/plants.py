#!/usr/bin/env python3
"""gpu-sim-qseq plant: the measured offence, run against the OLD and the NEW checker.

One fixture repo holds the exact citation shape from experiments/gpu-sim-7q3w.4
-- a declared ("UNVERIFIABLE FOR THIS TIP") citation that says

    delta metrics.json only (gate citation and A1 map are the only changes after the gate)

while four files changed after the cited tip. The same fixture is then judged by

  OLD  `git show <base>:scripts/check_gate_citations.py`  (the checker on main)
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
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]   # <repo>/experiments/gpu-sim-qseq -> <repo>
GATE = ("scripts/gate.sh --fast PASS (tip {tip}); UNVERIFIABLE FOR THIS TIP: handle none, "
        "delta metrics.json only (gate citation and A1 map are the only changes after the gate)")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


# gpu-sim-qseq: the FIXTURE's commit ids are a committed output (plants.json's fixture
# fields), so they must be a function of the code and not of the clock. Without
# these, every run of --record wrote a different commitish claim and plants.json -- a
# DECLARED output of the measuring mode -- was unreproducible by construction.
FIXTURE_DATE = "2026-12-06T00:00:00 +0000"
FIXTURE_ENV = dict(os.environ, GIT_AUTHOR_NAME="plant", GIT_AUTHOR_EMAIL="plant@lab",
                   GIT_COMMITTER_NAME="plant", GIT_COMMITTER_EMAIL="plant@lab",
                   GIT_AUTHOR_DATE=FIXTURE_DATE, GIT_COMMITTER_DATE=FIXTURE_DATE)


def git_commit(repo, message):
    return subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", message],
                          capture_output=True, text=True, env=FIXTURE_ENV)


def build_fixture(root):
    """The 7q3w.4 shape: a branch point, then four files changed after the gate."""
    d = root / "fixture"
    d.mkdir(parents=True, exist_ok=True)
    git(d, "init", "-q")
    git(d, "config", "user.email", "plant@lab")
    git(d, "config", "user.name", "plant")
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
    git(d, "add", "-A")
    git_commit(d, "gate ran here")
    base = git(d, "rev-parse", "HEAD").stdout.strip()
    git(d, "branch", "-f", "main", base)
    git(d, "checkout", "-q", "-b", "lab/plant")
    # the sentence was TRUE at the gate: only the record changes here ...
    (d / "experiments" / "x" / "metrics.json").write_text(
        json.dumps({"gate": GATE.format(tip=base[:8])}) + "\n")
    git(d, "add", "-A")
    git_commit(d, "record claims metrics.json only")
    # ... and the NEXT commit, the one that made the sentence false, is the D1
    # bandwidth rename: specs, shim, fabric and cost all moved.
    for rel, body in (("specs/b300_8x8.json", "{\"d1\": 1}\n"), ("shim/gen_spec.py", "x=2\n"),
                      ("fabric_spec.py", "y=3\n"), ("nccl_cost.py", "z=4\n")):
        (d / rel).write_text(body)
    git(d, "add", "-A")
    git_commit(d, "D1 bandwidth rename lands after the gate")
    return d, base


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
    args = ap.parse_args()
    out_root = pathlib.Path(os.environ.get("QSEQ_OUT") or (REPO / ".lab" / "tmp" / "qseq-plant"))
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)
    fixture, base = build_fixture(out_root)
    old_src = out_root / "old_checker.py"
    r = git(REPO, "show", f"{args.base}:scripts/check_gate_citations.py")
    if r.returncode != 0:
        sys.exit(f"cannot read the OLD checker from {args.base}: {r.stderr.strip()}")
    old_src.write_text(r.stdout)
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
        "old_checker": {"ref": args.base, "rc": old_rc},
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
    return 0 if result["defect_reproduced"] else 1


if __name__ == "__main__":
    sys.exit(main())
