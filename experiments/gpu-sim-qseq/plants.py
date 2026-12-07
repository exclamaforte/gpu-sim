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
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]   # <repo>/experiments/gpu-sim-qseq -> <repo>
GATE = ("scripts/gate.sh --fast PASS (tip {tip}); UNVERIFIABLE FOR THIS TIP: handle none, "
        "delta metrics.json only (gate citation and A1 map are the only changes after the gate)")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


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
    git(d, "commit", "-q", "-m", "gate ran here")
    base = git(d, "rev-parse", "HEAD").stdout.strip()
    git(d, "branch", "-f", "main", base)
    git(d, "checkout", "-q", "-b", "lab/plant")
    # the sentence was TRUE at the gate: only the record changes here ...
    (d / "experiments" / "x" / "metrics.json").write_text(
        json.dumps({"gate": GATE.format(tip=base[:8])}) + "\n")
    git(d, "add", "-A")
    git(d, "commit", "-q", "-m", "record claims metrics.json only")
    # ... and the NEXT commit, the one that made the sentence false, is the D1
    # bandwidth rename: specs, shim, fabric and cost all moved.
    for rel, body in (("specs/b300_8x8.json", "{\"d1\": 1}\n"), ("shim/gen_spec.py", "x=2\n"),
                      ("fabric_spec.py", "y=3\n"), ("nccl_cost.py", "z=4\n")):
        (d / rel).write_text(body)
    git(d, "add", "-A")
    git(d, "commit", "-q", "-m", "D1 bandwidth rename lands after the gate")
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
        "cited_tip": base,
        "files_changed_after_gate": len(diff),
        "files_changed_after_gate_names": diff,
        "old_checker": {"ref": args.base, "rc": old_rc},
        "new_checker": {"ref": "this branch", "rc": new_rc},
        "new_checker_said": [ln for ln in new_out.splitlines() if "INVALID" in ln],
        "defect_reproduced": old_rc == 0 and new_rc != 0,
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.write:
        (HERE / "plants.json").write_text(text)
        print(f"wrote {HERE / 'plants.json'}")
    print(text, end="")
    return 0 if result["defect_reproduced"] else 1


if __name__ == "__main__":
    sys.exit(main())
