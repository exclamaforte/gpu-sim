#!/usr/bin/env python3
"""gpu-sim-vxle: ask the GATE's OWN code what it would decide, both sides.

The bead's AC 4 requires the cost to be MEASURED, not asserted: before this
bead the workspace test was an ordinary failing id, i.e. a CANDIDATE, which is
what forces the paired base-side suite (base 1413s against presubmit.timeout
3000 -> GATE-DEFERRED). After the entry, it is not a candidate (or, once its
window lapses, it is tolerated and PRINTED).

This script does not re-implement the gate's parse. It imports the executing
lab.py (the harness root this lab runs on) and calls the two functions the gate
itself decides with:

    lab.reviewed_environment_sensitive_map(clone)  # MAIN's copy of the list
    lab.suite_new_failure_ids(current, base, set(map))

The input tree is a `git clone --shared --no-checkout` of this repository whose
`refs/heads/main` is pointed at the side under test -- exactly the shape
`reviewed_environment_sensitive_map` reads (`git -C <root> show main:<path>`):

  without (pre-vxle): main = 7c6528cf, the tip this branch was based on, whose
                      list has no entry -> empty map -> both id spellings are
                      candidates.
  with (head)       : main = this branch's HEAD -> both spellings are in the
                      map with the entry's window -> zero candidates.

Only derived numbers are printed (key counts, the window, candidate counts), so
the transcript is a function of the code and reproduces byte for byte.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PRE_VXLE = "7c6528cf"          # main's tip when the branch was cut (pre-entry)
WORKSPACE_DOTTED = ("test_94pp_read_only_integration."
                    "test_read_only_mode_is_not_refused_in_the_integration_tree")
WORKSPACE_CANONICAL = ("tests/test_94pp_read_only_integration.py"
                       "::test_read_only_mode_is_not_refused_in_the_integration_tree")
CURRENT = sorted({WORKSPACE_DOTTED, WORKSPACE_CANONICAL})


def fail(msg):
    print("VERIFY-GATE-MAP FAIL: %s" % msg, file=sys.stderr)
    raise SystemExit(1)


def harness_root():
    for cand in (os.environ.get("LAB_HARNESS_REPO"),
                 "/home/gabe/pi-research-lab"):
        if cand and (Path(cand) / "lab.py").is_file():
            return Path(cand)
    fail("cannot find the gate's lab.py (set LAB_HARNESS_REPO); the cost arm is "
         "measured with the gate's own code, so a missing gate is a failure, not a skip")


def import_lab(root):
    sys.path.insert(0, str(root))
    import lab as gate_lab  # noqa: E402  (the gate's own module)
    return gate_lab


def git(args, cwd=None):
    r = subprocess.run(["git", *args], cwd=str(cwd) if cwd else None,
                       capture_output=True, text=True, timeout=120,
                       env=dict(os.environ))
    if r.returncode != 0:
        fail("git %s failed in %s: %s" % (" ".join(args), cwd, (r.stderr or "").strip()))
    return r.stdout.strip()


def side(gate_lab, clone, rev):
    git(["update-ref", "refs/heads/main", rev], cwd=clone)
    mapping = gate_lab.reviewed_environment_sensitive_map(str(clone))
    env_ids = set(mapping)
    candidates = gate_lab.suite_new_failure_ids(CURRENT, [], env_ids)
    windows = sorted({mapping[k] for k in mapping if mapping.get(k)})
    return {
        "map_keys": len(mapping),
        "maps_dotted": WORKSPACE_DOTTED in mapping,
        "maps_canonical": WORKSPACE_CANONICAL in mapping,
        "windows": windows,
        "candidates": len(candidates),
        "candidate_ids": sorted(candidates),
    }


def main():
    head = git(["rev-parse", "HEAD"], cwd=REPO)
    scratch = REPO / ".lab" / "tmp" / "vxle" / "gate-map-clone"
    if scratch.exists():
        subprocess.run(["rm", "-rf", str(scratch)], check=False)
    scratch.parent.mkdir(parents=True, exist_ok=True)
    git(["clone", "--shared", "--no-checkout", "--quiet", str(REPO), str(scratch)])
    try:
        without = side(gate_lab := import_lab(harness_root()), scratch, PRE_VXLE)
        with_entry = side(gate_lab, scratch, head)
    finally:
        subprocess.run(["rm", "-rf", str(scratch)], check=False)

    print("GATE-MAP without (main %s): map_keys %d window %s candidates %d"
          % (PRE_VXLE, without["map_keys"],
             (without["windows"][0] if without["windows"] else "none"),
             without["candidates"]))
    print("GATE-MAP with (head): map_keys %d window %s candidates %d"
          % (with_entry["map_keys"],
             (with_entry["windows"][0] if with_entry["windows"] else "none"),
             with_entry["candidates"]))
    # The facts the record must not be able to lose silently.
    if without["map_keys"] != 0 or without["candidates"] != len(CURRENT):
        fail("pre-vxle side did not behave as the defect: %s" % json.dumps(without))
    if (with_entry["map_keys"] != len(CURRENT)
            or not with_entry["maps_dotted"] or not with_entry["maps_canonical"]
            or with_entry["candidates"] != 0
            or with_entry["windows"] != ["2026-12-12"]):
        fail("with-entry side did not exclude both spellings: %s" % json.dumps(with_entry))
    print("GATE-MAP both spellings: without candidates=%s with candidates=[]"
          % without["candidate_ids"])


if __name__ == "__main__":
    main()
