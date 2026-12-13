#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-vqjw -- every number is COMPUTED, never hand-typed.

The claim: the superset guard describes its OWN base (a pinned commit), so a land that adds
a mutation shard during a walk cannot turn it red, while a shard leaving the WORKTREE still
fails it by name.

The numbers are the bead's three acceptance arms, measured by driving the guard in the same
throwaway repo the bound test builds (tests/test_vqjw_base_pin.py) -- not by trusting a
pytest count:
  (a) fork at A, main advances to B with a new shard, checkout stays at A ->
      base == A, the new shard is NOT in the base, the guard stays green;
  (b) delete a shard from the worktree -> the guard fails naming that shard;
  (c) the worktree is clean afterwards.

`--write` rewrites experiments/gpu-sim-vqjw/metrics.json; run.sh re-executes this file and
byte-compares, so a hand-edited metrics.json fails the gate.
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# gpu-sim-c55k: write the record where this script runs (the artifact, or the stage's copy of it).
# The tree reads below still use ROOT, which is the repository root in both cases.
ART = HERE


def load_tests():
    spec = importlib.util.spec_from_file_location(
        "vqjw_bound_tests", ROOT / "tests" / "test_vqjw_base_pin.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pytest(*targets, env_extra=None):
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin:/usr/local/bin",
           "HOME": str(Path.home())}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", *targets],
                          cwd=str(ROOT), env=env, capture_output=True, text=True)


def passed_count(out):
    counts = re.findall(r"(\d+) passed", out or "")
    if not counts:
        raise SystemExit("vqjw metrics: pytest printed no 'N passed':\n" + (out or "")[-2000:])
    n = int(counts[-1])
    if n == 0:
        raise SystemExit("vqjw metrics: pytest reported 0 passed:\n" + (out or "")[-2000:])
    return n


def arms(tests):
    """Drive the guard in the throwaway repo: the three acceptance arms, measured."""
    observed = {}
    with tests.forked_repo() as (repo, fork):
        observed["checkout"] = fork
        observed["main_tip"] = tests._git(repo, "rev-parse", "main").strip()
        guard = tests._load_guard(repo)
        observed["pinned_base"] = guard.PINNED_BASE_SHA
        observed["new_shard_in_base"] = tests.PROBE in guard._load_main_keys()
        guard.test_branch_registry_is_superset_of_main()  # arm (a): must not raise
        observed["arm_a_green"] = True
        observed["arm_c_clean"] = tests._git(repo, "status", "--porcelain").strip() == ""
        (repo / "scripts" / "fs2y_mutations.d" / (tests.VICTIM + ".json")).unlink()
        try:
            tests._load_guard(repo).test_branch_registry_is_superset_of_main()
        except AssertionError as exc:
            observed["arm_b_named"] = tests.VICTIM in str(exc)
            observed["arm_b_message"] = str(exc)
        else:
            observed["arm_b_named"] = False
            observed["arm_b_message"] = ""
        # .strip() eats the leading status column of the first line, so compare the
        # whole status list to the ONE path the plant touched.
        dirty = tests._git(repo, "status", "--porcelain").strip().splitlines()
        observed["arm_c_clean_after_plant"] = (
            dirty == ["D scripts/fs2y_mutations.d/%s.json" % tests.VICTIM])
    return observed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json in place (the gate's jeb.2 convention)")
    args = ap.parse_args(argv)

    tests = load_tests()
    observed = arms(tests)
    print("vqjw: checkout=%s main_tip=%s pinned=%s"
          % (observed["checkout"][:12], observed["main_tip"][:12],
             str(observed["pinned_base"])[:12]))
    print("vqjw: arm(b) message: %s" % observed["arm_b_message"])
    if observed["checkout"] == observed["main_tip"]:
        raise SystemExit("vqjw: the throwaway repo's main did not advance -- the TOCTOU "
                         "window was not reproduced, so the measurement proves nothing")

    bound = pytest("tests/test_vqjw_base_pin.py")
    print("vqjw: pytest tests/test_vqjw_base_pin.py -> %s"
          % (bound.stdout or bound.stderr).strip().splitlines()[-1])
    if bound.returncode != 0:
        print(bound.stdout + bound.stderr, file=sys.stderr)
        return 1
    guard_suite = pytest("tests/test_k9e4_registry_superset.py")
    print("vqjw: pytest tests/test_k9e4_registry_superset.py -> %s"
          % (guard_suite.stdout or guard_suite.stderr).strip().splitlines()[-1])
    if guard_suite.returncode != 0:
        print(guard_suite.stdout + guard_suite.stderr, file=sys.stderr)
        return 1

    metrics = {
        # gpu-sim-s2qj citation ratchet: CPU-only fix, no GPU job and no gate of its own.
        "gate": "none -- CPU-only test fix, no gate run",
        "base_pin_tests_passed": passed_count(bound.stdout),
        "superset_guard_tests_passed": passed_count(guard_suite.stdout),
        "main_advanced_past_the_checkout": int(observed["main_tip"] != observed["checkout"]),
        "base_pinned_to_the_checkout_commit": int(observed["pinned_base"] == observed["checkout"]),
        "new_shard_on_main_excluded_from_base": int(not observed["new_shard_in_base"]),
        "arm_a_guard_green_while_main_advanced": int(observed["arm_a_green"]),
        "arm_b_removed_shard_named": int(observed["arm_b_named"]),
        "arm_c_worktree_clean": int(observed["arm_c_clean"]),
        "arm_c_clean_after_plant_except_the_plant": int(observed["arm_c_clean_after_plant"]),
    }
    for key, want in (
        ("main_advanced_past_the_checkout", 1),
        ("base_pinned_to_the_checkout_commit", 1),
        ("new_shard_on_main_excluded_from_base", 1),
        ("arm_a_guard_green_while_main_advanced", 1),
        ("arm_b_removed_shard_named", 1),
        ("arm_c_worktree_clean", 1),
        ("arm_c_clean_after_plant_except_the_plant", 1),
    ):
        if metrics[key] != want:
            raise SystemExit("vqjw: %s measured %r, expected %r -- the evidence does not "
                             "support the claim" % (key, metrics[key], want))

    blob = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    target = ART / "metrics.json"
    if args.write:
        before = target.read_bytes() if target.exists() else None
        target.write_text(blob)
        print("vqjw: metrics.json written; bytes %s"
              % ("unchanged" if before == blob.encode() else "CHANGED"))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
