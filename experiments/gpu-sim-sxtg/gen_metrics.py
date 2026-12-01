#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-sxtg -- every number is COMPUTED, never hand-typed.

The claim this bead makes is a POLICY claim about the ledger's self-reference rule, so
the numbers are the policy's four cases, computed by calling the checker's own predicates
on the real modules (no walk, no queue, no GPU):

* an EXECUTION shape is detected (tests/test_append_only.py drives the checker in a
  subprocess) and the checker itself is identified as the self-reference target;
* an IN-PROCESS shape is NOT an execution (tests/test_yy6o_integration_guard.py loads the
  module and calls _is_integration_tree()), so a checker-editing mutation is allowed
  there -- that row exists and must keep passing;
* an execution shape with a mutation that edits SOMETHING ELSE is allowed (the bead's
  attempt 3: the checker's dependency);
* the two ends of the policy are exercised end to end by the ledger tests themselves
  (tests/test_append_only.py: accepted-with-plant-bites and refused-by-name).

`--write` rewrites experiments/gpu-sim-sxtg/metrics.json; the gate re-executes run.sh and
byte-compares that file, so the serialisation here is the single source of its bytes.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "experiments" / "gpu-sim-sxtg"
sys.path.insert(0, str(ROOT / "scripts"))


def load_checker():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "cao_sxtg_metrics", ROOT / "scripts" / "check_append_only.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pytest(*targets):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", *targets],
                          cwd=str(ROOT), env=env, capture_output=True, text=True)


def passed_count(out):
    counts = re.findall(r"(\d+) passed", out or "")
    if not counts:
        raise SystemExit("sxtg metrics: pytest printed no 'N passed':\n" + (out or "")[-2000:])
    n = int(counts[-1])
    if n == 0:
        raise SystemExit("sxtg metrics: pytest reported 0 passed:\n" + (out or "")[-2000:])
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json in place (the gate's jeb.2 convention)")
    args = ap.parse_args(argv)

    policy = pytest("tests/test_sxtg_self_reference_rule.py")
    print("sxtg: pytest tests/test_sxtg_self_reference_rule.py -> %s"
          % (policy.stdout or policy.stderr).strip().splitlines()[-1])
    if policy.returncode != 0:
        print(policy.stdout + policy.stderr, file=sys.stderr)
        return 1
    policy_passed = passed_count(policy.stdout)

    ledger = pytest("tests/test_append_only.py")
    print("sxtg: pytest tests/test_append_only.py -> %s"
          % (ledger.stdout or ledger.stderr).strip().splitlines()[-1])
    if ledger.returncode != 0:
        print(ledger.stdout + ledger.stderr, file=sys.stderr)
        return 1
    ledger_passed = passed_count(ledger.stdout)

    cao = load_checker()
    root = str(ROOT)
    exec_shape = cao._module_execs_checker(root, "tests/test_append_only.py")
    in_process = cao._module_execs_checker(root, "tests/test_yy6o_integration_guard.py")
    checker_target = cao._is_checker_file("scripts/check_append_only.py", root)
    dep_target = cao._is_checker_file("scripts/plant_verify.py", root)
    print("sxtg: exec shape detected=%d; in-process exempt=%d; checker target=%d; "
          "dependency target=%d"
          % (int(exec_shape), int(not in_process), int(checker_target), int(dep_target)))

    metrics = {
        # gpu-sim-s2qj citation ratchet: no GPU job and no gate of its own, so there is
        # no tip to cite -- said out loud rather than left missing (INVALID).
        "gate": "none -- CPU-only test fix, no gate run",
        "policy_tests_passed": policy_passed,
        "append_only_ledger_tests_passed": ledger_passed,
        "execution_shape_detected": int(exec_shape),
        "in_process_shape_is_not_an_execution": int(not in_process),
        "checker_identified_as_the_self_reference_target": int(checker_target),
        "dependency_is_not_the_self_reference_target": int(not dep_target),
        # The two allowed cases, as the policy computes them: execution + a mutation
        # elsewhere is allowed, and so is the in-process shape whatever the mutation
        # edits (that is the yy6o row, which must keep passing).
        "execution_with_a_mutation_elsewhere_is_allowed":
            int(exec_shape and not dep_target),
        "in_process_with_a_checker_mutation_is_allowed":
            int((not in_process) and checker_target),
    }
    for key, want in (
        ("execution_shape_detected", 1),
        ("in_process_shape_is_not_an_execution", 1),
        ("checker_identified_as_the_self_reference_target", 1),
        ("dependency_is_not_the_self_reference_target", 1),
        ("execution_with_a_mutation_elsewhere_is_allowed", 1),
        ("in_process_with_a_checker_mutation_is_allowed", 1),
    ):
        if metrics[key] != want:
            raise SystemExit("sxtg: %s measured %r, expected %r -- the evidence does not "
                             "support the claim" % (key, metrics[key], want))

    blob = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    target = ART / "metrics.json"
    if args.write:
        before = target.read_bytes() if target.exists() else None
        target.write_text(blob)
        print("sxtg: metrics.json written; bytes %s"
              % ("unchanged" if before == blob.encode() else "CHANGED"))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
