#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-hyhk -- every number is COMPUTED by running the guard.

The claim: the deletes-landed guard protects lines a RECENT land added and NOTHING else, so
  (a) a branch that deletes only old code passes with no token, and the guard says the line was not
      protected (this is the regression: the verdict ignored the window, so every deletion was a
      violation and no token could ever cover an old line), and
  (b) a recent land's line is still refused without a token naming that land.
Plus: the guard passes on THIS tree, and the module pytest suite at or above a committed FLOOR.
The floor is the committed input; the live count is printed to the transcript and kept OUT of the
record (gpu-sim-uei5): a number that counts a shared test module moves on every branch that adds a
test, so a record carrying it can never reproduce where a branch lands -- the kme7/r4pp shape.
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

# gpu-sim-uei5: ART is THIS script's directory, not a canonical path under ROOT.  The staleness
# stage runs the declared command inside a COPY of the artifact directory, and the old
# `ROOT/experiments/gpu-sim-hyhk` constant made that copy write the REAL record and leave the copy
# empty (the gpu-sim-vqjw class).  ROOT is the tree both at home and in a copy.
ART = Path(__file__).resolve().parent
ROOT = ART.parents[1]
TEST_FLOOR = 10          # the module's suite must not shrink below this; the count lives in the transcript
GUARD = ROOT / "scripts" / "check_deletes_landed.py"
TESTS = ROOT / "tests" / "test_qf7c_deletes_landed.py"

ARMS = (
    ("a_branch_deleting_only_old_code_passes", "test_a_branch_that_deletes_old_code_passes_with_no_token"),
    ("a_recent_land_line_is_still_refused", "test_deletes_recent_line_refused"),
)


def load_tests():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("hyhk_arms", TESTS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pytest_count():
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin:/usr/local/bin",
           "HOME": str(Path.home())}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", str(TESTS)],
                         cwd=str(ROOT), env=env, capture_output=True, text=True)
    print("hyhk: pytest %s -> %s" % (TESTS.name, (run.stdout or run.stderr).strip().splitlines()[-1]))
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("hyhk: the module's own tests do not pass, so nothing below is measured")
    counts = re.findall(r"(\d+) passed", run.stdout or "")
    if not counts or int(counts[-1]) == 0:
        raise SystemExit("hyhk: pytest reported no passing tests:\n" + run.stdout)
    return int(counts[-1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json in place (the mode measure.json declares)")
    args = ap.parse_args(argv)

    tests = load_tests()
    measured = {}
    for key, fn_name in ARMS:
        fn = getattr(tests, fn_name)
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - the arm's own assertion IS the measurement
            raise SystemExit("hyhk: arm %s (%s) failed: %s: %s"
                             % (key, fn_name, type(exc).__name__, exc))
        measured[key] = 1
        print("hyhk: arm %s -> ok (%s)" % (key, fn_name))

    tests_passed = pytest_count()
    if tests_passed < TEST_FLOOR:
        raise SystemExit(
            "hyhk: %s ran %d passing tests, below the committed floor of %d -- if the suite "
            "legitimately shrank, lower TEST_FLOOR in this commit; never let the record ride a "
            "count it does not control" % (TESTS.name, tests_passed, TEST_FLOOR))

    run = subprocess.run([sys.executable, str(GUARD), "--strict"],
                         cwd=str(ROOT), capture_output=True, text=True)
    for line in (run.stdout or run.stderr).strip().splitlines():
        print("hyhk: guard | %s" % line)
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("hyhk: the guard refuses THIS tree, so the fix cannot be shipped")

    metrics = {
        # gpu-sim-s2qj citation ratchet: a CPU-only repo check, no GPU job and no gate of its own.
        "gate": "none -- CPU-only repo check, no gate run",
        "arms_measured": len(measured),
        # gpu-sim-uei5: the live count stays in the transcript; the record carries the committed
        # floor and whether it was met, so the record is a function of the artifact's inputs and
        # not of how many tests the tree happens to hold on the branch that measures it.
        "tests_passed_floor": TEST_FLOOR,
        "tests_passed_floor_met": 1,
        "guard_passes_on_this_tree": 1,
    }
    metrics.update(measured)

    expected = {"guard_passes_on_this_tree": 1, "arms_measured": len(ARMS),
                "tests_passed_floor_met": 1, "tests_passed_floor": TEST_FLOOR}
    expected.update({k: 1 for k, _ in ARMS})
    for key, want in expected.items():
        if metrics[key] != want:
            raise SystemExit("hyhk: %s measured %r, expected %r" % (key, metrics[key], want))

    blob = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    target = ART / "metrics.json"
    if args.write:
        before = target.read_bytes() if target.exists() else None
        target.write_text(blob)
        print("hyhk: metrics.json written; bytes %s"
              % ("unchanged" if before == blob.encode() else "CHANGED"))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
