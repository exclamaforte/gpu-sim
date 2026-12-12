#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-qf7c -- every number is COMPUTED by running the guard.

The claim: a branch that deletes a line a RECENT land added is refused, and the refusal NAMES
THE LAND; the exemption is DELETES-LANDED:<path>:<land-sha>:<reason>, and the guard verifies the
land (exists, is an ancestor of the branch, touches the path, and ADDED that exact line) before it
exempts anything -- so a token covers only its own land's lines, a token whose land is not on the
branch is refused as stale, and a free-text ASSERT-LOSS-OK exempts nothing here; a line older than
the window is not protected; and the guard passes on this tree.

The arms are not re-implemented here: they are the tests in
tests/test_qf7c_deletes_landed.py, called directly so that a failure of any arm raises here
too, and the pytest count is measured separately.  `--write` rewrites metrics.json; run.sh
re-executes this file and byte-compares, so a hand-edited record fails the gate.
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# injp: ART is THIS file's dir -- in the staleness stage's copy that is the COPY,
# so --write re-derives the copy's record; ROOT (../..) stays the tree for reads.
ART = Path(__file__).resolve().parent
GUARD = ROOT / "scripts" / "check_deletes_landed.py"
TESTS = ROOT / "tests" / "test_qf7c_deletes_landed.py"

ARMS = (
    ("a_recent_land_deletion_is_refused", "test_deletes_recent_line_refused"),
    ("the_refusal_names_the_land", "test_the_refusal_names_the_land_and_the_base_it_measured_against"),
    ("a_token_naming_the_real_land_passes", "test_structured_token_naming_the_real_land_passes_and_says_which"),
    ("a_token_naming_a_non_ancestor_land_fails", "test_token_naming_a_land_that_is_not_an_ancestor_fails"),
    ("two_deletions_one_token_fails_on_the_uncovered", "test_two_deletions_only_one_covered_fails_on_the_uncovered"),
    ("a_token_for_a_land_that_did_not_add_the_line_fails", "test_token_for_a_land_that_did_not_add_the_line_is_refused"),
    ("a_token_for_another_path_does_not_exempt", "test_a_token_for_another_path_does_not_exempt"),
    ("a_token_without_a_reason_does_not_exempt", "test_a_token_without_a_reason_does_not_exempt"),
    ("a_near_miss_token_is_named_back", "test_a_near_miss_token_is_named_back_to_the_author"),
    ("assert_loss_ok_alone_does_not_exempt", "test_assert_loss_ok_alone_does_not_exempt"),
    ("a_line_outside_the_window_is_not_protected", "test_a_line_added_before_the_window_is_not_protected"),
    # gpu-sim-hyhk: the same property asserted on the guard's VERDICT (the helper-only arm above let
    # the window condition be dropped from the verdict without any test going red)
    ("a_branch_deleting_only_old_code_passes", "test_a_branch_that_deletes_old_code_passes_with_no_token"),
)


def load_tests():
    # The arms import the guard as a package module (from scripts.check_deletes_landed ...),
    # which is how pytest sees it via conftest; do the same here instead of relying on cwd.
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("qf7c_arms", TESTS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pytest_count():
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin:/usr/local/bin",
           "HOME": str(Path.home())}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", str(TESTS)],
                         cwd=str(ROOT), env=env, capture_output=True, text=True)
    print("qf7c: pytest %s -> %s"
          % (TESTS.name, (run.stdout or run.stderr).strip().splitlines()[-1]))
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("qf7c: the guard's own tests do not pass, so nothing below is measured")
    counts = re.findall(r"(\d+) passed", run.stdout or "")
    if not counts or int(counts[-1]) == 0:
        raise SystemExit("qf7c: pytest reported no passing tests:\n" + run.stdout)
    return int(counts[-1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json in place (the gate's jeb.2 convention)")
    args = ap.parse_args(argv)

    tests = load_tests()
    measured = {}
    for key, fn_name in ARMS:
        fn = getattr(tests, fn_name)
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - the arm's own assertion IS the measurement
            raise SystemExit("qf7c: arm %s (%s) failed: %s: %s"
                             % (key, fn_name, type(exc).__name__, exc))
        measured[key] = 1
        print("qf7c: arm %s -> ok (%s)" % (key, fn_name))

    tests_passed = pytest_count()

    # The guard, on this tree: it must PASS -- this branch deletes nothing a recent land added,
    # and a guard that refused its own branch would be unusable.  Keep the output for the log.
    run = subprocess.run([sys.executable, str(GUARD), "--strict"],
                         cwd=str(ROOT), capture_output=True, text=True)
    # Print what the guard SAID, not just its last line: the point of the structured token is that
    # the guard names the land it verified, so the transcript has to carry that sentence.
    for line in (run.stdout or run.stderr).strip().splitlines():
        print("qf7c: guard | %s" % line)
    print("qf7c: guard on this tree rc=%d: %s"
          % (run.returncode, (run.stdout or run.stderr).strip().splitlines()[-1]))
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("qf7c: the guard refuses THIS tree, so it cannot be shipped as a gate stage")

    metrics = {
        # gpu-sim-s2qj citation ratchet: a CPU-only repo check, no GPU job and no gate of its own.
        "gate": "none -- CPU-only repo check, no gate run",
        "guard_tests_passed": tests_passed,
        "guard_passes_on_this_tree": 1,
        "arms_measured": len(measured),
    }
    metrics.update(measured)

    expected = {"guard_passes_on_this_tree": 1, "arms_measured": len(ARMS)}
    expected.update({k: 1 for k, _ in ARMS})
    for key, want in expected.items():
        if metrics[key] != want:
            raise SystemExit("qf7c: %s measured %r, expected %r -- the evidence does not support "
                             "the claim" % (key, metrics[key], want))

    blob = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    target = ART / "metrics.json"
    if args.write:
        before = target.read_bytes() if target.exists() else None
        target.write_text(blob)
        print("qf7c: metrics.json written; bytes %s"
              % ("unchanged" if before == blob.encode() else "CHANGED"))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
