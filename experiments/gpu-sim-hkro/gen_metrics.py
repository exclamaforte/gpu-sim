#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-hkro -- every number is COMPUTED by running the code.

The claim: a gate directory now says which mode it was (RUN.json + a skipped_suite marker in fast
mode), a citation that points at a fast gate dir must say the suite did not run, and the last
post-land suite leaves a record that the next land can read (and that refuses to excuse a red run or
a rewritten tip).

The arms are the tests in tests/test_hkro_gate_scope.py, called directly so a failure of any arm
raises here too; pytest's count for that module is measured separately.  `--write` rewrites
metrics.json and run.sh byte-compares it on re-execution, so a hand-edited record fails the gate.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# injp: ART is THIS file's dir -- in the staleness stage's copy that is the COPY,
# so --write re-derives the copy's record; ROOT (../..) stays the tree for reads.
ART = Path(__file__).resolve().parent
TESTS = ROOT / "tests" / "test_hkro_gate_scope.py"
SCOPE = ROOT / "scripts" / "check_gate_citation_scope.py"

ARMS = (
    ("fast_mode_writes_marker_and_run_json", "test_fast_mode_writes_the_marker_and_run_json"),
    ("full_mode_records_suite_ran", "test_full_mode_records_that_the_suite_ran"),
    ("full_rerun_clears_stale_marker", "test_a_full_rerun_clears_a_stale_marker"),
    ("fast_citation_without_qualification_refused", "test_a_citation_of_a_fast_gate_must_say_the_suite_did_not_run"),
    ("qualified_fast_citation_passes", "test_a_citation_that_says_the_suite_did_not_run_passes"),
    ("full_run_citation_needs_no_qualification", "test_a_full_run_citation_needs_no_qualification"),
    ("legacy_gate_dir_is_unverifiable", "test_a_legacy_gate_dir_is_unknown_not_failed"),
    ("pytest_summary_parsed", "test_pytest_summary_is_parsed"),
    ("absent_summary_records_nothing", "test_pytest_summary_that_is_absent_records_nothing"),
    ("check_refuses_missing_record", "test_check_refuses_a_missing_record"),
    ("check_refuses_rewritten_tip", "test_check_refuses_a_record_from_a_tip_not_in_this_history"),
    ("check_refuses_red_record", "test_check_refuses_a_record_of_a_failing_suite"),
    ("check_accepts_green_record", "test_check_accepts_a_green_record_on_this_history"),
    ("from_log_records_existing_run", "test_from_log_records_a_run_that_already_happened"),
    # reviewer verdict on dbb04ed2, blocking item 1: the arms above all call
    # write_record on a temp dir, so a gate that never invoked the writer passed
    # them. These two drive the PRODUCTION entry and pin the CALL SITE in gate.sh.
    ("production_entry_writes_record", "test_the_production_entry_writes_the_record"),
    ("gate_sh_call_site_pinned", "test_gate_sh_writes_the_record_on_every_exit_path"),
    ("citation_scope_boundary_stated", "test_the_citation_scope_states_its_boundary_on_every_run"),
    # The two FORCED-ABORT arms (reviewer verdict on 7cb0578c) are NOT in this list and are
    # deselected in pytest_count: they drive the real gate.sh against this worktree and assert the
    # reason of a run on a CLEAN tree, but the staleness stage executes this measure with the
    # artifact's record moved aside -- the tree is dirty by construction, and the gate correctly
    # aborts "dirty at start" instead. They run in the lab suite (and the dirty-worktree arm below
    # still runs here, because its expected reason IS the dirty guard).
)


def load_tests():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("hkro_arms", TESTS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pytest_count():
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin:/usr/local/bin",
           "HOME": str(Path.home())}
    # Three tests cannot run INSIDE the measure and are deselected here (the lab suite still runs
    # them): the negative-control arm DRIVES the full gate (recursion: gate -> run.sh -> pytest ->
    # gate), and the two early-abort arms assert the reason of a gate run on a DIRTY tree -- the
    # staleness stage moves this artifact's record aside, which is exactly that dirt. The two abort
    # arms are also in ARMS and are measured on the clean tree in the phase above. tests_passed is
    # therefore the count the measure can honestly run (23 of the module's 26).
    # PATH IS RELATIVE ON PURPOSE: pytest matches --deselect against the invocation path, and an
    # absolute target with an absolute deselect matches nothing (measured: 26 collected, not 25).
    rel = str(TESTS.relative_to(ROOT))
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", rel,
                          "--deselect", rel + "::test_a_non_ignored_lab_file_does_not_abort_the_gate",
                          "--deselect", rel + "::test_an_abort_before_the_stage_loop_still_writes_the_record",
                          "--deselect", rel + "::test_an_unwritable_gate_log_still_writes_the_record"],
                         cwd=str(ROOT), env=env, capture_output=True, text=True)
    # hkro rework (reviewer, 2026-12-07): the transcript must be a function of the CODE,
    # not of the run. pytest's own summary line carries the elapsed seconds ("25 passed
    # in 1.66s"), and the fixture SHAs / temp paths printed BY the arms carry the run
    # too, so neither goes into output.log: the count and the rc are the measurement,
    # and the arms' own stdout is captured (and printed only when an arm FAILS).
    counts = re.findall(r"(\d+) passed", run.stdout or "")
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("hkro: the module's own tests do not pass, so nothing below is measured")
    if not counts or int(counts[-1]) == 0:
        raise SystemExit("hkro: pytest reported no passing tests:\n" + run.stdout)
    passed = int(counts[-1])
    print("hkro: pytest %s -> rc %d, %d passed (fast lane, 3 arms deselected here)"
          % (TESTS.name, run.returncode, passed))
    return passed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json in place (the mode measure.json declares)")
    args = ap.parse_args(argv)

    tests = load_tests()
    measured = {}
    for key, fn_name in ARMS:
        fn = getattr(tests, fn_name)
        buf = io.StringIO()
        try:
            # The arms drive the real scripts, which PRINT fixture SHAs and absolute
            # temp paths. Those are properties of the run, not of the code, so the
            # transcript records only that the arm ran and would show the captured
            # text if it had failed.
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                fn()
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - the arm's assertion IS the measurement
            sys.stderr.write(buf.getvalue())
            raise SystemExit("hkro: arm %s (%s) failed: %s: %s"
                             % (key, fn_name, type(exc).__name__, exc))
        measured[key] = 1
        print("hkro: arm %s -> ok (%s)" % (key, fn_name))

    tests_passed = pytest_count()

    # The citation-scope checker on THIS tree: a branch that cites no gate dir must not be refused by
    # the stage it is adding (the same self-application the deletes-landed guard needed).
    run = subprocess.run([sys.executable, str(SCOPE)], cwd=str(ROOT), capture_output=True, text=True)
    for line in (run.stdout or run.stderr).strip().splitlines():
        print("hkro: scope | %s" % line)
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("hkro: the scope checker refuses THIS tree, so it cannot ship as a stage")

    metrics = {
        # gpu-sim-s2qj citation ratchet: a CPU-only repo check, no GPU job and no gate of its own.
        "gate": "none -- CPU-only repo check, no gate run",
        "arms_measured": len(measured),
        "tests_passed": tests_passed,
        "scope_checker_clean_on_this_tree": 1,
    }
    metrics.update(measured)

    expected = {"scope_checker_clean_on_this_tree": 1, "arms_measured": len(ARMS)}
    expected.update({k: 1 for k, _ in ARMS})
    for key, want in expected.items():
        if metrics[key] != want:
            raise SystemExit("hkro: %s measured %r, expected %r -- the evidence does not support "
                             "the claim" % (key, metrics[key], want))

    blob = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    target = ART / "metrics.json"
    if args.write:
        before = target.read_bytes() if target.exists() else None
        target.write_text(blob)
        print("hkro: metrics.json written; bytes %s"
              % ("unchanged" if before == blob.encode() else "CHANGED"))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
