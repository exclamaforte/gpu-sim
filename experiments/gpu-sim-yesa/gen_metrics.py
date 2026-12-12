#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-yesa -- every number is COMPUTED by running the checkers.

The claim (PI ruling 2026-12-02): a DECLARED generator-owned output is exempt from the deletes-landed
guard, and the licence for that exemption is the staleness stage -- which must therefore catch a
hand-edited record (naming it), refuse a declaration that claims a hand-written file is generated, and
accept a real generator.

The arms are the two test modules' functions, called directly (a failure raises here too), plus the
guard applied to THIS tree and the module pytest counts.  `--write` rewrites metrics.json and run.sh
byte-compares it on re-execution.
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
STALE_TESTS = ROOT / "tests" / "test_yesa_generated_outputs.py"
GUARD_TESTS = ROOT / "tests" / "test_qf7c_deletes_landed.py"

STALENESS_ARMS = (
    ("a_real_generator_passes", "test_a_real_generator_passes"),
    ("a_hand_edited_record_fails_naming_it", "test_a_hand_edited_record_fails_naming_the_path"),
    ("a_declared_output_not_produced_fails_naming_it",
     "test_a_declared_output_the_command_does_not_produce_fails_naming_it"),
    ("declared_outputs_produced_pass", "test_declared_outputs_the_command_produces_pass"),
    ("an_out_of_tree_declaration_is_refused", "test_an_out_of_tree_output_declaration_is_refused"),
    ("a_declaration_must_list_metrics_json", "test_a_declaration_must_list_metrics_json"),
    ("the_guard_skips_exactly_the_declaration", "test_the_guard_skips_exactly_what_the_declaration_covers"),
)

GUARD_ARMS = (
    ("a_declared_generator_owned_output_needs_no_token",
     "test_a_declared_generator_owned_output_needs_no_token"),
    ("an_undeclared_file_still_needs_a_token",
     "test_a_file_the_declaration_does_not_cover_still_needs_a_token"),
    ("a_human_written_path_still_needs_a_token", "test_a_human_written_path_still_needs_a_token"),
)


def _load(name, path):
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pytest_count(path):
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin:/usr/local/bin",
           "HOME": str(Path.home())}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", str(path)],
                         cwd=str(ROOT), env=env, capture_output=True, text=True)
    print("yesa: pytest %s -> %s" % (path.name, (run.stdout or run.stderr).strip().splitlines()[-1]))
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("yesa: %s does not pass, so nothing below is measured" % path.name)
    counts = re.findall(r"(\d+) passed", run.stdout or "")
    if not counts or int(counts[-1]) == 0:
        raise SystemExit("yesa: pytest reported no passing tests:\n" + run.stdout)
    return int(counts[-1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json in place (the mode measure.json declares)")
    ap.add_argument("--to", default=None,
                    help="write the record to this path instead of the artifact's metrics.json "
                         "(the verify mode's business: it must not touch the tree)")
    args = ap.parse_args(argv)

    stale = _load("yesa_stale_arms", STALE_TESTS)
    guard = _load("yesa_guard_arms", GUARD_TESTS)
    measured = {}
    for key, fn_name in STALENESS_ARMS:
        fn = getattr(stale, fn_name)
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - the arm's own assertion IS the measurement
            raise SystemExit("yesa: staleness arm %s (%s) failed: %s: %s"
                             % (key, fn_name, type(exc).__name__, exc))
        measured[key] = 1
        print("yesa: staleness arm %s -> ok (%s)" % (key, fn_name))
    for key, fn_name in GUARD_ARMS:
        fn = getattr(guard, fn_name)
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            raise SystemExit("yesa: guard arm %s (%s) failed: %s: %s"
                             % (key, fn_name, type(exc).__name__, exc))
        measured[key] = 1
        print("yesa: guard arm %s -> ok (%s)" % (key, fn_name))

    counts = {"tests_staleness_passed": pytest_count(STALE_TESTS),
              "tests_guard_passed": pytest_count(GUARD_TESTS)}

    run = subprocess.run([sys.executable, str(GUARD), "--strict"],
                         cwd=str(ROOT), capture_output=True, text=True)
    for line in (run.stdout or run.stderr).strip().splitlines():
        print("yesa: guard | %s" % line)
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("yesa: the guard refuses THIS tree, so the change cannot ship")

    metrics = {
        # gpu-sim-s2qj citation ratchet: a CPU-only repo check, no GPU job and no gate of its own.
        "gate": "none -- CPU-only repo check, no gate run",
        "arms_measured": len(measured),
        "guard_passes_on_this_tree": 1,
    }
    metrics.update(counts)
    metrics.update(measured)

    expected = {"guard_passes_on_this_tree": 1, "arms_measured": len(measured)}
    expected.update({k: 1 for k, _ in STALENESS_ARMS + GUARD_ARMS})
    for key, want in expected.items():
        if metrics[key] != want:
            raise SystemExit("yesa: %s measured %r, expected %r" % (key, metrics[key], want))

    blob = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    target = ART / "metrics.json"
    if args.to:
        Path(args.to).write_text(blob)
        print("yesa: record written to %s (the artifact was not touched)" % args.to)
        return 0
    if args.write:
        before = target.read_bytes() if target.exists() else None
        target.write_text(blob)
        print("yesa: metrics.json written; bytes %s"
              % ("unchanged" if before == blob.encode() else "CHANGED"))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
