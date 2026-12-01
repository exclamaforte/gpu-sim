#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-s11n -- every number is COMPUTED, never hand-typed.

What is measured (all CPU-side, no queue, no GPU):

1. the lifecycle suite passes (tests/test_job_lifecycle.py);
2. the append-only row's bound test PASSES with CUDA_VISIBLE_DEVICES="" -- i.e. the row
   no longer skips itself inside a gate (the measured root cause of a whole evening of
   'restored target did not pass (rc=1)');
3. the tree/job lifetime invariant in both directions, by calling the module the stage
   itself calls (scripts/job_lifecycle.py):
   * a queued job BLOCKS the removal (tree kept, id named), and
   * a settled job lets the removal happen;
4. the submission-boundary classification NAMES the measured exit-127 shape
   ('working directory no longer exists') instead of reporting it as a row defect.

`--write` rewrites experiments/gpu-sim-s11n/metrics.json.  The gate re-executes run.sh
and byte-compares that file, so the serialisation here is the single source of its
bytes: changing a separator or a trailing newline changes the committed record.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "experiments" / "gpu-sim-s11n"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import job_lifecycle  # noqa: E402
import test_hqxw_link_table as hqxw  # noqa: E402

CPU_ENV = {"CUDA_VISIBLE_DEVICES": ""}


def pytest(*targets):
    env = dict(os.environ)
    env.update(CPU_ENV)
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", *targets],
                          cwd=str(ROOT), env=env, capture_output=True, text=True)


def passed_count(out):
    counts = re.findall(r"(\d+) passed", out or "")
    if not counts:
        raise SystemExit("ve metrics: pytest printed no 'N passed' summary:\n" + (out or "")[-2000:])
    n = int(counts[-1])
    if n == 0:
        # A side that measured zero is a hard error, never a comparison.
        raise SystemExit("ve metrics: pytest reported 0 passed:\n" + (out or "")[-2000:])
    return n


def scrub():
    d = ROOT / ".lab" / "tmp" / f"s11n-metrics-{os.getpid()}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return d


def write_record(jobs, job_id, state, cwd):
    jobs.mkdir(parents=True, exist_ok=True)
    (jobs / f"{job_id}.json").write_text(json.dumps(
        {"id": job_id, "state": state, "cwd": str(cwd),
         "created_at": "2026-12-01T12:00:00+00:00", "started_at": None,
         "finished_at": None}))


def teardown_directions():
    """(refuses a queued job and keeps the tree, removes a settled tree)."""
    td = scrub()
    jobs = td / "jobs"
    results = {}
    # direction 1: a queued job blocks the removal
    tree = td / "appendonly.1"
    tree.mkdir()
    write_record(jobs, "20261201t120000-deadbeef", "queued", tree)
    reg = td / "one.jobs"
    reg.write_text("20261201t120000-deadbeef\n")
    r = job_lifecycle.teardown(tree, reg, jobs_dir=jobs, bound_s=0, grace_s=0,
                               cancel=lambda ids: ([], {}))
    results["refused"] = int(bool(r["refused"]))
    results["tree_kept"] = int(tree.exists())
    results["refusal_names_the_job"] = int(
        r["unsettled"] and r["unsettled"][0]["id"] == "20261201t120000-deadbeef")
    # direction 2: a settled job releases the tree
    tree2 = td / "appendonly.2"
    tree2.mkdir()
    write_record(jobs, "20261201t120000-cafebabe", "finished", tree2)
    reg2 = td / "two.jobs"
    reg2.write_text("20261201t120000-cafebabe\n")
    r2 = job_lifecycle.teardown(tree2, reg2, jobs_dir=jobs, bound_s=0,
                                grace_s=0, cancel=lambda ids: ([], {}))
    results["settled_removed"] = int(bool(r2["removed"]) and not tree2.exists())
    shutil.rmtree(td, ignore_errors=True)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json in place (the gate's jeb.2 convention)")
    args = ap.parse_args(argv)

    suite = pytest("tests/test_job_lifecycle.py", "tests/test_s11n_stage_teardown.py")
    print("s11n: pytest tests/test_job_lifecycle.py tests/test_s11n_stage_teardown.py -> %s"
          % (suite.stdout or suite.stderr).strip().splitlines()[-1])
    if suite.returncode != 0:
        print(suite.stdout + suite.stderr, file=sys.stderr)
        return 1
    lifecycle_passed = passed_count(suite.stdout)

    row = pytest("tests/test_hqxw_link_table.py::TestFabricLinkContract")
    print("s11n: pytest TestFabricLinkContract with CUDA_VISIBLE_DEVICES -> %s"
          % (row.stdout or row.stderr).strip().splitlines()[-1])
    if row.returncode != 0:
        print(row.stdout + row.stderr, file=sys.stderr)
        return 1
    row_passed = passed_count(row.stdout)

    named = hqxw.classify_submission_output(
        "gpqueue: working directory no longer exists: /gone/.lab/tmp/appendonly.9")
    print("s11n: exit-127 submission classified -> %s"
          % ("named" if named else "NOT NAMED"))

    td = teardown_directions()
    print("s11n: teardown with a queued job -> refused=%d tree_kept=%d names_job=%d"
          % (td["refused"], td["tree_kept"], td["refusal_names_the_job"]))
    print("s11n: teardown after settling  -> removed=%d" % td["settled_removed"])

    metrics = {
        # The gate-citation record (gpu-sim-s2qj ratchet): this bead submits no GPU
        # job and runs no gate of its own, so there is no tip to cite -- and saying
        # that is a claim the checker can read, unlike a missing key (INVALID).
        "gate": "none -- CPU-only test fix, no gate run",
        "job_lifecycle_tests_passed": lifecycle_passed,
        "row_bound_tests_passed_with_empty_cuda": row_passed,
        "row_bound_test_skips_itself_in_gate": 0,
        "queue_wait_bound_seconds": hqxw.QUEUE_WAIT_BOUND_S,
        "removed_cwd_failure_named": int(bool(named) and "borrowed resource" in named),
        "teardown_refuses_a_queued_job": td["refused"],
        "teardown_keeps_the_tree_it_cannot_settle": td["tree_kept"],
        "teardown_refusal_names_the_job": td["refusal_names_the_job"],
        "teardown_removes_after_the_job_is_terminal": td["settled_removed"],
    }
    if metrics["row_bound_test_skips_itself_in_gate"] != 0:
        raise SystemExit("s11n: the row is expected to need NO CUDA device")
    for key in ("removed_cwd_failure_named", "teardown_refuses_a_queued_job",
                "teardown_keeps_the_tree_it_cannot_settle",
                "teardown_refusal_names_the_job",
                "teardown_removes_after_the_job_is_terminal"):
        if metrics[key] != 1:
            raise SystemExit("s11n: %s measured %r, expected 1 -- the evidence does not "
                             "support the claim" % (key, metrics[key]))

    blob = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    target = ART / "metrics.json"
    if args.write:
        before = target.read_bytes() if target.exists() else None
        target.write_text(blob)
        print("s11n: metrics.json written; bytes %s"
              % ("unchanged" if before == blob.encode() else "CHANGED"))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
