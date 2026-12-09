#!/usr/bin/env python3
"""gpu-sim-eedx: run the append-only registry's five arms and record them.

Each arm is its own pytest process so one crashed arm cannot be counted as another
arm's pass. The five are the whole question this bead asks:
  * the DEFECT, reproduced deterministically (a concurrent append erased by a
    whole-file rewrite) -- the arm that must go red if the fix is reverted;
  * a record WAITS for the lock;
  * unrecord waits for a writer holding the lock;
  * many concurrent records all survive;
  * the rewrite is atomic and leaves no temp files behind.
--measure writes metrics.json and is the mode the declared command uses.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent.parent
T = "tests/test_eedx_registry_lost_update.py"
ARMS = [
    ("defect_concurrent_append_erased", T + "::LockTest::test_the_defect_a_concurrent_append_is_erased_by_a_whole_file_rewrite"),
    ("record_waits_for_lock", T + "::LockTest::test_a_record_waits_for_the_lock_too"),
    ("unrecord_waits_for_writer", T + "::LockTest::test_unrecord_waits_for_a_writer_that_holds_the_lock"),
    ("concurrent_records_all_survive", T + "::LockTest::test_many_concurrent_records_all_survive"),
    ("rewrite_atomic_no_temp_files", T + "::LockTest::test_the_rewrite_is_atomic_and_leaves_no_temp_files"),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", action="store_true")
    args = ap.parse_args()
    env = dict(os.environ)
    env.pop("GIT_CEILING_DIRECTORIES", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    cases, passed = [], 0
    for name, node in ARMS:
        proc = subprocess.run([sys.executable, "-m", "pytest", node, "-q", "-p", "no:cacheprovider"],
                              cwd=str(ROOT), env=env, capture_output=True, text=True)
        ok = proc.returncode == 0
        passed += int(ok)
        print(("ok   " if ok else "FAIL ") + name + "  (rc=" + str(proc.returncode) + ")")
        if not ok:
            print(proc.stdout[-2000:] + proc.stderr[-800:])
        cases.append({"case": name, "node": node, "exit_code": proc.returncode, "ok": ok})
    doc = {"bead": "gpu-sim-eedx", "arms_run": len(ARMS), "arms_passed": passed,
           "all_passed": passed == len(ARMS), "cases": cases,
           "gate": "none -- this bead fixes the append-only worktree REGISTRY (a lost update between "
                   "concurrent agents). It ADDS five tests (tests/test_eedx_registry_lost_update.py), "
                   "one ledger row (eedx_record_waits_for_lock) + its mutation shard, and this "
                   "artifact, which the gate's append-only stage runs and requires to BITE; it changes "
                   "no GATE STAGE and no existing suite, so its own five arms are the measurement it offers"}
    if args.measure:
        (EXP / "metrics.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: doc[k] for k in ("arms_run", "arms_passed", "all_passed")}))
    return 0 if doc["all_passed"] else 1

if __name__ == "__main__":
    sys.exit(main())
