#!/usr/bin/env python3
"""gpu-sim-kk5b: run the dirty-sync arms and record them.

Each arm is its own pytest process so a crashed arm cannot be counted as another arm's
pass. The five are the whole question: a clean root syncs nothing; .lab state is NOT
copied (it is what a gate grades, not content); modified, untracked and deleted files all
TRAVEL (the row's mutation must reach the shard); the ROOT is left untouched; and the
DEFECT is reproduced -- a worktree is checked out at HEAD, so a mutation made against the
root is invisible in the copy unless the dirty state is carried too.
--measure writes metrics.json and is the mode the declared command uses.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent.parent
T = "tests/test_kk5b_dirty_sync.py"
ARMS = [
    ("defect_worktree_is_head_so_mutation_invisible", T + "::SyncDirtyIntoTest::test_the_defect_a_worktree_is_HEAD_so_the_mutation_is_invisible"),
    ("clean_root_syncs_nothing", T + "::SyncDirtyIntoTest::test_a_clean_root_syncs_nothing"),
    ("lab_state_not_copied", T + "::SyncDirtyIntoTest::test_lab_state_is_not_copied"),
    ("modified_untracked_deleted_all_travel", T + "::SyncDirtyIntoTest::test_modified_untracked_and_deleted_all_travel"),
    ("root_is_untouched", T + "::SyncDirtyIntoTest::test_root_is_untouched"),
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
    doc = {"bead": "gpu-sim-kk5b", "arms_run": len(ARMS), "arms_passed": passed,
           "all_passed": passed == len(ARMS), "cases": cases,
           "gate": "none -- this bead fixes how a mutation_plant row carries DIRTY STATE into a "
                   "disposable worktree; it changes no gate stage and no suite, so its own arms are the measurement"}
    if args.measure:
        (EXP / "metrics.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: doc[k] for k in ("arms_run", "arms_passed", "all_passed")}))
    return 0 if doc["all_passed"] else 1

if __name__ == "__main__":
    sys.exit(main())
