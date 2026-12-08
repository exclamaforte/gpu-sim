#!/usr/bin/env python3
"""gpu-sim-2z4x: run the identity checker's nine arms and record them.

Each arm is a pytest node id run as its own process, so one crashed arm cannot be
counted as another arm's pass. The nine are the checker's whole answer space: a lab
identity passes, a non-lab identity is refused, plant-by-name and plant-email are
refused, an absent local identity passes while a restore is still required, a
NON-REPOSITORY is UNKNOWN (not ok, not dirty -- the three-answer rule), a commit with
no explicit identity is not a verdict, and the two REAL-worktree arms prove the
prefix comes from the git COMMON DIR's parent in both directions.

--measure writes metrics.json and is the mode the declared command uses.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent.parent
ARMS = [
    ("lab_identity_passes", "tests/test_2z4x_repo_identity.py::ClassifyTest::test_a_lab_identity_passes"),
    ("non_lab_identity_refused", "tests/test_2z4x_repo_identity.py::ClassifyTest::test_a_non_lab_identity_is_refused_because_the_land_refuses_it"),
    ("non_repository_is_unknown", "tests/test_2z4x_repo_identity.py::ClassifyTest::test_a_non_repository_is_unknown_not_ok"),
    ("absent_identity_restore_required", "tests/test_2z4x_repo_identity.py::ClassifyTest::test_absent_local_identity_passes_but_a_restore_requires_it"),
    ("plant_email_refused", "tests/test_2z4x_repo_identity.py::ClassifyTest::test_plant_email_alone_is_refused"),
    ("plant_name_refused", "tests/test_2z4x_repo_identity.py::ClassifyTest::test_plant_is_refused_by_name"),
    ("real_worktree_passes", "tests/test_2z4x_repo_identity.py::WorktreePrefixTest::test_a_real_worktree_passes_with_the_lab_identity"),
    ("real_worktree_refuses_wrong_identity", "tests/test_2z4x_repo_identity.py::WorktreePrefixTest::test_a_real_worktree_still_refuses_a_wrong_identity"),
    ("unpinned_commit_is_not_a_verdict", "tests/test_2z4x_repo_identity.py::UnpinnedCommitTest::test_a_commit_with_no_explicit_identity_is_not_plant"),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", action="store_true")
    args = ap.parse_args()
    env = dict(os.environ)
    env.pop("GIT_CEILING_DIRECTORIES", None)  # 89mu's own rule: the ceiling changes this answer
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
    doc = {"bead": "gpu-sim-2z4x", "arms_run": len(ARMS), "arms_passed": passed,
           "all_passed": passed == len(ARMS), "cases": cases,
           "gate": "none -- this bead fixes the repository IDENTITY checker and the three-answer rule. "
                   "It adds NINE tests of its own (tests/test_2z4x_repo_identity.py), one ledger row "
                   "and its mutation, and this artifact; it changes no GATE STAGE and no existing "
                   "suite, so its own nine arms are the measurement it offers."}
    if args.measure:
        (EXP / "metrics.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: doc[k] for k in ("arms_run", "arms_passed", "all_passed")}))
    return 0 if doc["all_passed"] else 1

if __name__ == "__main__":
    sys.exit(main())
