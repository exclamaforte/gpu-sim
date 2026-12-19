"""hw7a: revert lx7h's unrunnable-preflight wording to the stale 'rc not 0/1'.

Bound test: tests/test_hw7a_followups.py::test_lx7h_unrunnable_preflight_wording_matches_checker_exit_edges
fails by assertion when gen_metrics.py says a checker that cannot run is
"rc not 0/1", omitting the opt-in unreadable-METADATA edge (exit 3).

The replacement changes the target's byte length (gpu-sim-96uk).
"""
import os

MUTATIONS = {
    "hw7a_lx7h_unrunnable_rc_wording":
        "hw7a: lx7h gen_metrics unrunnable_preflight wording reverts to 'rc not 0/1'",
}

NEW_BLOCK = '''            "unrunnable_preflight": ("a checker that cannot run for any other reason (rc "
                                     "other than 0/1/3) is refused and named separately from a "
                                     "full filesystem -- the o4ke lesson -- and claims neither "
                                     "quantity tripped; under --require-readable-metadata rc 3 "
                                     "is the checker's own unreadable-METADATA refusal, not "
                                     "this case"),
'''

OLD_BLOCK = '''            "unrunnable_preflight": ("a checker that cannot run (rc not 0/1) is refused "
                                     "and named separately from a full filesystem -- the "
                                     "o4ke lesson -- and claims neither quantity tripped"),
'''


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-lx7h", "gen_metrics.py")
    backup = open(path).read()
    if backup.count(NEW_BLOCK) != 1:
        raise RuntimeError(
            "hw7a_lx7h_unrunnable_rc_wording: corrected unrunnable_preflight block not found")
    mutated = backup.replace(NEW_BLOCK, OLD_BLOCK, 1)
    if mutated == backup or len(mutated.encode()) == len(backup.encode()):
        raise RuntimeError("hw7a_lx7h_unrunnable_rc_wording: mutation changed nothing or kept byte length")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
