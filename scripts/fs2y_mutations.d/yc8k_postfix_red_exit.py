"""yc8k: restore the RETIRED behaviour -- a post-fix tree is a red exit again.

Before yc8k, check.py asserted the record reproduced on whatever tree it ran on:
the enforced/legacy agreement was a hard problem, so the current tree exited
nonzero ("168.98%") and the record looked non-reproducible everywhere.

This mutation puts that behaviour back in the two places the fix removed it:
the post-fix REPORT exits nonzero, and naming the landed record as --out exits
nonzero instead of refusing to rewrite it. The record itself stays fixed, as the
PI required; only the exit codes move.

tests/test_yc8k_postfix.py must then FAIL BY ASSERTION (rc != 0) -- a checker
that cannot distinguish "the tree moved on" from "the record is broken" is the
defect yc8k removes.
"""
MUTATIONS = {
    "yc8k_postfix_red_exit":
        "yc8k: a post-fix tree exits nonzero again (the retired red exit)",
}

OLD_NOT_REWRITING = (
    "            print(\"not rewriting the landed record (--out names it); pass another \"\n"
    "                  \"--out to keep the fresh numbers for inspection\")\n"
    "            return 0\n")
NEW_NOT_REWRITING = (
    "            print(\"not rewriting the landed record (--out names it); pass another \"\n"
    "                  \"--out to keep the fresh numbers for inspection\")\n"
    "            return 1   # yc8k mutation: the retired red exit\n")

OLD_FINAL = "    return 0 if not problems else 1\n"
NEW_FINAL = "    return 1 if (post_fix or problems) else 0   # yc8k mutation: post-fix is red\n"


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-ae2v", "check.py")
    backup = open(path).read()
    mutated = backup
    for old, new, what in ((OLD_NOT_REWRITING, NEW_NOT_REWRITING, "not-rewriting exit"),
                           (OLD_FINAL, NEW_FINAL, "final exit")):
        if old not in mutated:
            raise RuntimeError("yc8k mutation did not apply: the %s is gone "
                               "(check.py moved; re-point the mutation)" % what)
        mutated = mutated.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("yc8k mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
