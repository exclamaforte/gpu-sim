MUTATIONS = {"7mv0_skill_text": "7mv0 skill text restores the fixed review-request timeout (gpu-sim-7mv0)"}


def apply(root):
    """Mutation for 7mv0_skill_text: put the fixed-timeout sentence back.

    The regression this bead exists to stop is the skill carrying a number sized
    from the idle host (~465s, >= 900s) while a paired request runs two suite
    sides, one of which measured 1298.54s/1379.81s.  Under this mutation the
    bound test must fail by ASSERTION; after it, the skill's rule reads as it
    did before the fix.
    """
    import os
    path = os.path.join(root, ".pi", "skills", "lab-implementer", "SKILL.md")
    backup = open(path).read()
    start = ("The pre-submit gate runs the full unit suite, and the 7mv0 "
             "measurement kills the old fixed number:")
    end = " Do not pipe the gate through `tail`"
    if start not in backup or end not in backup:
        raise RuntimeError("7mv0_skill_text: the review-request paragraph moved")
    i = backup.index(start)
    j = backup.index(end)
    stale = ("The pre-submit gate runs the full unit suite and takes ~465s on "
             "this box. Invoke `lab review-request <id>` with an explicit bash "
             "tool timeout >= 900 (or via the `run` tool); a default-timeout "
             "call is killed before the gate finishes and that kill is NOT a "
             "verdict.")
    mutated = backup[:i] + stale + backup[j:]
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
