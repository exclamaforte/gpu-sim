MUTATIONS = {"9mk9_skill_text": "9mk9 skill text loses the fabricated-artifact clause (gpu-sim-9mk9)"}

def apply(root):
    """Mutation for 9mk9_skill_text: delete the sentence the skill's test pins.

    gpu-sim-9mk9's first attempt added the ledger row AND a POSITIVE_ONLY_GRANDFATHERED exemption for
    its own row, which zw79 refuses on sight ('the name was added to POSITIVE_ONLY_GRANDFATHERED while
    a ledger row of the same name exists'). The row now has a real plant: if the skill text loses the
    fabricated-artifact clause, the bound test must fail by ASSER.TION.
    """
    import os
    path = os.path.join(root, ".pi", "skills", "lab-implementer", "SKILL.md")
    backup = open(path).read()
    needle = "A fabricated job.json (a cpu_runs command of true/:/sleep 0, or a 0-byte log) is a defect."
    if needle not in backup:
        raise RuntimeError("9mk9_skill_text mutation did not apply: the clause moved")
    mutated = backup.replace(needle, "RESULTS ARE FINE.", 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
