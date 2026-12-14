MUTATIONS = {"nhsm_extra_output_mismatch_unchecked": "the staleness stage stops byte-comparing declared outputs other than metrics.json (gpu-sim-nhsm)"}


def apply(root):
    """Stop byte-comparing any declared output except metrics.json."""
    import os
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    backup = open(path).read()
    old = ("        else:\n"
           "            mismatches.append(\n"
           "                \"%s: the COMMITTED output %s is not what this tree measures. Re-run the measuring mode \"\n"
           "                \"and commit the regenerated file.\" % (exp.name, out))")
    new = ("        else:\n"
           "            continue  # MUTATED: only metrics.json is byte-compared")
    if old not in backup:
        raise RuntimeError("nhsm_extra_output_mismatch_unchecked: output mismatch branch not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("nhsm_extra_output_mismatch_unchecked: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
