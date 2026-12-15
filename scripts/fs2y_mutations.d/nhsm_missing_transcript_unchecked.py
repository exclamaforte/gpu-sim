MUTATIONS = {"nhsm_missing_transcript_unchecked": "the staleness stage stops requiring a declared transcript to exist and be tracked (gpu-sim-nhsm)"}


def apply(root):
    """Drop the transcript existence/tracked check from the staleness stage."""
    import os
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    backup = open(path).read()
    old = ("    for tr in declared_transcripts:\n"
           "        path = exp / tr\n"
           "        rel = \"%s/%s\" % (exp.relative_to(root), tr)\n"
           "        if not path.exists():\n"
           "            return False, [\"%s: measure.json declares transcript %s, but it is missing from the tree\"\n"
           "                           % (exp.name, tr)]\n"
           "        if not _tracked(root, rel):\n"
           "            return False, [\"%s: measure.json declares transcript %s, but it is not tracked in git \"\n"
           "                           \"(git ls-files --error-unmatch failed); a clone cannot check it\"\n"
           "                           % (exp.name, tr)]")
    new = ("    for tr in declared_transcripts:\n"
           "        pass  # MUTATED: do not check transcript existence/tracking")
    if old not in backup:
        raise RuntimeError("nhsm_missing_transcript_unchecked: transcript check not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("nhsm_missing_transcript_unchecked: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
