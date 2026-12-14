MUTATIONS = {"nhsm_transcript_not_a_record": "the staleness scope stops treating declared transcripts as records (gpu-sim-nhsm)"}


def apply(root):
    """Drop transcripts from _declared_outputs, so editing one is a code-only change."""
    import os
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    backup = open(path).read()
    old = "        return {str(o) for o in outs + trans if isinstance(o, str)}"
    new = "        return {str(o) for o in outs if isinstance(o, str)}  # MUTATED: transcripts are not records"
    if old not in backup:
        raise RuntimeError("nhsm_transcript_not_a_record: _declared_outputs return not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("nhsm_transcript_not_a_record: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
