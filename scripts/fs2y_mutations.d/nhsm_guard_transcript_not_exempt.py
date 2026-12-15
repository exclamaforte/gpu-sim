MUTATIONS = {"nhsm_guard_transcript_not_exempt": "the deletes-landed guard stops exempting declared transcripts (gpu-sim-nhsm)"}


def apply(root):
    """Exclude transcripts from the deletes-landed guard's declared-generated set."""
    import os
    path = os.path.join(root, "scripts", "check_deletes_landed.py")
    backup = open(path).read()
    old = "        declared = list(outs) + [t for t in trans if t not in outs]"
    new = "        declared = list(outs)  # MUTATED: transcripts are not exempt"
    if old not in backup:
        raise RuntimeError("nhsm_guard_transcript_not_exempt: declared list not found")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("nhsm_guard_transcript_not_exempt: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
