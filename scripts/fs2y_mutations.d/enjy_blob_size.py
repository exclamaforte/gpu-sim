MUTATIONS = {"enjy_blob_size": "enjy: blob-size check refuses over-limit blobs in history (gpu-sim-enjy)"}

def apply(root):
    import os
    path = os.path.join(root, "scripts", "check_blob_size.py")
    backup = open(path).read()
    old = "        if size > REMOTE_BLOB_LIMIT_BYTES:"
    # 96uk: the comment makes the replacement longer than the original line; the
    # comparison itself stays a one-character mutation (96uk, same-length class).
    mutated = backup.replace(old, "        if size < REMOTE_BLOB_LIMIT_BYTES:  # 96uk", 1)
    if mutated == backup:
        raise RuntimeError("enjy mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
