"""Revert 64tp's guarantee to the unconditional 'a clean exit unlinks' (gpu-sim-k4k9)."""
MUTATIONS = {"k4k9_clean_exit_claim": "64tp FINDINGS reverts to the unconditional 'a clean exit unlinks' claim that _exit(0) skips (gpu-sim-k4k9)"}


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-64tp", "FINDINGS.md")
    backup = open(path).read()
    old = ("young dead segment; SIGTERM unlinks; a clean exit unlinks unless the consumer skips `atexit`\n"
           "(`_exit()`: `experiments/gpu-sim-m3d.8/allreduce_test_size.c:64` ends the rank with `_exit(0)`);\n"
           "such segments are owner-named and the sweeper reaps them after the age guard; a full `/dev/shm`\n"
           "is REFUSED, not a SIGBUS.")
    new = ("young dead segment; SIGTERM unlinks; a clean exit unlinks; a full `/dev/shm` is REFUSED, "
           "not a SIGBUS.")
    if old not in backup:
        raise RuntimeError("k4k9_clean_exit_claim: the measured guarantee is not where it was")
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("k4k9_clean_exit_claim: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
