"""Blind the qlac guard: the spawn detector stops recognising GPU binaries.

The defect this bead exists for is a spawn that the guard cannot SEE.  The plant reproduces that
in the guard itself: `_is_gpu_token` stops matching GPU binary names, so the measured leak shape
(`bin_ = M3D8 / "build" / "allreduce_test_size"`; `subprocess.Popen([str(bin_), ...])`) passes the
check, and the bound test's own assertion (violations == []) fails, because the scratch tree it
builds still contains the direct spawn.

That is the point of the test's non-vacuity case: a guard that cannot see its motivating shape is
the defect class it exists to refuse.
"""
MUTATIONS = {"qlac_gpu_spawn_guard": "qlac: no experiment spawns a GPU binary outside gpu_run.sh (gpu-sim-qlac)"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "check_gpu_spawns.py")
    backup = open(path).read()
    needle = "    if GPU_NAME_RE.search(base):\n        return True\n"
    if needle not in backup:
        raise RuntimeError("qlac mutation did not apply: the name detector moved")
    mutated = backup.replace(needle, "    if False:   # mutation: the name detector is blind\n        return True\n", 1)
    if mutated == backup:
        raise RuntimeError("qlac mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
