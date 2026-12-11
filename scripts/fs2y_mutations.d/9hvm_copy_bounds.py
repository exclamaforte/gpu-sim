"""gpu-sim-9hvm mutation: make every destination look like the fake pool.

Re-introduces the measured defect at the boundary the bead fixed: the
whole-range pool test answers yes for every range, so cudaMemcpy into a foreign
destination proceeds to memcpy instead of returning cudaErrorInvalidValue.  The
bound arm (test_foreign_destination_refused_not_dereferenced) then sees rc=0
(and, for a foreign HOST pointer, the write it asserts must not happen), so the
plant fails as a test outcome rather than certifying a check that cannot fail
(gpu-sim-55sb).
"""
import os
import subprocess

MUTATIONS = {"9hvm_copy_bounds":
             "9hvm: the fake runtime's copy guard accepts every destination "
             "outside its pool (gpu-sim-9hvm)"}


def apply(root):
    path = os.path.join(root, "src", "fakegpu_pool.c")
    with open(path) as f:
        backup = f.read()
    start = backup.index("int fg_pool_range_is_fake(")
    needle = "    if (!g_pools_inited || !g_pools || !p) return 0;\n"
    idx = backup.index(needle, start)
    mutated = (backup[:idx]
               + "    return 1;   /* MUTATION (9hvm): every range looks like the pool */\n"
               + backup[idx + len(needle):])
    if mutated == backup:
        raise RuntimeError("9hvm mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    # C-source mutations must rebuild here; the checker also rebuilds after
    # restoring, so the post-restore run sees a fresh library (same pattern as
    # 3v6d3_nccl_enforce).
    subprocess.run(["make"], cwd=root, capture_output=True, text=True, timeout=300)
    return backup, path
