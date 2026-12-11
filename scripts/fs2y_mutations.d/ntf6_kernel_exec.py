"""gpu-sim-ntf6 mutation: strict mode is never on.

Re-introduces the defect at the boundary the bead fixed.  The recogniser still
identifies NCCL's collective by name, but STRICT -- whose whole purpose is to
refuse what the model cannot execute -- never engages, so an unknown collective
kernel is timed and handed to the real driver instead of being REFUSED.  The
bound arm then sees CUDA_SUCCESS where it asserts CUDA_ERROR_INVALID_VALUE, and
the plant fails as a TEST OUTCOME rather than certifying a check that cannot
fail (gpu-sim-55sb).
"""
import os
import subprocess

MUTATIONS = {"ntf6_kernel_exec":
             "ntf6: strict mode is never on, so an unknown collective kernel "
             "is timed instead of refused (gpu-sim-ntf6)"}


def apply(root):
    path = os.path.join(root, "src", "fakegpu_kernelexec.c")
    with open(path) as f:
        backup = f.read()
    needle = ('    const char *s = getenv("FAKEGPU_KERNELEXEC_STRICT");\n'
              '    return s && *s && strcmp(s, "0") != 0;\n')
    if backup.count(needle) != 1:
        raise RuntimeError("ntf6 mutation: strict_mode body not found exactly once")
    mutated = backup.replace(
        needle,
        '    (void)getenv("FAKEGPU_KERNELEXEC_STRICT");\n'
        '    return 0;   /* MUTATION (ntf6): strict mode is never on */\n')
    with open(path, "w") as f:
        f.write(mutated)
    # C-source mutations must rebuild here; the checker also rebuilds after
    # restoring, so the post-restore run sees a fresh library (same pattern as
    # 9hvm_copy_bounds).
    subprocess.run(["make"], cwd=root, capture_output=True, text=True, timeout=300)
    return backup, path
