"""ebmg: restore the fail-open mapping for unreadable btrfs metadata.

check_fs_headroom.py exits 3 on a btrfs path whose metadata cannot be read
when the GPU preflight passes --require-readable-metadata (gpu-sim-ebmg).
This mutation neuters the refusal in scripts/gpu_run.sh so rc3 leaves
meta_ok=1 (OK), the pre-fix fail-open behavior.

tests/test_ebmg_gpu_preflight.py::test_unreadable_btrfs_metadata_is_refused_not_ok
must fail by ASSERTION when this plant is applied.
"""
import os

MUTATIONS = {
    "ebmg_meta_fail_open":
        "ebmg: unreadable btrfs metadata passes the GPU preflight as OK again",
}

NEW = '''    elif [ "$hrc" -eq 3 ]; then
        meta_ok=0
        meta_kind=unreadable
'''

OLD = '''    elif [ "$hrc" -eq 3 ]; then
        meta_ok=1  # MUTATION: fail-open (gpu-sim-ebmg)
        meta_kind=unreadable
'''


def apply(root):
    path = os.path.join(root, "scripts", "gpu_run.sh")
    backup = open(path).read()
    if backup.count(NEW) != 1:
        raise RuntimeError("ebmg_meta_fail_open: the rc3 refusal block moved")
    mutated = backup.replace(NEW, OLD, 1)
    if mutated == backup:
        raise RuntimeError("ebmg_meta_fail_open: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
