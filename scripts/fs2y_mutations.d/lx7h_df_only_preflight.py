"""lx7h: put the df-only quota preflight back.

The defect is a preflight that reads df's DATA-available number and nothing else:
on 2026-12-07T05:10Z it read 149 GiB free while btrfs METADATA was 96.8% used and
writes were blocking. This mutation restores exactly that block (the pre-fix
form), so the metadata half is gone and the refusal cannot name which quantity
tripped.

tests/test_lx7h_gpu_preflight.py must then FAIL BY ASSERTION: every extraction
asserts the function still consults scripts/check_fs_headroom.py, names both
profiles, and keeps the 1 GiB data floor, so a revert is caught before a single
case runs (and the loopback metadata-low arm never gets a chance to pass).
"""
MUTATIONS = {
    "lx7h_df_only_preflight":
        "lx7h: the preflight reads df's data number only again (metadata unmeasured)",
}

OLD_BLOCK = '''gpu_run_preflight() {
    local dir="${1:-.}"
    local avail_kb
    avail_kb=$(df -kP "$dir" 2>/dev/null | awk 'NR==2{print $4}')
    if [[ -z "$avail_kb" || "$avail_kb" -lt 1048576 ]]; then
        echo "gpu_run: refusing to start: less than 1 GiB free in $dir (avail=${avail_kb:-unknown} KiB). Use a project-local dir, not /tmp." >&2
        exit 2
    fi
}
'''


def apply(root):
    import os
    path = os.path.join(root, "scripts", "gpu_run.sh")
    backup = open(path).read()
    start = backup.find("gpu_run_preflight() {")
    if start < 0:
        raise RuntimeError("lx7h mutation did not apply: gpu_run_preflight() is gone")
    end = backup.find("\n}\n", start)
    if end < 0:
        raise RuntimeError("lx7h mutation did not apply: the function has no closing brace")
    mutated = backup[:start] + OLD_BLOCK + backup[end + len("\n}\n"):]
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
