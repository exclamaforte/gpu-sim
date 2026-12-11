"""gpu-sim-o4ke mutation: the /dev/shm preflight goes back to caller-cwd resolution.

Re-introduces the measured defect at the boundary the bead fixed.  The wrapper
runs `python3 scripts/shm_preflight.py` relative to the CALLER's working
directory, and a single `rc != 0` branch calls every failure "/dev/shm
exhausted".  Run from a bead's artifact directory -- where scripts/ does not
exist -- python exits 2 for a missing file and the refusal names exhaustion on
a tmpfs at 0%.  The bound arm then sees "exhausted" (and the wrong path) where it
asserts a preflight that cannot run is reported as such, so the plant fails as a
TEST OUTCOME rather than certifying a check that cannot fail (gpu-sim-55sb).
"""
import os

MUTATIONS = {"o4ke_shm_preflight_cwd":
             "o4ke: the shm preflight is resolved from the caller's cwd and any "
             "non-zero exit reads as exhaustion (gpu-sim-o4ke)"}

_NEW = '''    local preflight
    preflight="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/shm_preflight.py"
    python3 "$preflight" --dir /dev/shm --threshold "${SHM_THRESHOLD_PCT:-80}" >/dev/null 2>&1
    local rc=$?
    if [ "$rc" -eq 1 ]; then
        echo "gpu_run: refusing to start: /dev/shm exhausted (shm_preflight exited 1, see $preflight)." >&2
        exit 2
    elif [ "$rc" -ne 0 ]; then
        echo "gpu_run: refusing to start: the /dev/shm preflight could not run ($preflight exited $rc from $(pwd)); a preflight that cannot run is not a full /dev/shm." >&2
        exit 2
    fi
'''

_OLD = '''    python3 scripts/shm_preflight.py --dir /dev/shm --threshold "${SHM_THRESHOLD_PCT:-80}" >/dev/null 2>&1
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "gpu_run: refusing to start: /dev/shm exhausted (see shm_preflight)." >&2
        exit 2
    fi
'''


def apply(root):
    path = os.path.join(root, "scripts", "gpu_run.sh")
    with open(path) as f:
        backup = f.read()
    if backup.count(_NEW) != 1:
        raise RuntimeError("o4ke mutation: the fixed preflight body was not "
                           "found exactly once")
    with open(path, "w") as f:
        f.write(backup.replace(_NEW, _OLD))
    return backup, path
