# d47g: a stale shim's legacy /dev/shm names are reclaimed, and the suite can no longer measure an old shim

## Findings

Measured 2026-12-03 (worktree gpu-sim-a2vi): `libfakenccl.so` was dated Nov 14
while its sources were current; a probe created `/dev/shm/gpusim-<rid>` (no
owner suffix) while the current `libfakegpu.so` resolved
`/gpusim-<rid>-<ppid>`. The test unlinked a name that did not exist, so every
sample leaked 604 MB until /dev/shm went 3.1M -> 13G and the suite died with
SIGBUS. The gate's freshness stage PASSED, because it only named
`libfakegpu.so`.

## What was already fixed upstream (ask 1)

`gpu-sim-ffcc` made `scripts/check_libfakegpu_fresh.py` read the library list
from `make --print-data-base all` and compare CONTENT hashes per target
(`GPUSIM_SRCS_SHA` + `GPUSIM_OWN_SRCS_SHA`). It now names all three shims and
fails by name if a target is added to `all:` with no build:

    shims from `make all`: libfakegpu.so, libfakecuda.so, libfakenccl.so
    PASS libfakegpu.so / libfakecuda.so / libfakenccl.so: fresh (content: ...)

## What this branch changes

1. **`tests/test_3v6d3_nccl_enforce.py` builds if STALE, not if ABSENT**
   (`_ensure_shims()`: `make -q all`, then `make all` only when it says the tree
   is out of date; once per process). A reused worktree with an old shim can no
   longer be measured. The 43hn collector splice still works (the helper is
   defined before the split marker; its 5 arms pass).
2. **`fg_fab_unlink()` also unlinks the legacy unsuffixed name** when the run
   id carries no pid (`/gpusim-<rid>`), so a stale shim's segments are
   reclaimed instead of leaking -- even if nobody rebuilds it. The current
   resolved name is still unlinked first; ENOENT on the legacy name is a quiet
   no-op.
3. `tests/test_d47g_legacy_unlink.py` -- 4 arms: legacy segment unlinked;
   current suffixed segment still unlinked; absent legacy is a no-op; a
   pid-carrying run id has no second spelling and is unlinked normally.

## Verification (`verify.sh` -> `verify.out`, exit 0)

* freshness check names and passes all three shims;
* the new arms: 4 passed;
* `test_3v6d3_nccl_enforce.py`: 6 passed (17s);
* the explicit negative: after the PRE-FIX resolved-name unlink the legacy
  segment still exists (`True`); after `fg_fab_unlink` it is gone (`False`);
* `/dev/shm` holds zero `gpusim*` segments after the run.
