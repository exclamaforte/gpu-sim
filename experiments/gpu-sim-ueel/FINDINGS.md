# gpu-sim-ueel: a rank that overruns left the GPU and /dev/shm behind

Measured 2026-11-30: nine `allreduce_test_size` processes spawned by
`tests/test_hqxw_link_table.py::TestTwoRankCollectiveWithTopology` ran **11 h 40 m** after their parent
died -- 942 MiB of VRAM each (9.2 GiB, 100% util at 106 W and 39 C: spin-wait, not work, each main thread
~2.5 h of CPU ticks) -- and 19 `/dev/shm/gpusim-hqxw-4mib-*` segments (1.8 GB) were left with no live
owner. Nothing in gpqueue was running, so the queue could not see any of it: a queued job landing there
would have OOM'd or been culled by `killed_underused`.

## What was already fixed, and what was not

The **process** half was closed by the `gpu_run.sh` rework: ranks live in `run_ranks.py` (own session,
`PR_SET_PDEATHSIG`, `kill_group` in `try/except/finally`) and the run's own bound returns 2 rather than
the queue's 124. `run_ranks` was already killing what it spawned.

What remained, and is fixed here:

1. **The segments outlived the ranks.** Killing them leaves their `/dev/shm` names behind, and the fabric
   cannot clean up after itself: `allreduce_test_size` ends in `_exit(0)`, which skips the library's
   `atexit` unlink (gpu-sim-k4k9) -- so a *successful* run leaks too. `run_ranks` now reaps in its
   `finally`, on success as well as after a kill.
2. **The reap is scoped, not a prefix sweep.** `reap_segments()` removes a name only when it is the run's
   own (`/gpusim-<run_id>`, today's fabric) or carries a pid that is a rank **we spawned** (the
   owner-append naming contract). Anything else is reported and kept. A blanket `rm /dev/shm/gpusim-<p>*`
   is exactly what the sweeper (gpu-sim-a8mb) must not do, and this code runs inside every hqxw test.
3. **The test asserted nothing.** The "the segments are ours: leave nothing behind" loop was a no-op
   stub. The collective helper now asserts zero `gpusim-<run_id>*` segments and zero surviving rank
   processes after every run -- on the real binary, through the queue.

## The measurement in `output.log`

    A  teardown tests (CPU-only)                                     3 passed
    B  overrun reproduced: fake ranks, 3 s bound, real run_ranks
         hang_rc=2 (run_ranks' own bound, not the queue's 124)        stray_procs=0
         segments for that run after                                 0     (was: 9 procs + 19 segments)
         teardown message present                                    1
    C  one REAL 2-rank collective through gpqueue                    1 passed
         rank processes before / after                               0 / 0
         gpusim-hqxw segments before / after                         0 / 0
         queue job 20261130t231529-3cbe70d9                          exit 0

The three new tests are CPU-only **on purpose**: the teardown is the subject, so the ranks are a script
that creates the segment the fabric would create and then hangs. That keeps the device time where the
device is the subject -- one queue job here, not one per suite run.

## Cleanup performed, and how it was checked

Six `gpusim-hqxw-4mib-*` segments from the 2026-11-29 runs were still in `/dev/shm` at measure time. They
were reaped **after an owner check**: `scan_ranks.py` found no process running the binary (0), and `fuser`
was silent for each name. That is the same check the sweeper must do; the sweep itself belongs to
gpu-sim-a8mb, whose classifier still does not list `gpusim-hqxw-*`.

## Open, unproven, and deliberately not claimed

The ranks' own logs end at `VALUE OK` (all 1 048 576 elements correct): they can finish the collective and
still not reach the harness's `sleep`/`_exit(0)` path, spinning in userspace or the driver. `ptrace` was
unavailable (yama `ptrace_scope=1`, no passwordless sudo), so the spin site is **not established**. With
the teardown fixed, an overrun can no longer hold the card for hours, so this is a performance question
rather than a leak -- and it is not answered here.

## What is deterministic here, and what deliberately is not

`metrics.json` is a function of the tree and of the run's RESULT: the collector test's own summary, the
segment/process counts, and `job_named` (1 when the artifact named the queue job this run submitted).

The literal job id is in `output.log` and nowhere else -- it embeds a timestamp (`20261201t034014-ea20bc6a`),
so a derived record holding it would differ on every run and could never converge under a byte comparison.
The record therefore states THAT its own job was named and asserted (1), while the log carries the id a
reader can look up in `~/.local/state/gpqueue/jobs`. The 96l8 stage compares `metrics.json`, and it restores
every path the measuring mode rewrote, so the log's job id neither blocks a stale-record verdict nor leaves
the worktree dirty.
