# gpu-sim-64tp: the "host memory pressure" SIGBUS was our own /dev/shm leak

## What was measured, before any fix

    /dev/shm          16 GiB tmpfs, 13 GB used (80%)
    segments          170 files named gpusim-<run_id>, 75,505,664 B each
                      = 12,835,962,880 B = 12.84 GB = 11.95 GiB (the ~13 GB of a 16 GiB tmpfs)
    live owners       ZERO of the 170 (every owning pid was gone)
    crash frame       Fatal Python error: Bus error at tests/test_3v6d2_contention.py:41 in _run
    code path         ftruncate(tsz) + mmap(MAP_SHARED) + memset(hdr, 0, tsz) in fg_fab_attach()

On tmpfs the pages are allocated as they are written, so a write that cannot be allocated faults with
**SIGBUS**, not ENOMEM. That is why one leak produced three different-looking symptoms: a suite that
died after 38 tests, ledger rows reported as `restored target did not pass (rc=-7)`, and NCCL ranks
`ranks exited {1: -7, 0: -7}`.

Reproduced with the host untouched, in a private mount namespace:

    unshare -rm bash -c 'mount -t tmpfs -o size=8M tmpfs /dev/shm && pytest tests/test_3v6d2_contention.py'
    -> Fatal Python error: Bus error, line 41 in _run
    control (normal /dev/shm): 4 passed in 0.56 s, 0 segments left behind

And on **main** (`8e43f79c`, clean disposable worktree, `make -j4` first) the same reproduction dies
identically at line 41 -- this is landed code, not one bead's branch.

## Why the leak accumulates

`fg_fab_attach()` unlinks its name from an `atexit` handler and from SIGTERM/SIGINT/SIGHUP handlers
only. **Nothing can run under SIGKILL or SIGSEGV**, so every run killed that way keeps its 72-75 MiB,
and each death makes the next one more likely. Measured: after clearing the 170 stale segments, one
clean suite run left **zero** -- CPython exits through `atexit`, so the file is removed on a normal
exit. A consumer that skips `atexit` with `_exit()` leaves an owner-named segment instead: the row's
own `experiments/gpu-sim-m3d.8/allreduce_test_size.c:64` ends the rank with `_exit(0)`, so a clean
exit there does NOT unlink; that segment is owner-named and the sweeper reaps it after the age guard.

## The fix (three parts, all in `src/fakegpu_fabric.c`)

1. `fg_reap_stale_segments()` at attach, **before** the create: unlink only when the trailing pid in
   the name is provably gone (`kill(pid,0)` -> `ESRCH`) **and** the segment is older than
   `GPUSIM_REAP_MIN_AGE_S` (default 300 s). A live owner's segment is never touched.
2. Parent-death path: `PR_SET_PDEATHSIG(SIGTERM)` on the creator, `SIGQUIT` added to the handler
   set, and an orphan (`getppid()==1`) unlinks immediately instead of waiting for a signal.
3. Measure before blaming: `fstatvfs` before the `memset`; too little free space now returns
   `FG_FAB_ENOMEM` with *"…needs 75505664; refusing instead of dying on SIGBUS (a killed run may have
   left a segment behind)"*. The 8 MB namespace that used to produce a crash now produces that line.

Plus `scripts/check_shm_leaks.py` (`--strict`, `--reap`, `--older-than`, `--prefix`): the same rule as
a tool a preflight can call, so the next agent does not have to rediscover it from `ls /dev/shm`.

## The detector, because a leak that shows up 170 processes later needs a test

`tests/test_64tp_shm_leak.py` (6) spawns real children against the real library: SIGKILL leaves a
segment and the next attach reaps it; a **live** owner's segment survives; the age guard keeps a
young dead segment; SIGTERM unlinks; a clean exit unlinks unless the consumer skips `atexit`
(`_exit()`: `experiments/gpu-sim-m3d.8/allreduce_test_size.c:64` ends the rank with `_exit(0)`);
such segments are owner-named and the sweeper reaps them after the age guard; a full `/dev/shm`
is REFUSED, not a SIGBUS.
`tests/test_64tp_shm_reaper.py` (5) pins the sweeper's rule. `experiments/gpu-sim-64tp/run.sh`
additionally requires **both plants to fail by ASSERTION**:

    plant 1/2  64tp_shm_sweeper (live owners read as leaks)  -> bound test fails
    plant 2/2  the reaper's shm_unlink removed in C          -> SIGKILL test fails
    segments=0 live=0 dead=0 unknown=0

## Two defects in my own harness, found by using it

* `mv` restores the backup's original mtime, which is older than the `.o` built from the mutant, so
  `make` said "up to date" and **the mutated library survived its own plant** -- five consecutive
  test runs then failed on a source that was correct. `run.sh` touches the source before rebuilding.
* `ls /dev/shm/gpusim-* | wc -l` under `set -euo pipefail` exits 2 when nothing matches, and an
  assignment inherits that status, so `--verify` silently ended at that line. The count now goes
  through `sh -c`.

## Independent reproduction at this tip (recorded, not assumed)

The reviewer ran this artifact itself at the tip it reviewed (the commit this branch carried before it
was rebased onto main; the artifact bytes are identical after the rebase), in a clean worktree,
`make -j2` with the device
visible: `bash experiments/gpu-sim-64tp/run.sh --verify` -> both plants bit by ASSERTION ('plant 2/2
bit'; 'plant bit (pytest exit 1/1, as required)'), 'metrics.json matches output.log', rc=0, tree clean
afterwards, and no `gpusim-*` segment left behind by the verify. That is the same outcome `run.sh
--verify` produces here, from a tree the measurements above did not build in -- which is the point of
keeping the reproduction path (`run.sh`, not a pytest helper) able to do it.

The gate record cited in metrics.json is the honest one: no GATE OK record under `.lab/gate-logs` names
a tip that is an ancestor of this commit with this artifact in its tree, so the citation says so and
names the 7 files of drift rather than claiming a gate that did not run here (gpu-sim-64tp review, B1).

## What this does not claim

No suite measurement is claimed here: the full suite was measured on other branches (hqxw 1390
passed, s2vc 1400 passed) after this leak was cleared, and those measurements are recorded on those
beads. This bead's own record is the 11 tests + 2 plants above. The gate never ran on this tree: the
GATE OK record for this artifact names a tip that the rebase onto main rewrote, so the citation in
metrics.json names the most recent gate record that IS an ancestor of this commit and measures the
delta to here rather than claiming otherwise.

## The gate citation commits the RULE, not a derived value (PI ruling)

An earlier version of this artifact DERIVED the gate citation in `make_metrics.py` and committed the
result. That is stale by construction: the committed text named tip 3a9d9883 and, one rebase later,
the same code derived tip 41a32fc9 -- a record asserting a provenance it did not have, which is the
class of defect this whole day was spent removing. Deriving at write time is not the fix; deriving at
READ time is.

So `metrics.json` now carries `GATE_RULE`: the rule, the record's *path* shape
(`.lab/gate-logs/<tip8>-<timestamp>/`), and the command that measures the drift. It is deliberately
declared unverifiable, with `handle none` and a delta clause -- `scripts/check_gate_citations.py`
classifies it as UNVERIFIABLE (exit 0), not as a pass, and not as a failure. A reader who wants the
answer now runs:

    python3 experiments/gpu-sim-64tp/make_metrics.py --cite

which prints the newest ancestor record and the file drift measured *at that moment*.

## One naming contract: every segment carries an owner (PI ruling, gpu-sim-ga1b)

The fabric used to name segments exactly `/gpusim-<run id>`. A launcher that passed a hex id
(`hqxw-2x4-ab12cd34ef`, which gpu-sim-hqxw's measure.py does) therefore produced a name with no pid in
it -- unownable: the reaper could never prove its owner was gone, so "measure before blaming" would
keep deferring on exactly the leak this bead exists to reap.

The contract is now: a name ends in `-<owner pid>`, always, and the owner is resolved in the fabric:

1. the run id already ends in `-<pid>` (the launchers that spell one out: `dump-$$`, `3v6d2-<pid>`) --
   used as given;
2. else `$GPUSIM_OWNER_PID`, for a launcher that wants to name the owning process explicitly;
3. else the LAUNCHER's pid, `getppid()` -- not `getpid()`, because every rank of one run must compute
   the SAME name or the rendezvous breaks (measured: ranks are separate processes, `Popen`);
4. else self pid, for an orphan.

`fg_fab_name()` exposes the resolved name (with the leading slash) so a test can read what the
producer chose. The tests no longer hand-write `gpusim-<tag>-<pid>`: they pass a PID-LESS run id and
assert on `fg_fab_name()`, because a hand-written name tests the test -- it would keep passing if the
fabric stopped appending an owner. The sweeper gained the matching end-to-end test: a real child, a
real producer name, a real SIGKILL, and the sweeper reaping the name the FABRIC made.

Both parsers keep the same pattern and needed no loosening: this file's `fg_trailing_pid` and the
landed `SHM_NAME_RE` in `scripts/check_append_only.py` both read `-<digits>` at the end, and the
producer now guarantees one is there. Nothing was taught to accept a hex id -- a hex id has no pid in
it, so an unownable name stays unownable by construction rather than by convention.

Measured after the change: 12 tests pass (6 leak + 6 sweeper, up from 11), both plants still bite by
ASSERTION, `/dev/shm` left with `segments=0 live=0 dead=0 unknown=0`, and
`python3 scripts/check_gate_citations.py` exits 0.

## The contract caught a consumer that guessed the name -- and the guess was the next leak

Changing the name meant changing who may COMPUTE it. `tests/test_3v6d3_nccl_enforce.py` (landed, main)
built the run id `corpus-<pid>-<N>-<uuid8>` and then

    fd = libc.shm_open(b'/gpusim-' + rid.encode(), ...)      # to pre-set busy_until
    libc.shm_unlink(b'/gpusim-' + rid.encode())              # to reclaim

i.e. it re-derived the name from the rule. Once the fabric appended the owner pid, both calls addressed
a file that did not exist: the `shm_open` failed (fd = -1, so the contention test could not even set up)
and the `shm_unlink` silently reclaimed nothing.

Measured, and this is why it matters: one pre-submit run of that file left **46 segments of 604,012,544
bytes -- 13 GB, 80% of /dev/shm** -- and the suite process died with **SIGBUS (exit -7)** at scipy import,
which is the same failure mode this bead was opened for, produced by our own fix. Nothing was hand-fixed:
the sweeper reaped 46 dead-owner segments (`--reap --older-than 0 --prefix corpus`) and /dev/shm returned
to 1%.

The fix is the same rule applied to consumers: **ask the fabric, do not re-derive**. Two exported
helpers, both tested through the real producer:

* `fg_fab_name(handle)` -- the name this handle got (tests assert on it);
* `fg_fab_resolve_name(run_id)` -- the name this run id resolves to, for a caller that needs the
  segment before a handle exists (the contention test pre-sets `busy_until` through it);
* `fg_fab_unlink(run_id)` -- reclaim by the same resolution instead of by hand-built string.

After the change: `tests/test_3v6d3_nccl_enforce.py` 4 passed, 0 segments left behind, /dev/shm at 1%.
The lesson generalises past this bead: when a name becomes derived, every consumer of the OLD rule is a
latent leak, and the compiler will not tell you.
