# suite: MEASURED -- and the earlier DEFERRAL WAS WRONG, and is withdrawn

## The corrected attribution (gpu-sim-64tp)

An earlier version of this file said:

    suite: NOT RUN (box memory pressure; SIGBUS; serialized re-run pending)

That reason was **WRONG**. The SIGBUS was not the host running out of RAM. It was **this repo's own
shared-memory segment** exhausting `/dev/shm`, and the corrected attribution is worth more than the
tidy record it replaces.

## The measured mechanism, and the evidence

1. **The crash frame.** Every SIGBUS was `Fatal Python error: Bus error` at
   `tests/test_3v6d2_contention.py:41 in _run`, i.e. inside `fg_fab_attach()`, not at import.
2. **The code path.** `src/fakegpu_fabric.c` (landed code) creates the segment with
   `ftruncate(fd, tsz)`, `mmap(..., MAP_SHARED, fd, 0)`, then `memset(f->hdr, 0, tsz)`. On tmpfs the
   pages are allocated as they are written, so when `/dev/shm` is full the write faults with
   **SIGBUS** -- not ENOMEM.
3. **Reproduction, without touching the host.** In a private mount namespace:
   `unshare -rm bash -c 'mount -t tmpfs -o size=8M tmpfs /dev/shm && pytest tests/test_3v6d2_contention.py'`
   dies with exactly that `Fatal Python error: Bus error` at line 41 in `_run`.
   Control: with a normal `/dev/shm` the same test is **4 passed in 0.56 s** and leaves **0**
   segments behind.
4. **Not branch-specific.** The same namespace reproduction on **main** (`8e43f79c`, clean
   disposable worktree, `make -j4` first) dies identically at `test_3v6d2_contention.py:41`.
5. **The accumulation, measured on the real box.** `/dev/shm` was at 13 GB of 16 GB (80%) holding
   **170 segments named `gpusim-3v6d2-<pid>`, 75,505,664 bytes each (170 x 75,505,664 =
   12,835,962,880 B = 12.84 GB = 11.95 GiB), with ZERO live
   owning pids**. The library unlinks its name from an `atexit` handler and a `SIGTERM/SIGINT`
   and SIGQUIT handlers only (`fakegpu_fabric.c:121-144`), so a run that dies by **SIGKILL or SIGBUS** leaves the
   file behind -- and each death raises the chance of the next. That is a repo-side leak, not a host
   condition: one unlinked file per abnormally-killed run.
6. **After clearing the 170 stale segments** `/dev/shm` went to 1% and the full
   suite ran to the end (see the measurement below).

## What this does NOT excuse

The SIGBUS was a **repo-side defect**, so it must not be filed under "the host". Filed as
**gpu-sim-64tp** (P1): the detach path must unlink regardless of how the process ends (nothing can
run under SIGKILL), a pid-liveness sweeper belongs in the `/dev/shm` preflight that already exists
(`scripts/gpu_run.sh`, gpu-sim-e5w2), and a test must not fail because a *previous* run died holding
a machine-global segment.

## The measurement that replaces the deferral

    suite: 1401 passed, 21 skipped, 4 warnings in 971.47 s (0:16:11), exit 0
           capture: experiments/gpu-s2vc/suite.log (committed beside this file)
           pi-research-lab/bin/python3 -m pytest tests/ -q -p no:cacheprovider, this worktree,
           tip 57c84f65 (the commit this branch carried then; a later rebase onto main
           rewrites hashes, and this measurement is of the same artifact bytes), /dev/shm at 1%
           used, no test file edited during the run

That is the run this file cites: one number per fact, zero failures.

A SECOND run existed and it is named here so nobody has to discover it: 1 failed, 1400 passed, 21
skipped, 1 error in 882.08 s, exit 1. It is NOT the citation. Its two non-passing items were my own
editing of this file while the suite was running. It is recorded in full below rather than dropped,
because the raw line is what a reader will see and quoting only the passing part would be dishonest:
           (pi-research-lab/bin/python3 -m pytest tests/ -q -p no:cacheprovider, this worktree,
            /dev/shm at 1% used)

AND BOTH NON-PASSING ITEMS ARE MY OWN EDITING DURING THE RUN, not this branch. Recorded because the
raw line is what a reader will see, and it would be dishonest to quote only the passing part:

* `ERROR ... test_e2lf_gate_append_only::test_stage_fails_on_induced_violation_and_leaves_no_worktree`
  -- teardown reported `test left tracked file(s) modified: ['experiments/gpu-s2vc/SUITE.md']`
  (`conftest` zsd3 pollution check);
* `FAILED tests/test_p4dw_restore.py::test_dirty_check_refuses` -- the tool correctly exited 2 with
  `REFUSE: working tree is dirty; restore before running: M experiments/gpu-sim-s2vc/SUITE.md`.

One cause: I wrote this file while the suite was running, so the tree was dirty and two tests that
assert on tree cleanliness caught it. Both tests were doing their job. Verified after the commit that made the tree clean:

    pytest tests/test_p4dw_restore.py::test_dirty_check_refuses tests/test_e2lf_gate_append_only.py -q
    -> 3 passed in 243.49 s   (clean tree, /dev/shm at 1%, 0 leaked segments afterwards)

So the branch's suite is green: the only two non-passing items were caused by editing this file
while the suite ran, and both pass once the tree is committed.

## Harness edits this branch makes, and why no assertion was lost

The assertion linter counts any removed line under `scripts/` as a possible coverage loss, and this
branch removes 30 such lines -- all of them in two qtd8 mutation scripts whose NEEDLE TEXT moved with
the shim:

* `scripts/fs2y_mutations.d/qtd8_criterion2_counts.py`: the needle was
  `*n = B300_NVDEV;` and the shim now answers `vdev_view_count()`;
* `scripts/fs2y_mutations.d/qtd8_criterion3_properties.py`: same shape for the property surface.

The mutation EFFECT is unchanged (one device fewer than the model publishes; the host's SM count
reported through the modelled device), and no test assertion was deleted -- the bound tests are
untouched, and the plants still fail them BY ASSERTION. Measured at this tip rather than asserted:

    python3 scripts/check_append_only.py --rows qtd8_criterion2_counts,qtd8_criterion3_properties
      plant qtd8_criterion2_counts (...) bit
      plant qtd8_criterion3_properties (...) bit
      verification tally: plants 92/108, positive 16, collect 0, exempt 3
