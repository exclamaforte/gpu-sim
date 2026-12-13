# suite: MEASURED at c4303d5f -- and the earlier deferral reason was WRONG, and is withdrawn

    suite: 1391 passed, 21 skipped, 0 failed in 918.70 s (0:15:18), exit 0
           /home/gabe/pi-research-lab/bin/python3 -m pytest tests/ -q -p no:cacheprovider
           this worktree, 2026-11-30 15:53Z (07:53 PST), /dev/shm at 1% used

## What this replaces

The submission before this one carried a suite DEFERRAL, recorded only in the submission comment
(the reviewer's NIT: nothing under `experiments/gpu-sim-qlac/` said the suite did not run, so the
artifact could be read as a pass). Its text said the suite had not run because of **box memory
pressure / SIGBUS**.

**That reason was WRONG.** The SIGBUS was not the host running out of RAM: it was this repo's own
`/dev/shm` leak (gpu-sim-64tp). `fg_fab_attach()` creates `/dev/shm/gpusim-<run_id>` (75,505,664 B)
and unlinks it only from `atexit` and catchable signals, so every run killed by SIGKILL/SIGSEGV leaks
72 MiB. Measured on this box: **170 segments, 170 x 75,505,664 B = 12.84 GB = 11.95 GiB, zero live owners, /dev/shm at 80%**. On tmpfs
a page that cannot be allocated faults with **SIGBUS**, not ENOMEM -- which is why one leak produced
three different-looking symptoms (a suite killed mid-run, ledger rows `rc=-7`, NCCL ranks
`{1: -7, 0: -7}`).

Reproduced without touching the host, in a private mount namespace:

    unshare -rm bash -c 'mount -t tmpfs -o size=8M tmpfs /dev/shm && pytest tests/test_3v6d2_contention.py'
    -> Fatal Python error: Bus error at tests/test_3v6d2_contention.py:41 in _run

and reproduced identically on **main** (`8e43f79c`), so it was never specific to this branch. After
clearing the stale segments the suite above ran to the end on the first attempt.

## Why this file exists rather than a sentence in a comment

A deferral that files a repo crash under "the host" is a substitution, and a comment is not part of
the artifact. The measured line above is the record; the withdrawn reason is kept here so the history
is not rewritten, and the fix lives in **gpu-sim-64tp** (reap stale segments at fabric init by
pid-liveness and age, unlink on the parent-death path, and refuse a full `/dev/shm` instead of dying
on SIGBUS in the `memset`).

## The pre-submit's own capture, with its one failure -- named, not omitted

The measured line above is the serialized run I made in this worktree. The pre-submit that gated the
submission ran the same selection on the same tree at 16:14Z and its capture says something slightly different,
so both are recorded here rather than only the cleaner one:

    .lab/runs/gpu-sim-qlac/unit-suite.log:
        1 failed, 1390 passed, 17 skipped, 4 deselected, 4 warnings in 982.51 s (0:16:22)
        FAILED tests/test_vuoq_collect_guard.py::test_checker_refuses_syntax_breaking_plant

That id is the harness's own recorded host-resource candidate for this tree, and it is the same id
that fails on main at this head, so the pre-submit classified the delta as "new failures on the BRANCH
side: none" and passed. Recorded here because a reader should see the run that gated the land, not
only the run I would prefer to quote: one number per fact, and the fact is that two runs of the same
selection exist and one of them has a failure.
