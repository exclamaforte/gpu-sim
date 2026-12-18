# gpu-sim-p3cu: when the machine takes the child away, that is not a verdict

## The three shapes, measured on 2026-11-30 between 05:20 and 05:50 on a 30 GiB box

| shape | what was seen |
|---|---|
| the gate's ledger rows | `FAIL: ledger row '3v6d1_fabric_rate': restored target did not pass (rc=-7)` -- and the same for `3v6d2_link_calendar` and `3v6d3_nccl_enforce`, three runs in a row |
| a worktree unit suite | `exit.json: {"code": null, "signal": "SIGBUS"}` after one progress line, no test count |
| a 2-rank collective inside gpqueue | `run_ranks: ranks exited {1: -7, 0: -7}` -- both ranks killed by the same signal |

`rc=-7` is SIGBUS, i.e. the kernel took the process away; the tests never spoke. The box held 18 GiB
of 30 GiB in use by other sessions, and the FILESYSTEM WAS HEALTHY at every attempt
(`scripts/check_fs_headroom.py`: metadata 76.6%, 9.96 of 13.00 GiB; 11.47 GiB device unallocated),
while `tests/test_s2vc_attribute_table.py` passed in 0.19 s. So the interpreter and the tree were
sound and the kill was memory.

Yet the walk reported that as a row failure -- "the restored target did not pass" -- which is a
statement about the BRANCH, and the gate then ended `MANIFEST FAILED: 14 passed, expected 15`. Every
bead on the box became unlandable for a reason that had nothing to do with any of them, and the
`--fast` gate's own careful deferral wording was buried under a manifest error.

## What the fix does

**Rows (scripts/check_append_only.py).** A NEGATIVE rc is a SIGNAL, classified by name. `SIGBUS`,
`SIGKILL`, `SIGTERM` and `SIGXCPU` are the OS, the OOM killer and the cgroup; `SIGSEGV` and `SIGABRT`
are deliberately NOT in `INFRA_SIGNALS`, because a crash is a real defect and must stay a row
failure. An infrastructure signal gets ONE serial retry (a transient page-cache/OOM kill usually
clears at once); if the retry is killed too, the row is reported

    DEFERRED (host memory): N ledger row(s) killed by a signal ... NOT judged

and the check exits 3. A deferred row was never judged, so it can never read as coverage -- and the
headline carries the marker `environmental_fail_line()` in the harness keys on.

**The gate (scripts/gate.sh).** Hard stages now have a THIRD outcome: rc=3 prints `DEFERRED` (with
the checker's own headline beneath it), is counted apart from pass and fail, and the declaration
check accepts `pass + deferred == declared` -- but only when `deferred > 0`, so a stage that simply
did not run is still `MANIFEST FAILED`. A deferred run ends

    GATE DEFERRED: 1 stage(s) could not be judged -- append-only records
    GATE DEFERRED (not a pass): append-only records

and exits 3. It never prints `GATE OK` with an unjudged stage; a real failure still exits 1 with
`FAILED: ...` before any deferred reporting, which the bound test pins by the ORDER of those lines.

## Measured

* `scripts/gate.sh --fast` before: `MANIFEST FAILED: 14 passed, expected 15`.
* `scripts/gate.sh --fast` after: `append-only records DEFERRED ... GATE DEFERRED (not a pass):
  append-only records`, rc=3.
* `python3 scripts/check_append_only.py --rows p3cu_deferred_stage`: the row's plant (gate.sh's rc=3
  branch rewritten to `if false`) makes the bound test fail BY ASSERTION; the walk reports
  `plant p3cu_deferred_stage ... bit`.
* 7 tests in `tests/test_p3cu_signal_rows.py` + `tests/test_p3cu_gate_deferred.py`, ~0.15 s, no GPU.

## What this does NOT do

It does not make a starved box a passing box. A deferred stage is a check the machine prevented: it
is recorded, it is re-run when the box is quiet, and it is never a green. The suite deferral on
affected beads reads `suite: NOT RUN (box memory pressure; SIGBUS; serialized re-run pending)`.

## Reviewer rework B1-B4 (2026-11-30): measure, do not blame; and the wording is corrected

**THE WORD "HOST MEMORY" WAS WRONG FOR THE CAUSE, AND THE RECORD SAYS SO HERE.** The marker
`DEFERRED (host memory)` is kept verbatim because the deferred-submission policy classifies on it,
but it must not be read as a finding about the machine. Measured on main (`8e43f79c`): every SIGBUS
in this incident was this repo's own `/dev/shm` leak -- `fg_fab_attach()` creates
`/dev/shm/gpusim-<run_id>` (75,505,664 B) and unlinks it only from `atexit`/catchable signals, so each
run killed between attach and unlink leaks 72 MiB; 170 such segments (12.84 GB = 11.95 GiB, zero live owners) filled
a 16 GiB tmpfs to 80%, and a tmpfs page that cannot be allocated faults with SIGBUS rather than ENOMEM.
Filed as **gpu-sim-64tp**. The same rule the reviewer set for the deferral reasons applies to the
reviewer's own wording: a cause that was not measured is withdrawn, not quietly renamed.

What each item changed, and the test that keeps it changed:

* **B1 measure before blaming.** Both deferral sites (post-restore run, mutation run) now call
  `_shm_state()` first: it counts `/dev/shm`'s `gpusim-*` segments, their bytes, and whether the pid
  their name ends in is alive. If any belong to a **gone** process, that is this repo's leak and the
  row **FAILS** with the leak named and `scripts/check_shm_leaks.py --reap` as the cleanup command --
  it is never written up as "host memory". Only a box state this repo does not own is deferrable, and
  the deferral line now prints `measured: /dev/shm X GiB free of Y GiB; N gpusim-* segment(s): ...`.
  Pinned by `tests/test_p3cu_b1_b4.py::TestB1MeasureBeforeBlaming`.
* **B2 the retry's success path was dead code.** `rrest = rretry` was only assigned when the retry
  returned NONZERO, so a retry that PASSED left the row reported as the killed run
  (`restored target did not pass (rc=-7)`). The verdict now comes from `_retry_outcome()`, a pure
  function with three tested cases, and `rrest` is assigned in every non-deferred case.
  Pinned by `::TestB2TheRetrySuccessPath` (a passing retry is `pass`, not the killed run).
* **B3 the mutation run's signal was read as a bite.** A mutation run killed by SIGBUS fell through
  to `non_assertion_failure()`, which does not know signals, so the walk printed
  `plant ... bit` from a run that never executed the test. It is classified the same way now: one
  serial retry, then DEFER (or FAIL, if the pressure is this repo's own leak).
  Pinned by `::TestB3TheMutationRunIsClassified`.
* **B4 the third outcome did not survive one layer up.** `scripts/ci_gates.py` turned exit 3 into a
  generic `GATE FAIL: one or more hard checks failed`, i.e. a deferral read as a branch red without
  saying why. It now prints `GATE DEFERRED (NOT a pass): ... at land a deferral counts as GATE FAIL`
  and returns 1 -- named, and never mistaken for a pass. `scripts/gate.sh`'s comment claimed the
  pre-submit's environmental classifier keys on the marker; it does not (the pre-submit does not run
  the gate), and that claim is removed.
  Pinned by `::TestB4TheThirdOutcomeUpOneLayer`.
