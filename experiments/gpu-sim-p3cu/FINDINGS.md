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
