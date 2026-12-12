# so38: the 7q3w.3 arm's rc-file predicate was inverted

## Finding

`experiments/gpu-sim-7q3w.3/gpu_arm.sh` launched rank1 as

    ( sleep 0.3; run_rank 1; echo "rank1 rc=$?" > "$RUN/rank1.rc" ) &

and asserted `[[ ! -e rank1.rc ]]` ("rank1 exited 0"). Three properties combine
into an INVERTED predicate, not a mere flake:

* the subshell inherits `set -euo pipefail`, so a FAILING `run_rank 1` exits it
  **before** the echo — the file is never written;
* rank0's file is written only on failure (`run_rank 0 || echo ...`), so absence
  is a correct success signal for rank0 only;
* therefore, on a clean run rank1.rc exists and the arm reports a red, and on a
  rank1 CRASH rank1.rc is absent and the arm reports **green**.

The bead's description ("the subshell always writes rank1.rc") is off by the
`set -e` detail; the consequence is worse than a race: a crash reads as success.

## Fix

* Both ranks now record their exit status unconditionally without defeating
  `set -e`: `rc=0; run_rank N || rc=$?; echo "rankN rc=$rc" > "$RUN/rankN.rc"`.
* The assertions read the RECORDED CODE: `grep -qx 'rankN rc=0' "$RUN/rankN.rc"`,
  and the FAIL message prints what was recorded, so a crash is named
  (`rank1 exited 0 (recorded: rank1 rc=1)`). A missing/malformed file is RED.
* `experiments/gpu-sim-ntf6/run.sh`: the stopgap that PINNED the known
  `rank1 exited 0` failure now requires ZERO failing assertions (with a
  `|| true` guard, because grep's exit 1 on zero matches would otherwise kill
  the script under `set -euo pipefail`).

## Verification (`verify_rc_assert.sh`, CPU-only, output in `output.log`)

A drift guard greps the arm for the exact exercised lines, then a stubbed
`run_rank` drives four cases (rank1's status is independently settable, so the
"rank1 alone crashes" case is the arm's own lines, not a rewritten copy):

* OLD launcher + OLD predicate with a failing rank1 -> `ASSERT ok` (the bug
  reproduced: 0 failures on a crash);
* FIXED snippet, rank rc=0 -> green, both files say `rc=0`;
* FIXED snippet, both ranks rc=1 -> two failures, both printing
  `recorded: rankN rc=1`;
* FIXED snippet, rank1 ALONE rc=3 -> exactly ONE failure,
  `ASSERT FAIL: rank1 exited 0 (recorded: rank1 rc=3)`, and rank0's own
  assertion passes.

The real arm was also run (`ARM_N=2`): NCCL's cuda init fails on this box without
7q3w.4's vdev shim (`no CUDA-capable device is detected`; ntf6 measures the arm
through `run_arm2.sh --ARM_SHADOW=vdev`, which runs kernels on the real GPU), so
that run is not a green-run proof. It IS a demonstration of the fix on the real
script: both ranks exited 1 and the summary now shows
`ASSERT FAIL: rank1 exited 0 (recorded: rank1 rc=1)` -- the pre-fix predicate
would have printed `ASSERT ok: rank1 exited 0` for that same crash.

## Acceptance (gpu-sim-so38)

1. *Assert from the recorded status, never absence*: both ranks write
   `rankN rc=<code>` unconditionally (`|| rc=$?` keeps `set -e` from skipping
   the write) and both assertions are `grep -qx 'rankN rc=0'`; the FAIL message
   prints the recorded code or `rankN.rc MISSING`.
2. *A crashing rank1 fails and is NAMED*: the rank1-only case forces `rc=3` and
   the summary reports exactly `rank1 exited 0 (recorded: rank1 rc=3)`; the
   recorded case with BOTH ranks crashing names both codes. The real-arm run
   above is the same observation on the unmodified arm.
3. *A clean run reports zero unexpected failures*: the rc=0 case is green, and
   `experiments/gpu-sim-ntf6/run.sh` -- which had pinned the known `rank1 exited
   0` failure -- now requires ZERO failing assertions.
4. *A test that fails against the old form*:
   `tests/test_so38_rank_rc.py::TestRankRcAssertion::test_the_arms_own_lines_assert_recorded_rc`
   extracts the arm's launcher/assertion lines and drives all three outcomes; a
   mutation (`scripts/fs2y_mutations.d/so38_absence_predicate.py`) restores the
   pre-fix pair and makes it fail at the drift guard.
5. *No hand-edited artifact*: `output.log` is printer output from
   `verify_rc_assert.sh`; `metrics.json` is derived from it by
   `gen_metrics.py`, which refuses to write when a case did not come out as
   above or when the arm carries an absence predicate.

## Artifacts

| file | what |
| --- | --- |
| `verify_rc_assert.sh` | the four-case verification (drift-guarded against the arm) |
| `output.log` | its transcript, byte-reproducible (`bash run.sh --check`) |
| `gen_metrics.py` | transcript -> record; refuses on any acceptance miss or drift |
| `metrics.json` | the record; a pure function of `output.log` |
| `run.sh` | `run` (regenerate), `--measure` (derive the record), `--check` (replay + diff) |
| `measure.json` | the measuring mode `run.sh --measure`, output `metrics.json` |
| `job.json` | CPU-only receipt: no queue job, no GPU, why |

Reproduce: `bash experiments/gpu-sim-so38/run.sh --check` (CPU, ~1 s).
