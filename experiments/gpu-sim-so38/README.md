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

## Verification (`verify_rc_assert.sh`, CPU-only, output in `verify_rc_assert.out`)

A drift guard greps the arm for the exact exercised lines, then a stubbed
`run_rank` drives all three cases:

* OLD launcher + OLD predicate with a failing rank1 → `ASSERT ok` (the bug
  reproduced: 0 failures on a crash);
* FIXED snippet, rank rc=0 → green, both files say `rc=0`;
* FIXED snippet, rank rc=1 → two failures, both printing `recorded: rankN rc=1`.

The real arm was also run (`ARM_N=2`): NCCL's cuda init fails on this box without
7q3w.4's vdev shim (`no CUDA-capable device is detected`; ntf6 measures the arm
through `run_arm2.sh --ARM_SHADOW=vdev`, which runs kernels on the real GPU), so
that run is not a green-run proof. It IS a demonstration of the fix on the real
script: both ranks exited 1 and the summary now shows
`ASSERT FAIL: rank1 exited 0 (recorded: rank1 rc=1)` — the pre-fix predicate
would have printed `ASSERT ok: rank1 exited 0` for that same crash.
