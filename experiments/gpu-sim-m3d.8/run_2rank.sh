#!/usr/bin/env bash
set -uo pipefail

# gpu-sim-qlac, 2026-11-30: this script backgrounds GPU ranks, so its WHOLE BODY is submitted to
# gpqueue instead of being started here.  A backgrounded rank is exactly the shape that leaked two
# 942 MiB processes for 2.5 minutes on 2026-11-30 (the parent gave up, the children kept the card
# at 100%, nothing reaped them).  Inside the queue the run has a job id, a wall clock and a
# queue-side kill, and the ranks cannot outlive the box's interest in them.
# GPUSIM_UNDER_QUEUE=1 marks the inner run, so the submission happens exactly once.
if [ "${GPUSIM_UNDER_QUEUE:-0}" != "1" ]; then
    _QLAC_W=$(cd "$(dirname "$0")/../.." && pwd)
    exec bash "$_QLAC_W/scripts/gpu_run.sh" 10m -L "manual: $(basename "$0") ${*:-}" \
        -- env GPUSIM_UNDER_QUEUE=1 bash "$0" "$@"
fi
# Reap the ranks if this harness is killed. A killed harness must NOT leave
# orphaned ranks spinning: on 2026-08-22 two probe ranks survived two hours
# at 77% CPU each on this lab's 2-CPU quota, which contaminated another bead's
# timing measurements and had to be killed by the PI. SIGINT, SIGTERM and a
# normal exit all run this.
RANKS=()
cleanup() {
  for p in "${RANKS[@]:-}"; do
    [ -n "$p" ] && kill -TERM "$p" 2>/dev/null
  done
  sleep 0.2
  for p in "${RANKS[@]:-}"; do
    [ -n "$p" ] && kill -KILL "$p" 2>/dev/null
  done
}
trap cleanup EXIT INT TERM
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NCCL_LIB="/home/gabe/.local/lib/python3.14/site-packages/nvidia/nccl/lib"
export LD_LIBRARY_PATH="$NCCL_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$HOME/.local/bin:$PATH"
RUNID="m3d8-$$"
UIDFILE="/tmp/m3d8-uid-$$"
rm -f "$UIDFILE"
export GPUSIM_RUN_ID="$RUNID"
export GPUSIM_NRANKS=2
export GPUSIM_TIMEOUT_NS=5000000
export NCCL_NET_PLUGIN="$HERE/build/libncclNetSimFab.so"
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,ENV
export GPUSIM_TRACE="$HERE/trace.log"
: > "$HERE/trace.log"
export NCCL_MAX_NCHANNELS=1
export NCCL_MULTI_RANK_GPU_ENABLE=1

# rank0
GPUSIM_RANK=0 "$HERE/build/allreduce_test" 0 2 "$UIDFILE" > "$HERE/rank0.log" 2>&1 &
P0=$!
# rank1
GPUSIM_RANK=1 "$HERE/build/allreduce_test" 1 2 "$UIDFILE" > "$HERE/rank1.log" 2>&1 &
P1=$!
RANKS+=("$P0" "$P1")
wait $P0; R0=$?
wait $P1; R1=$?
echo "rank0 exit=$R0 rank1 exit=$R1"
echo "=== rank0.log ==="; cat "$HERE/rank0.log"
echo "=== rank1.log ==="; cat "$HERE/rank1.log"
rm -f "$UIDFILE"