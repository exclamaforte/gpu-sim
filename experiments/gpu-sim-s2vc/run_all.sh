#!/bin/bash
# run_all.sh -- the three invocations this bead's record consists of, in one
# queue job, serially and each into its own directory.
#
# ONE JOB because the three share the build (B), the generated views (VIEWS) and
# the modelled wire's ring dir (S2VC_RING_DIR): present.py clears that ring dir at
# start, so two invocations running at once would serve each other stale peer
# state (measured once, gpu-sim-s2vc comment 06:25: an 8-rank and a 1-rank run
# wrote the same artifact dir in the same minute and the files disagreed).
#
# Each directory is one invocation's four artifacts:
#   .                    b300_2x4, 2 ranks   -- the claimed shape (cross-node NET/IB)
#   shapes/1x8/          b300_1x8, 1 rank    -- the same binary, a different shape
#   control_ib_disabled/ b300_2x4, 2 ranks, NCCL_IB_DISABLE=1 -- the control the
#                        reviewer asked for: with IB off the transport must fall
#                        back to Socket, and present.py refuses to pass otherwise
set -u
HERE=$(cd "$(dirname "$0")" && pwd)

rc_all=0
run_one() {
    local out="$1"; shift
    echo "=== run_all: $out :: $* ==="
    mkdir -p "$out"
    ( cd "$HERE/../.." && OUT="$out" "$@" ) || rc_all=1
}

run_one "$HERE"                                 env LAB_SPEC=b300_2x4.json RANKS=2 bash "$HERE/run_one.sh"
run_one "$HERE/shapes/1x8"                      env LAB_SPEC=b300_1x8.json RANKS=1 bash "$HERE/run_one.sh"
run_one "$HERE/control_ib_disabled"             env LAB_SPEC=b300_2x4.json RANKS=2 NCCL_IB_DISABLE=1 bash "$HERE/run_one.sh"

echo "=== run_all: exit $rc_all ==="
exit "$rc_all"
