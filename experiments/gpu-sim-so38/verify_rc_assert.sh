#!/usr/bin/env bash
# so38: verify the rc-file predicate WITHOUT the GPU/vdev stack.
#
# The committed arm could not be measured green on this box directly (NCCL's
# cuda init fails without 7q3w.4's vdev shim; ntf6 measures it that way, and that
# path runs kernels on the one real GPU). What so38 changed is the LAUNCHER and
# the ASSERTION, and those are pure shell -- so this script exercises them with
# a stubbed run_rank at both exit codes, and reproduces the OLD inversion
# separately:
#
#   A. run_rank returns 0  -> both rc files say '* rc=0', zero failures (green)
#   B. run_rank returns 1  -> both rc files say '* rc=1', two failures, and the
#                             recorded code is printed in the FAIL line
#   C. the OLD launcher+assertion with a failing rank1 -> the absence predicate
#                             PASSES a crash (the so38 bug, reproduced)
#
# A drift guard greps the arm for the exact lines exercised here, so a future
# edit to the arm cannot leave this script measuring a shape the arm no longer
# has (the 9eri text-slice precedent).
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
# u6j5: scratch NEVER defaults to /tmp (quota-limited tmpfs); a project-local
# directory is the contract, and TMPDIR still wins when the harness sets one.
scratch="${TMPDIR:-$root/.lab/tmp/so38}"
mkdir -p "$scratch" || { echo "FAIL: cannot create scratch $scratch"; exit 2; }
arm="$root/experiments/gpu-sim-7q3w.3/gpu_arm.sh"
[[ -f "$arm" ]] || { echo "FAIL: arm missing at $arm"; exit 2; }

fail=0
need() { grep -Fq "$1" "$arm" || { echo "FAIL(drift): the arm no longer contains: $1"; fail=1; }; }

# ---- drift guard: the exact fixed lines this script measures -----------------
need 'rc=0; run_rank 1 || rc=$?; echo "rank1 rc=$rc" > "$RUN/rank1.rc"'
need 'rc=0; run_rank 0 || rc=$?; echo "rank0 rc=$rc" > "$RUN/rank0.rc"'
need "chk \"grep -qx 'rank0 rc=0' '\$RUN/rank0.rc'\""
need "chk \"grep -qx 'rank1 rc=0' '\$RUN/rank1.rc'\""

# ---- the exercised snippet, identical to the arm's --------------------------
# shellcheck disable=SC2317  # run_rank is a stub here on purpose
# FAKE_RC1 sets rank1's exit status alone, so the arm's own lines can be driven
# with ONE rank crashing -- the acceptance's "force rank1 to exit 3" case.
run_rank() { if [[ "${1:-}" == "1" ]]; then return "${FAKE_RC1:-${FAKE_RC:-0}}"; fi; return "${FAKE_RC:-0}"; }

case_block() {   # $1 = expected failures, $2 = label, $3 = required FAIL substring
    local want=$1 label=$2 need_sub=${3:-} failures=0 RUN tf
    RUN="$(mktemp -d "$scratch/so38-rc-XXXXXX")"
    chk() { if eval "$1"; then echo "ASSERT ok: $2"; else echo "ASSERT FAIL: $2"; failures=$((failures+1)); fi; }
    ( rc=0; run_rank 1 || rc=$?; echo "rank1 rc=$rc" > "$RUN/rank1.rc" ) &
    local R1=$!
    rc=0; run_rank 0 || rc=$?; echo "rank0 rc=$rc" > "$RUN/rank0.rc"
    wait $R1 || true
    tf="$RUN/transcript.txt"
    {
        chk "grep -qx 'rank0 rc=0' '$RUN/rank0.rc'" \
            "rank0 exited 0 (recorded: $(cat "$RUN/rank0.rc" 2>/dev/null || echo 'rank0.rc MISSING'))"
        chk "grep -qx 'rank1 rc=0' '$RUN/rank1.rc'" \
            "rank1 exited 0 (recorded: $(cat "$RUN/rank1.rc" 2>/dev/null || echo 'rank1.rc MISSING'))"
    } > "$tf"
    cat "$tf"
    if [[ -n "$need_sub" ]] && ! grep -Fq -- "$need_sub" "$tf"; then
        echo "FAIL($label): the FAIL line does not NAME the rank: missing '$need_sub'"
        fail=1
    fi
    echo "$label: failures=$failures (want $want), rank0.rc=$(cat "$RUN/rank0.rc" 2>/dev/null || echo MISSING), rank1.rc=$(cat "$RUN/rank1.rc" 2>/dev/null || echo MISSING)"
    [[ "$failures" == "$want" ]] || { echo "FAIL($label): got $failures, want $want"; fail=1; }
    rm -rf "$RUN"
}

# ---- C first: reproduce the OLD inversion -----------------------------------
RUN="$(mktemp -d "$scratch/so38-old-XXXXXX")"
oldfail=0
chk() { if eval "$1"; then echo "ASSERT ok: $2"; else echo "ASSERT FAIL: $2"; oldfail=$((oldfail+1)); fi; }
FAKE_RC=1
# OLD launcher: the subshell inherits set -e, so a failing run_rank exits it
# BEFORE the echo, and the file is never written. The subshell is BACKGROUNDED
# exactly as in the arm: a `( ... ) || true` list would disable errexit inside
# it and mask this (measured while writing this check).
( set -e; run_rank 1; echo "rank1 rc=$?" > "$RUN/rank1.rc" ) &
wait $! || true
chk "[[ ! -e '$RUN/rank1.rc' ]]" "rank1 exited 0"
echo "OLD predicate on a rank1 crash: failures=$oldfail (the bug is: 0 = crash reads green)"
[[ "$oldfail" == "0" ]] || { echo "FAIL(old): the old absence predicate did not reproduce the inversion"; fail=1; }
rm -rf "$RUN"

# ---- A, B and D: the fixed snippet ------------------------------------------
FAKE_RC=0 case_block 0 "FIXED/pass"
FAKE_RC=1 case_block 2 "FIXED/crash"
# D (so38 acceptance 2): rank1 ALONE exits 3 -- the summary must name exactly
# that failure, with the recorded code, and rank0's own assertion must pass.
FAKE_RC=0 FAKE_RC1=3 case_block 1 "FIXED/rank1-only" \
    "ASSERT FAIL: rank1 exited 0 (recorded: rank1 rc=3)"

if (( fail )); then
    echo "SO38 VERIFY FAILED"
    exit 1
fi
echo "SO38 VERIFY OK: old predicate passed a crash; fixed predicate is green on rc=0, red (with the code) on rc=1, and names rank1 ALONE when only rank1 fails (forced rc=3)"
