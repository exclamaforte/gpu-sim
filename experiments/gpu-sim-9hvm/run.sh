#!/usr/bin/env bash
# gpu-sim-9hvm: the fake runtime must REFUSE a copy it cannot serve.
#
#   bash experiments/gpu-sim-9hvm/run.sh
#
# The defect (measured on gpu-sim-ntf6's two-heap arm): libfakegpu.so's
# cudaMemcpy did a plain memcpy into any destination.  Handed a destination from
# the OTHER heap -- real device memory from the real driver's cuMemAlloc -- it
# returned success and died with a bare SIGSEGV inside memcpy, with no
# attribution.  The fix checks the whole [dst, dst+count) range against the
# runtime's own pool and returns cudaErrorInvalidValue naming the pointer.
#
# This record asserts FIVE verdicts, each measured in its own child process so a
# fault is a measurement:
#   A host -> fake pool                  COPIED-CORRECTLY (control)
#   B host -> REAL device (cudaMemcpy)   REFUSED, rc=1, nothing landed, line names dst
#   C pool start + 1 TiB count           REFUSED (the range, not just the start)
#   D host -> REAL device (async)        REFUSED
#   E fake -> fake DtoD                  COPIED-CORRECTLY (no over-refusal)
# and runs the CPU-only suite arm (foreign HOST destination) as its second witness.
set -euo pipefail
# Thread pins: every experiments/*/run.sh must set them (tests/test_pin_coverage.py);
# a CPU-only box must not spawn a BLAS thread pool per rank.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
EXP="$here"
B="$root/.lab/tmp/9hvm"
mkdir -p "$B"

fail() { echo "9HVM FAIL: $*"; exit 1; }

# Re-exec once for the tee, so the committed log is this script's own output.
# The committed output.log is the GPU-HOST record (case B dst_kind=real-device).
# The pre-submit gate re-runs this script CPU-side in the same worktree and then
# runs the suite; a CPU log (host-fallback, different addresses) would leave the
# tracked artifact dirty and the gate-scope tests refuse a dirty worktree.  So a
# CPU-only execution (CUDA_VISIBLE_DEVICES set and empty) writes its log under
# .lab/tmp and leaves the committed artifact untouched.  The gate captures this
# run's stdout anyway, and rc/verdicts are asserted in both environments.
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" && -z "${CUDA_VISIBLE_DEVICES}" ]]; then
    artifact_log=0
else
    artifact_log=1
fi
if [[ -z "${NINEHVM_TEE:-}" ]]; then
    if [[ "$artifact_log" == 1 ]]; then
        tee_log="$EXP/output.log"
    else
        tee_log="$B/output-cpu.log"
        echo "NOTE: no visible GPU; this CPU-side run logs to .lab/tmp and does NOT"
        echo "      rewrite the committed GPU-host output.log (see the gate's capture)."
    fi
    : > "$tee_log"
    NINEHVM_TEE=1 bash "$0" "$@" 2>&1 | tee -a "$tee_log"
    exit "${PIPESTATUS[0]}"
fi

# ------------------------------------------------------- 0. provenance gate ----
head_sha=$(git -C "$root" rev-parse HEAD)
# jeb.2 (gate metrics byte-diff): the gate RE-RUNS this script at the artifact
# commit, so a metric naming HEAD would change under re-execution.  Name the
# last commit that touched anything outside this experiment instead: stable
# across the artifact commit, still a real tip.
code_sha=$(git -C "$root" rev-list -1 HEAD -- \
    ':(exclude)experiments/gpu-sim-9hvm/output.log' \
    ':(exclude)experiments/gpu-sim-9hvm/metrics.json')
dirty=$(git -C "$root" status --porcelain --untracked-files=no \
        | grep -v -E '^(..) experiments/gpu-sim-9hvm/(output\.log|metrics\.json)$' || true)
if [[ -n "$dirty" ]]; then
    echo "9HVM REFUSED: the tree is dirty; any artifact now would name HEAD=$head_sha" >&2
    echo "$dirty" | sed 's/^/    /' >&2
    exit 1
fi
echo "=== gpu-sim-9hvm: fake-runtime copy bounds ==="
echo "branch: $(git -C "$root" rev-parse --abbrev-ref HEAD) @ $head_sha"
echo "tree: CLEAN at start"

# ---------------------------------------------------------------- 1. build ----
echo ""
echo "--- 1. build the runtime under test"
( cd "$root" && CUDA_VISIBLE_DEVICES= make -s libfakegpu.so ) || fail "make libfakegpu.so"
[[ -f "$root/libfakegpu.so" ]] || fail "libfakegpu.so missing after make"
echo "libfakegpu.so sha256=$(sha256sum "$root/libfakegpu.so" | cut -d' ' -f1)"

# ---------------------------------------------------------------- 2. probe ----
echo ""
echo "--- 2. two-heap probe (each case in its own child)"
TMPDIR=$(python3 "$root/scripts/gate_tmpdir.py") \
    timeout 300 python3 "$EXP/two_heap_probe.py" > "$B/probe.log" 2>&1 || true
grep -a '^FG-9HVM\|^stderr | FG-RT-COPY-REFUSED' "$B/probe.log" || true

verdict() { sed -n "s/^FG-9HVM $1 VERDICT: //p" "$B/probe.log" | head -1; }
a_v=$(verdict A); b_v=$(verdict B); c_v=$(verdict C); d_v=$(verdict D); e_v=$(verdict E)
b_rc=$(sed -n 's/^FG-9HVM B .*cudaMemcpy_rc=\([0-9-]*\).*/\1/p' "$B/probe.log" | head -1)
b_landed=$(sed -n 's/^FG-9HVM B .*bytes_landed=\([0-9]*\).*/\1/p' "$B/probe.log" | head -1)
b_named=$(grep -ac 'FG-RT-COPY-REFUSED: cudaMemcpy dst=0x' "$B/probe.log" || true)
b_kind=$(sed -n 's/^FG-9HVM B dst_kind=\([a-z-]*\).*/\1/p' "$B/probe.log" | head -1)
c_rc=$(sed -n 's/^FG-9HVM C .*cudaMemcpyHtoD_rc=\([0-9-]*\).*/\1/p' "$B/probe.log" | head -1)
d_rc=$(sed -n 's/^FG-9HVM D .*cudaMemcpyAsync_rc=\([0-9-]*\).*/\1/p' "$B/probe.log" | head -1)
echo "verdicts: A=$a_v B=$b_v C=$c_v D=$d_v E=$e_v"
echo "verdicts: A=$a_v B=$b_v C=$c_v D=$d_v E=$e_v (case B destination: ${b_kind:-missing})"

[[ "$a_v" == "COPIED-CORRECTLY" ]] || fail "control A is not COPIED-CORRECTLY (got '$a_v')"
[[ "$b_v" == "REFUSED" ]] || fail "case B is not REFUSED (got '$b_v'); the foreign destination still faults or is accepted"
[[ "$b_kind" == "real-device" || "$b_kind" == "host-fallback" ]] \
    || fail "case B did not say which destination it used (dst_kind='$b_kind')"
if [[ "$b_kind" == "host-fallback" ]]; then
    echo "NOTE: this host has no visible GPU, so case B used a foreign HOST pointer."
    echo "      The refusal is about pool membership; the GPU-host run uses cuMemAlloc."
fi
[[ "$b_rc" == "1" ]] || fail "case B returned rc=$b_rc, want 1 (cudaErrorInvalidValue)"
[[ "$b_landed" == "0" ]] || fail "case B landed bytes into the foreign destination (bytes_landed=$b_landed)"
[[ "$b_named" -ge 1 ]] || fail "case B's refusal did not name the pointer (no FG-RT-COPY-REFUSED line)"
[[ "$c_v" == "REFUSED" ]] || fail "range overrun C is not REFUSED (got '$c_v')"
[[ "$d_v" == "REFUSED" ]] || fail "async case D is not REFUSED (got '$d_v')"
[[ "$e_v" == "COPIED-CORRECTLY" ]] || fail "fake->fake control E was over-refused (got '$e_v')"
echo "ASSERT ok: the runtime refuses every foreign/overrun destination and still serves its own pool"

# ---------------------------------------------------------- 3. suite witness ----
echo ""
echo "--- 3. CPU-only suite arm (foreign HOST destination)"
TMPDIR=$(python3 "$root/scripts/gate_tmpdir.py") CUDA_VISIBLE_DEVICES= \
    python3 -m pytest -q "$root/tests/test_9hvm_copy_bounds.py" > "$B/pytest.log" 2>&1 \
    || fail "tests/test_9hvm_copy_bounds.py failed (see $B/pytest.log)"
tail -2 "$B/pytest.log" | sed 's/^/pytest | /'
grep -q '4 passed' "$B/pytest.log" || fail "expected 4 passed in the suite arm"
echo "ASSERT ok: the host-destination and range-overrun arms pass in the suite"

# ---------------------------------------------------------------- 4. metrics ----
cat > "$EXP/metrics.json" <<JSON
{
  "stage": "copy bounds: foreign destination refused",
  "gate": "none -- the pre-submit gate is requested for this record; no gate run is claimed by it",
  "git_head": "$code_sha",
  "git_tree_clean_at_start": true,
  "libfakegpu_sha256": "$(sha256sum "$root/libfakegpu.so" | cut -d' ' -f1)",
  "case_a_fake_pool": "$a_v",
  "case_b_verdict": "$b_v",
  "case_b_rc": $b_rc,
  "case_b_bytes_landed": $b_landed,
  "case_b_refusal_names_pointer": $b_named,
  "case_c_range_overrun": "$c_v",
  "case_c_rc": $c_rc,
  "case_d_async_foreign": "$d_v",
  "case_d_rc": $d_rc,
  "case_e_fake_d2d": "$e_v",
  "suite_arm": "4 passed (tests/test_9hvm_copy_bounds.py)"
}
JSON
echo ""
echo "metrics written to ${LAB_TREE:-<tree>}/experiments/gpu-sim-9hvm/metrics.json"
echo "9HVM RESULT: PASS (B/C/D refused with cudaErrorInvalidValue; A/E still correct)"
