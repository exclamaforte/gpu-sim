#!/usr/bin/env bash
# run_nccl_gdr_arm.sh -- gpu-sim-smhb: the NCCL-level GDR/dmabuf arm.
#
# CPU-BOUND WORK: the two ranks get their devices from the repo's fake CUDA
# layer (FAKEGPU_NUM_DEVICES=2), the driver is the repo's fake driver, and the
# bytes cross processes through the shim's rings.  There is no real GPU work in
# this arm, so it runs DIRECTLY, not through gpqueue (same rule gpu_arm.sh
# learned for 7q3w.3: the queue killed a host-side arm for 0.2% GPU use).
#
#   bash experiments/gpu-sim-smhb/nccl/run_nccl_gdr_arm.sh            # the arm
#   MODE=control bash experiments/gpu-sim-smhb/nccl/run_nccl_gdr_arm.sh  # negative control
#
# MODE=control disables the driver forwarding (FAKEGPU_DRIVER_DSO points at a
# path that does not exist): NCCL's driver-entry asks must FAIL, the run must
# not reach registration or the transfer, and the shim counters must stay 0.
#
# Everything below NCCL is the repo's: libcudart.so.13 -> libfakegpu.so (this
# worktree's build, which now exports cudaGetDriverEntryPoint*), libcuda.so.1 ->
# libfakecuda.so (the fake driver: cuDriverGetVersion/cuInit and the driver
# entry points), libibverbs.so.1 -> the 7q3w.3 shim (UNMODIFIED; that record is
# closed and not re-measured), /sys/class/infiniband -> the sysfs spoof.
set -euo pipefail

MODE=${MODE:-normal}
ROOT=${GPU_SIM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
# injp: the artifact dir is THIS script's dir, so a COPY of the artifact (the
# staleness stage runs measuring modes in one) reads and writes the copy; the
# tree stays GPU_SIM_ROOT so the shim/libs still resolve.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHIMEXP="$ROOT/experiments/gpu-sim-7q3w.3"
BUILD="$ROOT/.lab/tmp/build-smhb-nccl"
MAIN=$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")
LIBS="$MAIN/experiments/gpu-sim-7q3w.1/libs/cu13"
CUDA=${CUDA_SYSROOT:-/home/gabe/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux}
NCCLINC=$(ls -d "$HOME"/.local/lib/python3.*/site-packages/nvidia/nccl/include 2>/dev/null | tail -1)
CC=${CC:-gcc}

fail() { echo "GDR ARM FAIL: $*"; exit 1; }
note() { echo "--- $*"; }

[[ -n "${NCCLINC:-}" && -f "$NCCLINC/nccl.h" ]] || fail "nccl.h not found (pip nvidia-nccl-cu13)"
[[ -s "$LIBS/libnccl.so.2" ]] || fail "libnccl.so.2 missing at $LIBS"
[[ -d "$CUDA/include" ]] || fail "CUDA sysroot missing at $CUDA"
[[ -s "$ROOT/libfakegpu.so" ]] || fail "libfakegpu.so missing in $ROOT (make all in the worktree)"
[[ -s "$ROOT/libfakecuda.so" ]] || fail "libfakecuda.so missing in $ROOT (make all in the worktree)"
command -v unshare >/dev/null || fail "unshare not installed"

mkdir -p "$BUILD"
RUN="$BUILD/run-$(date +%s)-$MODE"
mkdir -p "$RUN"
note "mode $MODE run dir $RUN"

# ---------------------------------------------------------------- build ----
$CC -O2 -Wall -Wextra -I"$SHIMEXP/vendor" -Wl,--version-script="$SHIMEXP/ibverbs.map" \
    -o "$RUN/libibverbs.so.1" "$SHIMEXP/ibverbs_shim.c" -shared -fPIC -ldl -lpthread \
    || fail "shim build"
ln -sfn libibverbs.so.1 "$RUN/libibverbs.so"
$CC -O1 -Wall -Wextra -fPIC -shared -o "$RUN/sysfs_spoof.so" "$SHIMEXP/sysfs_spoof.c" -ldl \
    || fail "spoof build"
$CC -O1 -Wall -Wextra -o "$RUN/nccl_gdr_arm" "$EXP/nccl_gdr_arm.c" \
    -I"$NCCLINC" -I"$CUDA/include" -L"$LIBS" -L"$CUDA/lib" \
    -lnccl -lcudart -ldl -Wl,-rpath,"$LIBS":"$CUDA/lib" || fail "arm build"

# ------------------------------------------------------------- topology ----
for r in 0 1; do bash "$SHIMEXP/fake_sysfs.sh" "$r" "$RUN/sysfs/rank$r"; done
b0=$(realpath -e "$RUN/sysfs/rank0/infiniband/mlx5_0/device")
b1=$(realpath -e "$RUN/sysfs/rank1/infiniband/mlx5_0/device")
[[ "$b0" != "$b1" ]] || fail "both ranks report NIC bridge $b0; NCCL would merge them into one node"
note "NIC bridges: rank0 $b0 / rank1 $b1"

# ------------------------------------------------------ the CUDA driver ----
# BOTH layers are ours: the runtime (libcudart.so.13) and the driver
# (libcuda.so.1).  The runtime's new cudaGetDriverEntryPoint* forwards to the
# driver by name; the driver is where cuDriverGetVersion/cuInit live.
FAKECUDA="$RUN/fakecuda"
mkdir -p "$FAKECUDA"
for so in libcudart.so libcudart.so.13; do
    ln -sfn "$ROOT/libfakegpu.so" "$FAKECUDA/$so"
done
ln -sfn "$ROOT/libfakecuda.so" "$FAKECUDA/libcuda.so.1"
ln -sfn "$ROOT/libfakecuda.so" "$FAKECUDA/libcuda.so"

DRIVER_DSO="$ROOT/libfakecuda.so"

# The fake driver is a HYBRID: it owns the pool (memory + the dmabuf export)
# and delegates the device/context identity surface to the REAL driver, whose
# export tables cudart validates against (measured: model-owned CUdevice
# handles made cudart's init fail 3/103).  The real driver lives in a private
# namespace (dlmopen) so its internal calls do not bind back to the fake.
# These were the two measured recursion sources on this box, both closed:
#   - "libcuda.so.1" opened BY NAME resolved through LD_LIBRARY_PATH to the
#     fake itself (fakecuda.c now opens an absolute path);
#   - RTLD_GLOBAL scope let the real driver's table calls bind to the fake
#     (fakecuda.c now uses LM_ID_NEWLM).
export GPUSIM_REAL_EXPORT_TABLE=${GPUSIM_REAL_EXPORT_TABLE-1}
export GPUSIM_REAL_CUDA_PATH=${GPUSIM_REAL_CUDA_PATH:-/usr/lib/libcuda.so.1}

if [[ "$MODE" == control ]]; then
    # NEGATIVE CONTROL: identical run, the driver's pool export REFUSES.
    # NCCL's dmabuf registration must not happen and the arm must not reach
    # its transfer -- otherwise the counters do not measure what they claim.
    export GPUSIM_EXPORT_REFUSE=1
fi

export LD_LIBRARY_PATH="$FAKECUDA:$RUN:$LIBS:$CUDA/lib"
export LD_PRELOAD="$RUN/sysfs_spoof.so"
export FAKEGPU_NUM_DEVICES=2
export FAKEGPU_TOPO=
export FAKEGPU_DRIVER_DSO="$DRIVER_DSO"
export FAKEGPU_DRIVER_REQ_LOG="$RUN/driver-requests.log"
export FAKEIB_RING_DIR="$RUN/rings"
export FAKEIB_RING_MB=64
export FAKEIB_NRANKS=2
export FAKEIB_BW_GBPS=400
export FAKEIB_LATENCY_US=1.2
export FAKEIB_TRACE=
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,TRANSPORT
export NCCL_IB_HCA=mlx5_0
export NCCL_GIN_ENABLE=${NCCL_GIN_ENABLE-0}
export NCCL_RMA_DISABLE=${NCCL_RMA_DISABLE-1}
export NCCL_ARM_DIR="$RUN/hs"
mkdir -p "$NCCL_ARM_DIR" "$FAKEIB_RING_DIR"

# --------------------------------------------------------------- launch ----
rank_log() { echo "$RUN/rank$1.log"; }
run_rank() {
    local r=$1
    ARM_CUDA_DEV=0 \
    FAKEIB_RANK=$r \
    FAKEIB_SYSFS="$RUN/sysfs/rank$r" \
    FAKEIB_COUNTERS_FILE="$RUN/counters-rank$r.json" \
        unshare -u -r -- sh -c "hostname nccl-rank$r; exec '$RUN/nccl_gdr_arm' $r 2 ${ARM_BYTES:-1048576}" \
        >"$(rank_log "$r")" 2>&1
}

note "launching rank1 then rank0 (each in its own UTS namespace)"
( sleep 0.3; run_rank 1; echo "rank1 rc=$?" > "$RUN/rank1.rc" ) &
R1=$!
set +e
run_rank 0; echo "rank0 rc=$?" > "$RUN/rank0.rc"
set -e
wait $R1 || true

# ------------------------------------------------------------ assertions ----
failures=0
chk() { if eval "$1"; then echo "ASSERT ok: $2"; else echo "ASSERT FAIL: $2"; failures=$((failures+1)); fi; }

rc0=$(cat "$RUN/rank0.rc" 2>/dev/null || echo "rank0 rc=missing")
rc1=$(cat "$RUN/rank1.rc" 2>/dev/null || echo "rank1 rc=missing")
note "rank exits: $rc0 / $rc1"

if [[ "$MODE" == control ]]; then
    # ---- the negative control: the same arm with the forwarding absent ----
    chk "grep -q 'SMHB_DRIVER .*loaded=0' '$RUN/driver-requests.log'" \
        "control: the runtime could NOT load the fake driver (loaded=0 recorded)"
    chk "grep -q 'source=none supported=0' '$RUN/driver-requests.log'" \
        "control: at least one driver ask was refused (source=none supported=0)"
    chk "grep -q 'rank0 rc=[^0]' '$RUN/rank0.rc' || grep -q 'rank0 rc=missing' '$RUN/rank0.rc'" \
        "control: rank0 FAILED (the ask cannot be satisfied without the fake driver)"
    chk "! grep -q 'ARM ok p2p byte-identical' '$(rank_log 0)' '$(rank_log 1)'" \
        "control: the transfer was never reached (no byte-identical line)"
    for r in 0 1; do
        C="$RUN/counters-rank$r.json"
        chk "! [[ -s '$C' ]] || python3 -c 'import json,sys; d=json.load(open(\"$C\")); sys.exit(0 if d[\"dmabuf_registrations\"]==0 and d[\"dmabuf_attempts\"]==0 else 1)'" \
            "control: rank$r registered NOTHING (registrations=0, attempts=0)"
    done
else
    # ---- the arm: NCCL's ask, the real fd, the byte-identical transfer ----
    for r in 0 1; do
        L=$(rank_log "$r")
        chk "grep -q 'ARM ok buffer fake-runtime' '$L'" \
            "rank$r: the registered memory IS the fake runtime's pool"
        chk "grep -q 'ARM ok entrypoint ask symbol=cuMemGetHandleForAddressRange supported=1' '$L'" \
            "rank$r: the runtime's entry point answered NCCL's dmabuf ask"
        chk "grep -q 'ARM ok runtime export fd=' '$L'" \
            "rank$r: the runtime exported its OWN memory as a real fd"
        chk "grep -q 'ARM ok p2p byte-identical' '$L'" \
            "rank$r: the transfer through the registered MR is byte-identical"
        chk "grep -q 'ARM ok allreduce .* bad=0' '$L'" \
            "rank$r: the collective path still works (allreduce bad=0)"
        chk "grep -q 'ARM OK rank=$r' '$L'" \
            "rank$r: arm exit line"
        # NCCL's own IB transport, not a fallback: the same predicates 7q3w.3
        # used, because a dmabuf registration that never crossed our QPs would
        # still be "a registration".
        chk "grep -q 'NET/IB : Using \[0\]mlx5_0' '$L'" \
            "rank$r: NCCL_DEBUG names our mlx5_0 as an IB device"
        chk "! grep -q 'Assigned NET plugin Socket' '$L'" \
            "rank$r: Socket was never assigned"
    done
    chk "grep -q 'symbol=cuMemGetHandleForAddressRange ver=11070 source=self supported=1' '$RUN/driver-requests.log'" \
        "the request log DERIVES the forwarding: NCCL's dmabuf ask was answered by the runtime (source=self)"
    # the registration counter: > 0 on BOTH ranks, and the data-path counter
    # moved too (a registration that never posted a WR would be a hollow pass).
    for r in 0 1; do
        C="$RUN/counters-rank$r.json"
        chk "[[ -s '$C' ]]" "rank$r: shim counters dumped"
        chk "python3 -c 'import json,sys; d=json.load(open(\"$C\")); sys.exit(0 if d[\"dmabuf_registrations\"]>0 else 1)'" \
            "rank$r: dmabuf registration counter > 0 (asserted from the shim's own counter)"
        chk "python3 -c 'import json,sys; d=json.load(open(\"$C\")); sys.exit(0 if d[\"post_send_calls\"]>0 and d[\"bytes_written\"]>0 else 1)'" \
            "rank$r: NCCL posted WRs and moved bytes on our QPs"
    done
fi

echo
if (( failures )); then
    echo "GDR ARM FAILED ($MODE): $failures assertion(s) -- run dir kept at $RUN"
    exit 1
fi
echo "GDR ARM OK ($MODE): run dir $RUN"
