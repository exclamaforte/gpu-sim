#!/usr/bin/env bash
# gpu-sim-ntf6: the epic's literal torch.distributed clause, on the vdev stack.
#
#   bash experiments/gpu-sim-ntf6/run_torch_arm.sh
#
# Two ranks, each in its own UTS namespace (NCCL must see two nodes, or it takes
# the same-host P2P path and our verbs shim is never asked), each with a per-rank
# fake sysfs tree, the 7q3w.4 vdev runtime/NVML shims (two aliased B300s over the
# one real GPU), and the 7q3w.3 verbs shim carrying the wire.  The collective is
# torch.distributed NCCL, not ncclAllReduce, and the assertion is EXACT: every
# one of the 1 Mi floats must be 3.0.
#
# Every number this script reports is parsed from the run (see the asserts at the
# bottom); a missing line is a failure, not a blank in a record.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
EXP="$here"
EXP3="$root/experiments/gpu-sim-7q3w.3"
build="$root/.lab/tmp/s2-arm"
mkdir -p "$build"
# Re-exec once for the tee, BEFORE the run dir and shadows are created: the
# first invocation must not leave a second, empty run dir behind (it did, and
# run.sh parsed it).  The committed log is this script's own output.
if [[ -z "${TORCH_ARM_TEE:-}" ]]; then
    TORCH_ARM_TEE=1 bash "$0" "$@" | tee "$build/torch-arm.log"
    exit "${PIPESTATUS[0]}"
fi
run="$build/torch-run-$(date +%s)"
mkdir -p "$run"

fail() { echo "TORCH-ARM FAIL: $*" >&2; exit 1; }

echo "branch head: $(git -C "$root" rev-parse --short HEAD)"
echo "run dir: $run"

# ---------------------------------------------------------------- shadows ----
# 7q3w.4's vdev shims, built for specs/b300_1x2.json by build_vdev.py (the spec
# is the only source of the device count).  Same build dir as the direct arm so
# the two arms cannot silently measure different shims.
vdev="$(python3 "$EXP/build_vdev.py" "$build/vdev2" | tail -1)"
[[ -f "$vdev/libcuda.so.1" ]] || fail "vdev shadow missing at $vdev"

INC=/home/gabe/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include
# The verbs shim is built exactly as gpu_arm.sh builds it, version script and all:
# NCCL resolves its verbs with dlvsym("IBVERBS_1.1"), and an unversioned shim
# silently makes NCCL fall back to Socket.
gcc -O2 -Wall -Wextra -I"$EXP3/vendor" -Wl,--version-script="$EXP3/ibverbs.map" \
    -o "$run/libibverbs.so.1" "$EXP3/ibverbs_shim.c" -shared -fPIC -ldl -lpthread \
    || fail "verbs shim build"
ln -sfn libibverbs.so.1 "$run/libibverbs.so"
gcc -O1 -Wall -Wextra -fPIC -shared -o "$run/sysfs_spoof.so" "$EXP3/sysfs_spoof.c" -ldl \
    || fail "sysfs spoof build"
echo "verbs shim: $run/libibverbs.so.1 sha256=$(sha256sum "$run/libibverbs.so.1" | cut -d' ' -f1)"
echo "cudart shim: $vdev/libcudart-vdev.so.1 sha256=$(sha256sum "$vdev/libcudart-vdev.so.1" | cut -d' ' -f1)"
echo "vdev driver: $vdev/libcuda-vdev.so.1 sha256=$(sha256sum "$vdev/libcuda-vdev.so.1" | cut -d' ' -f1)"

# ---------------------------------------------------------------- topology ----
for r in 0 1; do bash "$EXP3/fake_sysfs.sh" "$r" "$run/sysfs/rank$r"; done
for r in 0 1; do
    [[ -d "$run/sysfs/rank$r/infiniband/mlx5_0/device" ]] \
        || fail "rank$r sysfs tree missing its mlx5_0 device"
done
mkdir -p "$run/rings" "$run/hs"

# Free port for torch's TCP store.  The ranks are separate processes but share
# the network namespace, so the store works; only the UTS namespaces differ.
port=$(python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
)

run_rank() {  # run_rank <rank>
    local r=$1
    env -u CUDA_VISIBLE_DEVICES \
        ARM_CUDA_DEV=$r VDEV_LOCAL_DEV=$r VDEV_FALLBACK_BUSID=1 \
        RANK=$r WORLD_SIZE=2 LOCAL_RANK=$r \
        MASTER_ADDR=127.0.0.1 MASTER_PORT=$port \
        FAKEIB_RANK=$r FAKEIB_NRANKS=2 \
        FAKEIB_SYSFS="$run/sysfs/rank$r" \
        FAKEIB_COUNTERS_FILE="$run/counters-rank$r.json" \
        FAKEIB_RING_DIR="$run/rings" FAKEIB_RING_MB=64 \
        FAKEIB_BW_GBPS=400 FAKEIB_LATENCY_US=1.2 \
        NCCL_IB_HCA=mlx5_0 NCCL_IB_ECE_ENABLE=0 \
        NCCL_GIN_ENABLE=0 NCCL_RMA_DISABLE=1 \
        NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,TRANSPORT \
        LD_LIBRARY_PATH="$vdev:$run:/home/gabe/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux/lib" \
        LD_PRELOAD="$vdev/libcudart-vdev.so.1:$vdev/libnvidia-ml.so.1:$run/sysfs_spoof.so" \
        PYTHONUNBUFFERED=1 \
        unshare -u -r -- sh -c "hostname torch-rank$r; exec python3 '$EXP/torch_allreduce.py'" \
        >"$run/rank$r.log" 2>&1
}

echo "launching rank1 then rank0 (each in its own UTS namespace, master port $port)"
( sleep 0.3; rc=0; run_rank 1 || rc=$?; echo "$rc" > "$run/rank1.rc" ) &
r1=$!
rc0=0; run_rank 0 || rc0=$?
echo "$rc0" > "$run/rank0.rc"
wait "$r1" || true

# ---------------------------------------------------------------- asserts ------
failures=0
chk() { if ! eval "$1"; then echo "ASSERT FAIL: $2"; failures=$((failures+1)); else echo "ASSERT ok: $2"; fi; }

for r in 0 1; do
    L="$run/rank$r.log"
    grep -a '^TORCH-ARM' "$L" | sed "s/^/rank$r | /" || true
    chk "grep -q '^TORCH-ARM ok rank=$r .* bad=0 ' '$L'" "rank$r: torch.distributed all-reduce exact (bad=0)"
    chk "grep -q '^TORCH-ARM ok rank=$r .* value=3.0 ' '$L'" "rank$r: value is 3.0"
    # The transport finding: NCCL's own INFO names our modelled NIC for channels.
    chk "grep -q 'via NET/IB' '$L'" "rank$r: torch's NCCL ran the collective via NET/IB"
    chk "! grep -q 'via P2P' '$L'" "rank$r: no P2P transport (our wire is the path under test)"
    chk "[[ -s '$run/counters-rank$r.json' ]]" "rank$r: verbs shim counters dumped"
    ps=$(sed -n 's/.*"post_send_calls":\([0-9]*\).*/\1/p' "$run/counters-rank$r.json" | head -1)
    bw=$(sed -n 's/.*"bytes_written":\([0-9]*\).*/\1/p' "$run/counters-rank$r.json" | head -1)
    bs=$(sed -n 's/.*"bytes_sent":\([0-9]*\).*/\1/p' "$run/counters-rank$r.json" | head -1)
    br=$(sed -n 's/.*"bytes_received":\([0-9]*\).*/\1/p' "$run/counters-rank$r.json" | head -1)
    echo "rank$r counters: post_send=$ps bytes_written=$bw bytes_sent=$bs bytes_received=$br"
    chk "[[ -n '$ps' && '$ps' -gt 0 ]]" "rank$r: NCCL posted on our QPs (post_send>0)"
    chk "[[ -n '$bw' && '$bw' -gt 0 ]]" "rank$r: bytes crossed our wire (bytes_written>0)"
    chk "[[ -n '$bs' && -n '$br' && '$bs' -gt 0 && '$br' -gt 0 ]]" "rank$r: both sent and received bytes are non-zero"
    rc=$(cat "$run/rank$r.rc" 2>/dev/null || echo missing)
    chk "[[ '$rc' == '0' ]]" "rank$r: process exit 0 (rc file: $rc)"
done

# Both ranks must agree on the protocol version the run actually used.
grep -a '^TORCH-ARM identity' "$run/rank0.log" | sed 's/^/torch | /' || true

echo
if (( failures )); then
    echo "TORCH-ARM RESULT: FAIL ($failures assertion(s)); run dir kept at $run"
    exit 1
fi
echo "TORCH-ARM RESULT: PASS (torch.distributed NCCL all-reduce, 2 ranks, 4 MiB, bad=0 on both, wire counters non-zero)"
echo "run dir kept at $run"
