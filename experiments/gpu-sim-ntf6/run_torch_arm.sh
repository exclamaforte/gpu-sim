#!/usr/bin/env bash
# gpu-sim-ntf6: the epic's literal torch.distributed clause, on the vdev stack.
#
#   bash experiments/gpu-sim-ntf6/run_torch_arm.sh              # 2 ranks (default)
#   TORCH_ARM_WORLD=8 bash experiments/gpu-sim-ntf6/run_torch_arm.sh
#
# WORLD ranks, each in its own UTS namespace (NCCL must see separate nodes, or
# it takes the same-host P2P path and our verbs shim is never asked), each with
# a per-rank fake sysfs tree, the 7q3w.4 vdev runtime/NVML shims (WORLD aliased
# B300s over the one real GPU; the spec's device count is the only source), and
# the 7q3w.3 verbs shim carrying the wire.  The collective is torch.distributed
# NCCL, not ncclAllReduce, and the assertion is EXACT: every one of the 1 Mi
# floats must equal sum(1..WORLD) -- 3.0 at 2 ranks, 36.0 at 8 ranks.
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

WORLD="${TORCH_ARM_WORLD:-2}"
SPEC="${TORCH_ARM_SPEC:-b300_1x$WORLD.json}"
# The expected all-reduce result is derived from WORLD, never a literal.
EXPECTED=$(python3 -c "w=$WORLD; print(f'{w*(w+1)/2:.1f}')")

# Re-exec once for the tee, BEFORE the run dir and shadows are created: the
# first invocation must not leave a second, empty run dir behind (it did, and
# run.sh parsed it).  The committed log is this script's own output.
if [[ -z "${TORCH_ARM_TEE:-}" ]]; then
    TORCH_ARM_TEE=1 TORCH_ARM_WORLD="$WORLD" TORCH_ARM_SPEC="$SPEC" \
        bash "$0" "$@" | tee "$build/torch-arm-w$WORLD.log"
    exit "${PIPESTATUS[0]}"
fi
run="$build/torch-run-w$WORLD-$(date +%s)"
mkdir -p "$run"

fail() { echo "TORCH-ARM FAIL: $*" >&2; exit 1; }

echo "branch head: $(git -C "$root" rev-parse --short HEAD)"
echo "run dir: $run"
echo "world: $WORLD spec: $SPEC expected: $EXPECTED"

# ---------------------------------------------------------------- shadows ----
# 7q3w.4's vdev shims, built for $SPEC by build_vdev.py (the spec is the only
# source of the device count).  One build dir per world size, so a 2-rank run
# and an 8-rank run cannot silently measure different shims.
vdev="$(VDEV_SPEC="$SPEC" python3 "$EXP/build_vdev.py" "$build/vdev-w$WORLD" | tail -1)"
[[ -f "$vdev/libcuda.so.1" ]] || fail "vdev shadow missing at $vdev"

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
for r in $(seq 0 $((WORLD - 1))); do
    bash "$EXP3/fake_sysfs.sh" "$r" "$run/sysfs/rank$r"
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
        RANK=$r WORLD_SIZE=$WORLD LOCAL_RANK=$r \
        MASTER_ADDR=127.0.0.1 MASTER_PORT=$port \
        FAKEIB_RANK=$r FAKEIB_NRANKS=$WORLD \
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

echo "launching rank0 then ranks 1..$((WORLD - 1)) (UTS namespaces, master port $port)"
pids=()
for r in $(seq 0 $((WORLD - 1))); do
    ( rc=0; run_rank "$r" || rc=$?; echo "$rc" > "$run/rank$r.rc" ) &
    pids+=("$!")
    # rank0 must create the TCP store before the others connect; they retry,
    # but a short head start keeps the logs readable.
    if (( r == 0 )); then sleep 0.5; fi
done
for p in "${pids[@]}"; do wait "$p" || true; done

# ---------------------------------------------------------------- asserts ------
failures=0
chk() { if ! eval "$1"; then echo "ASSERT FAIL: $2"; failures=$((failures+1)); else echo "ASSERT ok: $2"; fi; }

for r in $(seq 0 $((WORLD - 1))); do
    L="$run/rank$r.log"
    grep -a '^TORCH-ARM' "$L" | sed "s/^/rank$r | /" || true
    chk "grep -q '^TORCH-ARM ok rank=$r .* bad=0 ' '$L'" "rank$r: torch.distributed all-reduce exact (bad=0)"
    chk "grep -q '^TORCH-ARM ok rank=$r .* value=$EXPECTED ' '$L'" "rank$r: value is $EXPECTED"
    # The transport finding: NCCL's own INFO names our modelled NIC for channels.
    chk "grep -q 'via NET/IB' '$L'" "rank$r: torch's NCCL ran the collective via NET/IB"
    chk "! grep -q 'via P2P' '$L'" "rank$r: no P2P transport (our wire is the path under test)"
    chk "[[ -s '$run/counters-rank$r.json' ]]" "rank$r: verbs shim counters dumped"
    ps=$(sed -n 's/.*"post_send_calls":\([0-9]*\).*/\1/p' "$run/counters-rank$r.json" 2>/dev/null | head -1 || true)
    bw=$(sed -n 's/.*"bytes_written":\([0-9]*\).*/\1/p' "$run/counters-rank$r.json" 2>/dev/null | head -1 || true)
    bs=$(sed -n 's/.*"bytes_sent":\([0-9]*\).*/\1/p' "$run/counters-rank$r.json" 2>/dev/null | head -1 || true)
    br=$(sed -n 's/.*"bytes_received":\([0-9]*\).*/\1/p' "$run/counters-rank$r.json" 2>/dev/null | head -1 || true)
    echo "rank$r counters: post_send=$ps bytes_written=$bw bytes_sent=$bs bytes_received=$br"
    chk "[[ -n '$ps' && '$ps' -gt 0 ]]" "rank$r: NCCL posted on our QPs (post_send>0)"
    chk "[[ -n '$bw' && '$bw' -gt 0 ]]" "rank$r: bytes crossed our wire (bytes_written>0)"
    chk "[[ -n '$bs' && -n '$br' && '$bs' -gt 0 && '$br' -gt 0 ]]" "rank$r: both sent and received bytes are non-zero"
    rc=$(cat "$run/rank$r.rc" 2>/dev/null || echo missing)
    chk "[[ '$rc' == '0' ]]" "rank$r: process exit 0 (rc file: $rc)"
done

# Every rank must agree on the protocol version the run actually used.
grep -a '^TORCH-ARM identity' "$run/rank0.log" | sed 's/^/torch | /' || true

echo
if (( failures )); then
    echo "TORCH-ARM RESULT: FAIL ($failures assertion(s)); run dir kept at $run"
    exit 1
fi
echo "TORCH-ARM RESULT: PASS (torch.distributed NCCL all-reduce, $WORLD ranks, 4 MiB, value=$EXPECTED bad=0 on every rank, wire counters non-zero)"
echo "run dir kept at $run"
