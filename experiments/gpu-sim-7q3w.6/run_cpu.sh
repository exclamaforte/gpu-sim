#!/usr/bin/env bash
# gpu-sim-7q3w.6 -- the CPU-side reproduction of the dma-buf contract.
#
# CPU-BOUND WORK: this is the model layer (fake driver pool + memfd export +
# ibverbs-shim registration).  It touches no device, so it must NOT hold the
# GPU queue (the 7q3w.3 arm's header records the same rule and the queue
# killing an earlier attempt for 0.2% GPU use).
#
#   bash experiments/gpu-sim-7q3w.6/run_cpu.sh
#
# The pytest that the gate runs is tests/test_7q3w6_dmabuf_contract.py; this
# script is the same thing by hand, with the build steps visible.
set -euo pipefail

ROOT=${GPU_SIM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
# injp: this is a READ-ONLY dependency on a LANDED sibling (its headers/shim), not
# this artifact's own dir -- the name says so, because a copy of THIS artifact
# must never read/write its records through the real tree.
LIBS_EXP="$ROOT/experiments/gpu-sim-7q3w.3"
NEW="$ROOT/experiments/gpu-sim-7q3w.6"
OUT="$ROOT/.lab/tmp/7q3w6-cpu"
CUDA_INC=${CUDA_INC:-/home/gabe/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include}
CC=${CC:-gcc}

mkdir -p "$OUT"

echo "--- build the fake DRIVER (fakecuda + the pool it exports from)"
$CC -shared -fPIC -O1 -I "$ROOT/include" -I "$ROOT/shim" -I "$CUDA_INC" \
    -o "$OUT/libfakecuda.so" \
    "$ROOT/src/fakecuda.c" "$ROOT/src/fakegpu_config.c" "$ROOT/src/fakegpu_random.c" \
    "$ROOT/src/fakegpu_pool.c" "$ROOT/src/fakegpu_latency.c" "$ROOT/src/fakegpu_topology.c" \
    -ldl -lpthread -lm

echo "--- build the verbs shim (same flags as gpu_arm.sh, including the version script)"
$CC -shared -fPIC -O1 -I "$LIBS_EXP/vendor" \
    -Wl,--version-script="$LIBS_EXP/ibverbs.map" \
    -o "$OUT/libibverbs.so.1" "$LIBS_EXP/ibverbs_shim.c" -ldl -lpthread

echo "--- build the contract test"
$CC -O1 -I "$LIBS_EXP/vendor" -o "$OUT/dmabuf_contract" "$NEW/dmabuf_contract.c" -ldl

echo "--- run: export -> register -> alias -> transfer -> refusals"
LD_LIBRARY_PATH="$OUT" "$OUT/dmabuf_contract" "$OUT/libfakecuda.so" "$OUT/libibverbs.so.1" \
    2> >(grep -v '^fakecuda: ' >&2)
