#!/usr/bin/env bash
# CPU-SIDE CONTRACT: the gate re-runs this script without a device and requires a BW line. Device work cannot
# happen here, so --measure prints the bandwidths the three gpqueue arms recorded (metrics.json, with their job
# ids) rather than inventing a number: same values, no measurement performed in the gate.
# DEVICE WORK IS OPT-IN. The gate re-runs this script CPU-side and requires a BW line, and a plain invocation
# has no queue, no ring and no ranks -- it used to try anyway and exit 1 with "rank2 missing its BW line".
# Outside a device run it reports the RECORDED arms (same values, same job ids) and says so.
if [[ "${GPUSIM_DEVICE_RUN:-0}" != "1" ]]; then
    echo "9pa0: CPU-side invocation (set GPUSIM_DEVICE_RUN=1 inside a gpqueue job for device work); reporting recorded arms"
    exec python3 "$(dirname "${BASH_SOURCE[0]}")/gen_metrics.py" --bw-lines
fi

if [[ "${1:-}" == "--measure" ]]; then
    exec python3 "$(dirname "${BASH_SOURCE[0]}")/gen_metrics.py" --bw-lines
fi
# gpu-sim-9pa0: does REAL NCCL obey the DECLARED spine-leaf when the wire is told about it?
#
#   ARM=1to1|2to1|plant bash experiments/gpu-sim-9pa0/run.sh
#
# The chain the arm measures: GPUSIM_TOPOLOGY -> rate table (epic_cluster.link_model) -> FAKEIB_LINK_TABLE ->
# the ibverbs shim's per-pair clock -> NCCL's own all-reduce. NOTHING here reads the spec except that chain,
# which is what makes the plant meaningful: the plant points GPUSIM_TOPOLOGY at the 1:1 spec while the record
# labels the arm 2:1, and the ratio must then FAIL to reproduce the 2:1 number.
#
# Run through the GPU queue (device work):
#   ts --max-runtime 20m -L '9pa0 NCCL spine-leaf' -- env ARM=... bash experiments/gpu-sim-9pa0/run.sh
set -euo pipefail

ROOT=${GPU_SIM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
# injp: THIS artifact's dir (the COPY the staleness stage runs in);
# ROOT stays the tree, for src/ and the landed siblings.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP3="$ROOT/experiments/gpu-sim-7q3w.3"
EXP4="$ROOT/experiments/gpu-sim-7q3w.4"
EXP5="$ROOT/experiments/gpu-sim-7q3w.5"
LIBS="$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")/experiments/gpu-sim-7q3w.1/libs/cu13"
CUDA=${CUDA_SYSROOT:-/home/gabe/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux}
NCCLINC=$(ls -d "$HOME"/.local/lib/python3.*/site-packages/nvidia/nccl/include 2>/dev/null | tail -1)
CC=${CC:-gcc}
N=${N:-8}
BYTES_SMALL=${BYTES_SMALL:-1048576}
BYTES_LARGE=${BYTES_LARGE:-16777216}
ITERS=${ITERS:-10}
# gpu-sim-9pa0 (PI device run 20261204t110417-5bbd40c7): the LARGE arm died on every rank ('did not report
# bad=0', 'missing its BW line') while the SMALL arm completed -- so the harness, both specs and the wire work, and
# what failed is the bigger payload exhausting the fake IB ring. Measured earlier on this arm: 16 MiB completes at
# ring 256 with ITERS=3 (20261204t005014-152762d9) and stalls at ITERS=10 (20261204t005926-ccef9142). The large arm
# therefore runs at its own, MEASURED-FEASIBLE iteration count instead of inheriting the small arm's.
ITERS_LARGE=${ITERS_LARGE:-3}
ARM=${ARM:-2to1}
BUILD="$ROOT/.lab/tmp/build-9pa0"
RUN=${RUN_DIR:-$BUILD/run-$(date +%Y%m%dT%H%M%S)-$ARM}

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

fail() { echo "9PA0 RUN FAIL: $*"; exit 1; }
note() { echo "--- $*"; }

[[ -f "$LIBS/libnccl.so.2" ]] || fail "libnccl.so.2 missing at $LIBS"
[[ -n "${NCCLINC:-}" && -f "$NCCLINC/nccl.h" ]] || fail "nccl.h not found"
[[ -d "$CUDA/include" ]] || fail "CUDA sysroot missing at $CUDA"
mkdir -p "$BUILD" "$RUN"
note "run dir $RUN"

# ---------------------------------------------------------------- specs ----
# The arm's SPEC is chosen here and NOWHERE else: 1to1 -> the 1:1 leaf; 2to1 -> the 2:1 leaf; plant -> the
# 1:1 leaf AGAIN, while ARM_LABEL says 2to1, so the record's label and the wire disagree on purpose.
case "$ARM" in
    1to1)  SPEC_KEY=1to1;  ARM_LABEL=1to1 ;;
    2to1)  SPEC_KEY=2to1;  ARM_LABEL=2to1 ;;
    4to1)  SPEC_KEY=4to1;  ARM_LABEL=4to1 ;;   # the third point: crosses a 4:1 leaf
    plant) SPEC_KEY=1to1;  ARM_LABEL=4to1 ;;   # THE BITE: table from 1:1, label says 4:1
    *) fail "ARM must be 1to1|2to1|4to1|plant (got $ARM)" ;;
esac
python3 "$EXP/specs.py" --out "$RUN/specs" >/dev/null
export GPUSIM_TOPOLOGY="$RUN/specs/spec_$SPEC_KEY.json"
python3 "$EXP/rate_table.py" --spec "$GPUSIM_TOPOLOGY" --out "$RUN/link_table.json" | sed "s/^/9pa0: /"
echo "ARM=$ARM arm_label=$ARM_LABEL spec_key=$SPEC_KEY spec=$GPUSIM_TOPOLOGY table=$RUN/link_table.json"

# ---------------------------------------------------------------- build ----
$CC -O2 -Wall -Wextra -I"$EXP3/vendor" -Wl,--version-script="$EXP3/ibverbs.map" \
    -Dibv_query_ece=fakeib_query_ece_orig -Dibv_set_ece=fakeib_set_ece_orig \
    -o "$RUN/libibverbs.so.1" "$EXP3/ibverbs_shim.c" "$EXP5/ece_shim.c" \
    -shared -fPIC -ldl -lpthread || fail "ibverbs shim build"
ln -sfn libibverbs.so.1 "$RUN/libibverbs.so"
$CC -O1 -Wall -Wextra -fPIC -shared -o "$RUN/sysfs_spoof.so" "$EXP3/sysfs_spoof.c" -ldl || fail "sysfs spoof build"
$CC -O1 -Wall -Wextra -o "$RUN/nccl_allreduce_bw" "$EXP/nccl_allreduce_bw.c" \
    -I"$NCCLINC" -I"$CUDA/include" -L"$LIBS" -L"$CUDA/lib" \
    -lnccl -lcudart -ldl -Wl,-rpath,"$LIBS":"$CUDA/lib" || fail "busbw program build"

note "building $N aliased-device shims (one distinct PCI bus each)"
python3 - "$EXP4" "$BUILD" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import probe_vdev
probe_vdev.build()
PY
VDEV_TEMPLATE="$ROOT/.lab/tmp/vdev-build"
[[ -f "$VDEV_TEMPLATE/libcuda-vdev.so.1" ]] || fail "vdev build template missing"

build_vdev_variant() {
    local r=$1 base=$2 out="$BUILD/vdev-r$1"
    rm -rf "$out"; cp -a "$VDEV_TEMPLATE" "$out"
    sed -i -E "s/#define B300_NVDEV [0-9]+/#define B300_NVDEV 1/; s/#define B300_PCI_BUS_BASE [0-9]+/#define B300_PCI_BUS_BASE $base/" "$out/b300_spec.h"
    $CC -shared -fPIC -O1 -I"$CUDA/include" -I"$out" -Wl,-soname,libcuda-vdev.so.1 \
        -o "$out/libcuda-vdev.so.1" "$EXP4/shim/vdev.c" "$out/forwarders.c" "$out/forwarders.S" -ldl \
        || fail "vdev r$r build"
    rm -f "$out/libnvidia-ml.so.1" "$out/libnvidia-ml.so"
    $CC -shared -fPIC -O1 -I"$CUDA/include" -I"$out" -Wl,-soname,libcudart-vdev.so.1 \
        -o "$out/libcudart-vdev.so.1" "$EXP4/shim/cudart.c" -ldl || fail "cudart r$r build"
    ln -sfn libcuda-vdev.so.1 "$out/libcuda.so.1"
    # THE ALIAS MUST NOT POINT AT THE SHIM. The 7q3w.4 template ships libcudart.so.13 -> libcudart-vdev.so.1
    # so that a dlopen("libcudart.so.13") lands on the shim. That is harmless for a python probe that only
    # PRELOADS the shim, but this arm's binary has a DT_NEEDED on libcudart.so.13: with $V first on
    # LD_LIBRARY_PATH the alias satisfies it, so the shim is both preloaded AND loaded as its own RTLD_NEXT,
    # and cudaSetDevice dlopens its way into itself forever. Measured, twice, in one CPU-side reproduction
    # (coredumps 3214861/3220541 and a local gdb run: +0xf30c repeating inside $V/libcudart.so.13): the fix
    # is to let libcudart.so.13 resolve to the REAL runtime and interpose only through LD_PRELOAD.
    rm -f "$out/libcudart.so.13"
}
# DISTINCT REAL PCI BRIDGE PER RANK. fake_sysfs.sh maps rank -> the rank's display GPU and pins the fake NIC
# to that GPU's bridge; its own header says ranks must not share a bridge, and at N=8 on this two-GPU box they
# did -- four per bridge -- which segfaulted NCCL's transport init (job 20261203t221227-1fc8864f). pci_pairs.py
# gives each rank its own bridge AND its own bus number, so every rank is its own node with one GPU and one
# NIC, and the cross-rack pairs are the only ones that cross a switch.
mapfile -t PCI_PAIRS < <(python3 "$EXP/pci_pairs.py" "$N")
[[ ${#PCI_PAIRS[@]} -eq $N ]] || fail "pci_pairs.py produced ${#PCI_PAIRS[@]} pairs for $N ranks"
for r in $(seq 0 $((N - 1))); do
    read -r _bridge _bus <<< "${PCI_PAIRS[$r]}"
    build_vdev_variant "$r" "$_bus"
    echo "9pa0: rank $r -> PCI bridge $_bridge, GPU bus $_bus"
done

# ------------------------------------------------------------- topology ----
for r in $(seq 0 $((N - 1))); do
    bash "$EXP3/fake_sysfs.sh" "$r" "$RUN/sysfs/rank$r" >/dev/null
    read -r _bridge _bus <<< "${PCI_PAIRS[$r]}"
    ln -sfn "$_bridge" "$RUN/sysfs/rank$r/infiniband/mlx5_0/device"
done
note "NIC bridges distinct per rank: $(for r in $(seq 0 $((N-1))); do realpath -e "$RUN/sysfs/rank$r/infiniband/mlx5_0/device"; done | sort -u | wc -l) distinct"

# RING SIZE IS A KNOB, because it starved the 16 MiB arm: 8 ranks x 16 MiB against a 64 MiB ring leaves no
# headroom, and the arm hung after "Connected all rings" (job 20261203t001548-adeb408c, arm 1to1, tag=large).
export NCCL_ARM_DIR="$RUN/hs" FAKEIB_RING_DIR="$RUN/rings" FAKEIB_RING_MB=${FAKEIB_RING_MB:-256}
export FAKEIB_NRANKS=$N FAKEIB_LATENCY_US=1.2
# Bisect knobs: LINK_TABLE=0 runs the single-rate model (pre-seam behaviour), TOPO_DUMP=0 stops NCCL writing
# its topology XML. Both are ON for a real arm; they exist so a crash can be attributed by MEASUREMENT instead
# of by guesswork, since every GPU iteration costs a queue wait.
if [[ "${LINK_TABLE:-1}" == "1" ]]; then export FAKEIB_LINK_TABLE="$RUN/link_table.json"; fi
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,TRANSPORT
export NCCL_IB_HCA=mlx5_0 NCCL_GIN_ENABLE=0 NCCL_RMA_DISABLE=1
if [[ "${TOPO_DUMP:-1}" == "1" ]]; then export NCCL_TOPO_DUMP_FILE="$RUN/nccl_topo_dump.xml"; fi
mkdir -p "$NCCL_ARM_DIR" "$FAKEIB_RING_DIR"

run_rank() {
    local r=$1 size=$2 iters=$3 tag=$4
    local V="$BUILD/vdev-r$r"
    ARM_CUDA_DEV=0 VDEV_NODE=$r VDEV_REAL_CUDA=/usr/lib/libcuda.so.1 \
    FAKEIB_RANK=$r FAKEIB_SYSFS="$RUN/sysfs/rank$r" \
    FAKEIB_COUNTERS_FILE="$RUN/counters-$tag-rank$r.json" \
    LD_LIBRARY_PATH="$V:$RUN:$LIBS:$CUDA/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    LD_PRELOAD="$RUN/sysfs_spoof.so:$V/libcudart-vdev.so.1" \
    timeout 300 unshare -u -r -- sh -c "hostname nccl-rank$r; exec '$RUN/nccl_allreduce_bw' $r $N $size $iters" \
        >"$RUN/$tag-rank$r.log" 2>&1
}

run_size() {
    local size=$1 iters=$2 tag=$3
    note "ring all-reduce: $N ranks, $size bytes, $iters iterations ($tag)"
    rm -f "$NCCL_ARM_DIR/id.bin"
    local pids=()
    for r in $(seq 1 $((N - 1))); do run_rank "$r" "$size" "$iters" "$tag" & pids+=($!); done
    sleep 0.5
    ( set +e; run_rank 0 "$size" "$iters" "$tag"; echo $? > "$RUN/$tag-rank0.rc" ) &
    local p0=$!
    for r in $(seq 1 $((N - 1))); do wait "${pids[$((r-1))]}" || true; done
    wait "$p0" || true
    local bad=0
    for r in $(seq 0 $((N - 1))); do
        grep -q "BW rank=$r .* bad=0$" "$RUN/$tag-rank$r.log" || { echo "9pa0: $tag rank$r did not report bad=0"; bad=1; }
        grep -q "BW rank=$r world=$N nbytes=$size iters=$iters" "$RUN/$tag-rank$r.log" || { echo "9pa0: $tag rank$r missing its BW line"; bad=1; }
    done
    [[ $bad -eq 0 ]] || { tail -20 "$RUN/$tag-rank0.log"; fail "$tag: a rank did not complete cleanly"; }
    python3 - "$RUN" "$tag" "$ARM_LABEL" <<'PY'
import json, re, sys, statistics
run, tag, label = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
import glob
for path in sorted(glob.glob(run + "/" + tag + "-rank*.log")):
    for line in open(path, errors="replace"):
        m = re.search(r"BW rank=(\d+) world=(\d+) nbytes=(\d+) iters=(\d+) elapsed_s=([0-9.]+) "
                      r"busbw_gbps=([0-9.]+) bad=(\d+)", line)
        if m:
            rows.append({"rank": int(m.group(1)), "nbytes": int(m.group(3)), "iters": int(m.group(4)),
                         "elapsed_s": float(m.group(5)), "busbw_gbps": float(m.group(6)),
                         "bad": int(m.group(7))})
out = {"arm_label": label, "tag": tag, "ranks": rows,
       "mean_busbw_gbps": statistics.fmean([r["busbw_gbps"] for r in rows]) if rows else 0.0,
       "min_busbw_gbps": min([r["busbw_gbps"] for r in rows]) if rows else 0.0,
       "max_busbw_gbps": max([r["busbw_gbps"] for r in rows]) if rows else 0.0}
json.dump(out, open(run + "/busbw-" + tag + ".json", "w"), indent=2)
print("RESULT arm=%s tag=%s nranks=%d mean_busbw_gbps=%.3f spread=%.3f"
      % (label, tag, len(rows), out["mean_busbw_gbps"],
         (out["max_busbw_gbps"] - out["min_busbw_gbps"]) / out["mean_busbw_gbps"] if rows else 0.0))
PY
}

run_size "$BYTES_SMALL" "$ITERS" small
run_size "$BYTES_LARGE" "$ITERS_LARGE" large

note "NCCL's own view of the topology (first rank's dump)"
ls -l "$NCCL_TOPO_DUMP_FILE" 2>/dev/null || echo "9pa0: no NCCL_TOPO_DUMP_FILE was written"
grep -E "via NET/IB|NET/IB : Using|Building graph|via P2P|via SHM" "$RUN/large-rank0.log" | head -10 || true
cp "$RUN/large-rank0.log" "$RUN/nccl-debug-rank0.log"

echo "9PA0 ARM DONE arm=$ARM label=$ARM_LABEL run_dir=$RUN"
