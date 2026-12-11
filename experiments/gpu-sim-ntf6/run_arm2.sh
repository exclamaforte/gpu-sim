#!/usr/bin/env bash
# gpu-sim-ntf6 S2: run 7q3w.3's committed 2-rank arm against THIS BRANCH's lib.
#
# The committed arm hard-codes FAKEGPU="$MAIN/libfakegpu.so" ("a worktree has no
# build products"), which is right for reproducing the OLD failure and wrong for
# measuring a change to libfakegpu: it would run main's binary and report on it.
# Rather than fork 300 lines of arm (which then drifts), this patches exactly that
# one line in a scratch copy and REFUSES to run if the line is not found verbatim
# -- an arm whose shape changed must not be silently measured with main's library.
#
# Default mode on purpose: FAKEGPU_KERNELEXEC_STRICT is NOT set, so an unpinned
# ncclDevKernel_* is RECORDED as FG-KERNEL-SEEN and still timed. That is the
# enumeration: the list of names this run actually launches.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
src="$root/experiments/gpu-sim-7q3w.3/gpu_arm.sh"
build="$root/.lab/tmp/s2-arm"
patched="$build/gpu_arm_branchlib.sh"

[[ -f "$src" ]] || { echo "FAIL: committed arm missing at $src" >&2; exit 2; }
[[ -f "$root/libfakegpu.so" ]] || { echo "FAIL: $root/libfakegpu.so not built (make)" >&2; exit 2; }
mkdir -p "$build"
[[ -f "$root/libfgcudaforward.so" ]] || { echo "FAIL: $root/libfgcudaforward.so not built (make libfgcudaforward.so)" >&2; exit 2; }
# S2a: the libcuda FORWARDER goes in as a shadow -- a directory holding
# libcuda.so.1, earlier in LD_LIBRARY_PATH than everything else -- because NCCL
# dlopens the driver and dlsyms its own handle (LD_PRELOAD is invisible to it).
shimdir="$build/shim"
mkdir -p "$shimdir"
ln -sfn "$root/libfgcudaforward.so" "$shimdir/libcuda.so.1"

sed 's|^FAKEGPU="\$MAIN/libfakegpu\.so"$|FAKEGPU="$ROOT/libfakegpu.so"|' "$src" > "$patched"
grep -qx 'FAKEGPU="$ROOT/libfakegpu.so"' "$patched" || {
    echo "FAIL: the arm's lib line is not the shape this wrapper knows; refusing to" >&2
    echo "      measure main's library by accident. Re-read the arm and update this." >&2
    exit 2
}
# Same discipline for the shadow: patch exactly the arm's LD_LIBRARY_PATH line
# and REFUSE if its shape changed, so a run can never silently measure the
# real driver instead of the forwarder (or vice versa).
sed -i 's|^export LD_LIBRARY_PATH="\$FAKECUDA:\$RUN:\$LIBS:\$CUDA/lib"$|export LD_LIBRARY_PATH="$FGCUDAFORWARD:$FAKECUDA:$RUN:$LIBS:$CUDA/lib"|' "$patched"
grep -qx 'export LD_LIBRARY_PATH="$FGCUDAFORWARD:$FAKECUDA:$RUN:$LIBS:$CUDA/lib"' "$patched" || {
    echo "FAIL: the arm's LD_LIBRARY_PATH line is not the shape this wrapper knows;" >&2
    echo "      the forwarder would not be on the path. Re-read the arm and update this." >&2
    exit 2
}
# The library under test must be the one this branch built, not a stale copy.
echo "branch lib: $root/libfakegpu.so sha256=$(sha256sum "$root/libfakegpu.so" | cut -d' ' -f1)"
echo "branch head: $(git -C "$root" rev-parse --short HEAD)"

echo "shim lib:  $root/libfgcudaforward.so sha256=$(sha256sum "$root/libfgcudaforward.so" | cut -d' ' -f1)"
exec env ARM_N="${ARM_N:-1}" ARM_INNER="${ARM_INNER:-1}" NCCL_DEBUG="${NCCL_DEBUG:-WARN}" \
    FGCUDAFORWARD="$shimdir" \
    GPU_SIM_ROOT="$root" bash "$patched"
