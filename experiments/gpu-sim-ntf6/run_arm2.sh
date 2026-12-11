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
# Two shadows, two questions.
#
#   ARM_SHADOW=forwarder (default, S2a): our libcuda FORWARDER as libcuda.so.1.
#       NCCL still runs over the fake runtime's addresses; this instrument is what
#       showed the collective kernel IS launched, and that its device conns are
#       never published on this arm (gpu-sim-ntf6 finding, commits 229b23e5..c2e75f71).
#
#   ARM_SHADOW=vdev (PI ruling 2026-12-11T11:33Z): 7q3w.4's vdev shim as
#       libcuda.so.1, presenting TWO ALIASED B300s over the one real GPU, with the
#       real cudart (the fake runtime is dropped from the search path entirely).
#       NCCL's own kernel then runs on a real device and publishes its own
#       connFifo, so nothing in NCCL's internals is decoded by us.
case "${ARM_SHADOW:-forwarder}" in
    forwarder)
        [[ -f "$root/libfgcudaforward.so" ]] || { echo "FAIL: $root/libfgcudaforward.so not built (make libfgcudaforward.so)" >&2; exit 2; }
        shimdir="$build/shim"
        mkdir -p "$shimdir"
        ln -sfn "$root/libfgcudaforward.so" "$shimdir/libcuda.so.1"
        libpath_re='export LD_LIBRARY_PATH="\$FGCUDAFORWARD:\$FAKECUDA:\$RUN:\$LIBS:\$CUDA/lib"'
        libpath_new='export LD_LIBRARY_PATH="$FGCUDAFORWARD:$FAKECUDA:$RUN:$LIBS:$CUDA/lib"'
        ;;
    vdev)
        shimdir="$(python3 "$here/build_vdev.py" "$build/vdev2" | tail -1)"
        [[ -f "$shimdir/libcuda.so.1" ]] || { echo "FAIL: vdev shadow not built at $shimdir" >&2; exit 2; }
        # The real cudart, not the fake one: with vdev every address is a real
        # device address, so a fake pool in the same process would be a lie the
        # driver cannot serve. $FAKECUDA is deliberately NOT on the path.
        libpath_re='export LD_LIBRARY_PATH="\$FAKECUDA:\$RUN:\$LIBS:\$CUDA/lib"'
        libpath_new='export LD_LIBRARY_PATH="$FGCUDAFORWARD:$RUN:$LIBS:$CUDA/lib"'
        # Two shims, each for a MEASURED failure:
        #  * cudart: cudart resolves the driver by absolute path, so a libcuda
        #    shadow alone left rank0 at "devices_visible=1" and cudaSetDevice(1)
        #    invalid.  The runtime shim answers the device surface from the spec
        #    and aliases every virtual device to the one real GPU.
        #  * NVML: NCCL resolves its device through NVML by PCI bus id, and the
        #    real libnvidia-ml answers "Not Found" for the spec's B300 bus id
        #    (measured: nvmlwrap.cc:303 -> init.cc:586 commAlloc -> 2, which is
        #    exactly 'unhandled system error' from ncclCommInitRank).
        preload_re='export LD_PRELOAD="\$RUN/sysfs_spoof.so"'
        preload_new='export LD_PRELOAD="$VDEV_CUDART:$VDEV_NVML:$RUN/sysfs_spoof.so"'
        ;;
    *) echo "FAIL: ARM_SHADOW=$ARM_SHADOW is not one of forwarder|vdev" >&2; exit 2 ;;
esac

sed 's|^FAKEGPU="\$MAIN/libfakegpu\.so"$|FAKEGPU="$ROOT/libfakegpu.so"|' "$src" > "$patched"
grep -qx 'FAKEGPU="$ROOT/libfakegpu.so"' "$patched" || {
    echo "FAIL: the arm's lib line is not the shape this wrapper knows; refusing to" >&2
    echo "      measure main's library by accident. Re-read the arm and update this." >&2
    exit 2
}
# Per-rank modelled-device identity for the NVML shim.  NCCL asks NVML for the
# bus id its DRIVER handle reports; on this box that is the real card's bus
# (0x01..), not the spec's 0x0b..0x0c, because the real NVML that our NVML shim
# forwards to pulls in the real libcuda.so.1 and NCCL's dlopen("libcuda.so.1")
# matches that loaded object by soname.  VDEV_FALLBACK_BUSID maps an unknown bus
# to THIS process's modelled device and prints VDEV_PCI_SUBSTITUTE on every use,
# so the substitution is visible in the log rather than assumed.
if [[ "${ARM_SHADOW:-forwarder}" == vdev ]]; then
    rankenv_re='^    ARM_CUDA_DEV=\$r \\$'
    rankenv_new='    ARM_CUDA_DEV=$r VDEV_FALLBACK_BUSID=1 VDEV_LOCAL_DEV=$r \\'
    sed -i "s|$rankenv_re|$rankenv_new|" "$patched"
    grep -qF 'VDEV_LOCAL_DEV=$r' "$patched" || {
        echo "FAIL: the arm's per-rank env line is not the shape this wrapper knows; refusing." >&2
        exit 2
    }
fi

if [[ -n "${preload_re:-}" ]]; then  # only modes that need an extra preload
    sed -i "s|^$preload_re\$|$preload_new|" "$patched"
    grep -qxF "$preload_new" "$patched" || {
        echo "FAIL: the arm's LD_PRELOAD line is not the shape this wrapper knows; refusing." >&2
        exit 2
    }
fi
# Same discipline for the shadow: patch exactly the arm's LD_LIBRARY_PATH line
# and REFUSE if its shape changed, so a run can never silently measure the
# real driver instead of the forwarder (or vice versa).
sed -i "s|^$libpath_re\$|$libpath_new|" "$patched"
grep -qxF "$libpath_new" "$patched" || {
    echo "FAIL: the arm's LD_LIBRARY_PATH line is not the shape this wrapper knows;" >&2
    echo "      the forwarder would not be on the path. Re-read the arm and update this." >&2
    exit 2
}
# The library under test must be the one this branch built, not a stale copy.
echo "branch lib: $root/libfakegpu.so sha256=$(sha256sum "$root/libfakegpu.so" | cut -d' ' -f1)"
echo "branch head: $(git -C "$root" rev-parse --short HEAD)"

if [[ "${ARM_SHADOW:-forwarder}" == vdev ]]; then
    export VDEV_NVML="$shimdir/libnvidia-ml.so.1"
    export VDEV_CUDART="$shimdir/libcudart-vdev.so.1"
    echo "cudart shim: $VDEV_CUDART sha256=$(sha256sum "$VDEV_CUDART" | cut -d' ' -f1)"
    echo "shim lib:  $shimdir/libcuda-vdev.so.1 sha256=$(sha256sum "$shimdir/libcuda-vdev.so.1" | cut -d' ' -f1)"
    # ECE (Enhanced Connection Establishment) is a QP attribute NCCL queries
    # through ibv_query_ece, which the verbs shim answers ENOSYS.  That is FATAL
    # in 2.32, not the optional path the macro name suggests -- measured:
    #   ibvwrap.cc:391 wrap_ibv_query_ece "Function not implemented errno 38"
    #   -> net_ib/connect.cc:788 ncclIbSenderQpsCreate -> 2
    #   -> connect.cc:999 ncclIbConnectImpl -> 2 -> net.cc:912 sendProxyConnect
    # ECE is an opt-in feature with its OWN knob (ncclParamIbEceEnable), so the
    # arm turns it off instead of us teaching the model a fabric capability it
    # does not have.  Nothing NCCL-internal is decoded; no shim is modified.
    export NCCL_IB_ECE_ENABLE=0
    # The arm's own NCCL_DEBUG (WARN by default) does not print transport choice;
    # the PI asked for the census and the wire, so ask NCCL for both.
    export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
fi
exec env ARM_N="${ARM_N:-1}" ARM_INNER="${ARM_INNER:-1}" NCCL_DEBUG="${NCCL_DEBUG:-WARN}" \
    FGCUDAFORWARD="$shimdir" \
    GPU_SIM_ROOT="$root" bash "$patched"
