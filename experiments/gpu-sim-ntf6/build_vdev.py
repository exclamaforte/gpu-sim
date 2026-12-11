#!/usr/bin/env python3
"""Build 7q3w.4's vdev shim with a 2-device B300 shape, for the NET/IB numerics arm.

PI ruling (2026-12-11T11:33Z, gpu-sim-ntf6): identity and topology are modelled,
arithmetic is real, and we decode NO NCCL internal structures.  So the arm is
pointed at a libcuda.so.1 that presents two aliased B300s over the one real GPU;
NCCL's own kernel then writes its connFifo on a real device, as on hardware.

The shape comes from specs/$VDEV_SPEC (default b300_1x2.json: 1 node, 2 devices),
NOT from a literal here: gen_spec.py refuses a spec it cannot resolve, and every shim includes the
generated header, so the device count cannot drift from the spec.

    python3 experiments/gpu-sim-ntf6/build_vdev.py <build-dir>

Prints the path of the directory holding libcuda.so.1 on success.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SHIM = os.path.join(ROOT, "experiments", "gpu-sim-7q3w.4", "shim")
SPEC = os.environ.get("VDEV_SPEC", "b300_1x2.json")


def main() -> int:
    build = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, ".lab", "tmp", "vdev2")
    os.makedirs(build, exist_ok=True)
    inc = os.path.expanduser(
        "~/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include")
    env = dict(os.environ, LAB_SPEC=SPEC)

    for gen in ("gen_spec.py", "gen_forwarders.py"):
        subprocess.run([sys.executable, os.path.join(SHIM, gen), build],
                       check=True, env=env)

    # DT_SONAME deliberately NOT libcuda.so.1: the file is reached through a
    # symlink of that name, and a matching soname made glibc's dlopen of the real
    # driver match the loaded map and hand back our own shim (cuInit recursed).
    out = os.path.join(build, "libcuda-vdev.so.1")
    subprocess.run([
        "gcc", "-shared", "-fPIC", "-O1", "-I" + inc, "-I" + build,
        "-Wl,-soname,libcuda-vdev.so.1", "-o", out,
        os.path.join(SHIM, "vdev.c"), os.path.join(build, "forwarders.c"),
        os.path.join(build, "forwarders.S"), "-ldl"], check=True)

    # NVML must agree with the driver, or cudart reports the REAL device count
    # (measured: rank0 "devices_visible=1" with vdev on the path, because the real
    # libnvidia-ml.so.1 has one GPU).  Same generators, same spec, LD_PRELOADed --
    # torch opens "libnvidia-ml.so.1" itself, so that file name must be the shim.
    subprocess.run([sys.executable, os.path.join(SHIM, "gen_nvml_forwarders.py"), build],
                   check=True, env=env)
    subprocess.run([
        "gcc", "-shared", "-fPIC", "-O1", "-DNVML_NO_UNVERSIONED_FUNC_DEFS",
        "-I" + inc, "-I" + build, "-Wl,-soname,libnvidia-ml.so.1",
        "-o", os.path.join(build, "libnvidia-ml.so.1"),
        os.path.join(SHIM, "nvml.c"), os.path.join(SHIM, "audit.c"),
        os.path.join(build, "nvml_forwarders.c"),
        os.path.join(build, "nvml_forwarders.S"), "-ldl"], check=True)

    # The RUNTIME shim: cudart resolves the driver by ABSOLUTE path (measured:
    # cudart.so.13.3.29 with our libcuda.so.1 first on LD_LIBRARY_PATH still maps
    # /usr/lib/libcuda.so.615.78.08 and reports the real device count), so a driver
    # shadow alone cannot make the arm's cudaSetDevice(1) succeed.  This shim
    # answers the runtime surface from the spec and aliases every virtual device to
    # the one real GPU; it is PRELOADED, because the arm has DT_NEEDED libcudart.
    subprocess.run([sys.executable, os.path.join(SHIM, "gen_cudart_forwarders.py"), build],
                   check=True, env=env)
    # Distinct soname on purpose: if it were libcudart.so.13, the forwarders'
    # dlopen(real cudart) would match this map by soname and hand back ourselves
    # (7q3w.4 measured that as a core dump).
    subprocess.run([
        "gcc", "-shared", "-fPIC", "-O1", "-I" + inc, "-I" + build,
        "-Wl,-soname,libcudart-vdev.so.1", "-o",
        os.path.join(build, "libcudart-vdev.so.1"),
        os.path.join(SHIM, "cudart.c"), os.path.join(build, "cudart_forwarders.c"),
        os.path.join(build, "cudart_forwarders.S"), "-ldl"], check=True)

    link = os.path.join(build, "libcuda.so.1")
    if os.path.lexists(link):
        os.unlink(link)
    os.symlink("libcuda-vdev.so.1", link)
    print(build)
    return 0


if __name__ == "__main__":
    sys.exit(main())
