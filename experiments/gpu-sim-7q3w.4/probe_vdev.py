#!/usr/bin/env python3
"""A1's first measured line: does torch see 8 B300s, and does real arithmetic run?

Runs the questions in a CHILD process (so the shim is loaded only there, and the
parent's RSS cannot contaminate the number), with LD_LIBRARY_PATH pointing at the
directory holding our libcuda.so.1. Prints one JSON object; exit code 0 iff every
assertion the bead's A1 names holds.

    python3 experiments/gpu-sim-7q3w.4/probe_vdev.py [--n 8] [--json]

What "aliasing" means here, and why this is not a reporting shim: the device count,
the names and the memory identity come from the shim (modelled), while the matmul
below really runs on the one real GPU through the real driver -- so a wrong answer
comes back wrong, and torch's own kernel launches are the ones executing.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "gpu-sim-7q3w.4"
SHIM = EXP / "shim"
BUILD = REPO / ".lab" / "tmp" / "vdev-build"

CHILD = r'''
import ctypes, json, os, resource, sys
import torch
out = {}
out["torch"] = torch.__version__
out["device_count"] = torch.cuda.device_count()
out["cudart_count"] = torch._C._cuda_getDeviceCount()
out["_device_count_nvml"] = torch.cuda._device_count_nvml()
out["node"] = int(os.environ.get("VDEV_NODE", "0"))
names, total, cc = [], [], []
for i in range(out["device_count"]):
    names.append(torch.cuda.get_device_name(i))
    p = torch.cuda.get_device_properties(i)
    total.append(int(p.total_memory))
    cc.append(f"{p.major}.{p.minor}")
out["names"] = names
out["total_memory_gib"] = [round(t / 2**30, 1) for t in total]
out["compute_capability"] = cc
out["is_available"] = torch.cuda.is_available()
# A1's other half: NVML's view of the same device, in the same invocation.
nv = ctypes.CDLL("libnvidia-ml.so.1")
nv.nvmlInit_v2.restype = ctypes.c_int
nv.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint)]
nv.nvmlDeviceGetCount_v2.restype = ctypes.c_int
nv.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
nv.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
nv.nvmlDeviceGetName.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
nv.nvmlDeviceGetName.restype = ctypes.c_int
nv.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
nv.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
out["nvml_init_rc"] = int(nv.nvmlInit_v2())
cnt = ctypes.c_uint(0)
out["nvml_count_rc"] = int(nv.nvmlDeviceGetCount_v2(ctypes.byref(cnt)))
out["nvml_count"] = int(cnt.value)
dev = ctypes.c_void_p()
rc = nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(dev))
out["nvml_handle_rc"] = int(rc)
buf = ctypes.create_string_buffer(96)
rc = nv.nvmlDeviceGetName(dev, buf, 96)
out["nvml_name_rc"] = int(rc)
out["nvml_name"] = buf.value.decode() if rc == 0 else None
mem = (ctypes.c_ulonglong * 3)()
rc = nv.nvmlDeviceGetMemoryInfo(dev, mem)
out["nvml_mem_rc"] = int(rc)
out["nvml_total_gib"] = round(mem[0] / 2**30, 1) if rc == 0 else None
out["nvml_free_gib"] = round(mem[1] / 2**30, 1) if rc == 0 else None
# The UUID path torch uses when CUDA_VISIBLE_DEVICES is unset, and the object
# /proc/self/maps says supplied libnvidia-ml.so.1 (the preload must be ours).
nv.nvmlDeviceGetUUID.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
nv.nvmlDeviceGetUUID.restype = ctypes.c_int
out["nvml_uuids"] = []
for i in range(out["nvml_count"]):
    d = ctypes.c_void_p()
    hrc = nv.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(d))
    ub = ctypes.create_string_buffer(96)
    urc = nv.nvmlDeviceGetUUID(d, ub, 96) if hrc == 0 else -1
    out["nvml_uuids"].append(ub.value.decode() if urc == 0 else None)
out["nvml_maps_paths"] = sorted({
    parts[5] for parts in
    (ln.split(None, 5) for ln in open("/proc/self/maps") if "libnvidia-ml" in ln)
    if len(parts) > 5
})
# arithmetic: really executed by the real GPU behind the alias
torch.manual_seed(0)
a = torch.randn(512, 512, device="cuda:0")
b = a @ a
ref = a.cpu() @ a.cpu()
out["matmul_max_abs_err"] = float((b.cpu() - ref).abs().max())
out["fake_device"] = b.device.type + ":" + str(b.device.index)
out["peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
with open("/proc/meminfo") as f:
    for line in f:
        if line.startswith("MemAvailable:"):
            out["mem_available_mib"] = int(line.split()[1]) // 1024
print("VDEV " + json.dumps(out))
'''


def build(cudart_alias: bool = False):
    BUILD.mkdir(parents=True, exist_ok=True)
    inc = Path.home() / ".local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include"
    # D1 is the only source of identity; every shim includes the generated header.
    subprocess.run([sys.executable, str(SHIM / "gen_spec.py"), str(BUILD)], check=True)
    subprocess.run([sys.executable, str(SHIM / "gen_forwarders.py"), str(BUILD)], check=True)
    subprocess.run([sys.executable, str(SHIM / "gen_nvml_forwarders.py"), str(BUILD)], check=True)
    subprocess.run([sys.executable, str(SHIM / "gen_cudart_forwarders.py"), str(BUILD)], check=True)
    # DT_SONAME deliberately NOT libcuda.so.1: our file is reached through a
    # symlink of that name, and if its soname were the same, glibc's dlopen of the
    # real driver would match the already-loaded map by soname and hand back OURSELF
    # (measured: infinite recursion inside cuInit, gdb bt 12 frames of cuInit).
    subprocess.run(["gcc", "-shared", "-fPIC", "-O1", "-I" + str(inc),
                    "-I" + str(BUILD), "-Wl,-soname,libcuda-vdev.so.1",
                    "-o", str(BUILD / "libcuda-vdev.so.1"),
                    str(SHIM / "vdev.c"), str(BUILD / "forwarders.c"),
                    str(BUILD / "forwarders.S"), "-ldl"], check=True)
    subprocess.run(["gcc", "-shared", "-fPIC", "-O1",
                    "-DNVML_NO_UNVERSIONED_FUNC_DEFS", "-I" + str(inc),
                    "-I" + str(BUILD), "-Wl,-soname,libnvidia-ml.so.1",
                    "-o", str(BUILD / "libnvidia-ml.so.1"),
                    str(SHIM / "nvml.c"), str(SHIM / "audit.c"),
                    str(BUILD / "nvml_forwarders.c"),
                    str(BUILD / "nvml_forwarders.S"), "-ldl"], check=True)
    # The driver shim's soname deliberately differs from libcuda.so.1 (it is
    # reached through a symlink; a matching soname made cuInit recurse).  The
    # NVML shim is the opposite: torch opens "libnvidia-ml.so.1" itself, so
    # that file name AND soname must be the shim, and it is LD_PRELOADed.
    link = BUILD / "libcuda.so.1"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to("libcuda-vdev.so.1")
    # s2vc: NO version script.  Two experiments settled it: exporting only the
    # overrides under "libcudart.so.13" and hiding the rest made torch fail at
    # import (missing symbols, because we occupy the wheel's file); exporting all
    # 452 under that node crashed inside dlsym during lazy init; and ld refuses to
    # mix an anonymous node with a named one.  Plain unversioned definitions do
    # satisfy versioned references, which is how set_device(8) worked before any
    # map existed -- so the map is gone and every symbol stays global.
    # s2vc: same construction as libcuda above, for the same measured reason.  If
    # our soname IS libcudart.so.13, the forwarders' dlopen(real) is matched by
    # soname to the already-loaded map and hands back OURSELVES: dlsym returns our
    # own cudaGetDeviceCount, which calls itself, and the process dies with a core
    # dump (measured).  Distinct soname + a symlink named libcudart.so.13 keeps
    # NEEDED resolution working while leaving dlopen(real) pointing at the wheel.
    subprocess.run(["gcc", "-shared", "-fPIC", "-O1", "-I" + str(inc),
                    "-I" + str(BUILD), "-Wl,-soname,libcudart-vdev.so.1",
                    "-o", str(BUILD / "libcudart-vdev.so.1"),
                    str(SHIM / "cudart.c"), str(BUILD / "cudart_forwarders.c"),
                    str(BUILD / "cudart_forwarders.S"), "-ldl"], check=True)
    # tbc7: the alias is OFF by default, because it is a recursion trap for any consumer that LINKS against
    # libcudart instead of dlopen()ing it by name. With $BUILD first on LD_LIBRARY_PATH, a binary whose
    # DT_NEEDED is libcudart.so.13 is satisfied by this symlink -- so the shim is both PRELOADED and its own
    # RTLD_NEXT, and cudaSetDevice dlopens into itself until the stack dies. Measured, not theorised: job
    # 20261203t235920-2837744d runs the VALIDATED 7q3w.5 arm unchanged on main and BOTH ranks segfault
    # (coredumpctl 1486361: dlsym -> "cudaSetDevice (libcudart.so.13 + 0xf300)" then +0xf30c repeating), and
    # the same signature killed every 9pa0 iteration. The probes do not need it either: they reach the shim
    # through CDLL(None), i.e. the preloaded global scope, exactly to avoid binding to a name. Pass
    # cudart_alias=True only for a consumer that dlopen()s "libcudart.so.13" and does not link it.
    cu13 = BUILD / "libcudart.so.13"
    if cu13.is_symlink() or cu13.exists():
        cu13.unlink()
    if cudart_alias:
        cu13.symlink_to(BUILD / "libcudart-vdev.so.1")
    return BUILD



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--node", type=int, default=0)
    args = ap.parse_args()
    build()
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(BUILD) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    # NVML by soname, preloaded: torch does CDLL("libnvidia-ml.so.1") itself,
    # and a name match to the already-loaded object is the only robust binding.
    env["LD_PRELOAD"] = (str(BUILD / "libnvidia-ml.so.1") + ":"
                        + str(BUILD / "libcudart-vdev.so.1"))
    env["VDEV_NVDEV"] = str(args.n)
    env["VDEV_NODE"] = str(args.node)
    # gpu-sim-ox7m: s2vc made the per-node view OPT-IN (shim/vdev.c
    # vdev_view_count: VDEV_VIEW_NODE set ? 8 : 64; unset is "the earlier
    # behaviour", the whole cluster). Without this line the child enumerates all
    # 64 devices and every count/uuid check below fails on main -- measured:
    # device_count_is_N, cudart_count_is_N, nvml_count_is_N,
    # nvml_private_count_is_N, nvml_uuids_distinct all false.
    env["VDEV_VIEW_NODE"] = str(args.node)
    with tempfile.TemporaryDirectory(dir=str(REPO / ".lab" / "tmp")) as td:
        cp = subprocess.run([sys.executable, "-c", CHILD], env=env, cwd=td,
                            capture_output=True, text=True, timeout=300)
    line = [l for l in cp.stdout.splitlines() if l.startswith("VDEV ")]
    if not line:
        print(cp.stdout[-2000:], cp.stderr[-2000:])
        print(f"FAIL: the child printed no VDEV line (rc={cp.returncode})")
        return 1
    got = json.loads(line[0][5:])
    # D1 is the only source of the identity the probe asserts; the 12.0 in the
    # capability check is the REAL card's, which A1 requires to be forwarded.
    d1 = next(iter(json.loads((REPO / "specs" / "b300_8x8.json").read_text())["models"].values()))
    d1_name = d1["name"]
    d1_total_gib = round(d1["mem_bytes"] / 2**30, 1)
    uuid_prefix = d1["uuid_prefix"]
    checks = {
        "device_count_is_N": got["device_count"] == args.n,
        "cudart_count_is_N": got["cudart_count"] == args.n,
        "nvml_count_is_N": got["nvml_count"] == args.n,
        "nvml_private_count_is_N": got["_device_count_nvml"] == args.n,
        "every_device_named_D1": all(n == d1_name for n in got["names"]),
        "nvml_name_matches_cudart": got["nvml_name"] == got["names"][0],
        "identity_memory_is_D1": all(t == d1_total_gib for t in got["total_memory_gib"]),
        "nvml_total_matches": got["nvml_total_gib"] == got["total_memory_gib"][0],
        "nvml_uuids_distinct": len(set(got["nvml_uuids"])) == args.n and None not in got["nvml_uuids"],
        "nvml_uuids_are_node_local": all(u.startswith(f"{uuid_prefix}-N{args.node}-D") for u in got["nvml_uuids"]),
        "nvml_preloaded_object_mapped": any(str(BUILD / "libnvidia-ml.so.1") in p for p in got["nvml_maps_paths"]),
        "capability_is_real_12_0": all(c == "12.0" for c in got["compute_capability"]),
        "cuda_available": got["is_available"] is True,
        "matmul_ran_on_the_alias": got["matmul_max_abs_err"] < 1e-3,
    }
    print(json.dumps({"measured": got, "checks": checks}, indent=2))
    if not all(checks.values()):
        print("FAIL: " + ", ".join(k for k, v in checks.items() if not v))
        return 1
    print(f"VDEV OK: node={args.node} device_count={got['device_count']} "
          f"nvml_private={got['_device_count_nvml']} name={got['names'][0]} "
          f"total={got['total_memory_gib'][0]} GiB peak_rss={got['peak_rss_mib']} MiB "
          f"mem_available={got.get('mem_available_mib')} MiB "
          f"matmul_err={got['matmul_max_abs_err']:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
