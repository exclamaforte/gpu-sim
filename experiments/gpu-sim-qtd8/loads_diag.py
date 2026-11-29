#!/usr/bin/env python3
"""Why does the SAME arm-D command see 8 devices in a shell and 1 inside the queue?

gpu-sim-qtd8, reviewer checklist 1-3: print the facts from both environments, name the ONE
difference that decides the load, then make them agree.

It prints, as one JSON object: the interpreter, sys.prefix, LD_LIBRARY_PATH / LD_PRELOAD /
PYTHONPATH, every mapped libcudart and libcuda (in map order), torch's own path and version,
libtorch_cuda.so's DT_RPATH/RUNPATH/NEEDED as `readelf -d` reports them, and the device count
the runtime answers -- 8 means OUR cudart answered, 1 means the real one did.

    python3 loads_diag.py            # human-readable
    python3 loads_diag.py --json     # machine-readable
"""
import json
import os
import subprocess
import sys


def maps(kind):
    """Mapped objects whose path mentions `kind`, deduplicated in map order."""
    seen, out = set(), []
    try:
        with open("/proc/self/maps") as fh:
            for line in fh:
                if kind not in line:
                    continue
                path = line.split()[-1]
                if path.startswith("/") and path not in seen:
                    seen.add(path)
                    out.append(path)
    except OSError as exc:
        return [f"<no /proc/self/maps: {exc}>"]
    return out


def dynamic(path):
    try:
        txt = subprocess.run(["readelf", "-d", path], capture_output=True, text=True,
                             timeout=20).stdout
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}
    keep = ("RPATH", "RUNPATH", "NEEDED")
    return {ln.split("(", 1)[1].split(")", 1)[0].strip(): ln.split("[", 1)[1].rstrip().rstrip("]")
            for ln in txt.splitlines() if any(k in ln for k in keep) and "[" in ln}


def main():
    info = {
        "executable": sys.executable,
        "prefix": sys.prefix,
        "py_version": sys.version.split()[0],
        "env": {k: os.environ.get(k) for k in
                ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH")},
        "maps_cudart": maps("libcudart"),
        "maps_cuda": maps("libcuda"),
    }
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["torch_file"] = torch.__file__
        libdir = os.path.join(os.path.dirname(os.path.dirname(torch.__file__)), "torch", "lib")
        cuda_lib = os.path.join(libdir, "libtorch_cuda.so")
        info["libtorch_cuda"] = cuda_lib if os.path.exists(cuda_lib) else None
        if info["libtorch_cuda"]:
            info["libtorch_cuda_dynamic"] = dynamic(info["libtorch_cuda"])
        info["device_count"] = torch.cuda.device_count()
    except Exception as exc:  # noqa: BLE001
        info["torch_error"] = repr(exc)
    # Which library answers the count, independent of torch: ours returns B300_NVDEV.
    try:
        import ctypes
        lib = ctypes.CDLL("libcudart.so.13")
        n = ctypes.c_int(-1)
        lib.cudaGetDeviceCount.restype = ctypes.c_int
        rc = lib.cudaGetDeviceCount(ctypes.byref(n))
        info["ctypes_cudart"] = {"file": getattr(lib, "_name", "?"), "rc": rc, "count": n.value}
    except Exception as exc:  # noqa: BLE001
        info["ctypes_cudart"] = {"error": repr(exc)}

    if "--json" in sys.argv:
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0
    for k in ("executable", "prefix", "py_version", "torch_version", "device_count"):
        if k in info:
            print(f"{k:14s} {info[k]}")
    for k, v in (info.get("env") or {}).items():
        print(f"{'env ' + k:14s} {v}")
    for key in ("maps_cudart", "maps_cuda"):
        for p in info[key]:
            print(f"{key:14s} {p}")
    for k, v in (info.get("libtorch_cuda_dynamic") or {}).items():
        print(f"dynamic {k:8s} {v}")
    print("ctypes:", info.get("ctypes_cudart"))
    if "torch_error" in info:
        print("torch_error:", info["torch_error"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
