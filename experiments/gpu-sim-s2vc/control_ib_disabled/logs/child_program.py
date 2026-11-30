
import ctypes, json, os, resource, sys, torch, torch.distributed as dist
rank, world, dev = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])

# D1-style probe before torch is imported: which library answers the count, and
# does cuInit succeed at all.  Printed unbuffered so a traceback cannot eat it.
def _dbg_counts():
    import ctypes as C
    m = {}
    for tag, lib, countfn, initfn in (
            ("rt", "libcudart.so.13", "cudaGetDeviceCount", None),
            ("drv", "libcuda.so.1", "cuDeviceGetCount", "cuInit")):
        try:
            h = C.CDLL(lib)
            n = C.c_int(-1)
            rc = getattr(h, countfn)(C.byref(n))
            m[tag] = {"count_rc": rc, "count": n.value}
            if initfn:
                ri = getattr(h, initfn)(C.c_int(0))
                n2 = C.c_int(-1)
                rc2 = getattr(h, countfn)(C.byref(n2))
                m[tag]["init"] = {"init_rc": ri, "count_rc": rc2, "count": n2.value}
        except Exception as e:
            m[tag] = {"error": repr(e)}
    # LD_* answer ABSOLUTE paths into the checkout that ran this; the child log is
    # committed, so it records the NAME of each entry (shim vs real copy), which is
    # the fact the probe is about.  See _name() in the parent for the measurement.
    _nm = lambda v: None if v is None else ":".join(
        os.path.basename(x) for x in v.split(":") if x)
    m["env"] = {k: _nm(os.environ.get(k)) for k in (
        "VDEV_VIEW_NODE", "VDEV_LOCAL_DEV", "CUDA_VISIBLE_DEVICES",
        "LD_PRELOAD", "LD_LIBRARY_PATH")}
    print("CHILD-DBG rank", rank, json.dumps(m, sort_keys=True), flush=True)


_dbg_counts()

# WHICH LIBRARY ANSWERS, AND WITH WHAT.  libnccl.so.2 has no NEEDED on
# libcudart and no dynamic cudaDeviceGetPCIBusId reference (readelf/nm), so the
# bus id NCCL builds can differ from the one this process' interposer answers.
# Name the runtime/driver surfaces and the mapped copies per rank: a claim about
# NCCL's own view is worth nothing without both.
def _probe():
    out = {"uid": os.environ.get("VDEV_LOCAL_DEV")}
    rt = ctypes.CDLL("libcudart.so.13")
    b = ctypes.create_string_buffer(64)
    rc = rt.cudaDeviceGetPCIBusId(b, 64, dev)
    out["runtime"] = {"rc": rc, "value": b.value.decode()}
    drv = ctypes.CDLL("libcuda.so.1")
    b = ctypes.create_string_buffer(64)
    rc = drv.cuDeviceGetPCIBusId(b, 64, ctypes.c_int(dev))
    out["driver"] = {"rc": rc, "value": b.value.decode()}
    maps = []
    for line in open("/proc/self/maps"):
        p = line.split()[-1]
        if any(k in p for k in ("libcuda", "libcudart", "libnvidia-ml", "libnccl")):
            maps.append(os.path.basename(p))
    out["mapped"] = sorted(set(maps))
    print("PROBE " + json.dumps(out, sort_keys=True))
_probe()
# A rank view owns exactly ONE modelled device: its driver handle is 0 (the
# physical card) and the modelled identity is carried by VDEV_LOCAL_DEV.  Using
# the modelled local index as a CUDA index would ask for device 1..N-1 of a
# one-card host, which is exactly the 'initialization error' measured before.
dev_idx = 0 if torch.cuda.device_count() == 1 else dev
torch.cuda.set_device(dev_idx)
dist.init_process_group("nccl", rank=rank, world_size=world,
                        init_method="tcp://127.0.0.1:%s" % os.environ["PORT"])
# AFTER init: if NCCL's static runtime loaded a REAL driver copy, or the runtime
# surface changed under us, this is where it shows.  The pre-init probe cannot
# see a library NCCL opens later, and that difference is the whole question.
_probe()
print("NCCL_VERSION " + json.dumps(list(torch.cuda.nccl.version())))
t = torch.ones(4, dtype=torch.float32, device="cuda")
dist.all_reduce(t)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print("RESULT " + json.dumps({
    "rank": rank, "dev": dev, "world": world,
    "name": torch.cuda.get_device_name(dev),
    "value": t[0].item(),
    "peak_rss_kib": peak,
    "hostname": os.uname().nodename,
}))
dist.destroy_process_group()
