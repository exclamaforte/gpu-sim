#!/usr/bin/env python3
"""present.py -- run a real torch+NCCL job against the modelled cluster.

Called by run.sh inside the mount namespace.  Writes, under the experiment dir:
    logs/child-<rank>.log     the rank's stdout+stderr (unbuffered, faulthandler)
    logs/nccl-%p.log          NCCL_DEBUG=INFO INIT,GRAPH, one per process
    output.log                the transcript this process prints
    metrics.json              identity facts measured before the collective

The identity probe runs FIRST and prints the return code and the value of every
call, because a claim about what a library sees is worth nothing without both.
"""
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
LOGS.mkdir(exist_ok=True)


def probe(per_node, n_nodes):
    """Ask each of the three surfaces the same question, and print rc + value."""
    out = {}
    rt = ctypes.CDLL("libcudart.so.13")
    rt.cudaGetDeviceCount.restype = ctypes.c_int
    n = ctypes.c_int(-1)
    rc = rt.cudaGetDeviceCount(ctypes.byref(n))
    out["runtime_count"] = {"rc": rc, "value": n.value}
    total = per_node * n_nodes
    sample = sorted({0, min(per_node, total - 1), total - 1})  # spec-derived, no literals
    busids = {}
    for d in sample:
        b = ctypes.create_string_buffer(64)
        rc = rt.cudaDeviceGetPCIBusId(b, 64, d)
        busids[d] = {"rc": rc, "value": b.value.decode()}
    out["runtime_busid"] = busids
    drv = ctypes.CDLL("libcuda.so.1")
    dbus = {}
    for d in sample:
        b = ctypes.create_string_buffer(64)
        rc = drv.cuDeviceGetPCIBusId(b, 64, ctypes.c_int(d))
        dbus[d] = {"rc": rc, "value": b.value.decode()}
    out["driver_busid"] = dbus
    nl = ctypes.CDLL("libnvidia-ml.so.1")
    m = ctypes.c_uint(0)
    rc = nl.nvmlInit_v2()
    nl.nvmlDeviceGetCount_v2(ctypes.byref(m))
    out["nvml"] = {"init_rc": rc, "count": m.value}
    # which copies are actually mapped: a MIXED set (real for one call, ours for
    # another) would explain an identity that disagrees with every API we trace.
    mapped = set()
    for line in open("/proc/self/maps"):
        path = line.split()[-1]
        if any(k in path for k in ("libnvidia-ml", "libcuda.so", "libcudart")):
            mapped.add(path)
    out["mapped"] = sorted(mapped)
    return out


def main():
    ranks = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    # The spec is the ONLY source of shape: device indices below are derived from
    # it, never written as literals (reviewer, 6d01b647: the probe hardcoded (0, 8),
    # which is out of range for a 2x4 shape).
    import json as _json
    spec = _json.loads((HERE.parent.parent / "specs" / os.environ["LAB_SPEC"]).read_text())
    per_node = len(spec["nodes"][0]["devices"])
    n_nodes = len(spec["nodes"])
    if len(sys.argv) > 2 and sys.argv[2].strip():
        devs = [int(x) for x in sys.argv[2].split(",")]
    else:
        # one device per node, taken from the spec's own arithmetic
        devs = [n * per_node for n in range(min(n_nodes, ranks))]
        while len(devs) < ranks:            # more ranks than nodes: add node 0's next
            devs.append(devs[len(devs) - n_nodes])
        devs = devs[:ranks]
    started = __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc)
    facts = probe(per_node, n_nodes)
    print("identity:", json.dumps(facts, sort_keys=True))
    # The project's metrics schema carries a GATE CITATION; a metrics.json without
    # one is INVALID to scripts/check_gate_citations.py (that lint is what caught
    # this file on its first appearance).  The citation is supplied by the caller
    # that ran the gate, so it is never invented here.
    doc = {
        "bead": "gpu-sim-s2vc",
        "captured_at_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "shape_chosen": os.environ.get("LAB_SPEC", "b300_4x8.json"),
        "identity": facts,
        "gate": os.environ.get("S2VC_GATE_CITATION", ""),
        "evidence": {
            "ranks": ranks,
            "devices": devs,
            "knobs": {k: os.environ.get(k) for k in (
                "NCCL_MULTI_RANK_GPU_ENABLE", "NCCL_P2P_DISABLE", "NCCL_IB_DISABLE",
                "USE_TOPO_FILE", "VIEW_PER_NODE")},
        },
    }
    (HERE / "metrics.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")

    child = r'''
import os, sys, torch, torch.distributed as dist
rank, world, dev = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
torch.cuda.set_device(dev)
dist.init_process_group("nccl", rank=rank, world_size=world,
                        init_method="tcp://127.0.0.1:%s" % os.environ["PORT"])
t = torch.ones(4, dtype=torch.float32, device="cuda")
dist.all_reduce(t)
print(f"RESULT rank {rank} dev {dev} name={torch.cuda.get_device_name(dev)} "
      f"value={t[0].item()}")
dist.destroy_process_group()
'''
    env = dict(os.environ)
    env.pop("NCCL_TOPO_FILE", None) if not os.environ.get("NCCL_TOPO_FILE") else None
    env.update({
        # DEFAULTS THAT ARE MEASURED TO WORK (world size 8, 4 modelled nodes):
        # every modelled device aliases the one card, so multi-rank-per-GPU is the
        # honest setting; P2P is what the model calls a NET edge, and with it on the
        # aliased device segfaults; the topo-file seam breaks the graph here.
        "NCCL_MULTI_RANK_GPU_ENABLE": os.environ.get("NCCL_MULTI_RANK_GPU_ENABLE", "1"),
        "NCCL_P2P_DISABLE": os.environ.get("NCCL_P2P_DISABLE", "1"),
        "NCCL_IB_DISABLE": os.environ.get("NCCL_IB_DISABLE", "1"),
        "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,GRAPH,TOPO",
        # supported seam: dump the topology NCCL believes it has, and (when the
        # caller supplies one) read it back instead of detecting.
        "NCCL_TOPO_DUMP_FILE": str(LOGS / "topo.xml"),
        "NCCL_TOPO_DUMP_FILE_RANK": "1",
        "NCCL_DEBUG_FILE": str(LOGS / "nccl_%p.log"),
        "PORT": str(30000 + os.getpid() % 9000),
    })
    for d in devs:
        if d >= per_node * n_nodes:
            sys.exit(f"present: device {d} is outside the spec shape "
                     f"({n_nodes} nodes x {per_node} devices); refusing")
    view = os.environ.get("VIEW_PER_NODE", "1") == "1"
    procs, handles = [], []
    for r in range(ranks):
        fh = open(LOGS / f"child-{r}.log", "w")
        handles.append(fh)
        # -u and faulthandler: a crash must leave a traceback, not an empty file
        # each rank is TOLD which modelled device it owns (spec-derived), so the
        # shim can answer an identity query it cannot intercept with THIS rank's
        # device instead of the physical card's.
        gdev = devs[r % len(devs)]
        local = gdev % per_node
        node = gdev // per_node
        renv = dict(env, VDEV_LOCAL_DEV=str(local if view else gdev))
        if view:
            renv["VDEV_VIEW_NODE"] = str(node)
        if r and os.environ.get("STAGGER"):
            # rank 0 owns the TCPStore; with many ranks the others can exhaust
            # their connect window while it is still enumerating devices.
            import time; time.sleep(float(os.environ["STAGGER"]))
        procs.append(subprocess.Popen(
            [sys.executable, "-X", "faulthandler", "-u", "-c", child,
             str(r), str(ranks), str(local if view else gdev)],
            env=renv, stdout=fh, stderr=subprocess.STDOUT, text=True))
    rcs = []
    for r, p in enumerate(procs):
        try:
            p.wait(timeout=int(os.environ.get("RANK_TIMEOUT", "600")))
        except subprocess.TimeoutExpired:
            p.kill()
        rcs.append(p.returncode)
        print(f"--- rank {r} rc={p.returncode}")
    print("rcs:", json.dumps(rcs))
    finished = __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc)
    # ALL FOUR ARTIFACTS COME FROM THIS ONE INVOCATION (reviewer, 6d01b647): the
    # transcript this process printed, the job record that describes it, and the
    # metrics written above.  Nothing is assembled by hand afterwards.
    job_id = f"s2vc-{ranks}ranks-{os.environ.get('LAB_SPEC', 'spec')}-" \
             f"{started.strftime('%Y%m%dt%H%M%S')}"
    job = {
        "bead": "gpu-sim-s2vc",
        "gpu_used": True,
        "job_id": job_id,
        "description": f"s2vc: torch+NCCL {ranks} ranks, shape {os.environ.get('LAB_SPEC')}",
        "command": ["bash", "experiments/gpu-sim-s2vc/run.sh"],
        "ranks": ranks, "devices": devs, "shape": os.environ.get("LAB_SPEC"),
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "wall_s": round((finished - started).total_seconds(), 1),
        "rcs": rcs,
        "state": "finished" if all(rc == 0 for rc in rcs) else "failed",
    }
    (HERE / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    return 0 if all(rc == 0 for rc in rcs) else 1


if __name__ == "__main__":
    sys.exit(main())
