#!/usr/bin/env python3
"""Collect the per-link transfer rows for gpu-sim-hqxw.

One 2-rank allreduce per size through the m3d.8 net plugin WITH a topology supplied, so the
per-link path runs: the trace then carries, per isend, the chunk size and the modelled delay.
This is the measurement the bead's acceptance asks for; it is CPU-only (the fabric, the plugin
and the runtime are simulated).
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
M3D8 = ROOT / "experiments" / "gpu-sim-m3d.8"
SCRATCH = ROOT / ".lab" / "tmp" / "hqxw-measure"
SIZES = [1 << 20, 2 << 20, 4 << 20, 8 << 20]
BW_GBPS, LAT_US = 10.0, 5.0


def emit_topo(path):
    sys.path.insert(0, str(ROOT / "epic_cluster"))
    from topology import emit
    spec = {
        "version": 1,
        "models": {"m": {"sm_count": 80, "clock_mhz": 1000, "mem_bytes": 1 << 30,
                         "mem_bw_gbs": 1000.0, "arch": "x", "source": "t"}},
        "nodes": [{"name": "n0", "devices": [{"id": 0, "model": "m"}]},
                  {"name": "n1", "devices": [{"id": 0, "model": "m"}]}],
        "links": [{"a": {"node": "n0", "device": 0}, "b": {"node": "n1", "device": 0},
                   "bw_gbps": BW_GBPS, "latency_us": LAT_US, "mtu": 4096, "loss_ppm": 0,
                   "jitter_us": 0.0, "shared_group": None, "kind": "ethernet"}],
        "ranks": [{"rank": 0, "node": "n0", "device": 0},
                  {"rank": 1, "node": "n1", "device": 0}],
    }
    path.write_bytes(emit(spec))


def run_one(size, topo):
    bin_ = M3D8 / "build" / "allreduce_test_size"
    nccl_lib = Path.home() / ".local/lib/python3.14/site-packages/nvidia/nccl/lib"
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{nccl_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    tag = f"{size}"
    import uuid
    env.update({
        "GPUSIM_RUN_ID": f"hqxw-{tag}-{uuid.uuid4().hex[:10]}", "GPUSIM_NRANKS": "2", "GPUSIM_TIMEOUT_NS": "5000000",
        "GPUSIM_ATTACH_TIMEOUT_NS": "5000000000", "GPUSIM_FAB_DELAY_US": "0",
        "GPUSIM_TOPOLOGY": str(topo),
        "NCCL_NET_PLUGIN": str(M3D8 / "build" / "libncclNetSimFab.so"),
        "NCCL_P2P_DISABLE": "1", "NCCL_SHM_DISABLE": "1", "NCCL_MIN_NCHANNELS": "4",
        "NCCL_MAX_NCHANNELS": "4", "NCCL_DEBUG": "WARN", "GPUSIM_DTYPE": "float32",
    })
    SCRATCH.mkdir(parents=True, exist_ok=True)
    uid = SCRATCH / f"uid-{tag}"
    uid.unlink(missing_ok=True)
    traces, logs, procs = {}, {}, {}
    for rank in (1, 0):
        t = SCRATCH / f"{tag}.r{rank}"
        t.write_text("")
        traces[rank] = t
        logs[rank] = SCRATCH / f"{tag}.r{rank}.log"
        e = dict(env, GPUSIM_RANK=str(rank), GPUSIM_TRACE=str(t), NCCL_HOSTID=f"node{rank}")
        procs[rank] = subprocess.Popen([str(bin_), str(rank), "2", str(uid), str(size // 4)],
                                       cwd=ROOT, env=e, stdout=open(logs[rank], "w"),
                                       stderr=subprocess.STDOUT)
        if rank == 1:
            time.sleep(1)
    rcs = {r: p.wait(timeout=180) for r, p in procs.items()}
    trace = "".join(traces[r].read_text() for r in (0, 1))
    err = "".join(logs[r].read_text() for r in (0, 1))
    isends = [l for l in trace.splitlines() if "isend" in l]
    sizes = sorted({int(m.group(1)) for l in isends if (m := re.search(r"bytes=(\d+)", l))})
    delays = sorted({round(float(m.group(1)), 3) for l in isends
                     if (m := re.search(r"delay_us=([0-9.]+)", l))})
    digests = {m.group(1) for l in isends if (m := re.search(r"digest=([0-9a-f]+)", l))}
    return {
        "size_bytes": size,
        "exit_codes": [rcs[0], rcs[1]],
        "isends": len(isends),
        "isends_per_rank": len(isends) // 2,
        "chunk_bytes": sizes[0] if len(sizes) == 1 else sizes,
        "distinct_digests": len(digests),
        "delay_us": delays[0] if len(delays) == 1 else delays,
        "expected_delay_us": round((sizes[0] if sizes else 0) / (BW_GBPS * 125.0) + LAT_US, 3),
        "transfer_failures": err.count("transfer failed"),
    }


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else SCRATCH / "rows.json"
    SCRATCH.mkdir(parents=True, exist_ok=True)
    topo = SCRATCH / "topo.bin"
    emit_topo(topo)
    rows = [run_one(s, topo) for s in SIZES]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"link": {"bw_gbps": BW_GBPS, "latency_us": LAT_US},
                               "rows": rows}, indent=2, sort_keys=True) + "\n")
    for r in rows:
        print(f"  S={r['size_bytes']:>8} isends={r['isends']:>2} chunk={r['chunk_bytes']} "
              f"digests={r['distinct_digests']} delay_us={r['delay_us']} "
              f"(model {r['expected_delay_us']}) failures={r['transfer_failures']} "
              f"rc={r['exit_codes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
