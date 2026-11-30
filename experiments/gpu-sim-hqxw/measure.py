#!/usr/bin/env python3
"""Collect the per-link transfer rows for gpu-sim-hqxw.

One 2-rank allreduce per size through the m3d.8 net plugin WITH a topology supplied, so the
per-link path runs: the trace then carries, per isend, the chunk size and the modelled delay.
The WIRE is modelled (the plugin and its fabric calendar); the collective is REAL NCCL on the real
device.  Every size is therefore a gpqueue submission through scripts/gpu_run.sh, and each row
records the job id it came from -- GPU work without a job id is unverifiable (gpu-sim-qlac).  The
ranks run under run_ranks.py, which starts each in its own session and kills the GROUP on timeout,
on any exception and on SIGINT/SIGTERM.
"""
import json
import os
import re
import subprocess
import sys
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


def _exit_codes_from_output(text):
    """run_ranks.py prints 'run_ranks: ranks exited {0: 0, 1: 0}'; parse that into a dict."""
    m = re.search(r"ranks exited \{(.*?)\}", text)
    if not m:
        return {0: -1, 1: -1}
    out = {}
    for part in m.group(1).split(","):
        k, _, v = part.partition(":")
        try:
            out[int(k.strip())] = int(v.strip())
        except ValueError:
            pass
    return out or {0: -1, 1: -1}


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

    # gpu-sim-qlac: the ranks are NOT spawned here.  A direct Popen pair is what leaked the GPU
    # for 2.5 minutes (p.wait(timeout=...) raises and kills nothing), so the whole collective goes
    # through scripts/gpu_run.sh, which SUBMITS it to gpqueue: the run has a job id, a wall clock
    # and a queue-side kill, and the ranks are started in their own sessions by run_ranks.py with
    # a group kill on every failure path.
    env_pairs = [f"{k}={v}" for k, v in sorted(env.items()) if k.startswith(("GPUSIM_", "NCCL_"))]
    jobs_file = SCRATCH / "gpu_jobs.txt"
    cmd = [os.environ.get("BASH", "/bin/bash"), str(ROOT / "scripts" / "gpu_run.sh"), "180s",
           "--job-file", str(jobs_file),
           "-L", f"hqxw: {size} bytes, 2-rank collective through the m3d.8 net plugin",
           "--", sys.executable, str(ROOT / "experiments" / "gpu-sim-hqxw" / "run_ranks.py"),
           "--bin", str(bin_), "--uid", str(uid), "--size-bytes", str(size),
           "--trace", str(SCRATCH / tag), "--log", str(SCRATCH / tag),
           "--timeout", "60"]
    for kv in env_pairs:
        cmd += ["--env", kv]
    run = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    rcs = _exit_codes_from_output(run.stdout + run.stderr)
    traces = {r: SCRATCH / f"{tag}.r{r}" for r in (0, 1)}
    logs = {r: SCRATCH / f"{tag}.r{r}.log" for r in (0, 1)}
    trace = "".join(traces[r].read_text() for r in (0, 1))
    err = "".join(logs[r].read_text() for r in (0, 1))
    isends = [l for l in trace.splitlines() if "isend" in l]
    sizes = sorted({int(m.group(1)) for l in isends if (m := re.search(r"bytes=(\d+)", l))})
    delays = sorted({round(float(m.group(1)), 3) for l in isends
                     if (m := re.search(r"delay_us=([0-9.]+)", l))})
    digests = {m.group(1) for l in isends if (m := re.search(r"digest=([0-9a-f]+)", l))}
    if run.returncode != 0:
        print(f"measure: size {size}: gpu_run.sh exited {run.returncode}; it did NOT produce a "
              f"queue job, so this row is not recorded\n{(run.stdout + run.stderr)[-1500:]}",
              file=sys.stderr)
        raise SystemExit(f"size {size}: no queue job (gpu_run.sh rc={run.returncode})")
    ids = [ln.strip() for ln in jobs_file.read_text().splitlines() if ln.strip()] \
        if jobs_file.exists() else []
    return {
        "size_bytes": size,
        # gpu-sim-qlac rule C: the queue record this row came from.  A row without one is GPU
        # work with no provenance, and scripts/check_gpu_spawns.py refuses the artifact for it.
        "gpu_job": ids[-1] if ids else None,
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
              f"rc={r['exit_codes']} job={r.get('gpu_job')}")
    # B3(b): THE COLLECTION'S OWN VERDICT.  This used to return 0 always, and run.sh computed the
    # bad rows and never acted on them, so a failed collective would still have been committed as a
    # measurement.  A row is good only if both ranks exited 0, the collective actually happened
    # (isends > 0) and no transfer failed.
    bad = [r for r in rows
           if r["transfer_failures"] or r["exit_codes"] != [0, 0] or r["isends"] == 0]
    for r in bad:
        print(f"  BAD ROW: size {r['size_bytes']} isends={r['isends']} "
              f"failures={r['transfer_failures']} exits={r['exit_codes']} job={r.get('gpu_job')}",
              file=sys.stderr)
    if bad:
        print(f"measure: {len(bad)} of {len(rows)} rows are not a measurement; refusing to report "
              f"success", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
