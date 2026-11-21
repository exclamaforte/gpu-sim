#!/usr/bin/env python3
"""gpu-sim-3v6d.4: run a config's step pattern through the fabric clock.

The model side (epic_cluster.parallelism_search) prices a step as
compute + tp + cp + cp_grad + pp + dp. Until now nothing ran the config it
ranked: every parallelism_search test is analytic.

This script takes the config's per-family collective bytes from
parallelism_search.comm_bytes() -- the SAME bytes the model prices -- drives
each collective through fake NCCL backed by the fabric calendar
(gpu-sim-3v6d.2/.3), and reports the enforced time per family next to the
model's term. The step time is then recomposed with the MEASURED comm terms:

    step_sim = compute(model) + sum(measured comm terms)

compute is not fabric-observable (no kernels are launched here: the fabric is
the clock, and a fabric cannot price arithmetic), so it stays analytic and is
named as such in the output rather than hidden inside a total.

Usage:
  python3 scripts/cluster_step.py --n-gpus 8 --spec specs/h100_rack_8node.json \
      --out experiments/gpu-sim-3v6d.4
"""
import argparse
import ctypes
import json
import os
import struct
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from epic_cluster import parallelism_search as ps  # noqa: E402

MAGIC = 0x47535043
DEVICE_SIZE = 88
LINK_SIZE = 120
RANK_SIZE = 12

# The families parallelism_search prices, and the group each one runs over.
def tag(cfg):
    """Stable name for a config, used in logs and trace filenames."""
    return f"tp{cfg.tp}-pp{cfg.pp}-cp{cfg.cp}-dp{cfg.dp}-z{cfg.zero}"


FAMILIES = [
    ("tp", "tp_allreduce", "tp"),
    ("cp", "cp_exchange", "cp"),
    ("cp_grad", "cp_grad_sync", "cp"),
    ("pp", "pp_sendrecv", "pp"),
    ("dp", "dp_allreduce", "dp"),
]


# ---------------------------------------------------------------- topology ---

def build_topology(spec_path, world, out_path):
    """Write the fabric's binary topology for the first `world` ranks.

    Layout is the one src/fakegpu_topology.c parses: 20-byte header, then
    fixed-size device/link/rank records (88/120/12 bytes).
    """
    spec = json.loads(Path(spec_path).read_text())
    ranks = spec["ranks"][:world]
    if len(ranks) < world:
        raise SystemExit(f"spec has {len(ranks)} ranks, need {world}")
    node_names = sorted({r["node"] for r in ranks})
    node_idx = {n: i for i, n in enumerate(node_names)}
    in_scope = {(r["node"], r["device"]) for r in ranks}

    devs = []
    for r in ranks:
        devs.append((node_idx[r["node"]], r["device"]))

    def _keep(l):
        return (l["a"]["node"], l["a"]["device"]) in in_scope and \
               (l["b"]["node"], l["b"]["device"]) in in_scope

    links = [l for l in spec["links"] if _keep(l)]

    model_name = "h100"
    out = bytearray()
    out += struct.pack("<IIIII", MAGIC, 1, len(devs), len(links), len(ranks))
    for node_i, dev_id in devs:
        out += struct.pack("<II", node_i, dev_id)
        out += model_name.encode()[:32].ljust(32, b"\0")
        out += struct.pack("<IIQd", 132, 1980, 80 * (1 << 30), 3350.0)
        out += b"sm90".ljust(16, b"\0")
        out += b"\0" * 8
    for l in links:
        a, b = l["a"], l["b"]
        bw = float(l["bw_gbps"])
        out += struct.pack("<IIII", node_idx[a["node"]], a["device"],
                           node_idx[b["node"]], b["device"])
        out += struct.pack("<dd", bw, float(l["latency_us"]))
        out += struct.pack("<IId", int(l.get("mtu", 4096)), int(l.get("loss_ppm", 0)),
                           float(l.get("jitter_us", 0.0)))
        out += str(l.get("shared_group") or "").encode()[:32].ljust(32, b"\0")
        # eff_bw_gbs: the fabric's bidirectional share of the link
        out += struct.pack("<d", bw if l.get("bw_is_bidirectional") else bw / 2.0)
        out += b"\0" * 32
    for i, (node_i, dev_id) in enumerate(devs):
        out += struct.pack("<III", i, node_i, dev_id)

    expect = 20 + len(devs) * DEVICE_SIZE + len(links) * LINK_SIZE + len(ranks) * RANK_SIZE
    assert len(out) == expect, (len(out), expect)
    Path(out_path).write_bytes(bytes(out))
    return len(devs), len(links), len(ranks)


def load_topology(path):
    lib = ctypes.CDLL(str(ROOT / "libfakegpu.so"))
    lib.fg_topo_load.restype = ctypes.c_void_p
    lib.fg_topo_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    err = ctypes.create_string_buffer(256)
    t = lib.fg_topo_load(str(path).encode(), err, 256)
    if not t:
        raise SystemExit(f"topology rejected: {err.value.decode()}")
    return t


# --------------------------------------------------------------- measuring ---

def _nccl_lib():
    lib_path = ROOT / "libfakenccl.so"
    if not lib_path.exists():
        import subprocess
        subprocess.run(["make"], cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL)
    lib = ctypes.CDLL(str(lib_path))
    lib.ncclCommInitAll.restype = ctypes.c_int
    lib.ncclCommInitAll.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_int)]
    lib.ncclAllReduce.restype = ctypes.c_int
    lib.ncclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    return lib


def measure_collective(lib, nranks, n_bytes, topo, trace_path, run_id):
    """One allreduce over `nranks` at `n_bytes`; return the fabric's enforced time."""
    if nranks < 2 or n_bytes <= 0:
        return {"enforced_s": 0.0, "predicted_s": 0.0, "delta_pct": 0.0,
                "skipped": True, "reason": "single rank or zero bytes"}
    os.environ["GPUSIM_TOPOLOGY"] = str(topo)
    os.environ["GPUSIM_NCCL_LEGACY_TABLE"] = "1"
    os.environ["GPUSIM_ALLOW_EXTRAPOLATE"] = "1"
    # The fabric calendar segment is sized by the run's world, so each
    # collective needs its own run id: reusing one made every later collective
    # (different group size) fall back to predict-only and report enforced_s
    # null -- measured here: 4 ranks enforced, then 2 and 8 did not, until the
    # run id was made per-call.
    os.environ["GPUSIM_FABRIC_RUN_ID"] = f"{run_id}-{nranks}-{uuid.uuid4().hex[:6]}"
    os.environ["GPUSIM_TRACE"] = str(trace_path)
    n_elems = max(1, n_bytes // 4)          # float32 payload
    comms = (ctypes.c_void_p * nranks)()
    rc = lib.ncclCommInitAll(comms, nranks, None)
    if rc != 0:
        raise SystemExit(f"ncclCommInitAll({nranks}) failed rc={rc}")
    send = (ctypes.c_float * n_elems)()
    recv = (ctypes.c_float * n_elems)()
    rc = lib.ncclAllReduce(send, recv, n_elems, 7, 0, comms[0], None)
    if rc != 0:
        raise SystemExit(f"ncclAllReduce rc={rc} nranks={nranks} bytes={n_bytes}")
    line = None
    for raw in Path(trace_path).read_text().splitlines():
        if raw.strip():
            line = raw
    if line is None:
        raise SystemExit("no NCCL trace line produced")
    o = json.loads(line)
    return {"enforced_s": o.get("enforced_s"), "predicted_s": o.get("predicted_s"),
            "delta_pct": o.get("delta_pct"), "bottleneck_link": o.get("bottleneck_link"),
            "regime": o.get("regime"), "skipped": False}


def measure_config(lib, cfg, hw, model, topo, out_dir, run_id):
    bytes_by_family = ps.comm_bytes(cfg.tp, cfg.pp, cfg.cp, cfg.dp, cfg.zero, hw, model)
    groups = {"tp": cfg.tp, "cp": cfg.cp, "pp": cfg.pp, "dp": cfg.dp}
    timeline = []
    measured = {}
    for term, key, group_key in FAMILIES:
        n_bytes = int(bytes_by_family.get(key, 0) or 0)
        nranks = int(groups[group_key])
        rec = measure_collective(lib, nranks, n_bytes, topo,
                                 out_dir / f"trace_{tag(cfg)}_{term}_{uuid.uuid4().hex[:6]}.jsonl",
                                 run_id)
        rec.update({"config": tag(cfg), "term": term, "group": group_key,
                    "nranks": nranks, "bytes": n_bytes})
        timeline.append(rec)
        measured[term] = float(rec["enforced_s"] or 0.0)
    return measured, timeline


# ----------------------------------------------------------------- report ---

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-gpus", type=int, default=8)
    ap.add_argument("--spec", default="specs/h100_rack_8node.json")
    ap.add_argument("--peak-tflops", type=float, default=989.0)
    ap.add_argument("--mem-gb", type=float, default=80.0)
    ap.add_argument("--out", default="experiments/gpu-sim-3v6d.4")
    ap.add_argument("--limit", type=int, default=0, help="measure only the top N analytic configs")
    args = ap.parse_args()

    hw = {"peak_flops": args.peak_tflops * 1e12, "mem_gb": args.mem_gb,
          "fabric": "nvlink4_h100", "spec_path": args.spec}
    model = ps.MODEL
    results, feasible = ps.search(args.n_gpus, hw)
    if not feasible:
        raise SystemExit("no feasible configs")
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    topo_path = out_dir / "topology.bin"
    n_dev, n_links, n_ranks = build_topology(ROOT / args.spec, args.n_gpus, topo_path)
    load_topology(topo_path)                     # refuse to proceed on a bad file
    print(f"topology: {out_dir.relative_to(ROOT)}/{topo_path.name} "
          f"devs={n_dev} links={n_links} ranks={n_ranks}")

    lib = _nccl_lib()
    run_id = f"3v6d4-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    targets = feasible[:args.limit] if args.limit else feasible

    rows = []
    timeline_all = []
    for cfg in targets:
        measured, timeline = measure_config(lib, cfg, hw, model, topo_path, out_dir, run_id)
        timeline_all.extend(timeline)
        model_terms = {"tp": cfg.tp_comm, "cp": cfg.cp_comm, "cp_grad": cfg.cp_grad,
                       "pp": cfg.pp_comm, "dp": cfg.dp_comm}
        terms = {}
        worst_term, worst_pct = None, 0.0
        for term in model_terms:
            m_model = model_terms[term]
            m_sim = measured[term]
            if m_model > 0:
                pct = 100.0 * (m_sim - m_model) / m_model
            else:
                pct = 0.0 if m_sim == 0 else float("inf")
            terms[term] = {"model_s": m_model, "sim_s": m_sim, "delta_pct": pct}
            if abs(pct) > abs(worst_pct):
                worst_term, worst_pct = term, pct
        comm_model = sum(model_terms.values())
        comm_sim = sum(measured.values())
        step_sim = cfg.compute + comm_sim
        rows.append({
            "config": tag(cfg), "tp": cfg.tp, "pp": cfg.pp, "cp": cfg.cp,
            "dp": cfg.dp, "zero": cfg.zero,
            "compute_s": cfg.compute, "model_step_s": cfg.step_sum,
            "comm_model_s": comm_model, "comm_sim_s": comm_sim,
            "step_sim_s": step_sim, "terms": terms,
            "diverging_term": worst_term, "diverging_pct": worst_pct,
        })
        print(f"  {tag(cfg):>22}  model={cfg.step_sum * 1e3:8.3f}ms  "
              f"sim={step_sim * 1e3:8.3f}ms  worst={worst_term}({worst_pct:+.1f}%)")

    rows.sort(key=lambda r: r["step_sim_s"])
    analytic_order = [tag(c) for c in feasible[:len(rows)]]
    sim_order = [r["config"] for r in rows]
    winner = rows[0]

    print("\n=== ranking (simulated step time) ===")
    for i, r in enumerate(rows[:12], 1):
        print(f"{i:2d}. {r['config']:>22} sim={r['step_sim_s'] * 1e3:8.3f}ms "
              f"model={r['model_step_s'] * 1e3:8.3f}ms  comm_model={r['comm_model_s'] * 1e3:7.3f} "
              f"comm_sim={r['comm_sim_s'] * 1e3:7.3f}  worst={r['diverging_term']}({r['diverging_pct']:+.1f}%)")

    # (a) does the analytic winner keep rank 1 when comm comes from the fabric?
    print(f"\nanalytic winner: {analytic_order[0]}   simulated winner: {sim_order[0]}")
    print(f"(a) winner reproduced: {sim_order[0] == analytic_order[0]}")

    # (b) margin between the top two under each ordering
    def margin(values):
        a, b = values[0], values[1]
        base = float(a) if not isinstance(a, dict) else a["step_sim_s"]
        other = float(b) if not isinstance(b, dict) else b["step_sim_s"]
        return 100.0 * (other - base) / base

    m_model = margin([c.step_sum for c in feasible[:2]])
    m_sim = margin(rows[:2])
    print(f"(b) top-2 margin: model {m_model:.2f}%  sim {m_sim:.2f}%  "
          f"pair={analytic_order[0]} vs {analytic_order[1]}")
    if m_model < 5.0:
        verdict = "CONFIRMED" if sim_order[0] == analytic_order[0] else "OVERTURNED"
        print(f"(b) pair with analytic margin <5%: {verdict} by the simulated measurement")
    else:
        verdict = "NO_CLOSE_PAIR"

    summary = {
        "n_gpus": args.n_gpus, "spec": args.spec, "world": n_ranks,
        "topology_sha256": __import__("hashlib").sha256(topo_path.read_bytes()).hexdigest(),
        "rows": rows, "analytic_order": analytic_order, "sim_order": sim_order,
        "winner_reproduced": sim_order[0] == analytic_order[0],
        "top2_margin_model_pct": m_model, "top2_margin_sim_pct": m_sim,
        "close_pair_verdict": verdict,
        "timeline": str((out_dir / "timeline.jsonl").relative_to(ROOT)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(out_dir / "timeline.jsonl", "w") as fh:
        for rec in timeline_all:
            fh.write(json.dumps(rec) + "\n")
    print(f"\nwrote {out_dir.relative_to(ROOT)}/summary.json and timeline.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
