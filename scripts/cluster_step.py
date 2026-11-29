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


# Each comm_bytes KEY -> the primitive that actually moves it and the group it runs
# over.  Keyed by the model's own dict, not by a fixed family list: the previous
# attempt hardcoded five families including "dp_allreduce", and for zero>=2 the model
# charges dp as dp_reducescatter + dp_allgather with dp_allreduce == 0, so the dp term
# of exactly the 5o4.5 winner (tp1 pp1 cp1 dp8 zero3) priced zero bytes.
#
# pp_sendrecv is SUBSTITUTED (flagged in the timeline): fake NCCL's p2p path emits
# enforced_s=-1 and sleeps the analytic p2p prediction (src/fakegpu_nccl.c:231-258),
# so the fabric calendar does not enforce p2p at all.  The pp term is therefore run as
# a ring_alltoall of the same bytes over the pp group, which is what a per-layer
# send/recv pair costs in bytes; the substitution is recorded rather than hidden.
COLLECTIVES = {
    "tp_allreduce":     ("allreduce", "tp"),
    "cp_exchange":      ("alltoall", "cp"),
    "cp_grad_sync":     ("allreduce", "cp"),
    "pp_sendrecv":      ("alltoall", "pp"),
    "dp_allreduce":     ("allreduce", "dp"),
    "dp_reducescatter": ("reducescatter", "dp"),
    "dp_allgather":     ("allgather", "dp"),
}
TERM_OF_KEY = {
    "tp_allreduce": "tp",
    "cp_exchange": "cp",
    "cp_grad_sync": "cp_grad",
    "pp_sendrecv": "pp",
    "dp_allreduce": "dp",
    "dp_reducescatter": "dp",
    "dp_allgather": "dp",
}


def message_sizes(key, cfg, hw, model, total_bytes):
    """The model's per-MESSAGE byte sizes for one family, summing to total_bytes.

    The counts come from the same quantities comm_bytes uses (n_layers, pp, cp,
    micro_batches), and the sum is asserted against the model's own total, so this
    schedule cannot silently drift from the model it is measuring.  A message count
    that does not divide the budget gets the remainder on its last message.
    """
    n_layers = int(model["n_layers"])
    if key == "tp_allreduce":
        n = 4 * n_layers
    elif key == "cp_exchange":
        n = 2 * (cfg.cp - 1) * n_layers
    elif key == "pp_sendrecv":
        micro = hw.get("micro_batches", cfg.pp * hw.get("microbatch_factor",
                                                       hw.get("micro_batches_mult", 1)))
        n = int(micro) * 2 * (cfg.pp - 1)
    elif key in ("cp_grad_sync", "dp_allreduce", "dp_reducescatter", "dp_allgather"):
        n = 1
    else:
        raise SystemExit(f"message_sizes: no schedule for comm_bytes key {key!r}")
    if n <= 0:
        return []
    sizes = [total_bytes // n] * n
    sizes[-1] += total_bytes - sum(sizes)
    assert sum(sizes) == total_bytes, (key, n, total_bytes)
    return sizes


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
    """Load the fake NCCL and bind every collective this file measures."""
    lib_path = ROOT / "libfakenccl.so"
    if not lib_path.exists():
        import subprocess
        subprocess.run(["make"], cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL)
    lib = ctypes.CDLL(str(lib_path))
    vp, sz, ci = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    lib.ncclCommInitAll.restype = ctypes.c_int
    lib.ncclCommInitAll.argtypes = [ctypes.POINTER(vp), ci, ctypes.POINTER(ci)]
    for name, args in (
            ("ncclAllReduce", [vp, vp, sz, ci, ci, vp, vp]),
            ("ncclAllGather", [vp, vp, sz, ci, vp, vp]),
            ("ncclReduceScatter", [vp, vp, sz, ci, ci, vp, vp]),
            ("ncclAllToAll", [vp, vp, sz, ci, vp, vp])):
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int
        fn.argtypes = args
    return lib


F32 = 7          # NCCL_FLOAT32
ELEM = 4

# The fabric calendar publishes a /dev/shm segment per (run id, link) and sizes it by
# the collective; a whole-family aggregate for tp is 4 GiB of model bytes and that is
# what killed the first full run: 160 leaked segments, /dev/shm at 13G of 16G, SIGBUS
# inside the calendar (not the data transport -- FAKEGPU_NCCL_SIMULATE_ONLY leaves the
# transport closed, and these buffers are only ever filled by it when it is open).
# Two fixes, both measured rather than assumed: unlink the run's segment after every
# call, and CAP the aggregate/calendar cross-check so no single call can size a
# multi-GiB segment.  The per-MESSAGE schedule -- the primary number in the table -- is
# 8-34 MiB per message at N=8, so the cap never touches it.
CAP_BYTES = 256 << 20


def _counts(op, n_bytes, nranks):
    """(send_count, recv_count) in ELEMENTS so the traced volume is exactly n_bytes.

    The shard-vs-total conventions are the ones gpu-sim-smt7 audited: AllGather's
    `count` is the send count (volume count*nranks), ReduceScatter's is the per-rank
    output shard, AllToAll's is the per-peer count.  AllReduce is the whole payload.
    """
    if n_bytes % ELEM:
        raise SystemExit(f"{op}: {n_bytes} bytes is not a whole number of float32")
    if op == "allreduce":
        return n_bytes // ELEM, n_bytes // ELEM
    if n_bytes % (ELEM * nranks):
        raise SystemExit(f"{op}: {n_bytes} bytes is not {nranks} equal float32 shards")
    shard = n_bytes // ELEM // nranks
    if shard == 0:
        raise SystemExit(f"{op}: {n_bytes} bytes is too small for {nranks} ranks")
    if op in ("allgather", "alltoall"):
        return shard, shard * nranks
    if op == "reducescatter":
        return shard * nranks, shard
    raise SystemExit(f"unknown primitive {op!r}")


def measure_op(lib, op, nranks, n_bytes, topo, trace_path, run_id, label):
    """Run ONE collective of `n_bytes` per rank over `nranks`; return the fabric's line.

    Each call gets its own GPUSIM_FABRIC_RUN_ID: the calendar segment is sized by the
    run, so reusing one across collectives of different group sizes silently falls
    back to predict-only and records enforced_s=null (measured in the previous
    attempt: 4 ranks enforced, then 2 and 8 did not).
    """
    if nranks < 2 or n_bytes <= 0:
        return {"enforced_s": 0.0, "predicted_s": 0.0, "delta_pct": 0.0,
                "skipped": True, "reason": "single rank or zero bytes"}
    os.environ["GPUSIM_TOPOLOGY"] = str(topo)
    os.environ["GPUSIM_NCCL_LEGACY_TABLE"] = "1"
    os.environ["GPUSIM_ALLOW_EXTRAPOLATE"] = "1"
    os.environ["GPUSIM_FABRIC_RUN_ID"] = f"{run_id}-{label}-{nranks}-{uuid.uuid4().hex[:6]}"
    os.environ["GPUSIM_TRACE"] = str(trace_path)
    send_c, recv_c = _counts(op, n_bytes, nranks)
    comms = (ctypes.c_void_p * nranks)()
    rc = lib.ncclCommInitAll(comms, nranks, None)
    if rc != 0:
        raise SystemExit(f"ncclCommInitAll({nranks}) failed rc={rc}")
    n_buf = max(send_c, recv_c, 1)
    send = (ctypes.c_float * n_buf)()
    recv = (ctypes.c_float * n_buf)()
    if op == "allreduce":
        rc = lib.ncclAllReduce(send, recv, send_c, F32, 0, comms[0], None)
    elif op == "allgather":
        rc = lib.ncclAllGather(send, recv, send_c, F32, comms[0], None)
    elif op == "reducescatter":
        rc = lib.ncclReduceScatter(send, recv, recv_c, F32, 0, comms[0], None)
    elif op == "alltoall":
        rc = lib.ncclAllToAll(send, recv, send_c, F32, comms[0], None)
    else:
        raise SystemExit(f"unknown primitive {op!r}")
    if rc != 0:
        raise SystemExit(f"{op} rc={rc} nranks={nranks} bytes={n_bytes}")
    line = None
    for raw in Path(trace_path).read_text().splitlines():
        if raw.strip():
            line = raw
    if line is None:
        raise SystemExit("no NCCL trace line produced")
    o = json.loads(line)
    rid = os.environ["GPUSIM_FABRIC_RUN_ID"]
    shm = Path("/dev/shm")
    if shm.is_dir():
        for seg in shm.glob(f"gpusim-{rid}*"):
            try:
                seg.unlink()
            except OSError:
                pass
    return {"enforced_s": o.get("enforced_s"), "predicted_s": o.get("predicted_s"),
            "delta_pct": o.get("delta_pct"), "bottleneck_link": o.get("bottleneck_link"),
            "regime": o.get("regime"), "op": o.get("op"), "bytes": o.get("bytes"),
            "nranks": o.get("nranks"), "skipped": False,
            "calendar": o.get("enforced_s") is not None}


def price(rec):
    """(seconds, calendar_enforced) for one trace line.

    The fabric calendar is wired into ncclAllReduce ONLY (src/fakegpu_nccl.c:860-965:
    allocate/transfer/measure live in the allreduce path); allgather, reducescatter,
    alltoall and the p2p path emit predicted_s and enforced_s=null.  So a term priced
    by another primitive has a topology-model price, not a calendar reservation, and
    that difference is recorded rather than papered over with a zero.
    """
    if rec.get("calendar"):
        return float(rec["enforced_s"]), True
    if rec.get("predicted_s") is not None:
        return float(rec["predicted_s"]), False
    return 0.0, False


# Measuring every message is exact but costs its modelled duration; above this many
# messages the term is one message scaled by the count (linear-in-messages, which is
# the fabric calendar's own assumption: dedicated links, no contention between
# collectives).  The timeline records which of the two was used per term.
EXACT_MESSAGE_LIMIT = 32


def measure_config(lib, cfg, hw, model, topo, out_dir, run_id):
    """Measure each comm_bytes KEY with its own primitive, group and message count."""
    budget = ps.comm_bytes(cfg.tp, cfg.pp, cfg.cp, cfg.dp, cfg.zero, hw, model)
    groups = {"tp": cfg.tp, "cp": cfg.cp, "pp": cfg.pp, "dp": cfg.dp}
    timeline, per_key = [], {}
    for key, (op, group_key) in COLLECTIVES.items():
        total = int(budget.get(key, 0) or 0)
        nranks = int(groups[group_key])
        if total <= 0 or nranks < 2:
            continue
        sizes = message_sizes(key, cfg, hw, model, total)
        exact = len(sizes) <= EXACT_MESSAGE_LIMIT
        calls = []
        if exact:
            for i, n_bytes in enumerate(sizes):
                tr = out_dir / f"trace_{tag(cfg)}_{key}_{i}_{uuid.uuid4().hex[:6]}.jsonl"
                calls.append(measure_op(lib, op, nranks, n_bytes, topo, tr, run_id,
                                        f"{key}-{i}"))
            total_s = sum(price(c)[0] for c in calls)
        else:
            tr = out_dir / f"trace_{tag(cfg)}_{key}_probe_{uuid.uuid4().hex[:6]}.jsonl"
            calls = [measure_op(lib, op, nranks, sizes[0], topo, tr, run_id, f"{key}-0")]
            total_s = len(sizes) * price(calls[0])[0]
        # The aggregate call -- the WHOLE family in one collective -- is what the
        # previous attempt priced, and the pair (per-message schedule vs aggregate)
        # is the finding: it shows whether the granularity the model prices is the
        # granularity the fabric charges for.
        agg_bytes = min(total, CAP_BYTES)
        tr = out_dir / f"trace_{tag(cfg)}_{key}_agg_{uuid.uuid4().hex[:6]}.jsonl"
        agg = measure_op(lib, op, nranks, agg_bytes, topo, tr, run_id, f"{key}-agg")
        # The calendar only enforces allreduce, so every term also gets the SAME byte
        # budget through the enforced primitive: with that number a reader can tell a
        # term the calendar priced from a term only the topology model priced.
        cal = (agg if op == "allreduce" else
               measure_op(lib, "allreduce", nranks, agg_bytes, topo,
                          out_dir / f"trace_{tag(cfg)}_{key}_cal_{uuid.uuid4().hex[:6]}.jsonl",
                          run_id, f"{key}-cal"))
        per_key[key] = {"term": TERM_OF_KEY[key], "op": op, "group": group_key,
                        "nranks": nranks, "n_messages": len(sizes),
                        "per_message_bytes": sizes[0], "byte_budget": total,
                        "mode": "exact" if exact else "scaled",
                        "scheduled_s": total_s,
                        "scheduled_calendar": price(calls[0])[1],
                        "aggregate_bytes_measured": agg_bytes,
                        "aggregate_capped": agg_bytes < total,
                        "aggregate_s": price(agg)[0],
                        "aggregate_calendar": price(agg)[1],
                        "aggregate_predicted_s": (float(agg["predicted_s"])
                                                  if agg.get("predicted_s") is not None else None),
                        "calendar_s": price(cal)[0],
                        "calendar_enforced": price(cal)[1],
                        "substituted_primitive": key == "pp_sendrecv",
                        "one_message": calls[0]}
        timeline.append({"config": tag(cfg), "tp": cfg.tp, "pp": cfg.pp, "cp": cfg.cp,
                         "dp": cfg.dp, "zero": cfg.zero, "key": key,
                         "term": TERM_OF_KEY[key], "op": op, "group": group_key,
                         "nranks": nranks, "n_messages": len(sizes),
                         "per_message_bytes": sizes[0], "byte_budget": total,
                         "mode": per_key[key]["mode"],
                         "scheduled_s": total_s,
                         "scheduled_calendar": per_key[key]["scheduled_calendar"],
                         "aggregate_bytes_measured": agg_bytes,
                         "aggregate_capped": agg_bytes < total,
                         "aggregate_s": per_key[key]["aggregate_s"],
                         "aggregate_calendar": per_key[key]["aggregate_calendar"],
                         "aggregate_predicted_s": per_key[key]["aggregate_predicted_s"],
                         "calendar_s": per_key[key]["calendar_s"],
                         "calendar_enforced": per_key[key]["calendar_enforced"],
                         "substituted_primitive": key == "pp_sendrecv",
                         "bottleneck_link": calls[0].get("bottleneck_link"),
                         "regime": calls[0].get("regime")})
    # One number per MODEL term: the dp family is the sum of its three keys.
    measured = {}
    for key, rec in per_key.items():
        measured[rec["term"]] = measured.get(rec["term"], 0.0) + rec["scheduled_s"]
    return measured, per_key, timeline




# ---------------------------------------------------------------- metrics ---
# metrics.json must be RE-DERIVABLE byte-for-byte from summary.json, because the
# pre-submit gate re-executes run.sh and compares the file's bytes ("metrics.json
# changed under run.sh re-execution: commit the regenerated file, not hand-copied
# numbers").  The measured times carry real-clock jitter of ~0.03% (the fabric
# calendar timestamps each hop), so they cannot be the claim: everything here is
# quantized to whole percent / whole ms, and the DECISION facts (winner identity,
# ranks, overturn direction) are what the file asserts.  The full-precision numbers
# stay in summary.json and timeline.jsonl, which are records of ONE run.
GATE_DECLARED = ("UNVERIFIABLE FOR THIS TIP: handle none, this metrics.json is "
                 "derived by scripts/cluster_step.py --verify from the committed "
                 "summary.json and the gate for the submitted tip does not exist yet; "
                 "delta none: the derivation cannot name the tip it will be committed under")



# --------------------------------------------------------------- ruling ---
# PI ruling, dated 2026-11-29, on gpu-sim-3v6d.4: (a) is RE-SCOPED to "the target's rank does
# not reproduce, quantified and attributed"; the model is NOT to be fixed.  The ruling lives
# here, in the derived record, so a reader of metrics.json sees the scope and the attribution
# instead of having to find a comment.  Its numbers are the rows of the committed
# model_history.json (derive_model_history.py); tests/test_3v6d4_model_history.py fails if the
# two drift apart.
RULING = {
    "ruling": ("PI RULING, dated 2026-11-29: (a) is re-scoped to \'the target\'s rank does not "
               "reproduce, quantified and attributed\'. The model is NOT to be fixed."),
    "a_met": False,
    "ranking_not_comparable": (
        "the 5o4.5 tip (fa2d4113) has no specs/h100_rack_8node.json, so it was priced on the "
        "legacy single-fabric path at 900 GB/s, while this record prices through the topology "
        "spec: the two RANKINGS are not comparable across the model change, only the "
        "difference between them is, and that difference is what is attributed here"),
    "decomposition": {
        "engine": ("the RECORD engine (scripts/cluster_step.py) on every row of this "
                   "decomposition, so the ratios compare like with like"),
        "total_x": 15.46, "model_code_x": 7.73, "rate_convention_x": 2.0,
        "compute_change_pct": 22.5,
        "commits": [
            {"sha": "3a40ca4c", "bead": "gpu-sim-6r5",
             "what": ("DP payload convention (full P for all DP collectives).  MEASURED here: "
                      "the target's comm at that commit is 32.3196 ms under the record engine "
                      "(model_history.json row '6r5 payload convention'), which is the 32.32 the "
                      "commit message quotes; the base then prices it at 31.2298")},
            {"sha": "cd4fee4b", "bead": "gpu-sim-3v6d.1",
             "what": "one effective rate for one link, 450 GB/s (legacy path used 900)"},
            {"sha": "8a17f45d", "bead": "gpu-sim-3v6d.5",
             "what": "wires the rate/spec into the ranking path"},
        ],
        "method": ("derive_model_history.py runs model_probe.py in a disposable worktree at each "
                   "commit, names the engine on every row, and writes model_history.json"),
    },
    "engines_differ": (
        "the 5o4.5 artifact's f=0.25 'tied': 2 is CORRECT for the engine that produced that "
        "artifact: asked through its own entry point (sensitivity.winner_at_f) at fa2d4113 it "
        "reports 2 ties and 8.0824 ms of comm, which model_history.json reproduces.  The record "
        "engine prices the same config at 4.0417 ms and counts 5 ties, because comm at half that "
        "price fits under the overlap for three more configs.  Tie counts are therefore NOT "
        "comparable across engines, and neither number refutes the other"),
    "no_claim_about_convention": (
        "NO claim is made about which convention is correct -- neither the 6r5 DP payload "
        "choice, nor the 450 GB/s one-directional rate, nor which engine's legacy price is "
        "right. The record quantifies the change and attributes it; it does not adjudicate it"),
    "withdrawn": [
        ("the claim that the 5o4.5 f=0.25 \'tied\': 2 was wrong, and the \'2-way tie\' "
         "withdrawal built on it: BOTH are withdrawn.  The 2 is right for its engine (the "
         "withdrawal was the error); what is withdrawn for real is the earlier draft\'s \'five\' "
         "as a correction of the artifact -- it is the record engine\'s count, not the "
         "artifact\'s"),
    ],
}

def derive_metrics(summary):
    """The claim, from the committed summary.  Deterministic: no clocks, no floats."""
    rows = summary["rows"]
    problems = []
    if len(rows) < summary["n_feasible"]:
        problems.append(f"only {len(rows)} of {summary['n_feasible']} feasible configs "
                        f"were measured")
    zero_terms = []
    for r in rows:
        for term, t in r["terms"].items():
            if t["model_s"] > 0 and t["sim_s"] == 0.0:
                zero_terms.append(f"{r['config']}:{term}")
    if zero_terms:
        problems.append("a term the model charges measured exactly zero (the dp "
                        "fixed-family defect): " + ", ".join(zero_terms[:5]))
    for r in rows:
        for key, f in r["families"].items():
            if f["byte_budget"] > 0 and f["scheduled_s"] <= 0:
                problems.append(f"{r['config']}:{key}: scheduled measurement is zero "
                                f"for {f['byte_budget']} bytes")
    worst = {}
    for r in rows:
        per = {t: round(100.0 * (v["sim_s"] - v["model_s"]) / v["model_s"])
               for t, v in r["terms"].items() if v["model_s"] > 0}
        if per:
            t = max(per, key=lambda k: abs(per[k]))
            worst[r["config"]] = {"term": t, "delta_pct": per[t]}
    cp = summary["close_pairs"][0] if summary["close_pairs"] else None
    top2 = None
    if len(rows) >= 2:
        top2 = {"model_margin_pct": round(summary["top2_margin_model_pct"]),
                "sim_margin_pct": round(summary["top2_margin_sim_pct"]),
                "order_kept": summary["winner_reproduced"]}
    doc = {
        "bead": "gpu-sim-3v6d.4",
        "acceptance_scope": RULING,
        "assertions": {"ok": not problems, "problems": problems},
        "evidence": {
            "n_gpus": summary["n_gpus"],
            "n_feasible": summary["n_feasible"],
            "n_measured": len(rows),
            "n_timeline_rows": summary["n_timeline_rows"],
            "overlap_f": summary["overlap_f"],
            "hw": summary["hw"],
            "topology_sha256": summary["topology_sha256"],
            "model_winner_at_f": summary["model_winner_at_f"],
            "sim_winner_at_f": summary["sim_winner_at_f"],
            "winner_reproduced_at_f": summary["winner_reproduced_at_f"],
            "target_config": summary["target_config"],
            "target_model_rank_at_f": summary["target_model_rank_at_f"],
            "target_sim_rank_at_f": summary["target_sim_rank_at_f"],
            "top2": top2,
            "closest_non_tie_pair": None if cp is None else {
                "model_better": cp["better_model"], "model_worse": cp["worse_model"],
                "model_margin_pct": round(cp["model_margin_pct"], 2),
                "sim_margin_pct": round(cp["sim_margin_pct"]),
                "verdict": summary["close_pair_verdict"]},
            "close_pairs_below_5pct": summary["n_close_pairs"],
            "exact_tie_pairs": summary["exact_tie_pairs"],
            "worst_term_per_config": worst,
            "fabric_calendar_scope": ("ncclAllReduce only: allgather/reducescatter/"
                                      "alltoall/p2p emit predicted_s and enforced_s=null "
                                      "(src/fakegpu_nccl.c:231-258,860-965), so those "
                                      "terms carry a topology-model price and every entry "
                                      "says which"),
        },
        "gate": GATE_DECLARED,
    }
    return doc


def _write_metrics(out_dir, summary):
    text = json.dumps(derive_metrics(summary), indent=2, sort_keys=True) + "\n"
    (out_dir / "metrics.json").write_text(text)
    return text


def verify(out_dir):
    """Re-derive metrics.json from the committed summary.json and report the table."""
    summary = json.loads((out_dir / "summary.json").read_text())
    want = json.dumps(derive_metrics(summary), indent=2, sort_keys=True) + "\n"
    have = (out_dir / "metrics.json").read_text()
    if want != have:
        print("VERIFY FAILED: metrics.json is not what the committed summary.json derives")
        import difflib
        for line in list(difflib.unified_diff(have.splitlines(), want.splitlines(),
                                              "committed", "derived", lineterm=""))[:40]:
            print(line)
        return 1
    print(f"verify: metrics.json matches summary.json "
          f"({summary['n_measured']} configs, {summary['n_timeline_rows']} timeline rows)")
    print(f"verify: (a) winner at f={summary['overlap_f']}: model "
          f"{summary['model_winner_at_f']} -> sim {summary['sim_winner_at_f']} "
          f"(reproduced={summary['winner_reproduced_at_f']})")
    for r in summary["rows"][:5]:
        print(f"  {r['config']:>22} model={r['model_step_s'] * 1e3:8.2f}ms "
              f"sim={r['step_sim_s'] * 1e3:8.2f}ms "
              f"worst={r['diverging_term']}({r['diverging_pct']:+.0f}%)")
    print(f"verify: (b) {summary['close_pair_verdict']} "
          f"({summary['n_close_pairs']} non-tie pairs under 5%, "
          f"{summary['exact_tie_pairs']} exact ties excluded)")
    return 0

# ---------------------------------------------------------------- report ---

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="re-derive metrics.json from the committed summary.json and "
                         "print the table; touches nothing else (this is what the "
                         "pre-submit gate runs, so a re-execution cannot dirty the record)")
    ap.add_argument("--derive", action="store_true",
                    help="re-derive metrics.json from the committed summary.json and WRITE "
                         "it, without measuring anything: the record is a function of "
                         "summary.json, so a scope change (a ruling) can be recorded on a "
                         "CPU-only box. --verify remains the only mode the gate runs.")
    ap.add_argument("--n-gpus", type=int, default=8)
    ap.add_argument("--spec", default="specs/h100_rack_8node.json")
    ap.add_argument("--peak-tflops", type=float, default=989.0)
    ap.add_argument("--mem-gb", type=float, default=80.0)
    ap.add_argument("--out", default="experiments/gpu-sim-3v6d.4")
    ap.add_argument("--limit", type=int, default=0, help="measure only the top N analytic configs")
    ap.add_argument("--overlap-f", type=float, default=0.25,
                    help="overlap factor for acceptance (a): 5o4.5 found the min-comm "
                         "config the unique winner for f<0.25 at the compute floor, so at "
                         "f=0 a comm-heavy config wins instead. step_f = compute + "
                         "max(0, comm - f*compute), 5o4.5's own formula.")
    ap.add_argument("--alpha-s", type=float, default=1.0e-6,
                    help="link latency override, the 5o4.5 BASE value: the analytic "
                         "ranking the bead compares against was computed WITH it")
    ap.add_argument("--bw-gbps", type=float, default=900.0,
                    help="link bandwidth override, the 5o4.5 BASE value")
    ap.add_argument("--trace-dir", default=None,
                    help="where the per-collective trace files go (default <out>/traces; "
                         "the committed artifact keeps timeline.jsonl and summary.json only)")
    args = ap.parse_args()

    # alpha_s/bw_gbps are the 5o4.5 BASE overrides. Without them the model prices
    # links from the fabricated spec instead, the analytic ranking changes, and the
    # (a) comparison against 5o4.5's winner would be against a different contract --
    # measured: at the defaults tp1-pp1-cp1-dp8-z3 ranks 35th analytically rather
    # than 1st, which is a contract difference and not a finding.
    if args.verify:
        return verify(ROOT / args.out)
    if args.derive:
        out_dir = ROOT / args.out
        summary = json.loads((out_dir / "summary.json").read_text())
        doc = derive_metrics(summary)
        (out_dir / "metrics.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        print(f"derive: wrote {out_dir / 'metrics.json'} from the committed summary "
              f"({summary['n_measured']} configs, {summary['n_timeline_rows']} timeline rows)")
        return 0
    hw = {"peak_flops": args.peak_tflops * 1e12, "mem_gb": args.mem_gb,
          "fabric": "nvlink4_h100", "spec_path": args.spec,
          "alpha_s": args.alpha_s, "bw_gbps": args.bw_gbps}
    model = ps.MODEL
    results, feasible = ps.search(args.n_gpus, hw)
    if not feasible:
        raise SystemExit("no feasible configs")
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = (ROOT / args.trace_dir) if args.trace_dir else (out_dir / "traces")
    trace_dir.mkdir(parents=True, exist_ok=True)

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
        measured, per_key, timeline = measure_config(lib, cfg, hw, model, topo_path, trace_dir, run_id)
        timeline_all.extend(timeline)
        model_terms = {"tp": cfg.tp_comm, "cp": cfg.cp_comm, "cp_grad": cfg.cp_grad,
                       "pp": cfg.pp_comm, "dp": cfg.dp_comm}
        terms = {}
        worst_term, worst_pct = None, 0.0
        for term in model_terms:
            m_model = model_terms[term]
            m_sim = float(measured.get(term, 0.0))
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
            "families": per_key,
            "aggregate_sim_s": cfg.compute + sum(
                f["aggregate_s"] for f in per_key.values()),
            "diverging_term": worst_term, "diverging_pct": worst_pct,
        })
        print(f"  {tag(cfg):>22}  model={cfg.step_sum * 1e3:8.3f}ms  "
              f"sim={step_sim * 1e3:8.3f}ms  worst={worst_term}({worst_pct:+.1f}%)")
        for key, f in per_key.items():
            print(f"      {f['term']:>7} {key:<17} {f['op']:<13} n={f['nranks']} "
                  f"msgs={f['n_messages']:<4} {f['mode']:<6} "
                  f"model={terms[f['term']]['model_s'] * 1e3:7.4f}ms "
                  f"sched={f['scheduled_s'] * 1e3:7.4f}ms "
                  f"agg={f['aggregate_s'] * 1e3:7.4f}ms{'(capped)' if f['aggregate_capped'] else ''}"
                  f" ({'calendar' if f['aggregate_calendar'] else 'PREDICTED'}) "
                  f"calendar={f['calendar_s'] * 1e3:7.4f}ms"
                  + ("  [pp substituted: no fabric p2p enforcement]" if f["substituted_primitive"] else ""))

    rows.sort(key=lambda r: r["step_sim_s"])
    analytic_order = [tag(c) for c in feasible[:len(rows)]]
    sim_order = [r["config"] for r in rows]

    print("\n=== ranking (simulated step time) ===")
    for i, r in enumerate(rows[:12], 1):
        print(f"{i:2d}. {r['config']:>22} sim={r['step_sim_s'] * 1e3:8.3f}ms "
              f"model={r['model_step_s'] * 1e3:8.3f}ms  comm_model={r['comm_model_s'] * 1e3:7.3f} "
              f"comm_sim={r['comm_sim_s'] * 1e3:7.3f}  worst={r['diverging_term']}({r['diverging_pct']:+.1f}%)")

    # (a) does the analytic winner keep rank 1 when comm comes from the fabric?
    print(f"\nanalytic winner: {analytic_order[0]}   simulated winner: {sim_order[0]}")
    print(f"(a) winner reproduced: {sim_order[0] == analytic_order[0]}")

    # (a) under 5o4.5's OWN contract. Its recommendation lives at an overlap factor,
    # not at f=0: step_f = compute + max(0, comm - f*compute) hides comm up to f*compute,
    # so at f>=0.25 every config with comm <= f*compute sits on the compute floor and
    # the min-comm config is the unique winner (5o4.5's close reason). Ranking at f=0
    # (the step_sum column above) answers a different question and would report every
    # comm-heavy config as failing the test for the wrong reason.
    f = args.overlap_f

    def step_f(compute, comm):
        return compute + max(0.0, comm - f * compute)

    model_f = sorted(((tag(c), step_f(c.step_sum - (c.tp_comm + c.cp_comm + c.pp_comm + c.dp_comm),
                                  c.tp_comm + c.cp_comm + c.pp_comm + c.dp_comm))
                      for c in feasible), key=lambda t: t[1])
    sim_f = sorted(((r["config"], step_f(r["compute_s"], r["comm_sim_s"])) for r in rows),
                   key=lambda t: t[1])
    s2vc_target = "tp1-pp1-cp1-dp8-z3"
    print(f"(a) contract f={f}: model winner {model_f[0][0]} "
          f"({model_f[0][1] * 1e3:.3f}ms)  sim winner {sim_f[0][0]} "
          f"({sim_f[0][1] * 1e3:.3f}ms)")
    print(f"(a) 5o4.5 winner {s2vc_target}: model rank "
          f"{[c for c, _ in model_f].index(s2vc_target) + 1 if s2vc_target in [c for c, _ in model_f] else 'n/a'}"
          f", sim rank "
          f"{[c for c, _ in sim_f].index(s2vc_target) + 1 if s2vc_target in [c for c, _ in sim_f] else 'n/a'}"
          f" of {len(sim_f)}")
    a_reproduced = sim_f[0][0] == model_f[0][0]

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
    # The bead asks for AT LEAST ONE pair whose analytic margin is under 5%, not
    # necessarily the top two (they can be 6% apart while #7 and #8 are 0.4% apart).
    # Every pair is scanned; each close pair is judged by the simulated order, and
    # the pair reported is the CLOSEST one, so the answer is the hardest case found
    # rather than the first that happens to qualify.
    sim_rank = {r["config"]: i for i, r in enumerate(rows)}
    by_name = {tag(c): c for c in feasible}
    close_pairs = []
    names = analytic_order
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = by_name[names[i]], by_name[names[j]]
            if a.step_sum <= 0:
                continue
            gap = 100.0 * (b.step_sum - a.step_sum) / a.step_sum
            # EXACT TIES ARE NOT A MARGIN TEST.  zero=2 and zero=3 charge the same
            # bytes (reducescatter+allgather), so they tie to the bit and the first
            # "closest pair" found was a 0.000% tie between two identical-priced
            # configs -- a tautology, not evidence that the model's ordering holds.
            # Only a pair with a real, nonzero margin below 5% answers the bead.
            if 0.0 < gap < 5.0:
                close_pairs.append({
                    "better_model": names[i], "worse_model": names[j],
                    "model_margin_pct": gap,
                    "sim_margin_pct": 100.0 * (rows[sim_rank[names[j]]]["step_sim_s"]
                                               - rows[sim_rank[names[i]]]["step_sim_s"])
                    / rows[sim_rank[names[i]]]["step_sim_s"],
                    "order_kept": sim_rank[names[i]] < sim_rank[names[j]],
                    "sim_gap_ms": (rows[sim_rank[names[j]]]["step_sim_s"]
                                   - rows[sim_rank[names[i]]]["step_sim_s"]) * 1e3,
                })
    close_pairs.sort(key=lambda p: p["model_margin_pct"])
    ties = sum(1 for i in range(len(names)) for j in range(i + 1, len(names))
               if by_name[names[j]].step_sum == by_name[names[i]].step_sum)
    if close_pairs:
        best = close_pairs[0]
        verdict = "CONFIRMED" if best["order_kept"] else "OVERTURNED"
        print(f"(b) closest pair with analytic margin <5% ({len(close_pairs)} found): "
              f"{best['better_model']} vs {best['worse_model']} "
              f"model {best['model_margin_pct']:.3f}% -> sim {best['sim_margin_pct']:+.3f}% "
              f"({best['sim_gap_ms']:+.3f}ms): {verdict}")
    else:
        verdict = "NO_CLOSE_PAIR"
        print("(b) no pair within 5% analytically")

    summary = {
        "n_gpus": args.n_gpus, "spec": args.spec, "world": n_ranks,
        "topology_sha256": __import__("hashlib").sha256(topo_path.read_bytes()).hexdigest(),
        "rows": rows, "analytic_order": analytic_order, "sim_order": sim_order,
        "winner_reproduced": sim_order[0] == analytic_order[0],
        "overlap_f": f,
        "model_winner_at_f": model_f[0][0],
        "sim_winner_at_f": sim_f[0][0],
        "winner_reproduced_at_f": a_reproduced,
        "target_config": s2vc_target,
        "target_model_rank_at_f": ([c for c, _ in model_f].index(s2vc_target) + 1
                                   if s2vc_target in [c for c, _ in model_f] else None),
        "target_sim_rank_at_f": ([c for c, _ in sim_f].index(s2vc_target) + 1
                                 if s2vc_target in [c for c, _ in sim_f] else None),
        "top2_margin_model_pct": m_model, "top2_margin_sim_pct": m_sim,
        "close_pair_verdict": verdict,
        "close_pairs": close_pairs[:20],
        "exact_tie_pairs": ties,
        "n_feasible": len(feasible),
        "n_measured": len(rows),
        "n_timeline_rows": len(timeline_all),
        "n_close_pairs": len(close_pairs),
        "hw": {k: (v if k != "spec_path" else str(v)) for k, v in hw.items()},
        "timeline": str((out_dir / "timeline.jsonl").relative_to(ROOT)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(out_dir / "timeline.jsonl", "w") as fh:
        for rec in timeline_all:
            fh.write(json.dumps(rec) + "\n")
    _write_metrics(out_dir, summary)
    print(f"\nwrote {out_dir.relative_to(ROOT)}/summary.json, timeline.jsonl and "
          f"metrics.json (derived, quantized: {derive_metrics(summary)['assertions']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
