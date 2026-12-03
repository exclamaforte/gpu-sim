"""gpu-sim-m3d.3: link/collective cost model (pure Python)."""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DTYPE_BYTES = {
    "int8": 1, "uint8": 1, "char": 1, "byte": 1,
    "int16": 2, "uint16": 2, "float16": 2, "half": 2, "bfloat16": 2,
    "int32": 4, "uint32": 4, "float32": 4, "float": 4, "int": 4,
    "int64": 8, "uint64": 8, "float64": 8, "double": 8, "long": 8,
}

ALGORITHMS = {"ring_allreduce", "ring_allgather", "ring_reduce_scatter",
               "tree_bcast", "ring_alltoall"}


def _load_spec(path: str) -> Any:
    # reuse spec validator if available
    try:
        from epic_cluster.spec import validate, load
        return load(path)
    except Exception:
        # fallback: parse json only
        with open(path) as f:
            return json.load(f)


_DEV_INDEX_CACHE = {}
_ADJ_CACHE = {}

def _dev_index(spec: Any) -> Dict[Tuple[str, Any], int]:
    """Vertex ids for the path search: every device, then every SWITCH (gpu-sim-vg7i).

    A switch is a vertex, not an implied corner: `resolve_switches` (epic_cluster/fabric_spec.py) has already
    derived its links' bandwidth and shared groups, so the search below prices a spine-leaf the same way it
    prices a GPU-to-GPU link. Devices come first so an existing spec's indices are unchanged; a spec without
    `switches` produces exactly the old index.
    """
    out: Dict[Tuple[str, Any], int] = {}
    idx = 0
    for node in spec["nodes"]:
        for dev in node["devices"]:
            out[(node["name"], dev["id"])] = idx
            idx += 1
    for sw in spec.get("switches") or []:
        out[("switch", sw["name"])] = idx
        idx += 1
    return out


def _endpoint_index(end: Any, dev_idx: Dict[Tuple[str, Any], int]) -> int:
    """One link end -> vertex id. A switch end is named {switch: <name>}; a device end {node, device}."""
    if "switch" in end:
        return dev_idx[("switch", end["switch"])]
    return dev_idx[(end["node"], end["device"])]


def _adjacency(spec: Any, dev_idx: Dict[Tuple[str, Any], int]):
    n = len(dev_idx)
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for li, link in enumerate(spec["links"]):
        a = _endpoint_index(link["a"], dev_idx)
        b = _endpoint_index(link["b"], dev_idx)
        adj[a].append((b, li))
        adj[b].append((a, li))
    return adj


def _shortest_path(adj, link_latency, src, dst):
    """Dijkstra by latency (sum of link latency_us). Returns list of link indices or None."""
    if src == dst:
        return []
    n = len(adj)
    INF = float("inf")
    dist = [INF] * n
    prev = [-1] * n
    prev_link = [-1] * n
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == dst:
            break
        for (v, li) in adj[u]:
            w = link_latency[li]
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                prev_link[v] = li
                heapq.heappush(pq, (nd, v))
    if dist[dst] == INF:
        return None
    links = []
    cur = dst
    while cur != src:
        links.append(prev_link[cur])
        cur = prev[cur]
    links.reverse()
    return links


def _shared_counts(spec: Any) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for link in spec["links"]:
        sg = link["shared_group"]
        if sg is None:
            continue
        counts[sg] = counts.get(sg, 0) + 1
    return counts


def _eff_bw(link: Any, counts: Dict[str, int]) -> float:
    """One-directional link bandwidth, in GB/s.

    gpu-sim-smt8: `bw_gbps` in the spec files is the AGGREGATE BIDIRECTIONAL figure for
    NVLink -- specs/h100_rack.json says so in its own provenance string ("NVLink 4:
    900 GB/s per GPU (aggregate bidirectional)"). Every transfer this model prices (a
    ring phase, a point-to-point send) runs in ONE direction at a time, so the usable
    rate is half of it. Using 900 as a per-direction rate made the spec path exactly 2x
    faster than the calibrated legacy path for the same collective (spec all-reduce
    31.24 ms vs legacy 62.46 ms at dp=8/bf16/8B); 450 GB/s is the figure the legacy
    nccl_cost table had used all along, and with the fix the two paths agree to 0.4%
    (94.12 vs 93.77 ms at N=8/seq 8192).

    The rule itself lives in epic_cluster.topology.effective_bw, which is also
    what emit() writes into the flat binary as `eff_bw_gbps` and therefore what
    fakegpu_nccl.c prices with.  It is DELEGATED to rather than reimplemented:
    when the two copies existed independently, this one halved the bidirectional
    NVLink while the topology copy did not, so the C predictor charged 900 GB/s
    where this model charged 450 (gpu-sim-3v6d.1).
    """
    from epic_cluster import topology as _topology

    return _topology.effective_bw(link, counts)


def _path_bw(links_spec, path_link_ids, counts):
    if not path_link_ids:
        return float("inf")
    return min(_eff_bw(links_spec[li], counts) for li in path_link_ids)


def _path_latency(links_spec, path_link_ids):
    return sum(float(links_spec[li]["latency_us"]) for li in path_link_ids)


def _ring_edges(n: int) -> List[Tuple[int, int]]:
    return [(i, (i + 1) % n) for i in range(n)]


def _tree_edges(n: int) -> List[Tuple[int, int]]:
    # binary tree by index: parent (i-1)//2 -> child i
    edges = []
    for i in range(1, n):
        edges.append(((i - 1) // 2, i))
    return edges


def _logical_edges(algorithm: str, n: int) -> List[Tuple[int, int]]:
    if algorithm in ("ring_allreduce", "ring_allgather", "ring_reduce_scatter", "ring_alltoall"):
        return _ring_edges(n)
    if algorithm == "tree_bcast":
        return _tree_edges(n)
    raise ValueError(f"unknown algorithm {algorithm}")


def _ring_chunk_factor(n: int) -> float:
    """Fraction of S carried by ONE ring transfer in one phase.

    gpu-sim-ggh: drop the n==2 special case. The standard ring formula
    (n-1)/n applies at every n, including n=2 (where it gives 1/2 and
    bf=2*(n-1)/n=1.0). eut committed traces (1.00 at every clean size)
    confirm this. Cited: experiments/gpu-sim-pkb/traces/.
    """
    return (n - 1) / n


def _ring_hops_per_phase(n: int) -> int:
    """Hops a phase takes through the ring: (n-1) for all n >= 2 (the classic
    ring allreduce has n-1 reduce-scatter steps and n-1 allgather steps). At
    n=2 this is 1, matching the observed 2 transfers per direction."""
    return n - 1


def _factor(algorithm: str, n: int) -> float:
    if algorithm == "ring_allreduce":
        # two phases (reduce-scatter, allgather)
        return 2.0 * _ring_chunk_factor(n)
    if algorithm in ("ring_allgather", "ring_reduce_scatter", "ring_alltoall"):
        return (n - 1.0) / n
    if algorithm == "tree_bcast":
        return 1.0
    raise ValueError(f"unknown algorithm {algorithm}")


def _latency_factor(algorithm: str, n: int) -> float:
    if algorithm == "ring_allreduce":
        # two phases, each paying hops_per_phase * alpha
        return 2.0 * _ring_hops_per_phase(n)
    if algorithm in ("ring_allgather", "ring_reduce_scatter", "ring_alltoall"):
        return n
    if algorithm == "tree_bcast":
        return math.log2(n) if n > 1 else 1.0
    raise ValueError(f"unknown algorithm {algorithm}")


def _bw_factor(algorithm: str, n: int) -> float:
    if algorithm == "ring_allreduce":
        return 2.0 * _ring_chunk_factor(n)
    if algorithm in ("ring_allgather", "ring_reduce_scatter", "ring_alltoall"):
        return (n - 1.0) / n
    if algorithm == "tree_bcast":
        return 1.0  # per edge S; log2 handled in latency? Actually bcast: log2(n)*(S/B+alpha)
    raise ValueError(f"unknown algorithm {algorithm}")


FG_FAB_MAX_PAYLOAD = 1 << 20  # 1 MiB, matches include/fakegpu_fabric.h


def _chunk_factor(n: int) -> float:
    """chunk(n): (n-1)/n*S for all n (ggh: no n=2 special case)."""
    return (n - 1) / n


# Measured phase-payload table for n=2 (experiments/gpu-sim-pkb/phase_payload_table.md).
# S (bytes) -> pieces per phase per direction.
# Measured: S=4096 -> P=1; S=65536 -> P=4; S=262144 -> P=4; S>=524288 -> P=8.
_N2_P_TABLE = [(4096, 1), (262144, 4), (2097152, 8)]


def _derived_pieces_per_phase(n: int, S: int) -> int:
    if n == 2:
        for threshold, P in _N2_P_TABLE:
            if S <= threshold:
                return P
        raise ValueError(f"n=2, S={S} outside measured range; no cap-based fallback")
    # n>=3: not yet measured; refuse rather than derive from cap
    raise ValueError(f"n={n} pieces_per_phase not measured; provide explicitly")


def predict(spec: Any, algorithm: str, count: int, dtype: str,
            n_ranks: Optional[int] = None,
            ranks: Optional[List[int]] = None,
            pieces_per_phase: Optional[int] = None,
            timeout_us: Optional[float] = None) -> Dict[str, Any]:
    """Predicted duration for a collective.

    pieces_per_phase (P): number of fabric pieces per logical phase per rank.
    If None (default), P is LOOKED UP from the measured phase-payload table
    (experiments/gpu-sim-pkb/phase_payload_table.md), not derived from the
    fabric's 1 MiB payload cap. For n=2 the measured entries are: 1 at S<=4 KiB,
    4 at 64 KiB <= S <= 256 KiB, 8 at 512 KiB <= S <= 2 MiB. For n>=3 the
    table is unmeasured and _derived_pieces_per_phase raises ValueError (a
    refusal, not a derived number); callers must pass pieces_per_phase explicitly
    or the model refuses. Pass an int to override (recorded in the result as
    pieces_per_phase_override=True).
    With per-isend accounting (pkb candidate A, the operating model), each
    piece pays the link latency, so the latency term scales by P. P depends on
    payload size and the fabric's 1 MiB payload cap (a SIMULATOR constant), so
    alpha (latency_us) is a per-piece charge, not a per-hop network property,
    when P > 1. See gpu-sim-8nt for the fidelity fix that makes alpha a
    per-hop property again.
    """
    override = pieces_per_phase is not None
    if pieces_per_phase is None:
        # derived; n not known yet, placeholder until n resolved below
        pieces_per_phase = 1  # placeholder, resolved after n is known
    if pieces_per_phase < 1:
        pieces_per_phase = 1
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm}")
    dtype = dtype.lower()
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unknown dtype {dtype}")
    S = count * DTYPE_BYTES[dtype]

    spec_ranks = spec.get("ranks", [])
    rank_to_dev = {}
    for r in spec_ranks:
        rank_to_dev[r["rank"]] = (r["node"], r["device"])
    if ranks is not None:
        # explicit rank list: resolve device for each
        if not ranks:
            raise ValueError("ranks list must be non-empty")
        for r in ranks:
            if r not in rank_to_dev:
                raise ValueError(f"rank {r} cannot be placed on spec")
        n = len(ranks)
        n_ranks = n
    else:
        if n_ranks is None:
            n_ranks = len(spec_ranks) if spec_ranks else None
        if not n_ranks or n_ranks < 1:
            raise ValueError("n_ranks must be >= 1")
        n = n_ranks
        # default: first n ranks of spec (legacy)
        ranks = [r["rank"] for r in sorted(spec_ranks, key=lambda x: x["rank"])[:n]]
    # Derive P if not explicitly provided (override).
    if not override:
        S_tmp = count * DTYPE_BYTES[dtype]
        pieces_per_phase = _derived_pieces_per_phase(n, S_tmp)
    if n == 1:
        # trivial
        return {
            "duration_s": 0.0,
            "algorithm": algorithm,
            "bottleneck": {"link_id": None, "kind": None},
            "per_link_bytes": {},
            "regime": "bandwidth",
            "loss_ppm": 0,
            "loss_factor": 1.0,
            "jitter_us": 0.0,
            "jitter_mean_us": 0.0,
            "jitter_sd_us": 0.0,
            "timeout_us": None,
            "deadline_exceed_prob": 0.0,
        }

    # Key on id(spec) but hold a reference to spec so its address cannot be
    # reused by a later freed-and-reallocated object (gpu-sim-wknt hazard fix).
    _key = id(spec)
    if _key not in _DEV_INDEX_CACHE:
        _DEV_INDEX_CACHE[_key] = (_dev_index(spec), spec)
    dev_idx = _DEV_INDEX_CACHE[_key][0]
    if _key not in _ADJ_CACHE:
        _ADJ_CACHE[_key] = (_adjacency(spec, dev_idx), spec)
    adj = _ADJ_CACHE[_key][0]
    links_spec = spec["links"]
    counts = _shared_counts(spec)
    link_latency = [float(l["latency_us"]) for l in links_spec]

    # map rank -> device index. Assume ranks sorted by rank id; device from spec.
    # Build list of device indices in rank order.
    if ranks and all(isinstance(r, int) for r in ranks):
        dev_for_rank = [dev_idx[rank_to_dev[r]] for r in ranks]
    else:
        ranks_sorted = sorted(spec_ranks, key=lambda r: r["rank"]) if spec_ranks else []
        if len(ranks_sorted) >= n:
            dev_for_rank = [dev_idx[(r["node"], r["device"])] for r in ranks_sorted[:n]]
        else:
            dev_for_rank = list(range(n))

    logical_edges = _logical_edges(algorithm, n)

    # For each logical edge compute path
    edge_paths: List[List[int]] = []
    edge_bw: List[float] = []
    edge_lat_us: List[float] = []
    for (u_rank, v_rank) in logical_edges:
        u = dev_for_rank[u_rank]
        v = dev_for_rank[v_rank]
        path = _shortest_path(adj, link_latency, u, v)
        if path is None:
            raise ValueError(f"no path between rank {u_rank} and {v_rank}")
        edge_paths.append(path)
        edge_bw.append(_path_bw(links_spec, path, counts))
        edge_lat_us.append(_path_latency(links_spec, path))

    # worst edge for formula: min bw, then max latency
    worst_bw = min(edge_bw) if edge_bw else float("inf")
    worst_lat_us = max(edge_lat_us) if edge_lat_us else 0.0
    # but for multi-hop test we want the single path's bw/lat; for uniform ring all same.
    # If edges differ, use min bw and corresponding latency? Use the edge with min bw; tie-break max lat.
    worst_idx = 0
    for i in range(1, len(edge_bw)):
        if edge_bw[i] < edge_bw[worst_idx] or (edge_bw[i] == edge_bw[worst_idx] and edge_lat_us[i] > edge_lat_us[worst_idx]):
            worst_idx = i
    B_gbps = edge_bw[worst_idx]
    alpha_s = edge_lat_us[worst_idx] * 1e-6

    _worst_link_spec = links_spec[worst_idx] if worst_idx < len(links_spec) else (links_spec[0] if links_spec else {})
    loss_ppm = int(_worst_link_spec.get("loss_ppm", 0) or 0)
    jitter_us_val = float(_worst_link_spec.get("jitter_us", 0.0) or 0.0)
    if loss_ppm >= 1000000:
        raise ValueError("loss_ppm>=1e6 (p>=1): every transfer dropped; refused (no finite expectation)")

    # bytes per second
    B_Bps = B_gbps * 1e9

    if algorithm == "tree_bcast":
        lf_t = (math.log2(n) if n > 1 else 1.0)
        bw_term = lf_t * S / B_Bps
        lat_term = lf_t * alpha_s * pieces_per_phase
        dur = bw_term + lat_term
        lat_factor = lf_t
    else:
        bf = _bw_factor(algorithm, n)
        lf = _latency_factor(algorithm, n)
        bw_term = bf * S / B_Bps
        lat_term = lf * alpha_s * pieces_per_phase
        dur = bw_term + lat_term

    p_loss = loss_ppm / 1e6 if loss_ppm > 0 else 0.0
    if p_loss >= 1.0:
        loss_factor = float("inf")
    elif p_loss > 0:
        loss_factor = 1.0 / (1.0 - p_loss)
    else:
        loss_factor = 1.0
    if loss_ppm > 0:
        # Loss scales the wire (bandwidth) term only: a retransmitted piece
        # re-traverses the link (paying bandwidth again) but the per-send
        # latency alpha is charged once per attempt, not per retransmit, because
        # the fabric's per-isend accounting (pkb) charges latency per piece
        # regardless of retry. See gpu-sim-5zv AC1.
        dur = bw_term * loss_factor + lat_term

    jitter_mean_us = jitter_us_val / 2.0 if jitter_us_val > 0 else 0.0
    jitter_sd_us = jitter_us_val / (12.0 ** 0.5) if jitter_us_val > 0 else 0.0

    deadline_exceed_prob = 0.0
    if timeout_us is not None and timeout_us > 0 and jitter_us_val > 0:
        base_us = dur * 1e6
        P = pieces_per_phase if pieces_per_phase and pieces_per_phase >= 1 else 1
        bins = 100
        step = jitter_us_val / bins
        dist = [1.0 / bins] * bins
        for _ in range(P - 1):
            new_dist = [0.0] * (bins * (_ + 2))
            for i in range(len(dist)):
                if dist[i] == 0:
                    continue
                for j in range(bins):
                    if i + j < len(new_dist):
                        new_dist[i + j] += dist[i] * (1.0 / bins)
            dist = new_dist
        total_prob = 0.0
        for idx in range(len(dist)):
            jitter_sum_us = idx * step
            if base_us + jitter_sum_us > timeout_us:
                total_prob += dist[idx]
        deadline_exceed_prob = min(1.0, max(0.0, total_prob))

    # per_link_bytes
    per_link_bytes: Dict[int, int] = {}
    f = _factor(algorithm, n)
    per_edge_bytes = int(f * S) if algorithm != "tree_bcast" else S
    if algorithm == "tree_bcast":
        per_edge_bytes = S
    for path in edge_paths:
        for li in path:
            per_link_bytes[li] = per_link_bytes.get(li, 0) + per_edge_bytes

    # bottleneck link id: the physical link on the worst path with min bw (or max lat contribution)
    worst_path = edge_paths[worst_idx]
    if worst_path:
        # bottleneck is the link with min eff bw along that path, tie max latency
        b_link = worst_path[0]
        for li in worst_path[1:]:
            if _eff_bw(links_spec[li], counts) < _eff_bw(links_spec[b_link], counts):
                b_link = li
            elif _eff_bw(links_spec[li], counts) == _eff_bw(links_spec[b_link], counts) and links_spec[li]["latency_us"] > links_spec[b_link]["latency_us"]:
                b_link = li
    else:
        b_link = None

    bottleneck_kind = links_spec[b_link]["kind"] if b_link is not None else None

    # regime
    if dur <= 0:
        regime = "bandwidth"
    else:
        if lat_term > bw_term:
            regime = "latency"
        else:
            regime = "bandwidth"

    return {
        "duration_s": dur,
        "pieces_per_phase": pieces_per_phase,
        "pieces_per_phase_derived": not override,
        "pieces_per_phase_override": override,
        "algorithm": algorithm,
        "bottleneck": {"link_id": b_link, "kind": bottleneck_kind},
        "per_link_bytes": per_link_bytes,
        "regime": regime,
        "loss_ppm": loss_ppm,
        "loss_factor": loss_factor,
        "jitter_us": jitter_us_val,
        "jitter_mean_us": jitter_mean_us,
        "jitter_sd_us": jitter_sd_us,
        "timeout_us": timeout_us,
        "deadline_exceed_prob": deadline_exceed_prob,
        "_debug": {"bw_term": bw_term, "lat_term": lat_term, "worst_bw_gbps": B_gbps, "worst_lat_us": edge_lat_us[worst_idx]},
    }




def point_to_point(spec: Any, src_rank: int, dst_rank: int, size_bytes: int) -> float:
    """Duration of one point-to-point transfer of size_bytes from src_rank to
    dst_rank over the spec's links: S/B + hops*alpha (hand-computed form)."""
    spec_ranks = spec.get("ranks", [])
    rank_to_dev = {r["rank"]: (r["node"], r["device"]) for r in spec_ranks}
    if src_rank not in rank_to_dev or dst_rank not in rank_to_dev:
        raise ValueError(f"rank {src_rank} or {dst_rank} cannot be placed on spec")
    # Key on id(spec) but hold a reference to spec so its address cannot be
    # reused by a later freed-and-reallocated object (gpu-sim-wknt hazard fix).
    _key = id(spec)
    if _key not in _DEV_INDEX_CACHE:
        _DEV_INDEX_CACHE[_key] = (_dev_index(spec), spec)
    dev_idx = _DEV_INDEX_CACHE[_key][0]
    if _key not in _ADJ_CACHE:
        _ADJ_CACHE[_key] = (_adjacency(spec, dev_idx), spec)
    adj = _ADJ_CACHE[_key][0]
    links_spec = spec["links"]
    counts = _shared_counts(spec)
    link_latency = [float(l["latency_us"]) for l in links_spec]
    u = dev_idx[rank_to_dev[src_rank]]
    v = dev_idx[rank_to_dev[dst_rank]]
    path = _shortest_path(adj, link_latency, u, v)
    if path is None:
        raise ValueError(f"no path between rank {src_rank} and {dst_rank}")
    B = _path_bw(links_spec, path, counts)
    alpha_s = _path_latency(links_spec, path) * 1e-6
    hops = len(path)
    if hops == 0:
        hops = 1
    # alpha per hop = latency_us per link; total alpha = sum of per-link latency
    total_alpha_s = _path_latency(links_spec, path) * 1e-6
    if B == float("inf"):
        dur = total_alpha_s
    else:
        dur = size_bytes / (B * 1e9) + total_alpha_s
    # bottleneck link kind along the path: min bw, tie max latency
    b_link = path[0] if path else None
    for li in (path or [])[1:]:
        if _eff_bw(links_spec[li], counts) < _eff_bw(links_spec[b_link], counts):
            b_link = li
        elif _eff_bw(links_spec[li], counts) == _eff_bw(links_spec[b_link], counts) and links_spec[li]["latency_us"] > links_spec[b_link]["latency_us"]:
            b_link = li
    kind = links_spec[b_link]["kind"] if b_link is not None else None
    return dur, kind

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", required=True)
    ap.add_argument("--op", required=True, choices=sorted(ALGORITHMS))
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--n-ranks", type=int, default=None)
    args = ap.parse_args(argv)

    try:
        spec = _load_spec(args.topology)
    except Exception as e:
        print(f"invalid topology: {e}", file=sys.stderr)
        return 1
    try:
        from epic_cluster.spec import validate as _validate
        _validate(spec)
    except ImportError:
        pass
    except Exception as e:
        print(f"invalid topology: {e}", file=sys.stderr)
        return 1
    # minimal structural validation
    for k in ("version", "nodes", "links", "ranks"):
        if k not in spec:
            print(f"invalid topology: missing {k}", file=sys.stderr)
            return 1

    try:
        rec = predict(spec, args.op, args.count, args.dtype, args.n_ranks)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    # remove debug key
    rec.pop("_debug", None)
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
