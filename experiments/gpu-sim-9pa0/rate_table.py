#!/usr/bin/env python3
"""gpu-sim-9pa0: per-pair rate table from a DECLARED spec -- the seam the interposer lacks.

The ibverbs shim models ONE global FAKEIB_BW_GBPS, so a four-uplink spec cannot change anything the wire
does: two specs would produce the same clock for a reason that has nothing to do with NCCL. This module
derives what the spec SAYS each rank pair gets, using the model's own path search (epic_cluster.link_model,
the code that produces vg7i's 1.968x) -- not a re-derivation, so the table and the acceptance number cannot
disagree about the same spec.

Writes {"bead", "nranks", "pairs": [[src, dst, gbps], ...]} -- every ORDERED pair, because a collective is
not symmetric in time even when the wire is. The shim refuses a table that misses a pair rather than
falling back to the global rate (a fallback would make the table decorative in the same way a defaulted
port count made a declared switch decorative).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from epic_cluster import fabric_spec, link_model   # noqa: E402


def pair_rates(spec_path) -> dict:
    """{(src, dst): gbps} for every ordered pair of declared ranks, from the model's path search."""
    spec = fabric_spec.load_spec(Path(spec_path))
    ranks = sorted(r["rank"] for r in spec["ranks"])
    n = len(ranks)
    dev_idx = link_model._dev_index(spec)
    adj = link_model._adjacency(spec, dev_idx)
    links = spec["links"]
    counts = link_model._shared_counts(spec)
    rank_to_dev = {r["rank"]: (r["node"], r["device"]) for r in spec["ranks"]}
    latency = [float(l["latency_us"]) for l in links]
    out = {}
    for src in ranks:
        for dst in ranks:
            if src == dst:
                continue
            u = dev_idx[rank_to_dev[src]]
            v = dev_idx[rank_to_dev[dst]]
            path = link_model._shortest_path(adj, latency, u, v)
            if path is None:
                raise SystemExit("rate_table: no path between rank %d and %d in %s -- the spec declares a "
                                 "fabric it cannot route" % (src, dst, spec_path))
            out[(src, dst)] = link_model._path_bw(links, path, counts)
    return {"nranks": n, "pairs": out}


def write_table(spec_path, out_path) -> dict:
    t = pair_rates(spec_path)
    doc = {
        "bead": "gpu-sim-9pa0",
        "spec": str(spec_path),
        "nranks": t["nranks"],
        "pairs": [[s, d, round(g, 6)] for (s, d), g in sorted(t["pairs"].items())],
        "derivation": ("epic_cluster.link_model: shortest path per ordered rank pair over the declared "
                       "switches, then _path_bw (which divides by the uplink pool's declared shared "
                       "group); the same functions produce vg7i's 1.968x"),
    }
    Path(out_path).write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def main(argv=None):
    ap = __import__("argparse").ArgumentParser(description="emit a per-pair rate table from a spec")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    doc = write_table(a.spec, a.out)
    rates = sorted({round(p[2], 3) for p in doc["pairs"]})
    print("wrote %s: %d ranks, %d ordered pairs, distinct rates %s GB/s"
          % (a.out, doc["nranks"], len(doc["pairs"]), rates))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
