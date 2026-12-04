#!/usr/bin/env python3
"""gpu-sim-9pa0: the DECLARED-RATE arithmetic a ring all-reduce must obey, and what the scaled arms measured.

THE QUESTION THIS ANSWERS (PI steer, 2026-12-04): the scaled arms measured 2to1/1to1 = 2.40 while vg7i's
model says 1.968, and the ask was to explain the gap ARITHMETICALLY -- in particular, whether a ring
all-reduce moves more bytes over the shared uplink than the payload S, which would raise the ratio.

WHAT THE MODEL ACTUALLY SAYS, and it is not one number:

  * vg7i's 1.968 is a TIME ratio for ONE point-to-point transfer: 256 MiB across a 2:1 vs a 1:1 leaf,
    at shares 900 / 1800 GB/s plus a 5 us per-hop latency term (vg7i metrics.json:
    303.262 us / 154.131 us).  It is not the ratio of a ring all-reduce.
  * the shim charges EVERY WR at its destination pair's rate: t = b/B + L, scaled by FAKEIB_DELAY_SCALE.
    The latency term L does NOT halve with the declared share, so it pulls any two-arm ratio TOWARD 1,
    never above the bandwidth ratio (the PI's reading, confirmed here in code).
  * a ring all-reduce sends 2S(N-1)/N per rank over N-1 hops; with N=8 that is 1.75 S, and the measured
    counters here are 5.833 S per rank per iteration (NCCL's proxy re-sends in 174784-byte WRs).  But only
    the senders whose RING-NEXT crosses the leaf pay the halved rate: ranks 3->4 and 7->0, i.e. 2 of 8
    senders (NCCL's own Channel lines, committed at raw/scaled/<arm>/ring.json).
  * so the ring's byte-weighted uplift is (6*1 + 2*r)/8 where r = (2b/B + L)/(b/B + L) is the per-WR
    ratio of a halved pair; the ring's MAKESPAN is set by the slowest sender and equals r.  Both are
    computed below from the arm's own counters and the spec-derived table -- no typed rate.

The upper bound matters more than either value: with the same per-WR latency on both arms, the largest
ratio ANY rate assignment can produce at this per-WR size is r (all hops halved).  A measured ratio above
r therefore cannot be produced by the declared-rate arithmetic at all -- it is instrument variance, and
the record must say so rather than call it agreement with 1.968.

Units, measured, and a defect worth naming: the rate table carries the SPEC's share in GB/s (tests assert
400.0 / 200.0 GB/s), while the shim's model_pair_bw_gbps() divides by 8 as if the number were Gbps, so the
wire it charges is 8x slower than the declaration.  The ratio is unaffected (both arms scale by 8); every
absolute time in the scaled arms is.  This module therefore reports both: `as_run` (what the instrument
charged) and `if_declared_gbs_honoured` (what the declaration asked for).

CPU-ONLY: this module reads committed inputs and the spec; it never touches a device.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RAW = HERE / "raw" / "scaled"
MODEL_RATIO_VG7I = 1.968
MODEL_RATIO_NOTE = ("vg7i: 256 MiB point-to-point across the leaf, 900 vs 1800 GB/s shares plus 5 us "
                    "per-hop latency -> 303.262 us / 154.131 us = 1.968 (a TIME ratio, not a byte ratio)")
RANKS = 8


def _table(spec_key: str) -> dict:
    """{(src,dst): GB/s} from the spec through the model's own path search (rate_table -> link_model)."""
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(HERE))
    import specs                       # noqa: F401  (committed spec generator)
    from epic_cluster import spine_leaf
    import rate_table
    desc = specs.both()[spec_key]
    spec = spine_leaf.build_spec(desc)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / ("spec_%s.json" % spec_key)
        p.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
        return rate_table.pair_rates(p)["pairs"]


def _inputs(arm: str, design: str = "scaled"):
    d = HERE / "raw" / design / arm
    if not (d / "provenance.json").exists():
        return None
    prov = json.loads((d / "provenance.json").read_text())
    counters = [json.loads((d / ("counters-large-rank%d.json" % r)).read_text()) for r in range(RANKS)]
    ring = json.loads((d / "ring.json").read_text())["rank_to_send_peer"]
    busbw = json.loads((d / "busbw-large.json").read_text())
    return prov, counters, {int(k): int(v) for k, v in ring.items()}, busbw


def _charge_ns(wr_bytes: float, gbs: float, latency_us: float, scale: float) -> float:
    """The shim's own rule: model_wire_ns_peer() = b/(B*1e9/8) scaled, plus latency*1000 scaled (ns)."""
    return (wr_bytes / (gbs * 1e9)) * 1e9 * scale + latency_us * 1000.0 * scale


def _derive_arms(design: str) -> dict:
    arms = {}
    for arm in ("1to1", "2to1", "plant"):
        got = _inputs(arm, design)
        if got is None:
            arms[arm] = None
            continue
        prov, counters, ring, busbw = got
        scale, lat = float(prov["fakeib_delay_scale"]), 1.2          # run.sh: FAKEIB_LATENCY_US=1.2
        iters = int(prov["iters_large"])
        table = _table(prov["spec_key"])
        per_rank, elapsed = {}, {}
        for r, c in enumerate(counters):
            writes = c.get("writes")
            nbytes = c.get("bytes_written")
            if not writes or not nbytes:
                raise SystemExit("uplink: rank %d of %s has no writes/bytes_written" % (r, arm))
            b = nbytes / writes
            peer = ring[r]
            gbs = float(table[(r, peer)])
            if gbs <= 0:
                raise SystemExit("uplink: rank %d -> %d has rate %r in the %s table" % (r, peer, gbs, prov["spec_key"]))
            per_rank[r] = {"send_peer": peer, "rate_gbs_from_spec": gbs,
                           "effective_gbs_as_run": gbs / 8.0,
                           "writes": writes, "bytes_written": nbytes, "bytes_per_wr": b,
                           "charge_ns": _charge_ns(b, gbs / 8.0, lat, scale),
                           "charge_if_declared_gbs_honoured_ns": _charge_ns(b, gbs, lat, scale)}
        timing = {r["rank"]: r for r in busbw["ranks"]}
        if sorted(timing) != list(range(RANKS)):
            raise SystemExit("uplink: %s busbw-large.json has ranks %r" % (arm, sorted(timing)))
        for r in range(RANKS):
            elapsed[r] = timing[r]["elapsed_s"] / iters
        payload = int(timing[0]["nbytes"])
        tot = sum(v["writes"] * v["charge_ns"] for v in per_rank.values())
        tot_d = sum(v["writes"] * v["charge_if_declared_gbs_honoured_ns"] for v in per_rank.values())
        arms[arm] = {"spec_key": prov["spec_key"], "job_id": prov["job_id"], "iters_large": iters,
                     "payload_bytes": payload,
                     "aggregate_bytes_per_rank_over_payload": (
                         sum(v["bytes_written"] for v in per_rank.values()) / RANKS / iters / payload),
                     "fakeib_delay_scale": scale, "per_rank": {str(k): v for k, v in per_rank.items()},
                     "elapsed_s_per_iter": {str(k): v for k, v in elapsed.items()},
                     "mean_elapsed_s_per_iter": sum(elapsed.values()) / RANKS,
                     "charge_s_all_ranks": tot / 1e9,
                     "charge_if_declared_gbs_honoured_s_all_ranks": tot_d / 1e9,
                     "makespan_bound_s": max(v["writes"] * v["charge_ns"] for v in per_rank.values()) / 1e9,
                     "fakeib_ring_mb": prov.get("fakeib_ring_mb"),
                     "pair_demand_mib": (sum(v["bytes_written"] for v in per_rank.values())
                                         / RANKS / 1024.0 / 1024.0),
                     "ring_jammed": bool(prov.get("fakeib_ring_mb")
                                         and sum(v["bytes_written"] for v in per_rank.values())
                                         / RANKS / 1024.0 / 1024.0 > float(prov["fakeib_ring_mb"]))}
    return arms


def derive() -> dict:
    arms = _derive_arms("scaled")
    arms_3iter = _derive_arms("scaled-3iter")
    out = {"model_ratio_vg7i": MODEL_RATIO_VG7I, "model_ratio_note": MODEL_RATIO_NOTE,
           "sha_unit_note": ("the spec's share is GB/s; the shim divides its 'gbps' argument by 8, so the "
                            "wire it charges is 8x slower than the declaration (ratio unaffected)"),
           "design_note": ("scaled = the tight design: the FAKEIB_RING_MB ring holds every byte a rank "
                           "posts over the whole arm, so senders never block (ring_jammed false). "
                           "scaled_3iter = the earlier 3-iteration arms on a 256 MiB ring, which demanded "
                           "~280 MiB per pair and jammed; their ratio is retracted, not compared here."),
           "arms": arms, "arms_3iter": arms_3iter}
    one, two, plant = arms.get("1to1"), arms.get("2to1"), arms.get("plant")
    if one and two:
        # the per-WR ratio of a halved pair, from the arms' own counters
        r_wr = two["per_rank"]["3"]["charge_ns"] / one["per_rank"]["3"]["charge_ns"]
        out["ratios"] = {
            "per_wr_halved_pair": r_wr,
            "byte_weighted_ring_2to1_over_1to1": (6 * 1.0 + 2 * r_wr) / 8.0,
            "makespan_2to1_over_1to1": two["makespan_bound_s"] / one["makespan_bound_s"],
            "max_possible_from_rate_assignment": r_wr,
            "measured_2to1_over_1to1": two["mean_elapsed_s_per_iter"] / one["mean_elapsed_s_per_iter"],
            "ring_aggregate_bytes_per_rank_over_payload": one["aggregate_bytes_per_rank_over_payload"],
            "slow_senders_of_8": sum(1 for v in two["per_rank"].values()
                                     if v["rate_gbs_from_spec"] < 400.0),
            "per_wr_halved_pair_if_declared_gbs_honoured": (
                two["per_rank"]["3"]["charge_if_declared_gbs_honoured_ns"]
                / one["per_rank"]["0"]["charge_if_declared_gbs_honoured_ns"]),
        }
        out["ratios"]["measured_over_max_possible"] = (out["ratios"]["measured_2to1_over_1to1"]
                                                      / out["ratios"]["max_possible_from_rate_assignment"])
        if plant:
            out["ratios"]["plant_over_1to1_same_table"] = (plant["mean_elapsed_s_per_iter"]
                                                           / one["mean_elapsed_s_per_iter"])
            out["ratios"]["replicate_noise_1to1_table"] = abs(
                out["ratios"]["plant_over_1to1_same_table"] - 1.0)
            out["ratios"]["declared_share_visible_as_slowdown"] = (
                out["ratios"]["measured_2to1_over_1to1"]
                > 1.0 + out["ratios"]["replicate_noise_1to1_table"])
    if arms_3iter.get("1to1") and arms_3iter.get("2to1"):
        out["ratios"]["measured_2to1_over_1to1_3iter_retracted"] = (
            arms_3iter["2to1"]["mean_elapsed_s_per_iter"]
            / arms_3iter["1to1"]["mean_elapsed_s_per_iter"])
    return out


def main(argv=None):
    print(json.dumps(derive(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
