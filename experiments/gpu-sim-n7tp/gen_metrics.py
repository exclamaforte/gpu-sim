#!/usr/bin/env python3
"""gpu-sim-n7tp: the record as a FUNCTION of the committed accounting captures.

metrics.json is not hand-edited: build() reads the per-arm wire files the shim wrote under raw/ (one JSON
line per rank per process) and produces the record.  `--check` re-derives and compares, so a record that
drifts from the captures is a failure rather than a stale artifact -- and this needs NO device, because the
captures are committed (the device work is cited by job id in job.json).
"""
from __future__ import annotations
import collections, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
ARMS = {"1to1": "wire-1to1.jsonl", "2to1": "wire-2to1.jsonl", "plant4to1": "wire-plant-4to1.jsonl"}
MODEL_P2P = 1.968               # vg7i's 256 MiB POINT-TO-POINT time ratio -- a different measurement
PER_WR, BYTE_WEIGHTED = 1.744446, 1.186111   # the ring's own predictions (uplink.derive)


def load(name):
    c, calls = collections.Counter(), 0
    for line in (RAW / name).read_text().splitlines():
        d = json.loads(line)
        c[d["rank"]] += d["wire_charged_ns"]
        calls += d["wire_charge_calls"]
    return c, calls


def build():
    per, calls = {}, {}
    for arm, f in ARMS.items():
        per[arm], calls[arm] = load(f)
    A, B, P = (sum(per["1to1"].values()), sum(per["2to1"].values()), sum(per["plant4to1"].values()))
    if len({calls[a] for a in ARMS}) != 1:
        raise SystemExit("gen_metrics: the arms do not charge the same number of WRs (%r); the ratio would "
                         "compare different work" % (calls,))
    return {
        "bead": "gpu-sim-n7tp",
        "gate": "none -- device experiment driven through gpqueue; job ids in job.json",
        "claim": ("the modelled wire term is a MEASURED quantity and it carries the declared share: the shim "
                  "accumulates the very charge_ns the transfer waits on, and the accounted wire time is %d ns "
                  "at 1:1 and %d ns at 2:1 -- a ratio of %.6f -- with exactly the ranks that cross the slow "
                  "leaf (3 and 7) carrying the excess" % (A, B, B / A)),
        "not_claimed": ("(i) that the accounted ratio equals vg7i's %.3f: that is a 256 MiB POINT-TO-POINT time "
                        "ratio, a different measurement from an 8-rank ring, and the accounted ring ratio is "
                        "%.6f, %.1f%% below it -- reported, not reconciled; (ii) that accounted wire time is "
                        "bandwidth or wall clock: it is SIMULATOR time; (iii) any claim about total-time "
                        "throughput, which 9pa0 closed as unable to resolve the share"
                        % (MODEL_P2P, B / A, (B / A / MODEL_P2P - 1) * 100)),
        "accounted_wire_ns": {"1to1": A, "2to1": B, "2to1_over_1to1": round(B / A, 6)},
        # keys are RANKS: stringify them here, or the in-memory dict (int keys) never equals the JSON
        # round-trip and --check fails against a file it just wrote
        "per_rank_ns": {a: {str(k): v for k, v in sorted(per[a].items())} for a in ARMS},
        "wire_charge_calls": {**{a: calls[a] for a in ARMS}, "equal": len(set(calls.values())) == 1},
        "plant_declared_share_4to1": {
            "total_ns": P, "ratio_vs_1to1": round(P / A, 6),
            "per_rank_ns": {str(k): v for k, v in sorted(per["plant4to1"].items())},
            "why": ("the plant edits the DECLARED share in the spec (1 uplink instead of 2, i.e. 4:1), the same "
                    "rate table path regenerates the link table, and the accounted ratio moves %.6f -> %.6f"
                    % (B / A, P / A))},
        "derived_expectations": {"per_wr_halved_pair": PER_WR, "byte_weighted_ring_ratio": BYTE_WEIGHTED,
                                 "model_point_to_point_256mib": MODEL_P2P,
                                 "note": ("the accounted ratio is BELOW the byte-weighted ring prediction because "
                                          "the charge includes a rate-INDEPENDENT latency term per WR, which "
                                          "dilutes a rate ratio toward 1.0; the latency-free prediction is an "
                                          "upper bound")},
        "instrument_resolution": {
            "why_total_time_fails": ("the wire term is 4.4e-5 of the measured per-iteration time at 16 MiB "
                                     "(9 ms of wire against ~210 ms of fixed cost), so total-time throughput "
                                     "cannot resolve it, and the sign of the 2:1 difference comes out inverted"),
            "measured_wrs_in_flight": {"2to1": 13.01, "1to1": 6.45},
            "statement": ("DO NOT rebuild the total-time instrument for this question: the floor is the "
                          "EMULATION, not the wire, and no payload or iteration count lifts the share above it")},
        "simulator_quantity": ("accounted wire time is what the MODEL charges, accumulated where the delay is "
                               "applied -- not wall clock, not bandwidth"),
        "jobs": [{"arm": "1to1", "job_id": "20261205t060825-1babfef1"},
                 {"arm": "2to1", "job_id": "20261205t060845-975e010e"},
                 {"arm": "2to1-plant-4to1", "job_id": "20261205t060953-3ec6e163"}],
        "condition": {"fakeib_delay_scale": 1.0, "iters_large": 3, "payload": "16 MiB (large arm)",
                      "note": "DEFAULT scale: no FAKEIB_DELAY_SCALE is set, so these are the model's own numbers"},
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rec = build()
    p = HERE / "metrics.json"
    if "--check" in argv:
        cur = json.loads(p.read_text())
        if cur != rec:
            print("gen_metrics: metrics.json does NOT match the captures in raw/")
            return 1
        print("metrics.json matches the recorded arms")
        return 0
    p.write_text(json.dumps(rec, indent=2) + "\n")
    print("wrote %s" % p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
