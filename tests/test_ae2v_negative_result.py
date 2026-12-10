"""gpu-sim-ae2v: the recorded negative result is self-consistent and load-bearing.

The artifact is a NEGATIVE result: A6 is not measurable as designed because the
fabric-calendar enforcement charges the hop latency per 1 MiB packet (602
charges at 8 ranks x 50.4 MB) and cannot see a doubled line rate.  This test
pins the recorded artifact, not the current runtime: a later fix (gpu-sim-gj6k)
will change the live code, and that must not silently rewrite this record.

So the assertions are on experiments/gpu-sim-ae2v/metrics.json and on the
independent ring formula recomputed here from the recorded topology -- if the
recorded numbers or the mechanism arithmetic are edited, the test fails.
"""
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
METRICS = REPO / "experiments" / "gpu-sim-ae2v" / "metrics.json"
EXP = REPO / "experiments" / "gpu-sim-ae2v"


def _metrics():
    return json.loads(METRICS.read_text())


def _ring_formula(nranks, nbytes, eff_bw_gbs, latency_us):
    steps = max(nranks - 1, 1)
    alpha = latency_us * 1e-6
    per_step = nbytes / nranks
    hop_s = per_step / (eff_bw_gbs * 1e9)
    phase_total = alpha + steps * hop_s
    return 2.0 * phase_total


def test_the_recorded_negative_result_is_self_consistent():
    d = _metrics()
    assert d["result"].startswith("NEGATIVE"), d["result"]
    assert d["a6"]["status"] == "suspended"
    assert d["a6"]["claim"].startswith("NOT MEASURABLE AS DESIGNED")
    assert d["kept"] is True
    assert d["ok"] is True and d["problems"] == []

    # The two D1 variants differ in exactly the NIC line-rate leaves.
    assert d["d1"]["changed_leaf_count"] == 128
    assert d["d1"]["changed_leaf_kinds"] == ["bw_gbs", "line_rate_gbps"]
    assert d["d1"]["nic_base"] == [800] and d["d1"]["nic_doubled"] == [1600]
    assert d["d1"]["nic_bw_gbs_base"] == [100.0] and d["d1"]["nic_bw_gbs_doubled"] == [200.0]

    runs = {r["tag"]: r for r in d["runs"]}
    assert set(runs) == {"base-analytical", "base-legacy", "doubled-analytical", "doubled-legacy"}
    for tag, r in runs.items():
        assert r["rc"] == 0 and r["predicted_s"] is not None and r["enforced_s"] is not None
        t = r["topology"]
        formula = _ring_formula(t["nranks"], r["bytes"], t["eff_bw_gbs"], t["latency_us"])
        if r["mode"] == "analytical":
            rel = abs(formula - r["predicted_s"]) / r["predicted_s"]
            assert rel <= 0.01, f"{tag}: formula {formula:.9f} vs predicted {r['predicted_s']:.9f}"

    # The recorded ratios and the divergence are the finding; they must not drift.
    assert abs(d["ratios"]["analytical_predicted"] - 0.5028) < 5e-4
    assert abs(d["ratios"]["analytical_enforced"] - 0.8152) < 5e-4
    item2 = d["a6"]["item_2_match"]
    assert item2["passed"] is False
    assert abs(item2["delta_pct_base"] - 168.966921) < 1e-3
    assert abs(item2["delta_pct_doubled"] - 336.056193) < 1e-3

    m = d["a6"]["mechanism"]
    assert m["code_cite"] == "src/fakegpu_nccl.c:929-947"
    assert m["n_hops"] == 14 and m["packets_per_hop"] == 43
    assert m["latency_charges"] == m["n_hops"] * m["packets_per_hop"] == 602
    assert m["stop_and_wait"] is True
    assert abs(m["cap_gbs_from_latency"] - 16.7568584717608) < 1e-6
    # The mechanism arithmetic is recomputed from the code's own expression.
    packet = m["payload_bytes"] / m["nranks"] / m["packets_per_hop"]
    assert m["packets_per_hop"] == max(1, math.ceil((m["nranks"] - 1) / m["nranks"] * m["payload_bytes"] / (1 << 20)))

    # The artifact's pieces are present (a row that cites a missing file is not evidence).
    for name in ("run.sh", "check.py", "spec.py", "topology.py", "probe.py",
                 "FINDING.md", "output.log", "job.json"):
        assert (EXP / name).exists(), name
