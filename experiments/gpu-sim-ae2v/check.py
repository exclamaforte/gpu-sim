#!/usr/bin/env python3
"""Assertions + metrics for gpu-sim-ae2v (A6: NOT MEASURABLE AS DESIGNED).

A6 asks for two things at once: doubling D1's per-NIC line rate must halve the
allreduce time, and the measured time must equal the fabric-calendar
prediction.  On this code they cannot both hold, and the reason is in the
enforcement path, not in the analytical model:

  - the analytical ring price (fg_nccl_predict) halves: 0.5028 (it pays the hop
    latency once per ring step);
  - the fabric-calendar enforcement (src/fakegpu_nccl.c:929-947) pays that
    latency _P times per hop (602 calls = 14 hops x 43 packets at this payload), so its
    time is 169% above the prediction at the base rate and 336% above at the
    doubled rate, and does not halve.

This script asserts the measurement is self-consistent (the spec diff, the
independent ring formula, the legacy model's own agreement) and records the A6
verdict as SUSPENDED with both numbers.  It does not claim ratio 0.5 for A6 and
does not rescope the claim.
"""
import argparse
import json
import sys
from pathlib import Path

PAYLOAD_NOTE = "12.6M-param DDP gradient bucket (float32)"
CODE_CITE = "src/fakegpu_nccl.c:929-947"

# gpu-sim-yc8k: this record is a HISTORICAL NEGATIVE, measured at MEASURED_AT with the
# ring model of that day (the two-branch form, before gpu-sim-xyy1 collapsed it).
# check.py must not claim the record reproduces on ANY tree: it verifies that the
# RECORD is internally consistent and UNCHANGED, and reports POST-FIX when the current
# tree has moved on.  Neither the record nor the tests that pin its historical numbers
# are rewritten.
MEASURED_AT = "3169b308"
RECORD_PATH = Path(__file__).resolve().parent / "metrics.json"
RECORD_SHA256 = "562b449e3072ced5374848cc756353040feabc77a150a07c8bc35a51ff0121e7"
RECORDED = {  # seconds, exactly as the record carries them
    "base-analytical": {"predicted_s": 0.00177533504, "enforced_s": 0.004775064},
    "doubled-analytical": {"predicted_s": 0.00089266752, "enforced_s": 0.003892532},
}
POST_FIX_POINTERS = ("gpu-sim-hkkh (experiments/gpu-sim-hkkh/FINDING.md) and "
                     "gpu-sim-xyy1 (experiments/gpu-sim-xyy1/FINDING.md)")


def historical_ring_formula(nranks, nbytes, eff_bw_gbs, latency_us):
    """The ring model the RECORD was measured with (two-branch), not today's code.

    gpu-sim-xyy1 collapsed the live model to steps*(alpha+hop_s); this copy is kept
    on purpose so the record's own arithmetic can be re-derived without asserting
    that the current tree still prices the same way.
    """
    steps = max(nranks - 1, 1)
    alpha = latency_us * 1e-6
    per_step = nbytes / nranks
    hop_s = per_step / (eff_bw_gbs * 1e9)
    if hop_s > alpha:
        phase_total = alpha + steps * hop_s
        phase_lat = alpha
    else:
        phase_total = steps * (alpha + hop_s)
        phase_lat = steps * alpha
    phase_bw = phase_total - phase_lat
    return 2.0 * phase_total, 2.0 * phase_bw, 2.0 * phase_lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs = [json.loads(l) for l in Path(a.runs).read_text().splitlines() if l.strip()]
    spec = json.loads(Path(a.spec).read_text())
    by = {(r["tag"].rsplit("-", 1)[0], r["mode"]): r for r in runs}
    if set(by) != {("base", "analytical"), ("base", "legacy"),
                   ("doubled", "analytical"), ("doubled", "legacy")}:
        raise SystemExit(f"expected four runs, got {sorted(by)}")

    problems = []
    if spec["changed_leaf_count"] != 2 * 8 * 8:
        problems.append(f"spec diff has {spec['changed_leaf_count']} leaves, expected 128")
    if spec["changed_leaf_kinds"] != ["bw_gbs", "line_rate_gbps"]:
        problems.append(f"changed leaf kinds {spec['changed_leaf_kinds']}")

    independent = {}
    formula_rel = {}
    for (which, mode), r in sorted(by.items()):
        t = r["topology"]
        dur, bw_term, lat_term = historical_ring_formula(t["nranks"], r["bytes"],
                                              t["eff_bw_gbs"], t["latency_us"])
        independent[f"{which}-{mode}"] = {"formula_s": dur, "bw_term_s": bw_term,
                                          "lat_term_s": lat_term}
        if mode == "analytical":
            rel = abs(dur - r["predicted_s"]) / r["predicted_s"]
            # NOT a problem: the record's model is the historical one.  A tree that
            # moved on is POST-FIX, which is reported below, never a red exit.
            formula_rel[f"{which}-{mode}"] = rel

    pred_base = by[("base", "analytical")]["predicted_s"]
    pred_doubled = by[("doubled", "analytical")]["predicted_s"]
    enf_base = by[("base", "analytical")]["enforced_s"]
    enf_doubled = by[("doubled", "analytical")]["enforced_s"]
    ratio_pred = pred_doubled / pred_base
    ratio_enf = enf_doubled / enf_base
    legacy_base = by[("base", "legacy")]["enforced_s"]
    legacy_doubled = by[("doubled", "legacy")]["enforced_s"]
    ratio_legacy = legacy_doubled / legacy_base
    legacy_delta = abs(by[("base", "legacy")]["predicted_s"] - legacy_base) / legacy_base

    # Factual checks about the two models, not A6 verdicts.
    if not 0.45 <= ratio_pred <= 0.55:
        problems.append(f"the analytical model does not halve: ratio {ratio_pred:.4f}")
    # POST-FIX evidence, not a problem: the recorded legacy/enforced agreement was a
    # property of the pre-gj6k enforcement (both sides shared the packet term).

    # The enforcement's own arithmetic, from the code cite.
    nranks = by[("base", "analytical")]["topology"]["nranks"]
    payload = by[("base", "analytical")]["bytes"]
    lat_us = by[("base", "analytical")]["topology"]["latency_us"]
    n_hops = 2 * (nranks - 1)
    # _P = ceil(chunk * bytes / 1 MiB), the same expression the code uses
    import math
    chunk = (nranks - 1) / nranks
    p_packets = max(1, math.ceil(chunk * payload / (1 << 20)))
    latency_charges = n_hops * p_packets
    cap_gbs = payload / (latency_charges * lat_us * 1e-6) / 1e9
    enforced_from_charges = latency_charges * (lat_us * 1e-6 + (payload / nranks / p_packets) / (by[("base", "analytical")]["topology"]["eff_bw_gbs"] * 1e9))

    post_fix = False
    for key, rec in RECORDED.items():
        which, mode = key.split("-")
        fresh = by[(which, mode)]
        for f in ("predicted_s", "enforced_s"):
            if fresh.get(f) is None:
                continue
            if abs(fresh[f] - rec[f]) > 1e-6 * rec[f]:
                post_fix = True
    a6 = {
        "status": "suspended",
        "claim": "NOT MEASURABLE AS DESIGNED on this code; A6 is suspended, not rescoped",
        "why": ("the enforcement path charges the hop latency %d times (2*(nranks-1) hops "
                "x %d packets), and each packet completes its %d hops before the next "
                "packet starts (stop-and-wait, no pipelining): %d latency charges "
                "instead of %d" % (latency_charges, p_packets, n_hops, latency_charges, n_hops)),
        "item_1_ratio": {
            "asked": "doubling the per-NIC line rate halves the allreduce (ratio 0.5 within a stated tolerance)",
            "analytical_ratio_measured": ratio_pred,
            "enforced_ratio_measured": ratio_enf,
            "claimed": False,
            "note": "the analytical model halves (0.5028); the enforced calendar does not (0.8152)",
        },
        "item_2_match": {
            "asked": "measured time equals the fabric-calendar prediction within tolerance",
            "delta_pct_base": by[("base", "analytical")]["delta_pct"],
            "delta_pct_doubled": by[("doubled", "analytical")]["delta_pct"],
            "tolerance_pct": 5.0,
            "passed": False,
            "note": ("the legacy model agrees to 0.006% only because it shares the "
                     "per-packet latency term with the enforcement; agreement between "
                     "two copies of the same suspect term is not evidence"),
        },
        "mechanism": {
            "code_cite": CODE_CITE,
            "nranks": nranks,
            "n_hops": n_hops,
            "packets_per_hop": p_packets,
            "latency_charges": latency_charges,
            "latency_us": lat_us,
            "payload_bytes": payload,
            "stop_and_wait": True,
            "cap_gbs_from_latency": cap_gbs,
            "enforced_s_from_charges": enforced_from_charges,
        },
        "what_would_be_needed": ("pipeline the enforcement so each hop's packets "
                                 "overlap (or reserve one busy window per hop: latency "
                                 "once + bytes/rate); that is gpu-sim-gj6k, together "
                                 "with the absolute reconciliation of the 1.775 ms "
                                 "analytical price and the 3.5*S-vs-1.75*S factor"),
    }

    # Deterministic artifact: the wall clock (host overhead) varies run to run and
    # is recorded in output.log by the run that produced it, not in metrics.json
    # (the gate re-executes run.sh and requires the tracked bytes to be stable).
    runs_out = [{k: v for k, v in r.items() if k != "wall_s"} for r in runs]
    doc = {
        "bead": "gpu-sim-ae2v",
        "result": "NEGATIVE: A6 is not measurable as designed; the enforcement is the suspect",
        "what": "8-rank DDP allreduce over a one-rank-per-node NIC ring from D1, "
                "analytical prediction vs fabric-calendar enforcement, base vs "
                "doubled per-NIC line rate",
        "payload": {"count": runs[0]["count"], "bytes": runs[0]["bytes"], "why": PAYLOAD_NOTE},
        "d1": spec,
        "runs": runs_out,
        "independent_formula": independent,
        "ratios": {"analytical_predicted": ratio_pred,
                   "analytical_enforced": ratio_enf,
                   "legacy_enforced": ratio_legacy},
        "gate": ("scripts/gate.sh --fast PASS at tip 3a041e81: 19/19 hard stages "
                 "passed, 0 failed, in .lab/gate-logs/3a041e81-20261210T040816Z "
                 "(RUN.json); the pytest suite was NOT RUN there, because --fast "
                 "skips it and that directory carries the skipped_suite marker. "
                 "This record cannot name the tip that carries it (the land commit "
                 "does not exist when run.sh writes this file), so: UNVERIFIABLE "
                 "FOR THIS TIP: handle none, the gate is recorded per tip under "
                 ".lab/gate-logs/ rather than as one handle; delta unavailable: the "
                 "numbers here are the A6 measurement (168.97% / 336.06% "
                 "divergence), not a gate output, and everything after the cited "
                 "tip is the land commit plus this record's own files"),
        "split": {
            "modelled": "the fabric time (predicted_s analytic from D1; enforced_s "
                        "from the calendar's own busy_until reservations)",
            "measured_not_modelled": "the wall clock minus the enforced fabric time "
                                     "(the fake data path and process overhead, ~0.19 s) "
                                     "is recorded in output.log by the run; it is NOT "
                                     "B300 arithmetic and is not claimed as such",
            "not_modelled": "GPU compute: the real device is one GPU, not B300-like",
        },
        "measured_at": MEASURED_AT,
        "record_sha256": RECORD_SHA256,
        "post_fix": post_fix,
        "superseded_by": ["gpu-sim-hkkh", "gpu-sim-xyy1"],
        "a6": a6,
        "problems": problems,
        "ok": not problems and not post_fix,
        "kept": True,
    }
    # The landed record must be byte-identical to the one this checker is for: a
    # change there is a REAL defect (the historical negative was rewritten).
    if RECORD_PATH.exists():
        import hashlib
        got = hashlib.sha256(RECORD_PATH.read_bytes()).hexdigest()
        if got != RECORD_SHA256:
            print(f"RECORD CHANGED: {RECORD_PATH} is {got}, pinned {RECORD_SHA256}",
                  file=sys.stderr)
            return 2
    target = Path(a.out).resolve()
    if post_fix:
        print("POST-FIX: the current tree no longer produces this record (measured at "
              f"{MEASURED_AT}); the record is UNCHANGED and remains the historical "
              f"negative.  Why it moved: {POST_FIX_POINTERS}.")
        print(json.dumps({"post_fix": True, "recorded": RECORDED,
                          "formula_rel": formula_rel,
                          "a6_status": a6["status"]}, indent=1))
        if target == RECORD_PATH.resolve():
            print("not rewriting the landed record (--out names it); pass another "
                  "--out to keep the fresh numbers for inspection")
            return 0
    Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"ok": doc["ok"], "post_fix": post_fix, "problems": problems,
                      "ratios": doc["ratios"], "measured_at": MEASURED_AT,
                      "a6_status": a6["status"], "latency_charges": latency_charges,
                      "cap_gbs_from_latency": cap_gbs}, indent=1))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
