#!/usr/bin/env python3
"""gpu-sim-9pa0: the record, as a FUNCTION of the raw run data.

metrics.json is not edited by hand: build() reads the per-arm raw files capture.py wrote (job id + per-rank
busbw for each arm) and produces the record. check_metrics_staleness re-runs build() and compares, so a
record that drifts from the runs is a failure rather than a stale artifact.

The MODEL side (vg7i's 1.968x) is included but LABELLED as the model -- the bead is explicit that the model's
number is the claim under test, not an answer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
SCALED = RAW / "scaled"
MODEL_RATIO = 1.968        # vg7i's analytical answer for a 2:1 leaf; the CLAIM, not the result


def _scaled(arm):
    """The SCALED arm's committed inputs, or None when that arm has not been copied in yet."""
    d = SCALED / arm
    if not (d / "provenance.json").exists():
        return None
    prov = json.loads((d / "provenance.json").read_text())
    busbw = json.loads((d / "busbw-large.json").read_text())
    return {"provenance": prov, "busbw": busbw,
            "mean_large": busbw.get("mean_busbw_gbps"),
            "spread": ((busbw["max_busbw_gbps"] - busbw["min_busbw_gbps"]) / busbw["mean_busbw_gbps"])
            if busbw.get("mean_busbw_gbps") else None}


def _scaled_section() -> dict:
    """The x1000 arms, and the ONE decision the plant exists to make.

    The plant's inputs are IDENTICAL to the 1:1 arm's (run.sh: `plant) SPEC_KEY=1to1; ARM_LABEL=2to1`) -- the
    label reaches only the report, never a rank -- so the plant is a REPLICATE of the 1:1 arm.  Its job: a
    value near the 1:1 number means the RATE TABLE drove the run; a value near the 2:1 number would mean
    the LABEL did.  The decision boundary is the geometric midpoint of the two measured arms, and the report
    says how far the plant sits from it (a plant inside the noise band of the midpoint decides nothing).
    """
    arms = {a: _scaled(a) for a in ("1to1", "2to1", "plant")}
    got = {a: v["mean_large"] for a, v in arms.items() if v and v["mean_large"]}
    out = {"condition": {
        "fakeib_delay_scale": next((v["provenance"]["fakeib_delay_scale"] for v in arms.values() if v), None),
        "large_payload_bytes": next((int(v["busbw"]["ranks"][0]["nbytes"]) for v in arms.values() if v), None),
        "rule": ("absolute rates from a scaled run are NOT bandwidth: FAKEIB_DELAY_SCALE multiplies the modelled "
                 "wire, so only the RATIO between arms is claimed")},
        "busbw_gbps": got,
        "jobs": [{"arm": a, "job_id": v["provenance"]["job_id"],
                  "iters_large": v["provenance"]["iters_large"],
                  "spec_key": v["provenance"]["spec_key"]} for a, v in arms.items() if v],
        "spread": {a: v["spread"] for a, v in arms.items() if v}}
    one, two, plant = got.get("1to1"), got.get("2to1"), got.get("plant")
    if one and two and plant:
        mid = (one + two) / 2.0
        out["plant"] = {
            "value_gbps": plant, "one_to_one_gbps": one, "two_to_one_gbps": two,
            "midpoint_gbps": mid,
            "distance_to_midpoint_over_half_gap": (plant - mid) / ((one - two) / 2.0),
            "reads": "rate_table_1to1" if plant > mid else "label_2to1",
            "plant_over_1to1_same_table": plant / one,
            "decides": abs(plant - mid) > 0.25 * abs(one - two),
        }
        if out["plant"]["decides"] and out["plant"]["reads"] == "rate_table_1to1":
            out["plant"]["bites"] = True
        elif out["plant"]["decides"]:
            out["plant"]["bites"] = False
        else:
            out["plant"]["bites"] = None
    return out


def _arm(name):
    p = RAW / (name + ".json")
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _mean(arm, tag):
    if not arm:
        return None
    for r in arm["results"]:
        if r["tag"] == tag:
            return r["mean_busbw_gbps"]
    return None


def _emitter_xml_identical():
    """Derive the boolean instead of asserting it: emit both specs through OUR emitter and compare the bytes.

    Same loading as tests/test_9pa0_rate_table.py, and the same caveat: this is our emitter of NCCL's schema, not
    NCCL's own NCCL_TOPO_DUMP_FILE (see topology_observation.not_evidenced).
    """
    try:
        import importlib.util
        sys.path.insert(0, str(HERE))
        spec = importlib.util.spec_from_file_location(
            "nccl_topo", HERE.parents[1] / "epic_cluster" / "nccl_topo.py")
        topo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(topo)
        sys.path.insert(0, str(HERE))
        import specs  # type: ignore
        return bool(topo.emit(specs.one_to_one()) == topo.emit(specs.two_to_one()))
    except Exception as exc:  # never silently claim equality
        print("gen_metrics: cannot derive the emitter comparison (%s: %s) -- recording None"
              % (type(exc).__name__, exc), file=sys.stderr)
        return None


def build() -> dict:
    arms = {name: _arm(name) for name in ("1to1", "2to1", "plant")}
    large = {k: _mean(v, "large") for k, v in arms.items()}
    small = {k: _mean(v, "small") for k, v in arms.items()}
    ratio = (large["1to1"] / large["2to1"]) if large.get("1to1") and large.get("2to1") else None
    plant_ratio = (large["1to1"] / large["plant"]) if large.get("1to1") and large.get("plant") else None
    repro = (abs(plant_ratio - ratio) <= 0.2 * ratio) if (ratio and plant_ratio) else None
    unscaled_verdict = None
    if ratio is not None:
        if 1.7 <= ratio <= 2.3:
            unscaled_verdict = "model_and_nccl_agree"
        elif ratio < 1.7:
            unscaled_verdict = "nccl_not_using_the_declared_uplink_share"
        else:
            unscaled_verdict = "arbitration_costs_more_than_modelled"

    import uplink                      # the arithmetic; CPU-only, committed inputs (see its docstring)
    scaled = _scaled_section()
    arith = uplink.derive()
    arith_ratios = arith.get("ratios") or {}
    # THE VERDICT IS ABOUT THE SCALED ARMS NOW. The unscaled arms cannot see the declaration at all
    # (4.4e-5 of the signal, FINDING.md section 5); what the x1000 arms decide is the MECHANISM, and the
    # arithmetic decides whether the measured magnitude is a ratio the declaration can produce.
    verdict, basis = None, {}
    if scaled.get("busbw_gbps", {}).get("1to1") and scaled.get("busbw_gbps", {}).get("2to1"):
        one, two = scaled["busbw_gbps"]["1to1"], scaled["busbw_gbps"]["2to1"]
        measured = one / two                      # 1to1 / 2to1, the same direction as vg7i's model
        bound = arith_ratios.get("max_possible_from_rate_assignment")
        basis = {"measured_ratio_1to1_over_2to1": measured,
                 "arithmetic_max_from_rate_assignment": bound,
                 "measured_over_arithmetic_max": (measured / bound) if bound else None,
                 "plant": scaled.get("plant")}
        if scaled.get("plant", {}).get("bites") is False:
            verdict = "label_used_instead_of_the_rate_table"
        elif bound is not None and measured > bound:
            verdict = "mechanism_works_ratio_not_established"
        elif bound is not None and measured > 1.2:
            verdict = "mechanism_works_ratio_within_the_arithmetic_bound"
        else:
            verdict = "declared_share_not_visible_to_nccl"
    else:
        verdict = unscaled_verdict
    return {
        "bead": "gpu-sim-9pa0",
        # the gate-citations checker refuses an artifact with no 'gate' key (measured: "INVALID ...
        # missing 'gate' citation"); this run is device work driven through gpqueue, not a gate, so the
        # value says exactly that rather than citing a gate that does not exist.
        "gate": "none -- device experiment driven through gpqueue; job ids in job.json",
        "claim": ("with FAKEIB_DELAY_SCALE=1000 lifting the DECLARED per-pair rate above the emulation's own "
                  "cost, a 2:1 leaf is measurably slower than a 1:1 leaf behind real NCCL (direction: the "
                  "mechanism works); the plant (1:1 table under a 2:1 label) must read the 1:1 number"),
        "not_claimed": ("that the measured ratio EQUALS vg7i's 1.968 (a 256 MiB point-to-point time ratio, not a "
                        "ring number): the ring's arithmetic bound at this per-WR size is 1.744, so a measured "
                        "ratio above that is instrument variance, not agreement -- see verdict_basis and "
                        "uplink_arithmetic"),
        # ARTIFACTS MUST NOT CITE A PRUNABLE WORKTREE: a run dir under .lab/wt stops being readable as soon as
    # the tree is removed, and the gate refuses it (measured on gpu-sim-tbc7).
    # ARTIFACTS MUST NOT CITE A PRUNABLE WORKTREE: a run dir under .lab/wt stops being readable when the tree
    # is removed, and the gate refuses such a log (measured on gpu-sim-tbc7). Keep the last two components.
    # THE JOB ID IS THE CITATION; the run_dir is NOT recorded. A run dir under .lab/tmp is prunable, and a
    # committed path to it is a citation that stops resolving (the gate refuses such a log on tbc7); the
    # numbers are reproducible from the committed raw/ inputs instead.
    "jobs": [{"arm": k, "job_id": (v or {}).get("job_id")} for k, v in arms.items()],
        "absolute_rates_are_simulator_bound": (
            "NOT A BANDWIDTH. Per-iteration time at these sizes is dominated by FIXED cost (kernel launches "
            "through the shim, fake-runtime work, NCCL per-iteration overhead); the modelled wire costs "
            "microseconds. The unscaled busbw is a total-time throughput and must not be quoted as a wire "
            "bandwidth. Unscaled arms (large 16MiB): %s"
            % json.dumps({k: v for k, v in (large or {}).items() if v is not None}, sort_keys=True)),
        "scaled_runs": ("FAKEIB_DELAY_SCALE multiplies the modelled wire delay only (default 1.0 = unscaled). "
                        "At x%s the 2:1-vs-1:1 effect is above the emulation floor. ABSOLUTE RATES FROM A "
                        "SCALED RUN ARE SCALED AND ARE NOT BANDWIDTH: only the ratio is claimed. The plant "
                        "(1:1 table under a 2:1 label) must read the 1:1 number, or the label is driving the "
                        "run and every number is worthless."
                        % (int(scaled.get("condition", {}).get("fakeib_delay_scale") or 1))),
        "busbw_gbps": (scaled.get("busbw_gbps") or {"small_1MiB": small, "large_16MiB": large}),
        "busbw_gbps_basis": ("SCALED x%d: absolute rates are NOT bandwidth, only the ratio is claimed"
                              % int(scaled["condition"]["fakeib_delay_scale"] or 1)
                              if scaled.get("busbw_gbps") else "unscaled arms: the declaration is 4.4e-5 of the signal"),
        "unscaled_busbw_gbps": {"small_1MiB": small, "large_16MiB": large},
        "ratio_1to1_over_2to1": ratio,
        "unscaled_ratio_1to1_over_2to1": ratio,
        "model_ratio_vg7i": MODEL_RATIO,
        "verdict": verdict,
        "verdict_basis": basis,
        "scaled": scaled,
        "uplink_arithmetic": arith,
        "plant": {"ratio_1to1_over_plant": plant_ratio,
                  "reproduced_the_2to1_number": repro,
                  "bites": (not repro) if repro is not None else None,
                  "scaled": scaled.get("plant")},
        "per_rank": {k: (v or {}).get("results") for k, v in arms.items()},
        "unmodelled": ["switch queueing and arbitration (the >2.3 branch is exactly this term)",
                       "concurrent-flow contention beyond the spec's static shared group",
                       "NCCL's algorithm choice: the busbw here is whatever NCCL chose, not a fixed ring"],
        # REQUIRED 1 (reviewer): the old key asserted what the tree did not evidence. "NCCL's own XML" was a
        # hardcoded True, while the test that looked like its provenance compared OUR emitter of NCCL's format,
        # not the NCCL_TOPO_DUMP_FILE the arm writes. The dumps did exist during the runs (each arm's file hashed
        # to bf4e298a...) but they lived in prunable scratch and were never committed, so the record cannot cite
        # them -- changing the LABEL to what is actually evidenced is the honest repair (the reviewer's option B).
        # The finding does not rest on this observation: outcome 2 is decided by the rates, not by the XML.
        "topology_observation": {
            "note": ("our EMITTER's XML (epic_cluster.nccl_topo.emit) is byte-identical for the two specs: its "
                     "schema has no leaf/uplink/ratio, so the rack layout (one numa per rack) survives and the "
                     "leaf does not exist for it; the rate table is the only channel that can carry the declared "
                     "share. This is a statement about OUR emitter, not about NCCL's own detector output"),
            "scope": "emitter-only",
            "evidence": "derived below by comparing emit() for the two specs at record time",
            "not_evidenced": ("NCCL's own NCCL_TOPO_DUMP_FILE was captured per arm during the run and hashed "
                              "identically, but it lived in prunable scratch and was not committed; no claim is "
                              "made from it here"),
            "emitter_xml_identical_for_both_specs": _emitter_xml_identical()},
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    out = HERE / "metrics.json"
    rec = build()
    if "--check" in argv:
        # 9pa0: --check must VERIFY, not rewrite. measure.json declares this command so the gate's staleness
        # stage can re-derive the record; a --check that silently overwrote the file would make that stage
        # vacuous (it would compare the record to itself).
        if not out.exists():
            print("metrics.json missing")
            return 1
        want = json.loads(out.read_text())
        if want != rec:
            print("metrics.json is STALE: recorded %r, recomputed %r" % (want, rec))
            return 1
        print("metrics.json matches the recorded arms")
        return 0
    if "--bw-lines" in argv:
        # the gate's CPU-side contract: a BW line per arm, from the RECORDED arms, with their job ids.
        # busbw_gbps is the SCALED large-tag map when those arms exist (flat arm->value) and the unscaled
        # two-tag map otherwise; name which one the line is, because the scaled values are not bandwidth.
        bus = rec.get("busbw_gbps") or {}
        if "large_16MiB" in bus:
            flat, basis = bus["large_16MiB"], "unscaled"
        else:
            flat, basis = bus, "scaled x%g (ratio only, not bandwidth)" % (
                (rec.get("scaled") or {}).get("condition", {}).get("fakeib_delay_scale") or 1)
        for arm, bw in sorted(flat.items()):
            job = next((j["job_id"] for j in rec["jobs"] if j["arm"] == arm), "?")
            sj = next((j["job_id"] for j in (rec.get("scaled") or {}).get("jobs", []) if j["arm"] == arm), None)
            print("BW arm=%s busbw_gbps=%s (%s; job %s)" % (arm, bw, basis, sj or job))
        return 0
    out.write_text(json.dumps(rec, indent=2) + "\n")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    main()
