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
SCALED = RAW / "scaled"           # the TIGHT design: the 1024 MiB ring holds every byte a rank posts
SCALED_3ITER = RAW / "scaled-3iter"  # the earlier 3-iteration/256 MiB-ring arms: ring_jammed, ratio RETRACTED
MODEL_RATIO = 1.968        # vg7i's analytical answer for a 2:1 leaf; the CLAIM, not the result


def _scaled(arm, root=None):
    """The SCALED arm's committed inputs, or None when that arm has not been copied in yet."""
    d = (root or SCALED) / arm
    if not (d / "provenance.json").exists():
        return None
    prov = json.loads((d / "provenance.json").read_text())
    busbw = json.loads((d / "busbw-large.json").read_text())
    return {"provenance": prov, "busbw": busbw,
            "mean_large": busbw.get("mean_busbw_gbps"),
            "spread": ((busbw["max_busbw_gbps"] - busbw["min_busbw_gbps"]) / busbw["mean_busbw_gbps"])
            if busbw.get("mean_busbw_gbps") else None}


def _scaled_arms(root, arith):
    """One design's arms: the rates, the conditions, and whether the ring jammed."""
    arms = {a: _scaled(a, root) for a in ("1to1", "2to1", "plant")}
    got = {a: v["mean_large"] for a, v in arms.items() if v and v["mean_large"]}
    per_arm = arith.get("arms" if root == SCALED else "arms_3iter") or {}
    return {"design": root.name,
            "condition": {
                "fakeib_delay_scale": next((v["provenance"]["fakeib_delay_scale"] for v in arms.values() if v), None),
                "large_payload_bytes": next((int(v["busbw"]["ranks"][0]["nbytes"]) for v in arms.values() if v), None),
                "iters_large": next((int(v["provenance"]["iters_large"]) for v in arms.values() if v), None),
                "fakeib_ring_mb": next((v["provenance"].get("fakeib_ring_mb") for v in arms.values() if v), None),
                "rule": ("absolute rates from a scaled run are NOT bandwidth: FAKEIB_DELAY_SCALE multiplies the "
                         "modelled wire, so only the RATIO between arms is claimed")},
            "busbw_gbps": got,
            "jobs": [{"arm": a, "job_id": v["provenance"]["job_id"],
                      "iters_large": v["provenance"]["iters_large"],
                      "spec_key": v["provenance"]["spec_key"]} for a, v in arms.items() if v],
            "spread": {a: v["spread"] for a, v in arms.items() if v},
            "ring": {a: {"pair_demand_mib": round(v["pair_demand_mib"], 1),
                         "ring_mb": v["fakeib_ring_mb"], "jammed": v["ring_jammed"]}
                     for a, v in per_arm.items() if v}}


def _scaled_section(arith) -> dict:
    """The x1000 arms, and the ONE decision the plant exists to make.

    The plant's inputs are IDENTICAL to the 1:1 arm's (run.sh: `plant) SPEC_KEY=1to1; ARM_LABEL=2to1`)
    -- the label reaches only the report, never a rank -- so the plant is a REPLICATE of the 1:1 arm.
    Its job: a value near the 1:1 number means the RATE TABLE drove the run; a value near the 2:1
    number would mean the LABEL did.  The decision is mechanical (identical counters, asserted by
    test) with the measured distances reported beside it; a statistical margin is NOT assumed.

    TWO DESIGNS ARE RECORDED.  `scaled` is the tight one: 10 iterations, and a ring (FAKEIB_RING_MB=1024)
    large enough to hold every byte a rank posts, so no sender ever blocks.  `scaled-3iter` is the earlier
    3-iteration/256 MiB-ring design: its per-pair demand exceeded the ring, every arm jammed, and its
    2.40 ratio does NOT reproduce in the tight design -- it is recorded as RETRACTED, with the ring
    arithmetic that explains it, not as a result.
    """
    tight = _scaled_arms(SCALED, arith)
    loose = _scaled_arms(SCALED_3ITER, arith)
    ratios = arith.get("ratios") or {}
    ratio_3iter = ratios.get("measured_2to1_over_1to1_3iter_retracted")
    in_flight = {}
    for name, arm_data in (arith.get("arms") or {}).items():
        mean, mk, iters = (arm_data.get("mean_elapsed_s_per_iter"),
                           arm_data.get("makespan_bound_s"), arm_data.get("iters_large"))
        if mean and mk and iters:
            in_flight[name] = round(mk / (iters * mean), 2)
    one, two = tight["busbw_gbps"].get("1to1"), tight["busbw_gbps"].get("2to1")
    plant = tight["busbw_gbps"].get("plant")
    if one and two and plant:
        d1, d2 = abs(plant - one) / one, abs(plant - two) / two
        tight["plant"] = {
            "value_gbps": plant, "one_to_one_gbps": one, "two_to_one_gbps": two,
            "rel_distance_to_1to1": d1, "rel_distance_to_2to1": d2,
            "reads": "rate_table_1to1" if d1 < d2 else "label_2to1",
            # named as CONSISTENCY, not separation: one replicate, and the real argument is mechanical
            "consistent_with_1to1_table": d1 < d2,
            "mechanical_note": ("the plant's spec_key, counter bytes and per-WR charge are identical to the "
                                "1:1 arm's (tests/test_9pa0_rate_table.py asserts the charge equality), so the "
                                "LABEL hypothesis is eliminated by construction, not only by the numbers"),
            "bites": d1 < d2,
        }
    return {"condition": tight["condition"],
            "busbw_gbps": tight["busbw_gbps"],
            "jobs": tight["jobs"] + loose["jobs"],
            "spread": tight["spread"],
            "plant": tight.get("plant"),
            "tight": tight,
            "jammed_3iter": loose,
            "retraction": {
                # item 4: DERIVED, not typed -- uplink.py computes 2.414389 from the same two rates
                "ratio_2to1_over_1to1_3iter": ratio_3iter,
                "why": ("the 3-iteration arms demanded %.0f MiB per ordered pair against a 256 MiB ring "
                        "(ring.jammed true on all three), so their senders blocked on a full ring; the tight "
                        "design demands %.0f MiB against 1024 MiB, no sender blocks, and the same two rates "
                        "give %.3f instead of 2.414 -- the 2.40 was FLOW CONTROL, not the declared share"
                        % (loose["ring"].get("1to1", {}).get("pair_demand_mib") or 0,
                           tight["ring"].get("1to1", {}).get("pair_demand_mib") or 0,
                           (one / two) if (one and two) else 0))
                + (" (the retracted ratio itself is uplink's derived %.6f, not a typed constant)"
                   % ratio_3iter if ratio_3iter is not None else ""),
                "never_claimed": True},
            "wrs_in_flight": in_flight,
            "verdict_basis_note": (
                "the only INDEPENDENT bound is the serial one its own uplink_arithmetic produces: "
                "makespan_bound_s 33.028 s / 10 iters = 3.303 s/iter for the 2:1 arm (18.933 s / 10 = "
                "1.893 s/iter for 1:1). The measured wall, 0.2538 s/iter, is 13.01x below the 2:1 bound. "
                "That factor is MEASURED, not assumed: makespan/(iters x mean) is the mean number of WRs in "
                "flight, 13.01 for the 2:1 arm and 6.45 for 1:1 (wrs_in_flight). An earlier note divided the "
                "serial bound by an ASSUMED overlap of 14.4 to get a '229 ms overlapped bound' and then "
                "reported the measurement as '9% above' it -- the measurement compared against itself, with "
                "an underived factor; that figure is deleted. What the bounds cannot explain is the SIGN: at "
                "declared rates the 2:1 arm carries the larger wire term (1.744x per-WR, 1.186x "
                "byte-weighted) and measures 14% faster, so whatever exceeds the wire term is the "
                "emulation's CPU/scheduling work, not the declaration")}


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
    arith = uplink.derive()
    scaled = _scaled_section(arith)
    arith_ratios = arith.get("ratios") or {}
    # THE VERDICT IS ABOUT THE SCALED ARMS. The unscaled arms cannot see the declaration at all (4.4e-5 of
    # the signal, FINDING.md section 5). The tight design decides what the instrument CAN show; the 3-iter
    # design's 2.40 is retracted in scaled["retraction"], so it must not reach this verdict.
    verdict, basis = None, {}
    tight = scaled.get("tight") or {}
    if tight.get("busbw_gbps", {}).get("1to1") and tight.get("busbw_gbps", {}).get("2to1"):
        one, two = tight["busbw_gbps"]["1to1"], tight["busbw_gbps"]["2to1"]
        measured = one / two                      # 1to1 / 2to1, the same direction as vg7i's model
        bound = arith_ratios.get("max_possible_from_rate_assignment")
        noise = arith_ratios.get("replicate_noise_1to1_table")
        basis = {"measured_ratio_1to1_over_2to1": measured,
                 "arithmetic_max_from_rate_assignment": bound,
                 "measured_over_arithmetic_max": (measured / bound) if bound else None,
                 "replicate_noise_1to1_table": noise,
                 "declared_share_visible_as_slowdown": arith_ratios.get("declared_share_visible_as_slowdown"),
                 "plant": scaled.get("plant")}
        if scaled.get("plant", {}).get("bites") is False:
            verdict = "label_used_instead_of_the_rate_table"
        elif measured < 1.0:
            # the declaration's cost is not the term that decides the scaled arms' time: they are CPU/flow-
            # control bound, and the 2:1 arm measured FASTER than the 1:1 arm.  Naming it is the honest
            # close: the table is read (plant above), the modelled cost is not visible as time.
            verdict = "rate_table_read_but_declared_cost_not_visible"
        elif bound is not None and measured > bound:
            verdict = "mechanism_works_ratio_not_established"
        elif measured > 1.2:
            verdict = "mechanism_works_ratio_within_the_arithmetic_bound"
        else:
            verdict = "declared_share_not_visible_to_nccl"
    else:
        # item 5: the fallback used to emit the UNSCALED verdict, and for the unscaled 0.5146 that is
        # nccl_not_using_the_declared_uplink_share -- the claim not_claimed and FINDING section 5 disown.
        # A record must not be able to say it.  Refuse, naming the input that is missing.
        raise SystemExit(
            "gen_metrics: raw/scaled/ is missing or unreadable, so the only verdict available would be the "
            "UNSCALED one (%r), which this record explicitly disowns. Copy the scaled arms into raw/scaled/ "
            "before generating the record." % (unscaled_verdict,))
    return {
        "bead": "gpu-sim-9pa0",
        # the gate-citations checker refuses an artifact with no 'gate' key (measured: "INVALID ...
        # missing 'gate' citation"); this run is device work driven through gpqueue, not a gate, so the
        # value says exactly that rather than citing a gate that does not exist.
        "gate": "none -- device experiment driven through gpqueue; job ids in job.json",
        "claim": ("the declared 2:1 uplink share REACHES the ranks (the plant, whose inputs are byte-identical "
                  "to the 1:1 arm's, reads the 1:1 number) but at FAKEIB_DELAY_SCALE=1000 it is NOT visible as "
                  "time: with a ring that never jams the scaled arms are CPU/flow-control bound, the 2:1 arm "
                  "measures FASTER than the 1:1 arm, and the earlier 2.40 ratio is retracted (ring jam) -- this "
                  "instrument cannot establish the mechanism"),
        "not_claimed": ("(i) that the measured ratio EQUALS vg7i's 1.968 (a 256 MiB point-to-point time ratio, "
                        "not a ring number; the ring's arithmetic bound at this per-WR size is 1.744); "
                        "(ii) that a 2:1 leaf costs ~2x -- the tight measurement contradicts it, and the 2.40 "
                        "that suggested it was flow control, not the declared share (scaled.retraction); "
                        "(iii) absolute rates from the scaled arms, which are scaled and are not bandwidth"),
        # ARTIFACTS MUST NOT CITE A PRUNABLE WORKTREE: a run dir under .lab/wt stops being readable when the tree
    # is removed, and the gate refuses such a log (measured on gpu-sim-tbc7). Keep the last two components.
    # THE JOB ID IS THE CITATION; the run_dir is NOT recorded. A run dir under .lab/tmp is prunable, and a
    # committed path to it is a citation that stops resolving (the gate refuses such a log on tbc7); the
    # numbers are reproducible from the committed raw/ inputs instead.
    # item 2: the TOP-LEVEL rates are the scaled ones, so the top-level job ids must be the scaled ones
    # too.  The unscaled 3-iteration ids stay with the unscaled rates, where their numbers come from.
    "jobs": [{"arm": j["arm"], "job_id": j["job_id"], "basis": "scaled x1000 (busbw_gbps)"}
             for j in ((scaled.get("tight") or {}).get("jobs") or [])],
    "unscaled_jobs": [{"arm": k, "job_id": (v or {}).get("job_id"), "basis": "unscaled (unscaled_busbw_gbps)"}
                      for k, v in arms.items()],
        "absolute_rates_are_simulator_bound": (
            "NOT A BANDWIDTH. Per-iteration time at these sizes is dominated by FIXED cost (kernel launches "
            "through the shim, fake-runtime work, NCCL per-iteration overhead); the modelled wire costs "
            "microseconds. The unscaled busbw is a total-time throughput and must not be quoted as a wire "
            "bandwidth. Unscaled arms (large 16MiB): %s"
            % json.dumps({k: v for k, v in (large or {}).items() if v is not None}, sort_keys=True)),
        "scaled_runs": ("FAKEIB_DELAY_SCALE multiplies the modelled wire delay only (default 1.0 = unscaled). "
                        "At x%s the DECLARED share is read (plant) but its cost is NOT above the emulation's "
                        "own floor -- see scaled.tight and scaled.retraction. ABSOLUTE RATES FROM A SCALED RUN "
                        "ARE SCALED AND ARE NOT BANDWIDTH: no ratio is claimed either, because the tight arms "
                        "contradict the direction."
                        % (int(scaled.get("condition", {}).get("fakeib_delay_scale") or 1))),
        "busbw_gbps": (scaled.get("busbw_gbps") or {"small_1MiB": small, "large_16MiB": large}),
        "busbw_gbps_basis": ("SCALED x%d: absolute rates are NOT bandwidth, and no ratio is claimed (the tight "
                             "arms' order contradicts the declaration)"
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
                  "tight_design": scaled.get("plant")},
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
