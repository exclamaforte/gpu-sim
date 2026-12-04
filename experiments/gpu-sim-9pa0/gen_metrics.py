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
MODEL_RATIO = 1.968        # vg7i's analytical answer for a 2:1 leaf; the CLAIM, not the result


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
    verdict = None
    if ratio is not None:
        if 1.7 <= ratio <= 2.3:
            verdict = "model_and_nccl_agree"
        elif ratio < 1.7:
            verdict = "nccl_not_using_the_declared_uplink_share"
        else:
            verdict = "arbitration_costs_more_than_modelled"
    return {
        "bead": "gpu-sim-9pa0",
        # the gate-citations checker refuses an artifact with no 'gate' key (measured: "INVALID ...
        # missing 'gate' citation"); this run is device work driven through gpqueue, not a gate, so the
        # value says exactly that rather than citing a gate that does not exist.
        "gate": "none -- device experiment driven through gpqueue; job ids in job.json",
        "claim": ("real NCCL's ring all-reduce, paced per rank pair by rates DERIVED from the declared "
                  "spine-leaf, reproduces the declared oversubscription cost; and the plant (1:1 spec under "
                  "a 2:1 label) fails to reproduce it"),
        # ARTIFACTS MUST NOT CITE A PRUNABLE WORKTREE: a run dir under .lab/wt stops being readable as soon as
    # the tree is removed, and the gate refuses it (measured on gpu-sim-tbc7).
    # ARTIFACTS MUST NOT CITE A PRUNABLE WORKTREE: a run dir under .lab/wt stops being readable when the tree
    # is removed, and the gate refuses such a log (measured on gpu-sim-tbc7). Keep the last two components.
    "jobs": [{"arm": k, "job_id": (v or {}).get("job_id"),
              "run_dir": "/".join(str((v or {}).get("run_dir") or "").replace(".lab/wt/", "").split("/")[-3:])}
                 for k, v in arms.items()],
        "busbw_gbps": {"small_1MiB": small, "large_16MiB": large},
        "ratio_1to1_over_2to1": ratio,
        "model_ratio_vg7i": MODEL_RATIO,
        "verdict": verdict,
        "plant": {"ratio_1to1_over_plant": plant_ratio,
                  "reproduced_the_2to1_number": repro,
                  "bites": (not repro) if repro is not None else None},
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
        # the gate's CPU-side contract: a BW line per arm, from the RECORDED arms, with their job ids
        for arm, bw in sorted((rec.get("busbw_gbps") or {}).get("large_16MiB", {}).items()):
            job = next((j["job_id"] for j in rec["jobs"] if j["arm"] == arm), "?")
            print("BW arm=%s busbw_gbps=%s (job %s)" % (arm, bw, job))
        return 0
    out.write_text(json.dumps(rec, indent=2) + "\n")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    main()


def _emitter_xml_identical():
    """Derive the boolean instead of asserting it: emit both specs through our emitter and compare the bytes."""
    try:
        sys.path.insert(0, str(HERE))
        import nccl_topo  # type: ignore
        one = nccl_topo.emit(rank_count=8, numas=2, racks=[1, 1, 1, 1], spec="1to1")
        two = nccl_topo.emit(rank_count=8, numas=2, racks=[1, 1, 1, 1], spec="2to1")
        return bool(one == two)
    except Exception as exc:  # never silently claim equality
        print("gen_metrics: cannot derive the emitter comparison (%s: %s) -- recording None"
              % (type(exc).__name__, exc), file=sys.stderr)
        return None
