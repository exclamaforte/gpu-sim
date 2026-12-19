#!/usr/bin/env python3
"""Re-derive experiments/gpu-sim-7q3w.5/metrics.json from committed evidence.

Why this exists (gpu-sim-umk4): the record was captured from a live GPU job
whose per-run directories lived under .lab/tmp (now gone).  The committed
manifest.json carries the run records and the committed A-1..D-5.log phase
logs carry the program output and the control's own ASSERT lines, so every
number in metrics.json is a deterministic function of committed bytes.

This generator is the artifact's declared measuring mode (measure.json):
check_metrics_staleness deletes metrics.json in a copy and runs
`python3 gen_metrics.py --write`, which must reproduce the committed bytes.
No clock, no queue, no device: the only inputs are the committed files here.
"""
import argparse
import importlib.util
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent


def _load_capture():
    spec = importlib.util.spec_from_file_location("capture_7q3w5", HERE / "capture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CAPTURE = _load_capture()
AR_RE = CAPTURE.AR_RE
P2P_RE = CAPTURE.P2P_RE
WEDGE_RE = CAPTURE.WEDGE_RE

# The capture ran on 2026-11-23 and capture.py wrote datetime.now(); no
# committed input records the capture wall time, so it is frozen here as the
# canonical constant instead of being invented on each regeneration.
CAPTURED_AT_UTC = "2026-11-23T02:01:44.946508+00:00"

# The gate citation in the committed record (first written at metrics-only
# commit 84302e3b; umk4 qualifies its historical claim and makes its delta
# clause a machine-checkable path list over 9959349c..this tip); capture.py
# could not know it, so the deterministic mode reproduces it.
GATE = (
    "scripts/gate.sh --fast PASS at tip 9959349c (15 hard stages passed, 0 failed, "
    "1 skipped = the suite, which --fast skips); gate logs "
    ".lab/gate-logs/9959349c-20261123T022834Z. At 84302e3b only this metrics file "
    "had changed after the 9959349c gate, and the directory was then otherwise "
    "byte-identical to 6180b8cb. Later landed commits (a248114b, 26cd176d, 2e18203f) "
    "and this umk4 branch changed the directory further; the current changed paths "
    "after the 9959349c gate are listed below. UNVERIFIABLE FOR THIS TIP: handle none, "
    "because the rows are a gpqueue GPU job (20261123t014332-bef05369) and gpqueue "
    "keeps no .lab/runs record; the gate directory is the record. delta: "
    "experiments/gpu-sim-7q3w.5/capture.py, "
    "experiments/gpu-sim-7q3w.5/control_record.json, "
    "experiments/gpu-sim-7q3w.5/gen_metrics.py, "
    "experiments/gpu-sim-7q3w.5/measure.json, "
    "experiments/gpu-sim-7q3w.5/metrics.json; earlier, umk4 regenerated this record "
    "through its deterministic measuring mode after rewriting the stale dmabuf "
    "wording; earlier, the gate at 6180b8cb was RED on this very file (append-only "
    "row dliz_gate_citations: 'no run handle cited'), and the gate at 03202cc4 was "
    "13/15 on v5l3_pin_coverage (numeric-thread pins missing from run.sh, fixed "
    "before 6180b8cb)."
)

WIRE_OK = {
    0: "ASSERT ok: rank0: no dropped recv WR and no remote access error on the wire",
    1: "ASSERT ok: rank1: no dropped recv WR and no remote access error on the wire",
}


def evidence(rec):
    """Facts for one run, read from its committed phase log and manifest entry."""
    text = (HERE / f"{rec['phase']}-{rec['rep']}.log").read_text(errors="replace")
    allreduce = {}
    for m in AR_RE.finditer(text):
        allreduce[int(m.group(1))] = {
            "n": int(m.group(2)), "expected": float(m.group(3)),
            "value": float(m.group(4)), "max_abs_err": float(m.group(5)),
            "bad": int(m.group(6)),
        }
    p2p = {}
    for m in P2P_RE.finditer(text):
        tail = m.group(3)
        entry = {"nbytes": int(m.group(2))}
        mm = re.search(r"mismatches=(\d+)", tail)
        if mm:
            entry["mismatches"] = int(mm.group(1))
        if "sent=1" in tail:
            entry["sent"] = 1
        p2p[int(m.group(1))] = entry
    wedges = [(int(a), int(b)) for a, b in WEDGE_RE.findall(text)]
    return {
        "phase": rec["phase"], "rep": rec["rep"], "rc": rec["rc"],
        "wall_s": rec["wall_s"], "run_dir": rec["run_dir"],
        "rank_rc": {"0": rec["rank0_rc"], "1": rec["rank1_rc"]},
        "allreduce": {str(k): v for k, v in allreduce.items()},
        "p2p": {str(k): v for k, v in p2p.items()},
        "wire_clean": WIRE_OK[0] in text and WIRE_OK[1] in text,
        "rank1_posts_conn": bool(rec["rank1_posts_conn"]),
        "rank0_sees_inbound": bool(rec["rank0_sees_inbound"]),
        "rank0_posts_payload": bool(rec["rank0_posts_payload"]),
        "rank1_gets_payload": bool(rec["rank1_gets_payload"]),
        "rank1_p2p_line": bool(rec["rank1_p2p_line"]),
        "wedged": bool(wedges),
        "wedge_last_rings": wedges[-1] if wedges else None,
        "nccl_named_ib_device": "NET/IB : Using [0]mlx5_0" in text,
        "socket_fallback": "Initialized NET plugin Socket" in text,
    }


def build():
    manifest = json.loads((HERE / "manifest.json").read_text())
    nrep = manifest["config"]["nrep"]
    wedge_timeout = manifest["config"]["wedge_timeout_s"]
    recs = manifest["records"]
    if len(recs) != nrep * 4:
        raise SystemExit(f"expected {nrep*4} records, got {len(recs)}")
    by_phase = defaultdict(list)
    for rec in recs:
        by_phase[rec["phase"]].append(evidence(rec))
    for phase in "ABCD":
        if len(by_phase[phase]) != nrep:
            raise SystemExit(f"phase {phase}: {len(by_phase[phase])} runs, want {nrep}")

    exact_ar = CAPTURE.exact_ar
    exact_p2p = CAPTURE.exact_p2p
    clean_wire = CAPTURE.clean_wire
    wedge_case = CAPTURE.wedge_case

    def walls(phase):
        return [ev["wall_s"] for ev in by_phase[phase]]

    b_walls = walls("B")
    cd_walls = walls("C") + walls("D")
    margin_ratio = min(cd_walls) / max(b_walls) if max(b_walls) > 0 else 0.0

    checks = {
        "A_all_runs_exit_zero": all(ev["rc"] == 0 for ev in by_phase["A"]),
        "A_allreduce_exact_every_run": all(exact_ar(ev) for ev in by_phase["A"]),
        "A_p2p_byte_identical_every_run": all(exact_p2p(ev) for ev in by_phase["A"]),
        "A_wire_clean_every_run": all(clean_wire(ev) for ev in by_phase["A"]),
        "B_all_runs_exit_zero": all(ev["rc"] == 0 for ev in by_phase["B"]),
        "B_p2p_byte_identical_every_run": all(exact_p2p(ev) for ev in by_phase["B"]),
        "B_wire_clean_every_run": all(clean_wire(ev) for ev in by_phase["B"]),
        "B_no_allreduce_claim_any_run": all(not ev["allreduce"] for ev in by_phase["B"]),
        "C_wedges_every_run": all(wedge_case(ev) for ev in by_phase["C"]),
        "D_wedges_every_run": all(wedge_case(ev) for ev in by_phase["D"]),
        "B_sender_posted_the_payload_every_run": all(
            ev["rank0_posts_payload"] for ev in by_phase["B"]),
        "B_receiver_delivered_the_payload_every_run": all(
            ev["rank1_gets_payload"] for ev in by_phase["B"]),
        "B_wall_under_quarter_of_wedge_timeout":
            max(b_walls) * 4 < wedge_timeout,
        "C_D_wall_at_least_wedge_timeout": min(cd_walls) >= wedge_timeout,
        "much_margin_between_B_and_C_D": margin_ratio >= 4.0,
        "nccl_named_our_ib_device_every_run": all(
            ev["nccl_named_ib_device"] for phase in "ABCD" for ev in by_phase[phase]),
        "no_socket_fallback_any_run": not any(
            ev["socket_fallback"] for phase in "ABCD" for ev in by_phase[phase]),
    }

    def dist(vals):
        return {"min": min(vals), "median": round(statistics.median(vals), 2),
                "max": max(vals), "values": vals}

    phases_out = {}
    for phase in "ABCD":
        evs = by_phase[phase]
        phases_out[phase] = {
            "n": len(evs),
            "rcs": [ev["rc"] for ev in evs],
            "rank_rc": [ev["rank_rc"] for ev in evs],
            "wall_s": [ev["wall_s"] for ev in evs],
            "rank1_posts_conn": [ev["rank1_posts_conn"] for ev in evs],
            "rank0_sees_inbound": [ev["rank0_sees_inbound"] for ev in evs],
            "rank0_posts_payload": [ev["rank0_posts_payload"] for ev in evs],
            "rank1_gets_payload": [ev["rank1_gets_payload"] for ev in evs],
            "rank1_p2p_line": [ev["rank1_p2p_line"] for ev in evs],
            "wedge_last_rings": [ev["wedge_last_rings"] for ev in evs],
            "p2p_mismatches": [ev["p2p"].get("1", {}).get("mismatches")
                               for ev in evs],
            "allreduce_bad": [ev["allreduce"].get("0", {}).get("bad") for ev in evs],
        }

    return {
        "bead": "gpu-sim-7q3w.5",
        "captured_at_utc": CAPTURED_AT_UTC,
        "scope": CAPTURE.scope_text(nrep),
        "shape_chosen": CAPTURE.SHAPE_CHOSEN,
        "config": {"nrep": nrep, "wedge_timeout_s": wedge_timeout},
        "phases": phases_out,
        "margin": {
            "phase_B_wall_s": dist(b_walls),
            "phase_C_D_wall_s": dist(cd_walls),
            "ratio_min_wedge_wall_over_max_B_wall": round(margin_ratio, 2),
            "meaning": (
                "B completes in well under a quarter of the rank timeout, while "
                "every C and D run was still wedged when the timeout killed it; "
                "the wedge is a deadlock, not a slow path."
            ),
        },
        "wedge_signature": CAPTURE.WEDGE_SIGNATURE,
        "result": {"checks": checks},
        "error_budget": CAPTURE.error_budget(),
        "gate": GATE,
        "evidence": {
            "run_sh": "experiments/gpu-sim-7q3w.5/run.sh",
            "control_sh": "experiments/gpu-sim-7q3w.5/control_p2p.sh",
            "capture_py": "experiments/gpu-sim-7q3w.5/capture.py",
            "output_log": "experiments/gpu-sim-7q3w.5/output.log",
            "manifest": "experiments/gpu-sim-7q3w.5/manifest.json",
            "per_run_logs": sorted(p.name for p in HERE.glob("[ABCD]-[0-9]*.log")),
            "job_json": "experiments/gpu-sim-7q3w.5/job.json",
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true", help="write metrics.json")
    g.add_argument("--check", action="store_true",
                   help="compare the fresh derivation with committed metrics.json")
    args = ap.parse_args(argv)
    blob = json.dumps(build(), indent=2) + "\n"
    path = HERE / "metrics.json"
    if args.write:
        path.write_text(blob)
        sys.stdout.write(f"wrote {path.name} (%d bytes)\n" % len(blob.encode()))
        return 0
    if args.check:
        current = path.read_text()
        if current != blob:
            sys.stderr.write("FAIL: metrics.json does not match the fresh derivation\n")
            return 1
        sys.stdout.write("OK: metrics.json matches a fresh derivation\n")
        return 0
    sys.stdout.write(blob)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
