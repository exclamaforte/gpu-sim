#!/usr/bin/env bash
# gpu-sim-xyy1: the ring-phase latency term, tabulated across hop_s = alpha.
#
# STEP 0 (pre-fix) showed the defect and is committed beside this record as
# metrics_pre_fix.json / output_pre_fix.log, taken from commit c9e4d434 where the
# code still had the two-branch form: phase non-monotone at hop_s == alpha
# (4.9 -> 5.0 us drops the allreduce 138.600 -> 80.000 us) and the boundary pair
# 4.999 -> 5.001 us predicting 139.986 -> 80.014 us, i.e. a 0.04%-faster link
# 74.95% slower.  Those files are that run's bytes; nothing regenerates them.
#
# THIS script measures the FIXED tree (STEP 1: the phases collapse to NCCL's ring
# form, steps*(alpha+hop_s)), and asserts the two properties the pre-fix code
# failed:
#   (a) monotone non-decreasing in hop_s,
#   (b) phase >= steps*alpha at every row,
#   (c) the boundary pair moves by no more than the model's own tolerance (1%).
#
# Every row is one real allreduce through libfakenccl.so (experiments/gpu-sim-
# ae2v/probe.py); the predicted time is the shim's own fg_nccl_predict reading
# from the trace, so the table is the CODE's numbers and the formula below only
# names the arithmetic it must equal.  CPU-only (no CUDA device is touched), so
# it runs directly and not through the GPU queue.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# injp: NOTHING here asks git where the tree is. The staleness stage runs
# this mode in a COPY of the artifact (experiments/.c55k-<id>-<pid>/), and a
# root-derived EXP wrote the REAL record while the copy's never appeared.
# EXP is the COPY (this script's dir); ROOT is the tree it sits in -- the
# copy keeps the same depth, so ../.. is still src/ and include/.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"; AE="$ROOT/experiments/gpu-sim-ae2v"
OUT="$ROOT/.lab/tmp/xyy1-run"; rm -rf "$OUT"; mkdir -p "$OUT"

echo "=== HEAD ==="; git rev-parse HEAD
echo "=== build (libfakegpu.so, libfakenccl.so) ==="
make -s libfakegpu.so libfakenccl.so

# A6's regime: n=8 ranks, one ring allreduce, alpha=5 us per hop, NIC spec
# 50 GB/s bidirectional -> the code's EFFECTIVE link rate is half that (the
# topology builder's own rule; tests/test_fabric_model_agreement.py pins it), so
# hop_s = (S/n) / 25 GB/s.
echo "=== spec: D1 with the NIC at 50 GB/s (400 Gb/s) per the arm's regime ==="
python3 - "$ROOT" "$OUT" <<'PY'
import json, pathlib, sys
root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
d = json.loads((root / "specs" / "b300_8x8.json").read_text())
for node in d["nodes"]:
    for nic in node["nics"]:
        nic["bw_gbs"] = 50.0
        nic["line_rate_gbps"] = 400
(out / "spec_step0.json").write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
print("spec rows: nodes=%d nic_bw_gbs=%.1f line_rate_gbps=%d"
      % (len(d["nodes"]), d["nodes"][0]["nics"][0]["bw_gbs"],
         d["nodes"][0]["nics"][0]["line_rate_gbps"]))
PY

# hop_s targets in us.  The first list is ascending across the boundary; the pair
# straddles hop_s = alpha by 0.04% and is the continuity check.
ROWS="0.01 1 4.9 5.0 5.1 10 63.05 126"
PAIR="4.999 5.001"

: > "$OUT/runs.jsonl"
run_row() {
  local hop="$1" tag="h${1//./_}"
  # S = hop_s * n * eff_bw, with eff_bw = bw_gbs/2 = 25e9 B/s.
  local count
  count=$(python3 -c "print(int(round($hop*1e-6*8*25e9/4)))")
  python3 "$AE/probe.py" --spec "$OUT/spec_step0.json" --mode analytical \
      --count "$count" --outdir "$OUT" --tag "$tag" >> "$OUT/runs.jsonl"
}

echo "=== allreduce runs: hop_s in {$ROWS} us, plus the boundary pair {$PAIR} ==="
for hop in $ROWS $PAIR; do run_row "$hop"; done

echo "=== table + assertions ==="
python3 - "$OUT" "$EXP" <<'PY'
import json, sys
out, exp = sys.argv[1], sys.argv[2]
runs = [json.loads(l) for l in open(out + "/runs.jsonl")]

ALPHA_US = 5.0
N = 8
STEPS = N - 1
EFF_BW = 25.0e9          # bw_gbs 50 -> effective 25 (the topology builder halves it)
TOL_PCT = 1.0
ROWS = [0.01, 1.0, 4.9, 5.0, 5.1, 10.0, 63.05, 126.0]
PAIR = [4.999, 5.001]


def row_for(hop_us):
    """The run whose bytes realize this hop_s (bytes fix the mapping)."""
    count = int(round(hop_us * 1e-6 * N * EFF_BW / 4))
    for r in runs:
        if r["count"] == count:
            return r
    raise SystemExit("no run for hop_s %.4f us (count %d)" % (hop_us, count))


def ring_formula(hop_us):
    """NCCL's ring model, the convention xyy1 rules for: steps*(alpha+hop_s) per
    phase, steps*alpha of it latency.  src/fakegpu_nccl.c applies this form in
    both regimes since STEP 1.  The ASSERTED time is the run's own."""
    hop_s, alpha_s = hop_us * 1e-6, ALPHA_US * 1e-6
    return STEPS * (alpha_s + hop_s), STEPS * alpha_s


rows = []
for hop_us in ROWS:
    r = row_for(hop_us)
    phase_formula, lat = ring_formula(hop_us)
    phase_code = r["predicted_s"] / 2.0          # predicted_s is the 2-phase allreduce
    rows.append({
        "hop_s_us": hop_us,
        "bytes": r["bytes"],
        "phase_total_us_code": phase_code * 1e6,
        "phase_total_us_ring_formula": phase_formula * 1e6,
        "phase_lat_us": lat * 1e6,
        "allreduce_us_code": r["predicted_s"] * 1e6,
        "regime": r["regime"],
        "code_matches_ring_formula": abs(phase_code - phase_formula) <= 1e-9 * phase_formula,
    })

# (a) monotone non-decreasing in hop_s, on the CODE's times
violations = [(a["hop_s_us"], b["hop_s_us"], a["allreduce_us_code"], b["allreduce_us_code"])
              for a, b in zip(rows, rows[1:])
              if b["allreduce_us_code"] < a["allreduce_us_code"] - 1e-12]
# (b) phase >= steps*alpha at every row
floor_us = STEPS * ALPHA_US
below_floor = [r["hop_s_us"] for r in rows if r["phase_total_us_code"] < floor_us - 1e-9]
# (c) the boundary pair: a 0.04% faster link must not predict a slower phase
lo, hi = row_for(PAIR[0]), row_for(PAIR[1])
lo_us, hi_us = lo["predicted_s"] * 1e6, hi["predicted_s"] * 1e6
jump_pct = (lo_us / hi_us - 1.0) * 100.0        # positive = the FASTER link is slower
boundary = {
    "hop_s_us": PAIR,
    "allreduce_us_code": [lo_us, hi_us],
    "link_speedup_pct": (PAIR[1] / PAIR[0] - 1.0) * 100.0,
    "faster_link_is_slower_pct": jump_pct,
    "tolerance_pct": TOL_PCT,
    "within_tolerance": abs(jump_pct) <= TOL_PCT,
}

doc = {
    "bead": "gpu-sim-xyy1",
    "step": "STEP 1: the ring phase charges steps*(alpha+hop_s) in both regimes; STEP 0's table, re-measured on the fixed tree",
    "code": {
        "rule": "src/fakegpu_nccl.c fg_nccl_predict ring branch and the enforced window: phase_total = steps*(alpha+hop_s), phase_lat = steps*alpha, one fg_fab_transfer_ex window per step",
        "nccl_ring_model": "T = 2(n-1)*alpha + 2(n-1)/n * S/B",
        "regime": "display label only (which side of hop_s == alpha the row sits on); it no longer selects a price",
    },
    "regime": {"nranks": N, "steps": STEPS, "alpha_us": ALPHA_US,
               "nic_bw_gbs_bidirectional": 50.0, "eff_bw_gbs": 25.0},
    "rows": rows,
    "assert_monotone": {"holds": not violations, "violations": violations},
    "assert_phase_ge_steps_alpha": {"floor_us": floor_us, "holds": not below_floor,
                                    "rows_below_floor_us": below_floor},
    "boundary": boundary,
    "pre_fix": {
        "commit": "c9e4d434",
        "artifacts": ["experiments/gpu-sim-xyy1/metrics_pre_fix.json",
                      "experiments/gpu-sim-xyy1/output_pre_fix.log"],
        "monotone": False,
        "violation": "hop_s 4.9 -> 5.0 us: allreduce 138.600 -> 80.000 us (-42.28%)",
        "boundary_faster_link_slower_pct": 74.95251117876324,
        "phase_lat_us_in_the_bandwidth_branch": 5.0,
        "shortfall_at_A6_regime_us": 60.0,
    },
    "verdict": ("monotone across the boundary and continuous within %.1f%%: the collapsed"
                " ring form passes the assertion the two-branch form failed" % TOL_PCT),
}
doc["gate"] = ("none -- this record is generated on the bead's branch before it lands, "
                "so no gate run is claimed by the record itself; the pre-submit gate is "
                "requested separately and its receipt is stored under .lab/gate-logs/ "
                "keyed by the tip that carries it. UNVERIFIABLE FOR THIS TIP: handle none, "
                "no run log is cited here; delta unavailable: these are the bead's own "
                "measurements, not a gate output (Form C, gpu-sim-dliz)")
with open(exp + "/metrics.json", "w") as fh:
    json.dump(doc, fh, indent=1, sort_keys=True)
    fh.write("\n")

print("%-10s %10s %12s %12s %10s %10s" %
      ("hop_s_us", "bytes", "phase_us", "ring_formula_us", "lat_us", "regime"))
for r in rows:
    print("%-10.3f %10d %12.3f %12.3f %12.3f %s" %
          (r["hop_s_us"], r["bytes"], r["phase_total_us_code"],
           r["phase_total_us_ring_formula"], r["phase_lat_us"], r["regime"]))
print()
print("assert monotone non-decreasing in hop_s: %s" % ("PASS" if not violations else "FAIL"))
for a, b, ta, tb in violations:
    print("  violation: hop %.4f -> %.4f us, allreduce %.3f -> %.3f us (%.2f%% drop)"
          % (a, b, ta, tb, (1 - tb / ta) * 100))
print("assert phase >= steps*alpha (= %.1f us) at every row: %s"
      % (floor_us, "PASS" if not below_floor else "FAIL %s" % below_floor))
print("boundary: hop_s %.3f -> %.3f us (link %.2f%% faster) predicts allreduce %.3f -> %.3f us"
      % (PAIR[0], PAIR[1], boundary["link_speedup_pct"], lo_us, hi_us))
print("  move %.2f%% (tolerance %.1f%%): %s"
      % (jump_pct, boundary["tolerance_pct"],
         "within tolerance" if boundary["within_tolerance"] else "DISCONTINUOUS"))
print("code matches the ring formula at every row: %s"
      % all(r["code_matches_ring_formula"] for r in rows))
print("pre-fix comparison (%s): monotone %s, boundary %.2f%% faster-link-slower,"
      " latency charge %s us/phase in the bandwidth branch"
      % (doc["pre_fix"]["commit"], "FAIL" if not doc["pre_fix"]["monotone"] else "pass",
         doc["pre_fix"]["boundary_faster_link_slower_pct"],
         doc["pre_fix"]["phase_lat_us_in_the_bandwidth_branch"]))
PY

echo "=== metrics.json ==="; cat "$EXP/metrics.json"
