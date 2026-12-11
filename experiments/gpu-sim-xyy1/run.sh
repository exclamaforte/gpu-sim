#!/usr/bin/env bash
# gpu-sim-xyy1 STEP 0 (no code change): tabulate the ring-phase latency term
# across the hop_s = alpha boundary, and assert the two properties a model of a
# network must have -- monotone non-decreasing in hop_s, and phase >= steps*alpha
# at every row.
#
# The numbers are the CODE's, not a rewrite of it: every row is one real
# allreduce through libfakenccl.so (experiments/gpu-sim-ae2v/probe.py), and the
# predicted time is the shim's fg_nccl_predict reading, taken from the trace it
# writes.  The formula printed beside each row is only used to name WHICH branch
# the code took and the latency charge that branch applies.
#
# CPU-only: the arm simulates the calendar; no CUDA device is touched (ae2v's
# run.sh header says the same).  It is therefore run directly, not through the
# GPU queue.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(git rev-parse --show-toplevel)"
ROOT="$PWD"; EXP="$ROOT/experiments/gpu-sim-xyy1"; AE="$ROOT/experiments/gpu-sim-ae2v"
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

# hop_s targets in us.  The first list is ascending across the boundary; the
# pair straddles hop_s = alpha by 0.04% and is the discontinuity demonstration.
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
by = {(r["bytes"], round(r["predicted_s"], 12)): r for r in runs}

ALPHA_US = 5.0
N = 8
STEPS = N - 1
EFF_BW = 25.0e9          # bw_gbs 50 -> effective 25 (the topology builder halves it)
ROWS = [0.01, 1.0, 4.9, 5.0, 5.1, 10.0, 63.05, 126.0]
PAIR = [4.999, 5.001]


def row_for(hop_us):
    """The run whose bytes realize this hop_s (bytes fixed the mapping)."""
    count = int(round(hop_us * 1e-6 * N * EFF_BW / 4))
    for r in runs:
        if r["count"] == count:
            return r
    raise SystemExit("no run for hop_s %.4f us (count %d)" % (hop_us, count))


def candidates(hop_us):
    """Both branch formulas, in the shim's own units (src/fakegpu_nccl.c:650).
    WHICH branch the code took is read off the code's own time, not assumed:
    at hop_s == alpha the C test `hop_s > alpha_s` is decided by a 1-ulp
    floating-point difference (5.0*1e-6 vs 125000/25e9), so guessing it from
    the decimal value would be a claim about the model, not a reading of it."""
    hop_s, alpha_s = hop_us * 1e-6, ALPHA_US * 1e-6
    return {"pipelined": alpha_s + STEPS * hop_s,
            "serialised": STEPS * (alpha_s + hop_s)}


rows = []
for hop_us in ROWS:
    r = row_for(hop_us)
    cand = candidates(hop_us)
    phase_code = r["predicted_s"] / 2.0          # predicted_s is the 2-phase allreduce
    # Which formula did the CODE apply?  The one its own time equals.
    branch = min(cand, key=lambda k: abs(phase_code - cand[k]))
    matches = abs(phase_code - cand[branch]) <= 1e-9 * max(cand[branch], 1e-30)
    lat = ALPHA_US * 1e-6 if branch == "pipelined" else STEPS * ALPHA_US * 1e-6
    rows.append({
        "hop_s_us": hop_us,
        "bytes": r["bytes"],
        "branch": branch if matches else "NEITHER",
        "phase_total_us_code": phase_code * 1e6,
        "phase_total_us_serialised": cand["serialised"] * 1e6,
        "phase_total_us_pipelined": cand["pipelined"] * 1e6,
        "phase_lat_us": lat * 1e6,
        "allreduce_us_code": r["predicted_s"] * 1e6,
        "regime": r["regime"],
        "code_matches_a_branch_formula": matches,
    })

# (a) monotone non-decreasing in hop_s, on the CODE's times
violations = [(a["hop_s_us"], b["hop_s_us"], a["allreduce_us_code"], b["allreduce_us_code"])
              for a, b in zip(rows, rows[1:])
              if b["allreduce_us_code"] < a["allreduce_us_code"] - 1e-12]
# (b) phase >= steps*alpha at every row
floor_us = STEPS * ALPHA_US
below_floor = [r["hop_s_us"] for r in rows if r["phase_total_us_code"] < floor_us - 1e-9]

# boundary: 0.04% faster link, how much slower is the predicted phase?
lo, hi = row_for(PAIR[0]), row_for(PAIR[1])
lo_us, hi_us = lo["predicted_s"] * 1e6, hi["predicted_s"] * 1e6
jump_pct = (lo_us / hi_us - 1.0) * 100.0        # positive = the FASTER link is slower
boundary = {
    "hop_s_us": PAIR,
    "allreduce_us_code": [lo_us, hi_us],
    "link_speedup_pct": (PAIR[1] / PAIR[0] - 1.0) * 100.0,
    "faster_link_is_slower_pct": jump_pct,
    "tolerance_pct": 1.0,
    "within_tolerance": abs(jump_pct) <= 1.0,
}

doc = {
    "bead": "gpu-sim-xyy1",
    "step": "STEP 0: monotonicity + phase >= steps*alpha across hop_s = alpha",
    "code": {
        "ring_branch": "src/fakegpu_nccl.c:650-656 (predictor) and the matching enforced window",
        "formula_as_coded": "hop_s > alpha: phase_total = alpha + steps*hop_s, phase_lat = alpha;"
                            " else phase_total = steps*(alpha+hop_s), phase_lat = steps*alpha",
        "nccl_ring_model": "T = 2(n-1)*alpha + 2(n-1)/n * S/B  (steps*alpha + steps*hop_s per phase)",
    },
    "regime": {"nranks": N, "steps": STEPS, "alpha_us": ALPHA_US,
               "nic_bw_gbs_bidirectional": 50.0, "eff_bw_gbs": 25.0},
    "rows": rows,
    "assert_monotone": {"holds": not violations, "violations": violations},
    "assert_phase_ge_steps_alpha": {"floor_us": floor_us, "holds": not below_floor,
                                    "rows_below_floor_us": below_floor},
    "boundary": boundary,
    "verdict": ("PRE-FIX: the model is NOT monotone in hop_s and the boundary jump is"
                " %.2f%% for a %.2f%% faster link" % (jump_pct, boundary["link_speedup_pct"]))
               if violations else "monotone across the boundary; no discontinuity",
}
with open(exp + "/metrics.json", "w") as fh:
    json.dump(doc, fh, indent=1, sort_keys=True)
    fh.write("\n")

print("%-10s %10s %12s %12s %10s %10s" %
      ("hop_s_us", "bytes", "phase_us", "phase_lat_us", "branch", "regime"))
for r in rows:
    print("%-10.3f %10d %12.3f %12.3f %10s %10s" %
          (r["hop_s_us"], r["bytes"], r["phase_total_us_code"],
           r["phase_lat_us"], r["branch"], r["regime"]))
print()
print("assert monotone non-decreasing in hop_s: %s" % ("PASS" if not violations else "FAIL"))
for a, b, ta, tb in violations:
    print("  violation: hop %.4f -> %.4f us, allreduce %.3f -> %.3f us (%.2f%% drop)"
          % (a, b, ta, tb, (1 - tb / ta) * 100))
print("assert phase >= steps*alpha (= %.1f us) at every row: %s"
      % (floor_us, "PASS" if not below_floor else "FAIL %s" % below_floor))
print("boundary: hop_s %.3f -> %.3f us (link %.2f%% faster) predicts allreduce %.3f -> %.3f us"
      % (PAIR[0], PAIR[1], boundary["link_speedup_pct"], lo_us, hi_us))
print("  the faster link is %.2f%% SLOWER (tolerance %.1f%%): %s"
      % (jump_pct, boundary["tolerance_pct"],
         "within tolerance" if boundary["within_tolerance"] else "DISCONTINUOUS"))
print("code matches one branch formula at every row: %s"
      % all(r["code_matches_a_branch_formula"] for r in rows))
ulp = row_for(5.0)
print("at hop_s == alpha exactly (%.0f B) the code took the %s branch: phase %.3f us,"
      " i.e. the branch is decided by the 1-ulp C test, not by the physical quantity"
      % (ulp["bytes"],
         "pipelined" if abs(ulp["predicted_s"] * 5e5 - (ALPHA_US + STEPS * ALPHA_US))
         < abs(ulp["predicted_s"] * 5e5 - STEPS * 2 * ALPHA_US) else "serialised",
         ulp["predicted_s"] * 5e5))
PY

echo "=== metrics.json ==="; cat "$EXP/metrics.json"
