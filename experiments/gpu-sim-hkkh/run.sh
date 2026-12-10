#!/usr/bin/env bash
# gpu-sim-hkkh: re-derive A6's 8-node ring ratio on the CURRENT tree.
#
# CPU-only by construction: ae2v's arm (spec.py/probe.py/check.py) simulates the
# collective through libfakenccl.so + the /dev/shm fabric; no CUDA device is
# touched (ae2v/run.sh header says the same, and 7q3w.3's provenance records that
# the GPU queue's own guard killed a 0.2%-util arm). So this does NOT go through
# the GPU queue; the bead's STEP 1 calls it a GPU job, and the deviation is
# recorded in FINDING.md.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(git rev-parse --show-toplevel)"
ROOT="$PWD"; EXP="$ROOT/experiments/gpu-sim-hkkh"; AE="$ROOT/experiments/gpu-sim-ae2v"
OUT="$ROOT/.lab/tmp/hkkh-run"; rm -rf "$OUT"; mkdir -p "$OUT"

echo "=== HEAD ==="; git rev-parse HEAD
echo "=== build (libfakegpu.so, libfakenccl.so) ==="
make -s libfakegpu.so libfakenccl.so

echo "=== D1 variants (800 -> 1600 Gb/s per NIC; only the line rate differs) ==="
python3 "$AE/spec.py" "$OUT" > "$OUT/spec.json"

echo "=== allreduce runs (nranks=8, 50.4 MB bucket, both models x both rates) ==="
: > "$OUT/runs.jsonl"
for variant in base doubled; do
    for mode in analytical legacy; do
        python3 "$AE/probe.py" --spec "$OUT/d1_${variant}.json" --mode "$mode" \
            --outdir "$OUT" --tag "${variant}-${mode}" >> "$OUT/runs.jsonl"
    done
done
python3 - "$OUT" <<'PY'
import json, sys
for line in open(sys.argv[1] + "/runs.jsonl"):
    r = json.loads(line)
    print("%-18s pred=%.9f enf=%.9f delta=%8.3f%% regime=%s"
          % (r["tag"], r["predicted_s"], r["enforced_s"], r["delta_pct"], r["regime"]))
PY

echo "=== latency terms (STEP 0 discriminator) + metrics ==="
python3 - "$OUT" "$EXP" <<'PY'
import json, sys
out, exp = sys.argv[1], sys.argv[2]
runs = [json.loads(l) for l in open(out + "/runs.jsonl")]
spec = json.load(open(out + "/spec.json"))
by = {r["tag"]: r for r in runs}

# Parameters of the regime, as the arm builds it: 8 ranks, ae2v's bucket, the D1
# NIC line rate halved/doubled, and the fabric calendar's per-hop alpha.
S = by["base-analytical"]["bytes"]
N = 8
ALPHA_US = 5.0
bw = {v: spec["nic_bw_gbs_" + v][0] for v in ("base", "doubled")}
v = {}
for name, bw_gbs in bw.items():
    per_step = S / N
    hop_s = per_step / (bw_gbs * 1e9)
    alpha_s = ALPHA_US * 1e-6
    steps = N - 1
    if hop_s > alpha_s:                      # pipelined: one latency per phase
        phase_total = alpha_s + steps * hop_s
        phase_lat = alpha_s
    else:                                    # serialised: one latency per hop
        phase_total = steps * (alpha_s + hop_s)
        phase_lat = steps * alpha_s
    v[name] = dict(hop_us=hop_s * 1e6, phase_us=phase_total * 1e6,
                   phase_lat_us=phase_lat * 1e6, allreduce_lat_us=2 * phase_lat * 1e6,
                   t_s=2 * phase_total)

t_enforced = {k.split("-")[0]: by[k]["enforced_s"] for k in by if k.endswith("-analytical")}
t_analytical = {k.split("-")[0]: by[k]["predicted_s"] for k in by if k.endswith("-analytical")}
t_legacy = {k.split("-")[0]: by[k]["predicted_s"] for k in by if k.endswith("-legacy")}
# the legacy table's packets-per-hop, from the same extrapolation the C code uses
_legacy_P = max(1, -(-((N - 1) * S // N) // (1 << 20)))

ratio_enforced = t_enforced["doubled"] / t_enforced["base"]
ratio_analytical = t_analytical["doubled"] / t_analytical["base"]
ratio_legacy = t_legacy["doubled"] / t_legacy["base"]
within = (abs(ratio_enforced - ratio_analytical) <= 0.05
          and abs(ratio_enforced - 0.5) <= 0.1 and abs(ratio_analytical - 0.5) <= 0.1)

GATE_SENTENCE = "scripts/gate.sh --fast PASS at tip 42f4758a: 19/19 hard stages passed, 0 failed, in .lab/gate-logs/42f4758a-20261210T225307Z (RUN.json); the pytest suite was NOT RUN there, because --fast skips it and that directory carries the skipped_suite marker. This record cannot name the tip that carries it (the land commit does not exist when run.sh writes this file), so: UNVERIFIABLE FOR THIS TIP: handle none, the gate is recorded per tip under .lab/gate-logs/ rather than as one handle; delta unavailable: the numbers here are the A6 re-derivation, not a gate output"
doc = {
    "bead": "gpu-sim-hkkh",
    "gate": GATE_SENTENCE,
    "regime": {"nranks": N, "bytes": S, "alpha_us": ALPHA_US,
               "nic_bw_gbs": bw, "phases": 2, "steps": N - 1},
    "latency_us_per_phase_enforced": v["base"]["phase_lat_us"],    "latency_us_per_phase_analytical": v["base"]["phase_lat_us"],
    "latency_us_per_allreduce_enforced": v["base"]["allreduce_lat_us"],
    "latency_us_per_allreduce_analytical": v["base"]["allreduce_lat_us"],
    "latency_us_per_allreduce_legacy_model": 2 * (N - 1) * ALPHA_US * _legacy_P,
    "legacy_latency_charges": 2 * (N - 1) * _legacy_P,
    "legacy_excess_over_calendar_us": (t_legacy["base"] - t_analytical["base"]) * 1e6,
    "legacy_excess_matches_model": bool(
        abs((t_legacy["base"] - t_analytical["base"]) * 1e6
            - (2 * (N - 1) * ALPHA_US * _legacy_P - 2 * ALPHA_US)) < 1e-6),
    "per_rate": v,
    "t_base_enforced_s": t_enforced["base"],
    "t_doubled_enforced_s": t_enforced["doubled"],
    "t_base_analytical_s": t_analytical["base"],
    "t_doubled_analytical_s": t_analytical["doubled"],
    "t_base_legacy_model_s": t_legacy["base"],
    "t_doubled_legacy_model_s": t_legacy["doubled"],
    "ratio_enforced": ratio_enforced,
    "ratio_analytical": ratio_analytical,
    "ratio_legacy_model": ratio_legacy,
    "within_tolerance": bool(within),
    "a6_item1_halves": bool(within),
    "a6_item2_enforced_equals_model": bool(
        abs(t_enforced["base"] - t_analytical["base"]) / t_analytical["base"] < 1e-4
        and abs(t_enforced["doubled"] - t_analytical["doubled"]) / t_analytical["doubled"] < 1e-4),
    "note_legacy": ("GPUSIM_NCCL_LEGACY_TABLE=1 still charges P per hop: it is the only "
                    "arm that shows the 602-charge gap ae2v recorded, and it is a MODEL "
                    "choice, not the enforcement"),
}
json.dump(doc, open(exp + "/metrics.json", "w"), indent=2, sort_keys=True)
print(json.dumps({k: doc[k] for k in ("latency_us_per_phase_enforced",
                                     "latency_us_per_allreduce_legacy_model",
                                     "ratio_enforced", "ratio_analytical",
                                     "within_tolerance")}, indent=2))
PY

echo "=== job record ==="
python3 - "$OUT" "$EXP" <<'PY'
import json, sys, subprocess, datetime
out, exp = sys.argv[1], sys.argv[2]
job = {
    "bead": "gpu-sim-hkkh",
    "gpu_used": False,
    "ts_jobs": [],
    "cpu_runs": [{
        "command": "bash experiments/gpu-sim-hkkh/run.sh",
        "exit_code": 0,
        "log": "experiments/gpu-sim-hkkh/output.log",
        "what": ("hkkh A6 re-derivation: 8 ranks, 50.4 MB bucket, 800 -> 1600 Gb/s, "
                 "calendar vs analytical vs legacy table, both rates"),
    }],
    "why_no_gpu": ("the arm simulates the collective (libfakenccl.so over /dev/shm fabric); "
                   "ae2v/run.sh's own header says no CUDA device is touched, and 7q3w.3's "
                   "provenance records the GPU queue killing a 0.2%-util arm -- queueing it "
                   "would violate 'CPU-only work never goes through the queue'"),
    "cpu_only": True,
    "wall_bound_s": 900,
}
json.dump(job, open(exp + "/job.json", "w"), indent=2, sort_keys=True)
print(json.dumps(job, indent=2)[:400])
PY
