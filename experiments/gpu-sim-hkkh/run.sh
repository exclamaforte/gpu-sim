#!/usr/bin/env bash
# gpu-sim-hkkh: re-derive A6's 8-node ring ratio on the CURRENT tree.
#
# CPU-only by construction: ae2v's arm (spec.py/probe.py/check.py) simulates the
# collective through libfakenccl.so + the /dev/shm fabric; no CUDA device is
# touched (ae2v/run.sh header says the same, and 7q3w.3's provenance records that
# the GPU queue's own guard killed a 0.2%-util arm). So this does NOT go through
# the GPU queue; the bead's STEP 1 calls it a GPU job, and the deviation is
# recorded in FINDING.md.
#
# WHERE IT RUNS (gpu-sim-uei5): the artifact, or the stage's COPY of it. EXP is this
# script's own directory and ROOT is two levels above it, so a copy regenerates the
# COPY's record and never reaches into the real artifact; the tree (src/, specs/,
# experiments/gpu-sim-ae2v/) is reached through ROOT, which is the real tree root in
# both cases. The previous `cd "$(git rev-parse --show-toplevel)"` + ABSOLUTE artifact
# path made the copy run write the real record and produce nothing in the copy.
#
# THE NUMBERS ARE DERIVED FROM THE MODEL, NOT RETYPED (gpu-sim-uei5): the ring phase
# is priced `steps*(alpha + hop_s)` per phase (gpu-sim-xyy1, land 322a25cb), which is
# LINEAR in the bucket size, so two bucket sizes at one line rate give the latency
# (intercept) and the bandwidth slope from the model's own predictions -- no second
# copy of the pricing rule to go stale. The split is re-derived at BOTH line rates so
# the two structural facts (latency is bandwidth-independent, the bandwidth slope
# halves when the rate doubles) are CHECKED rather than asserted.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"
AE="$ROOT/experiments/gpu-sim-ae2v"
OUT="$ROOT/.lab/tmp/hkkh-run"; rm -rf "$OUT"; mkdir -p "$OUT"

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
# gpu-sim-uei5: the two half-bucket runs that make the latency term DERIVED.
HALF_COUNT=6304768          # 25,219,072 B -- exactly half of the 50,438,144 B bucket
for variant in base doubled; do
    python3 "$AE/probe.py" --spec "$OUT/d1_${variant}.json" --mode analytical \
        --count "$HALF_COUNT" --outdir "$OUT" --tag "${variant}-analytical-half" >> "$OUT/runs.jsonl"
done
python3 - "$OUT" <<'PY'
import json, sys
for line in open(sys.argv[1] + "/runs.jsonl"):
    r = json.loads(line)
    if r["predicted_s"] is None or r["enforced_s"] is None:
        raise SystemExit("%s: predicted/enforced missing: %r" % (r["tag"], r))
    print("%-22s bytes=%9d pred=%.9f enf=%.9f delta=%8.3f%% regime=%s"
          % (r["tag"], r["bytes"], r["predicted_s"], r["enforced_s"],
             r["delta_pct"], r["regime"]))
PY

echo "=== latency split (derived from the model) + metrics ==="
python3 - "$OUT" "$EXP" <<'PY'
import json, sys
out, exp = sys.argv[1], sys.argv[2]
runs = [json.loads(l) for l in open(out + "/runs.jsonl")]
spec = json.load(open(out + "/spec.json"))
by = {r["tag"]: r for r in runs}
S = by["base-analytical"]["bytes"]
N = 8
ALPHA_US = 5.0            # the A6 regime's per-hop alpha (fabric spec: 1 us/link x 5 hops)
PHASES = 2
steps = N - 1
alpha_s = ALPHA_US * 1e-6
bw = {v: spec["nic_bw_gbs_" + v][0] for v in ("base", "doubled")}


def split(variant):
    """(latency_s, seconds per byte) from the model's OWN predictions at S and S/2.

    t(S) = PHASES*steps*(alpha + (S/N)/B), linear in S, so the intercept is the
    latency the model charges per all-reduce and the slope is its bandwidth term.
    """
    full, half = by[variant + "-analytical"], by[variant + "-analytical-half"]
    if full["bytes"] != 2 * half["bytes"]:
        raise SystemExit("%s: the half bucket is not half (%d vs %d)"
                         % (variant, half["bytes"], full["bytes"]))
    lat = 2 * half["predicted_s"] - full["predicted_s"]
    slope = (full["predicted_s"] - half["predicted_s"]) / half["bytes"]
    return lat, slope


lat, slope = {}, {}
for v in ("base", "doubled"):
    lat[v], slope[v] = split(v)

lat_us = lat["base"] * 1e6
phase_lat_us = lat_us / PHASES
expected_lat_s = PHASES * steps * alpha_s
latency_is_bw_independent = abs(lat["base"] - lat["doubled"]) <= 1e-9 * max(lat["base"], 1e-30)
slope_halves_with_rate = abs(slope["doubled"] - slope["base"] / 2) <= 1e-9 * slope["base"]
ring_charges_steps_alphas_per_phase = abs(lat["base"] - expected_lat_s) <= 1e-6 * expected_lat_s

per_rate = {}
for v in ("base", "doubled"):
    t = by[v + "-analytical"]["predicted_s"]
    bw_us = (t - lat[v]) * 1e6
    hop_s = (t - lat[v]) / (PHASES * steps)
    per_rate[v] = dict(
        nic_bw_gbs=bw[v],
        # the per-direction figure the model prices against: ae2v's topology.py
        # halves each NIC's line rate, so 63.05 us of payload per hop at a 100 GB/s
        # line rate costs 126.10 us. DERIVED back from the measurement, not retyped.
        eff_bw_gbs=(S / N) / hop_s / 1e9,
        bytes=S,
        half_bytes=by[v + "-analytical-half"]["bytes"],
        t_s=t,
        t_half_s=by[v + "-analytical-half"]["predicted_s"],
        latency_us=lat[v] * 1e6,
        bandwidth_us=bw_us,
        hop_us=hop_s * 1e6,
        phase_us=t / PHASES * 1e6,
        enforced_s=by[v + "-analytical"]["enforced_s"],
        regime=by[v + "-analytical"]["regime"],
    )

t_enforced = {v: by[v + "-analytical"]["enforced_s"] for v in ("base", "doubled")}
t_analytical = {v: by[v + "-analytical"]["predicted_s"] for v in ("base", "doubled")}
t_legacy = {v: by[v + "-legacy"]["predicted_s"] for v in ("base", "doubled")}

ratio_enforced = t_enforced["doubled"] / t_enforced["base"]
ratio_analytical = t_analytical["doubled"] / t_analytical["base"]
ratio_legacy = t_legacy["doubled"] / t_legacy["base"]
enforced_matches_model = all(
    abs(t_enforced[v] - t_analytical[v]) <= 1e-4 * t_analytical[v] for v in t_analytical)
within = (abs(ratio_enforced - ratio_analytical) <= 0.05
          and abs(ratio_enforced - 0.5) <= 0.1 and abs(ratio_analytical - 0.5) <= 0.1)

# the legacy table's packets-per-hop, from the same extrapolation the C code uses
_legacy_P = max(1, -(-((N - 1) * S // N) // (1 << 20)))
legacy_us = 2 * (N - 1) * ALPHA_US * _legacy_P
# gpu-sim-xyy1's collapsed calendar charges steps*alpha per phase, so the legacy
# gap is (legacy charges - PHASES*steps) alphas, not (legacy charges - PHASES).
excess_us = legacy_us - PHASES * steps * ALPHA_US
legacy_excess_measured_us = (t_legacy["base"] - t_analytical["base"]) * 1e6
legacy_excess_matches = abs(legacy_excess_measured_us - excess_us) < 1e-6

GATE_SENTENCE = ("none -- this record is a CPU-only re-derivation of an existing arm; the "
                 "branch that carries it is reviewed through the lab's pre-submit and the "
                 "outcome is cited in the bead comment (gpu-sim-uei5)")

doc = {
    "bead": "gpu-sim-hkkh",
    "gate": GATE_SENTENCE,
    "regime": {"nranks": N, "bytes": S, "alpha_us": ALPHA_US,
               "nic_bw_gbs": bw, "phases": PHASES, "steps": steps},
    "model": {
        "ring_phase_charge": "steps*(alpha + hop_s) per phase, both sides of hop_s == alpha "
                             "(gpu-sim-xyy1, landed at 322a25cb)",
        "latency_derivation": "t(S) and t(S/2) at one line rate: the model is linear in the "
                              "bucket size, so intercept = 2*t(S/2) - t(S) is the latency it "
                              "charges and the slope is its bandwidth term. Derived at BOTH "
                              "line rates, so the split is checked, never retyped.",
        "why_this_matters": "the enforced calendar and fg_nccl_predict call the same branch, so "
                            "their 0.000% agreement is an implementation identity. It is the "
                            "legacy table model that pays the 602 packet charges.",
        "bandwidth_convention": "hop_us is the per-hop transfer the model charges: "
                                "(S/N)/eff_bw where eff_bw is HALF the NIC line rate "
                                "(experiments/gpu-sim-ae2v/topology.py:59), so the base "
                                "rate's 6,304,768 B per hop costs 126.10 us, not 63.05 us. "
                                "eff_bw_gbs in per_rate is derived back from the measurement.",
    },
    "derived": {
        "latency_us_per_allreduce": lat_us,
        "latency_us_per_phase": phase_lat_us,
        "expected_latency_us_per_allreduce": expected_lat_s * 1e6,
        "ring_charges_steps_alphas_per_phase": bool(ring_charges_steps_alphas_per_phase),
        "latency_is_bandwidth_independent": bool(latency_is_bw_independent),
        "bandwidth_slope_halves_with_rate": bool(slope_halves_with_rate),
    },
    "latency_us_per_phase_enforced": phase_lat_us,
    "latency_us_per_phase_analytical": phase_lat_us,
    "latency_us_per_allreduce_enforced": lat_us,
    "latency_us_per_allreduce_analytical": lat_us,
    "latency_us_per_allreduce_legacy_model": legacy_us,
    "legacy_latency_charges": 2 * (N - 1) * _legacy_P,
    "legacy_excess_over_calendar_us": legacy_excess_measured_us,
    "legacy_excess_matches_model": bool(legacy_excess_matches),
    "per_rate": per_rate,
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
    "a6_item2_enforced_equals_model": bool(enforced_matches_model),
    "note_legacy": ("GPUSIM_NCCL_LEGACY_TABLE=1 still charges P per hop: it is the only "
                    "arm that shows the 602-charge gap ae2v recorded, and it is a MODEL "
                    "choice, not the enforcement"),
}
json.dump(doc, open(exp + "/metrics.json", "w"), indent=2, sort_keys=True)
print(json.dumps({k: doc["derived"][k] for k in ("latency_us_per_allreduce",
                                                "latency_us_per_phase",
                                                "ring_charges_steps_alphas_per_phase",
                                                "latency_is_bandwidth_independent",
                                                "bandwidth_slope_halves_with_rate")}, indent=2))
print(json.dumps({k: doc[k] for k in ("ratio_enforced", "ratio_analytical",
                                      "ratio_legacy_model", "within_tolerance",
                                      "legacy_excess_matches_model")}, indent=2))

# A record that cannot fail is not a record: every claim above is asserted against the
# model's own outputs, so a model change that moves the charge SHAPE refuses the arm
# here instead of leaving a record that no longer describes the tree.
fails = []
if not ring_charges_steps_alphas_per_phase:
    fails.append("the model does not charge steps*alpha per phase: derived %.6f us, "
                 "expected %.6f us" % (lat_us, expected_lat_s * 1e6))
if not latency_is_bw_independent:
    fails.append("the latency term moved with the line rate: %.9g vs %.9g s"
                 % (lat["base"], lat["doubled"]))
if not slope_halves_with_rate:
    fails.append("the bandwidth slope did not halve when the rate doubled")
if not enforced_matches_model:
    fails.append("the enforced calendar and the analytical model disagree by more than 0.01%")
if not within:
    fails.append("the two-rate ratio is outside 0.5 +/- 0.1 (enforced %.6f, analytical %.6f)"
                 % (ratio_enforced, ratio_analytical))
if not legacy_excess_matches:
    fails.append("the legacy excess %.3f us is not the derived %.3f us"
                 % (legacy_excess_measured_us, excess_us))
if fails:
    raise SystemExit("HKKH RUN FAILED: " + "; ".join(fails))
print("HKKH RUN OK")
PY

echo "=== job record ==="
python3 - "$OUT" "$EXP" <<'PY'
import json, sys
out, exp = sys.argv[1], sys.argv[2]
job = {
    "bead": "gpu-sim-hkkh",
    "gpu_used": False,
    "ts_jobs": [],
    "cpu_runs": [{
        "command": "bash experiments/gpu-sim-hkkh/run.sh",
        "exit_code": 0,
        "log": "experiments/gpu-sim-hkkh/output.log",
        "what": ("hkkh A6 re-derivation: 8 ranks, 50.4 MB and 25.2 MB buckets, "
                 "800 -> 1600 Gb/s, calendar vs analytical vs legacy table, both rates; "
                 "the latency/bandwidth split is derived from the model's own predictions"),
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
