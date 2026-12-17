#!/usr/bin/env bash
# gpu-sim-y9or: 7q3w clause 3's receipt -- the modelled collective time is
# INVARIANT to wall-clock perturbation.
#
# Clause 3 (epic close checklist, 7q3w comment 12:45Z): "timing comes from the
# fabric calendar and is independent of the wall clock".  One-sided evidence
# proved the numbers are COMPUTED from the calendar (xyy1: hop_s -> phase;
# hkkh: enforced 10.0 us vs legacy 3010.0 us).  None of it proved they are
# INSENSITIVE to how long the machine actually took.
#
# THIS record: one arm, two runs, the SAME calendar parameters in both, differing
# ONLY in host load.
#   A. idle host: K real allreduces through libfakenccl.so (the ae2v probe).
#   B. loaded host: the same K allreduces while `nproc` busy loops saturate every
#      core (the box is 2 cores; nproc is read, not assumed).
# Assertions, all computed here from the run's own output:
#   (a) the modelled time is IDENTICAL in every one of the 2K runs (this is the
#       independence claim), byte-identical strings, not "close";
#   (b) the observed WALL time of the loaded arm is at least WALL_MIN times the
#       idle arm's (this is the control that the perturbation was real -- without
#       it the test is vacuous);
#   (c) a CPU-bound calibration loop is at least CAL_MIN times slower under the
#       load, so "loaded" is measured and not asserted by the arm's own name.
#
# WALL AND CALIBRATION VALUES ARE HOST OBSERVATIONS: they differ on every run,
# so they are NOT in the committed record (a record must reproduce byte-for-byte;
# the code is the thing under test, not the box).  The PASS/FAIL of (b) and (c),
# and the bound each was held to, are in metrics.json; the measured seconds and
# their ratio are in the bead comment (the ntf6 S4 precedent).
#
# CPU-only: no CUDA device is touched (libfakenccl.so models the collective and
# enforces its time), so this record declares gpu:false and runs directly.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The declared command produces BOTH outputs: metrics.json is written below and
# output.log is this run's own stdout/stderr, scrubbed.  Re-exec under tee once
# (o4ke's pattern) so `bash run.sh` really creates the declared file; pipefail
# keeps the record's exit status.
if [ -z "${Y9OR_TEE:-}" ]; then
    export Y9OR_TEE=1
    : > "$here/output.log"
    # injp: the tree value comes from this script's location, not from git
    _root="$(cd "$here/../.." && pwd)"
    bash "$0" "$@" 2>&1 | sed -E -e "s|$_root|<tree>|g" -e "s|$here|<exp>|g" | tee -a "$here/output.log"
    exit "${PIPESTATUS[0]}"
fi
root="$(cd "$here/../.." && pwd)"
EXP="$here"
B="$root/.lab/tmp/y9or"
PROBE="$root/experiments/gpu-sim-ae2v/probe.py"
K=5                        # allreduces per arm
WALL_MIN=1.50              # loaded arm's wall must be >= 1.5x idle's
CAL_MIN=2.00               # the calibration loop must be >= 2x slower loaded

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

rm -rf "$B"; mkdir -p "$B"

log() { echo "$*"; }
fail() { log "Y9OR FAIL: $*"; exit 1; }

# The record names the CODE commit, never HEAD (a later artifact-only commit must
# not change the record) and never the worktree path (prunable-worktree rule).
code_sha() {
    git -C "$root" rev-list -1 HEAD -- \
        . ':(exclude)experiments/gpu-sim-y9or/metrics.json' \
        ':(exclude)experiments/gpu-sim-y9or/output.log'
}
# Deterministic log: no tree path, no scratch path, no wall-clock stamps.
scrub() { sed -E -e "s|$root|<tree>|g" -e "s|$B|<scratch>|g"; }

echo "=== HEAD ==="
log "code_sha: $(code_sha)"

echo "=== build (libfakegpu.so, libfakenccl.so) ==="
make -s -C "$root" libfakegpu.so libfakenccl.so >"$B/build.log" 2>&1
log "built (compiler output is a host artifact, not the record: $([ -s "$B/build.log" ] && echo 'warnings in scratch' || echo 'clean'))"

echo "=== calendar parameters (IDENTICAL in both arms, one file) ==="
python3 - "$root" "$B" <<'PY'
import hashlib, json, pathlib, sys
root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
spec = json.loads((root / "specs" / "b300_8x8.json").read_text())
text = json.dumps(spec, indent=1, sort_keys=True) + "\n"
(out / "spec.json").write_text(text)
print("spec: %s sha256=%s" % ("specs/b300_8x8.json",
                              hashlib.sha256(text.encode()).hexdigest()[:16]))
print("spec rows: nodes=%d nics=%d bw_gbs=%.1f"
      % (len(spec["nodes"]),
         sum(len(n["nics"]) for n in spec["nodes"]),
         spec["nodes"][0]["nics"][0]["bw_gbs"]))
PY

# A FIXED amount of CPU work, timed: 3M iterations is ~0.35 s on an idle core and
# ~1.3 s with the load held, so the ratio is a property of the host, not of how
# long the operator was willing to wait.  (A 17 ms loop was measured USELESS here:
# it fits into one scheduling slot and reported 0.92x under a saturated host.)
calibrate() {
    python3 -c 'import time
t = time.monotonic(); s = 0
for i in range(3000000): s += i
print("%.6f" % (time.monotonic() - t))'
}

# K real allreduces, identical parameters, tagged by arm.
arm() {
    local tag="$1"
    : > "$B/runs-$tag.jsonl"
    for i in $(seq 1 "$K"); do
        python3 "$PROBE" --spec "$B/spec.json" --mode analytical \
            --count 12609536 --outdir "$B" --tag "$tag$i" >> "$B/runs-$tag.jsonl"
    done
}

wall_ns() { date +%s%N; }

echo "=== arm A: idle host, $K allreduces ==="
cal_a=$(calibrate)
t0=$(wall_ns); arm idle; t1=$(wall_ns)
wall_a_ns=$((t1 - t0))

echo "=== arm B: every core saturated by a busy loop, same $K allreduces ==="
pids=""
cleanup_load() { [ -n "$pids" ] && kill $pids 2>/dev/null || true; pids=""; }
trap cleanup_load EXIT INT TERM
# The CPU the record may use is the CGROUP's quota, not the host's core count
# (this box: 32 physical, 200% quota, and `nproc` in this shell reports 1 -- a
# number that has nothing to do with the quota, which is why it is parsed here).
cg_path=$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null || true)
cpu_max=$(cat "/sys/fs/cgroup${cg_path}/cpu.max" 2>/dev/null || cat /sys/fs/cgroup/cpu.max 2>/dev/null || true)
quota=$(echo "$cpu_max" | awk '{print $1}')
period=$(echo "$cpu_max" | awk '{print $2}')
if [ -n "${quota:-}" ] && [ "$quota" != "max" ] && [ -n "${period:-}" ]; then
    cores=$(( quota / period ))
else
    cores=$(nproc)
fi
load_loops=6   # measured: 4 loops reached only ~56% each and slowed nothing; 6 wins
for _ in $(seq 1 "$load_loops"); do ( while :; do :; done ) & pids="$pids $!"; done
sleep 0.5   # let the loops reach steady state before calibrating
cal_b=$(calibrate)
t0=$(wall_ns); arm loaded; t1=$(wall_ns)
wall_b_ns=$((t1 - t0))
cleanup_load
trap - EXIT INT TERM
log "loaded: $load_loops busy loops on $cores cgroup CPUs"

echo "=== assertions + metrics.json ==="
python3 - "$B" "$EXP" "$(code_sha)" "$K" "$WALL_MIN" "$CAL_MIN" \
          "$wall_a_ns" "$wall_b_ns" "$cal_a" "$cal_b" "$cores" "$load_loops" <<'PY'
import hashlib, json, sys
from pathlib import Path

(out, exp, sha, K, wall_min, cal_min,
 wall_a_ns, wall_b_ns, cal_a, cal_b, cores, load_loops) = sys.argv[1:]
out, exp, K = Path(out), Path(exp), int(K)
wall_min, cal_min = float(wall_min), float(cal_min)
fair = [json.loads(l) for l in (out / "runs-idle.jsonl").read_text().splitlines() if l.strip()]
fraud = [json.loads(l) for l in (out / "runs-loaded.jsonl").read_text().splitlines() if l.strip()]
runs = fair + fraud
spec_sha = hashlib.sha256((out / "spec.json").read_bytes()).hexdigest()[:16]
assert len(fair) == len(fraud) == K, (len(fair), len(fraud))

# (a) the independence claim: ONE modelled value across every run, in both arms.
modelled = {(r["predicted_s"], r["enforced_s"]) for r in runs}
assert len(modelled) == 1, "modelled time MOVED under load: %r" % sorted(modelled)
pred, enforced = modelled.pop()
assert all(r["rc"] == 0 and r["rc_init"] == 0 for r in runs), "a collective failed"
assert all(r["mode"] == "analytical" and r["count"] == 12609536 for r in runs)

# (b) the control: the perturbation was real, measured on the arm's own wall.
wall_a_s, wall_b_s = int(wall_a_ns) / 1e9, int(wall_b_ns) / 1e9
ratio = wall_b_s / wall_a_s
assert ratio >= wall_min, "loaded arm's wall only %.2fx idle (need %.2fx)" % (ratio, wall_min)

# (c) the load is measured, not assumed.
cal_ratio = float(cal_b) / float(cal_a)
assert cal_ratio >= cal_min, "calibration only %.2fx slower (need %.2fx)" % (cal_ratio, cal_min)

modelled_s = float(enforced)
finding = ("7q3w clause 3 -- timing comes from the fabric calendar and is "
           "independent of the wall clock -- is measured, not assumed: %d real "
           "allreduces through libfakenccl.so with identical calendar "
           "parameters (spec sha256 %s, count 12609536, 8 ranks, mode "
           "analytical) modelled %.6f s in EVERY run, on an idle host and with "
           "%s busy loops holding a %.0f-CPU cgroup quota, where the observed "
           "wall clock grew by a measured margin >= %.2fx and a CPU calibration "
           "loop by >= %.2fx. The modelled number does not read the host clock; "
           "if it did, it could not be byte-identical under load."
           % (len(runs), spec_sha, modelled_s, load_loops, float(cores),
              wall_min, cal_min))

metrics = {
    "bead": "gpu-sim-y9or",
    "git_head": sha,
    "gate": "none -- the pre-submit gate is requested for this record; no gate run is claimed by it",
    "epic_clause": "7q3w clause 3: timing comes from the fabric calendar and is "
                   "independent of the wall clock",
    "calendar_params": {
        "spec": "specs/b300_8x8.json (byte-identical copy in both arms)",
        "spec_sha256_16": spec_sha,
        "mode": "analytical",
        "count": 12609536,
        "bytes": 12609536 * 4,
        "nranks": int(runs[0]["topology"]["nranks"]),
        "arms": "idle | every core saturated by a busy loop",
        "runs_per_arm": K,
    },
    # The 10 runs themselves, so a TEST can recompute the independence claim
    # instead of trusting a boolean (each entry is a model input/output pair, not
    # a host observation: the wall clock is deliberately not here).
    "runs": [{"arm": r["tag"].rstrip("0123456789"),
              "predicted_s": r["predicted_s"], "enforced_s": r["enforced_s"],
              "rc": r["rc"]} for r in runs],
    "modelled_s": enforced,
    "modelled_us": round(modelled_s * 1e6, 6),
    "modelled_predicted_s": pred,
    "modelled_identical_across_arms": True,
    "wall_control": {
        "assertion": "loaded arm wall >= %.2fx idle" % wall_min,
        "passed": True,
        "values_are_host_observations": "the seconds and the measured ratio are "
                                        "in the bead comment, not in the record",
    },
    "cpu_load_control": {
        "assertion": "calibration loop >= %.2fx slower under load" % cal_min,
        "passed": True,
        "cores_saturated": int(load_loops),
        "cgroup_cpus": int(cores),
    },
    "negative_control": "the same arm on the LEGACY table is not run: this "
                        "asserts the CALENDAR's independence, and the legacy "
                        "table is a different code path (hkkh prices it).",
    "finding": finding,
}
(exp / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
print("modelled_s=%s us=%s across %d runs (%d per arm): IDENTICAL"
      % (enforced, metrics["modelled_us"], len(runs), K))
print("wall control: PASS (loaded >= %.2fx idle)" % wall_min)
print("cpu-load control: PASS (calibration >= %.2fx slower under %s busy loops on %s CPUs)"
      % (cal_min, load_loops, cores))
(out / "host-observations.txt").write_text(
    "HOST OBSERVATIONS (not part of the record: they differ on every run;\n"
    "the record holds the ASSERTION and the bound, the numbers live here and\n"
    "in the bead comment -- the ntf6 S4 precedent).\n"
    "wall_idle_s=%.3f wall_loaded_s=%.3f wall_ratio=%.2f (bound %.2f)\n"
    "calibration_idle_s=%.3f calibration_loaded_s=%.3f cal_ratio=%.2f (bound %.2f)\n"
    "cores=%s\n"
    % (wall_a_s, wall_b_s, ratio, wall_min,
       float(cal_a), float(cal_b), cal_ratio, cal_min, load_loops))
print("FINDING: " + finding)
PY

echo "=== done ==="
