#!/usr/bin/env python3
"""gpu-sim-fwc6: derive the suite-budget metrics from the committed measurement.

Input  (committed, both pure data):  durations.json  -- nodeid -> [wall_s, cpu_s]
                                    policy.json     -- the recorded fast/slow rule
Output (committed, byte-reproducible): metrics.json

The output is a pure function of the two inputs: no clock, no host state, no
randomness. That is what makes it checkable by re-running this generator
(run.sh refuses on a byte difference).

The per-test windows do NOT cover collection or session-scoped fixture setup:
`wall_total_s` is the sum of the per-test windows, which is why it is smaller
than the suite's own wall time. It is the right quantity for a LANE decision
(what a test costs) and the wrong one for predicting the whole command
(collection is a fixed add-on; see conditions.json wall_s for the whole run).
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
BUCKETS = [(0, 1), (1, 5), (5, 20), (20, 60), (60, 300), (300, 10 ** 9)]
# gpu-sim-fwc6: the bead's central question is WHERE the fast lane stops being
# representative of the full suite, so the record carries the whole curve, not just the
# chosen point. Each row is what the fast lane would cost if the threshold were there.
CANDIDATE_THRESHOLDS = [5, 10, 20, 30, 60, 90, 120, 300]


def load(name):
    with open(HERE / name, encoding="utf-8") as fh:
        return json.load(fh)


def bucket_key(lo, hi):
    return "%d-%ds" % (lo, hi) if hi < 10 ** 9 else ">=%ds" % lo


def bucket_of(seconds):
    for lo, hi in BUCKETS:
        if lo <= seconds < hi:
            return bucket_key(lo, hi)
    raise AssertionError(seconds)


def main():
    durations = load("durations.json")["tests"]
    policy = load("policy.json")
    threshold = float(policy["slow_lane_threshold_s"])
    fast_budget = float(policy["fast_lane_budget_s"])

    rows = sorted(((wall, cpu, nodeid) for nodeid, (wall, cpu) in durations.items()),
                  key=lambda r: (-r[0], r[2]))
    wall_total = round(sum(r[0] for r in rows), 3)
    cpu_total = round(sum(r[1] for r in rows), 3)
    slow = [r for r in rows if r[0] >= threshold]
    fast = [r for r in rows if r[0] < threshold]
    fast_projected = round(sum(r[0] for r in fast), 3)

    buckets = {bucket_key(lo, hi): 0 for lo, hi in BUCKETS}
    for wall, _cpu, _nodeid in rows:
        buckets[bucket_of(wall)] += 1

    def pct(part, whole):
        return round(100.0 * part / whole, 1) if whole else 0.0

    # per-FUNCTION totals: a marker marks a function, so the lane decision is made there
    per_function = {}
    for wall, _cpu, nodeid in rows:
        base = nodeid.split("[", 1)[0]
        per_function[base] = round(per_function.get(base, 0.0) + wall, 3)
    # what LEAVES the fast lane at the chosen threshold, by file: a threshold that drops
    # the only end-to-end exercise of a subsystem is not just cheaper, it is less
    # representative, and the record must say which files that is.
    slow_by_file = {}
    for base, wall in per_function.items():
        if wall >= threshold:
            f = base.split("::", 1)[0]
            slow_by_file.setdefault(f, [0, 0.0])
            slow_by_file[f][0] += 1
            slow_by_file[f][1] = round(slow_by_file[f][1] + wall, 3)
    excluded_by_file = {f: {"funcs": n, "wall_s": w}
                        for f, (n, w) in sorted(slow_by_file.items())}
    curve = []
    for t in CANDIDATE_THRESHOLDS:
        over = [w for w in per_function.values() if w >= t]
        curve.append({
            "threshold_s": t,
            "excluded_functions": len(over),
            "excluded_wall_s": round(sum(over), 3),
            "excluded_share_pct": pct(sum(over), wall_total),
            "fast_projected_s": round(wall_total - sum(over), 3),
            "fits_budget": (wall_total - sum(over)) <= fast_budget,
        })

    out = {
        # experiments/*/metrics.json must carry a 'gate' citation; this record is a
        # measurement, not a gate run, so it declares that (the checker reports
        # declared-none without failing it).
        "gate": policy["gate_note"],
        "tests_total": len(rows),
        "wall_total_s": wall_total,
        "cpu_total_s": cpu_total,
        "wall_median_s": rows[len(rows) // 2][0],
        "wall_p90_s": rows[int(len(rows) * 0.10)][0],
        "wall_max_s": rows[0][0],
        "top20": [{"test": n, "wall_s": w, "cpu_s": c} for w, c, n in rows[:20]],
        "top20_wall_sum_s": round(sum(r[0] for r in rows[:20]), 3),
        "top20_share_pct": pct(sum(r[0] for r in rows[:20]), wall_total),
        "slow_lane": {
            "threshold_s": threshold,
            "count": len(slow),
            "wall_sum_s": round(sum(r[0] for r in slow), 3),
            "cpu_sum_s": round(sum(r[1] for r in slow), 3),
            "share_pct": pct(sum(r[0] for r in slow), wall_total),
        },
        "fast_lane": {
            "budget_s": fast_budget,
            "projected_s": fast_projected,
            "count": len(fast),
            "headroom_s": round(fast_budget - fast_projected, 3),
            "fits": fast_projected <= fast_budget,
        },
        "buckets": buckets,
        "threshold_curve": curve,
        "excluded_by_file": excluded_by_file,
        "candidate_thresholds_s": CANDIDATE_THRESHOLDS,
    }
    (HERE / "metrics.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    print("metrics: %d tests, wall %.1fs (cpu %.1fs); slow lane %d tests %.1fs (%.1f%%); "
          "fast lane projected %.1fs vs budget %.0fs -> %s"
          % (out["tests_total"], wall_total, cpu_total, len(slow),
             out["slow_lane"]["wall_sum_s"], out["slow_lane"]["share_pct"],
             fast_projected, fast_budget, "FITS" if out["fast_lane"]["fits"] else "OVER"))


if __name__ == "__main__":
    main()
