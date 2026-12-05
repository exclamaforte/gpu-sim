#!/usr/bin/env python3
"""Derive experiments/gpu-sim-qfgy/metrics.json from committed bytes -- never a hand-typed number.

WHY THIS ARTIFACT EXISTS (gpu-sim-qfgy): the v2 measurement contract's acceptance threshold was
5 * sigma, with sigma estimated PER CELL from ~20 launches as (p95 - p05)/3.29. At n=20 the "p95" index
int(20*0.95) is 19 -- the MAXIMUM -- so a single slow launch (usually the cold first one) set the
threshold for that cell. Admission became a lottery over which cell caught a slow launch.

WHAT THE FIX CLAIMS, and what it does NOT (PI ruling 2026-12-02): the established result is STABILITY --
one session-level floor (60 empty launches, first 5 discarded, sigma = 1.4826 * MAD) shared by every cell
collapses the threshold spread from 1023.6% around the committed v2 median (this arm's 56
`divergent_branch` rows, scoped) to 0%. ADMISSION is a separate,
corpus-scoped measurement: on THIS run's 56 cells it is the number below, and no other corpus' number may
be quoted for these cells. The reviewer's 11-12-cell curve belongs to a corpus whose cells reach ~6 us; the
route to raising admission here is gpu-sim-21no (raise the work per cell), not a weaker estimator.

INPUTS (all committed; the sole measured input is a rows file produced by a gpqueue job, cited in job.json):
  experiments/gpu-sim-u5r4/measured_rows_v2.jsonl             -- the pre-fix rows (per-cell thresholds)
  experiments/gpu-sim-u5r4/measured_rows_v2_sessionfloor.jsonl -- one session under the fix
  tests/test_qfgy_session_floor.py, tests/test_qfgy_staleness_scope.py -- the arms, RUN here, not counted

Nothing here reads the clock, the hostname, the device or the network, so `run.sh --measure` reproduces
metrics.json byte-for-byte under the staleness stage's re-execution (gpu-sim-96l8/yesa).
"""
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
ROWS_OLD = ROOT / "experiments" / "gpu-sim-u5r4" / "measured_rows_v2.jsonl"
ROWS_NEW = ROOT / "experiments" / "gpu-sim-u5r4" / "measured_rows_v2_sessionfloor.jsonl"
ARMS = [ROOT / "tests" / "test_qfgy_session_floor.py",
        ROOT / "tests" / "test_qfgy_staleness_scope.py"]
LEDGER = ["tests/fs2y_ledger.d/qfgy_session_floor.json", "tests/fs2y_ledger.d/qfgy_stage_scope.json"]


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def spread_pct(values):
    med = statistics.median(values)
    return round((max(values) - min(values)) / med * 100.0, 3)


def run_arms(floor_us=None):
    """Run the arms with their pins; return (arms_measured, tests_passed, summary).

    floor_us is handed to the arms through the environment: the staleness stage moves the RECORD aside before
    it runs this command, so an arm that read the record would fail on a file this command is producing.
    """
    measured = 0
    for path in ARMS:
        measured += len(re.findall(r"^\s*def test_", path.read_text(), flags=re.M))
    env = dict(os.environ, **PINS, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    if floor_us is not None:
        env["GPUSIM_QFGY_SESSION_FLOOR_US"] = repr(float(floor_us))
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider",
                          *[str(p.relative_to(ROOT)) for p in ARMS]],
                         cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=1800)
    m = re.search(r"(\d+) passed", out.stdout)
    passed = int(m.group(1)) if m else 0
    # pytest's summary line ends "in 1.34s" -- a clock reading, so it is stripped before it can enter the
    # record: the measuring mode must reproduce this file byte-for-byte under re-execution (gpu-sim-96l8).
    tail = [re.sub(r" in [0-9.]+s$", "", l) for l in out.stdout.splitlines() if l.strip()][-1:] or [""]
    if out.returncode != 0:
        raise SystemExit("qfgy arms FAILED:\n%s\n%s" % (tail, out.stdout[-3000:]))
    if passed != measured:
        raise SystemExit("qfgy arms: %d collected but %d reported passed" % (measured, passed))
    return measured, passed, tail[0].strip()


def check_ledger():
    """Each ledger row must exist, name this bead and bind a test that is present in an arms file."""
    names = []
    for rel in LEDGER:
        row = json.loads((ROOT / rel).read_text())
        if "gpu-sim-qfgy" not in row.get("beads", []):
            raise SystemExit("%s does not name gpu-sim-qfgy" % rel)
        test = row["test"]
        file_part, _, cls_test = test.partition("::")
        if not (ROOT / file_part).exists():
            raise SystemExit("%s binds %s, which does not exist" % (rel, test))
        if cls_test.split("::")[-1] not in (ROOT / file_part).read_text():
            raise SystemExit("%s binds %s, which is not in that file" % (rel, test))
        names.append(row["name"])
    return sorted(names)


def build():
    old = rows(ROWS_OLD)
    new = rows(ROWS_NEW)
    old_thr = [r["threshold_us"] for r in old if isinstance(r.get("threshold_us"), (int, float))]
    new_thr = [r["threshold_us"] for r in new if isinstance(r.get("threshold_us"), (int, float))]
    kernel = [r["kernel_us"] for r in new if isinstance(r.get("kernel_us"), (int, float))]
    floors = sorted({round(r["session_within_us"], 6) for r in new if r.get("session_within_us")})
    estimators = sorted({r.get("estimator") for r in new if r.get("estimator")})
    usable_new = sum(1 for r in new if r.get("target_usable"))
    # SCOPE TO THIS ARM'S FAMILY BEFORE ANY STATISTIC (reviewer's blocking item): measured_rows_v2.jsonl
    # holds 80 rows = 56 divergent_branch (this arm) + 24 gemm_naive, whose thresholds are exactly 5*residual,
    # a compute-bound residual floor rather than the launch-floor estimator this bead is about. Mixing them
    # quoted 26 admitted cells (23 of them gemm) as this arm's admission, and the 0.135 us minimum belonged to
    # a gemm row. Same-corpus before/after is 3/56 -> 2/56; nothing here speaks for another corpus (ruling 2).
    old_div = [r for r in old if r.get("family") == "divergent_branch"]
    old_thr_div = [float(r["threshold_us"]) for r in old_div if r.get("threshold_us")]
    usable_old = sum(1 for r in old_div if r.get("target_usable"))
    if len(floors) != 1:
        raise SystemExit("expected ONE session floor across the run, saw %r" % floors)
    floor = floors[0]
    arms_measured, tests_passed, arms_line = run_arms(floor_us=floor)
    ledger = check_ledger()
    return {
        "bead": "gpu-sim-qfgy",
        "arms_measured": arms_measured,
        "tests_passed": tests_passed,
        "arms_summary": arms_line,
        "ledger_rows": ledger,
        "session_floor_us": floor,
        "shared_threshold_us": round(new_thr[0], 6) if new_thr else None,
        "threshold_spread_pct_new": spread_pct(new_thr) if new_thr else None,
        "estimators_new": estimators,
        "cells_new": len(new),
        "cells_admit_new": usable_new,
        "kernel_us_median_new": round(statistics.median(kernel), 3) if kernel else None,
        "old_corpus": {
            "families": ["divergent_branch"],
            "rows_mixed_file": len(old),
            "rows": len(old_div),
            "thresholds": len(old_thr),
            "threshold_min_us": min(old_thr_div) if old_thr_div else None,
            "threshold_median_us": round(statistics.median(old_thr_div), 3) if old_thr_div else None,
            "threshold_max_us": max(old_thr_div) if old_thr_div else None,
            "threshold_spread_pct": spread_pct(old_thr_div) if old_thr_div else None,
            "cells_admit": usable_old,
            "note": "divergent_branch rows only; gemm_naive (threshold == 5*residual) is a different, "
                    "compute-bound corpus and is excluded",
        },
        "admission_statement": (
            "%d of %d cells admit under a stable floor of %.3f us on this corpus"
            % (usable_new, len(new), floor)),
        "admission_scope_note": (
            "corpus-scoped: these 56 cells (build_div_v2, gpqueue job in job.json) sit 0-2 us above the "
            "floor; the reviewer's 11-12 belongs to a corpus whose cells reach ~6 us and must not be cited "
            "for these cells (PI ruling 2026-12-02). Raising admission is gpu-sim-21no's question."),
        "stability_statement": (
            "threshold spread across cells: %.1f%% (pre-fix rows) -> %.1f%% (one session floor shared by "
            "every cell)" % (spread_pct(old_thr_div), spread_pct(new_thr))),
        "gate": ("pending -- paired gate requested with this branch; the arms above run inside its "
                 "--measure mode, so the gate re-execution is what checks them"),
    }


def main(argv):
    write = "--write" in argv
    check = "--check" in argv
    metrics = build()
    text = json.dumps(metrics, indent=2, sort_keys=False) + "\n"
    report = [
        "gpu-sim-qfgy: the launch floor's spread, measured once per session",
        "",
        "arms: %d measured, %d passed (%s)" % (metrics["arms_measured"], metrics["tests_passed"],
                                               metrics["arms_summary"]),
        "ledger rows: %s" % ", ".join(metrics["ledger_rows"]),
        "",
        "session floor: %.4f us (%s), shared threshold %.3f us"
        % (metrics["session_floor_us"], ", ".join(metrics["estimators_new"]),
           metrics["shared_threshold_us"]),
        "threshold spread: %.1f%% -> %.1f%%" % (metrics["old_corpus"]["threshold_spread_pct"],
                                                metrics["threshold_spread_pct_new"]),
        "admission: %s" % metrics["admission_statement"],
        "  (%s)" % metrics["admission_scope_note"],
        "",
        "METRICS JSON:",
        text,
    ]
    out = "\n".join(report)
    if write:
        (HERE / "metrics.json").write_text(text)
        (HERE / "output.log").write_text(out)
        print("wrote metrics.json and output.log")
    elif check:
        for name, fresh in (("metrics.json", text), ("output.log", out)):
            committed = (HERE / name).read_text()
            if committed != fresh:
                print("FAIL: %s is not what this tree derives" % name)
                return 1
            print("OK: %s matches a fresh derivation" % name)
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
