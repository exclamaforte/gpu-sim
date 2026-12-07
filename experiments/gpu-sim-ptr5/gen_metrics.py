#!/usr/bin/env python3
"""gpu-sim-ptr5: derive this artifact's record from the code state and the arithmetic.

No device, no clock, no host state: every number here is either a constant imported from the
committed records (21no's 1.298 us/pass, 6ofy's 1.184 us launch residual) or arithmetic on them.
The device arms (K=16, K=30) are NOT measured here -- the record says so in `status`.

    python3 gen_metrics.py --write     # rewrite metrics.json
    python3 gen_metrics.py --check     # compare with the committed bytes
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "gpu-sim-8zqr"))
sys.path.insert(0, str(REPO))

import measure  # noqa: E402

# gpu-sim-21no's measured multiplier at 16 MiB (its record: 1.298 us/pass, k*=64)
US_PER_PASS_21NO = 1.298
# ptr5's budget from the bead (21no: K=32 = 39.424 us, 1.6% under 40)
BUDGET_US = 40.0
# 6ofy's measured launch floor, which is the floor the cheap cells are judged against
LAUNCH_FLOOR_US = measure.RESIDUAL_US


def cost(k):
    return round(US_PER_PASS_21NO * k, 6)


def build_record():
    arms = []
    for k in (16, 30, 32):
        total = cost(k)
        arms.append({
            "passes": k,
            "predicted_kernel_us_total": total,
            "within_40us_budget": total <= BUDGET_US,
            "predicted_kernel_us_per_pass": round(total / k, 6),
            "above_the_cleared_cells_floor": total > 5 * LAUNCH_FLOOR_US,
        })
    return {
        "bead": "gpu-sim-ptr5",
        "mode": {
            "entry": "experiments/gpu-sim-8zqr/build.py --passes K, consumed by measure.py",
            "launches_per_timed_region": "K launches inside ONE cudaEventRecord pair; the driver "
                                        "already emitted the K-loop, so the mode is a build parameter "
                                        "recorded in the manifest and read by measure.py",
            "row_fields": ["passes", "kernel_us_total", "kernel_us_per_pass"],
            "kernel_us_meaning": "unchanged: the timed kernel time of the row, so a K=1 row is what it "
                                 "was before this mode existed",
            "per_pass_time_meaning": "time_ms keeps the driver's existing per-launch meaning (gpu-sim-"
                                     "8yb4 depends on it and documents it); the TIMED TOTAL is added "
                                     "beside it as time_ms_total, because the total is what the event "
                                     "pair actually measured",
        },
        "comparisons": {
            "floor": "a cell is admitted when its TIMED TOTAL exceeds the session floor measured in "
                     "the same session; K makes work separable from a launch and does NOT divide the "
                     "floor",
            "budget": "cost per cell is kernel_us_total, the same quantity, compared with the budget",
            "why": "if either comparison used the per-pass figure, admission and cost would get "
                   "EASIER the more passes a cell did, which is the arithmetic equivalent of "
                   "measuring launches instead of work",
        },
        "arithmetic": {
            "us_per_pass_source": "gpu-sim-21no (measured at 16 MiB)",
            "us_per_pass": US_PER_PASS_21NO,
            "budget_us": BUDGET_US,
            "launch_floor_us": LAUNCH_FLOOR_US,
            "cleared_cells_floor_us": round(5 * LAUNCH_FLOOR_US, 6),
            "arms": arms,
        },
        "falsifiers": [
            "if per-pass cost at 1-8 MiB is > 40/K us, the cheap cells cannot be lifted inside the "
            "budget by that K, and the budget is the binding constraint after all",
            "if kernel_us_total/K is materially below 1.298, the per-pass figure measured at 16 MiB "
            "does not transfer, and the arm's cost model is wrong -- itself the finding, because the "
            "corpus's cost model assumes it",
            "if the 16 MiB cells cannot come inside 40 us at ANY K>=1, the corpus must drop or "
            "re-size them and no multiplier fixes the budget",
        ],
        "status": {
            "implemented": True,
            "device_arms_measured": False,
            "why_not": "the arms need one quiet session so the floor is that session's own, and the "
                       "host has been carrying a fleet of foreign suites; a jitter-sensitive "
                       "quantity measured on a thrashing box is how a clean result becomes an "
                       "unmeasurable one",
            "next": "one session: build.py --passes 16 and --passes 30 over the 56-cell corpus, "
                    "measure.py in the same session, then compare each cell's TIMED TOTAL against "
                    "that session's floor and against 40 us",
        },
        "not_claimed": [
            "no admission number: the arms have not run, and an admission number is a property of a "
            "named corpus and a named session's floor",
            "no m choice: ptr5 asks whether K lifts the cheap cells; if both arms satisfy admission "
            "and budget the choice between them is a margin decision for whoever owns the budget",
            "nothing about the device: 1.298 us/pass was measured at 16 MiB, where every pass moves "
            "real data; a 1 KiB cell with 30 passes is 30 KiB of traffic and its per-pass cost is "
            "very likely lower",
        ],
        "gate": "none -- this branch changes the measuring code and adds this record; the host's "
                "fs-metadata headroom guard is red, so no gate run was fired and none is claimed",
    }


def dumps(record):
    return json.dumps(record, indent=2, sort_keys=True) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.write == args.check:
        ap.error("exactly one of --write / --check")
    fresh = dumps(build_record())
    out = HERE / "metrics.json"
    if args.write:
        out.write_text(fresh)
        print(f"wrote {out} ({len(fresh)} bytes)")
        return 0
    if not out.exists() or out.read_text() != fresh:
        raise SystemExit("metrics.json is not what these inputs derive (stale or hand-edited)")
    print("metrics.json matches the inputs it claims to derive from")
    return 0


if __name__ == "__main__":
    sys.exit(main())
