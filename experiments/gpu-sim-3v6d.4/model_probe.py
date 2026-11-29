#!/usr/bin/env python3
"""Price ONE config grid with the parallelism_search OF THE TREE THIS RUNS IN.

Run inside a disposable worktree (scripts/disposable_worktree.sh --commit <sha> -- ...) so a
historical model can be priced without checking anything out in the working tree.  It prints
one JSON object: the target config's comm/compute/step, the f=0.25 minimum and how many
configs share it, and the target's rank under that ordering.

The formulas are copied from scripts/cluster_step.py (the code that produced the record), not
re-derived: compute_part = step_sum - (tp+cp+pp+dp) and step_f = compute_part +
max(0, comm_part - f*compute_part), which is what the record's (a) line compares against.
"""
import json
import os
import sys

sys.path.insert(0, ".")
from epic_cluster import parallelism_search as ps  # noqa: E402

# The record's own hw/model (experiments/gpu-sim-3v6d.4/summary.json "hw"), so a historical
# price is comparable with today's rather than with a differently configured one.
HW = {
    "peak_flops": 989e12, "mem_gb": 80.0, "fabric": "nvlink4_h100",
    "spec_path": "specs/h100_rack_8node.json", "alpha_s": 1e-6, "bw_gbps": 900.0,
}
N_GPUS = 8
F = 0.25
TARGET = (1, 1, 1, 8, 3)   # tp1-pp1-cp1-dp8-zero3: the bead's 5o4.5 target


def tag(tp, pp, cp, dp, zero):
    return f"tp{tp}-pp{pp}-cp{cp}-dp{dp}-z{zero}"


def parts(c):
    comm = c.tp_comm + c.cp_comm + c.pp_comm + c.dp_comm
    compute = c.step_sum - comm
    return compute, comm


def step_f(compute, comm):
    return compute + max(0.0, comm - F * compute)


def hw_for_this_tree():
    """The record's hw, minus the spec path when this tree predates it.

    MEASURED FIRST TRY: at fa2d4113 `specs/h100_rack_8node.json` does not exist (the
    canonical fabric spec is bead 3v6d.5, 8a17f45d), so the 5o4.5 model could not have been
    priced through the topology path at all -- it used the legacy single-fabric path with the
    alpha_s/bw_gbps overrides ("5o4.5 sensitivity" in score()).  Feeding today's spec_path to
    yesterday's model is not a comparison, it is an error.
    """
    import os
    hw = dict(HW)
    # FORCE_LEGACY isolates the RATE convention from the code: the same tree priced at the
    # 900 GB/s legacy rate answers "did the model code reprice dp, or did the rate?".
    if os.environ.get("V6D4_FORCE_LEGACY") == "1" or not os.path.exists(hw["spec_path"]):
        hw.pop("spec_path")
        hw["_path"] = "legacy single-fabric (alpha_s/bw_gbps)"
    else:
        hw["_path"] = "topology spec " + hw["spec_path"]
    return hw


def main():
    hw = hw_for_this_tree()
    results, feasible = ps.search(N_GPUS, hw)
    ranked = sorted(((tag(c.tp, c.pp, c.cp, c.dp, c.zero), step_f(*parts(c)), c) for c in feasible),
                    key=lambda t: t[1])
    names = [n for n, _, _ in ranked]
    min_step = ranked[0][1]
    # "tie" is rounded to a microsecond: the record's own tie test is exact equality, and a
    # 1e-9 tolerance would call two configs tied that differ in the 12th digit.
    # Two tie definitions, both reported, because "tied" decides whether a winner is
    # unique and the two answers differ: exact float equality, and within 1 microsecond.
    ties_exact = [n for n, s, _ in ranked if s == min_step]
    ties = [n for n, s, _ in ranked if round(s, 6) == round(min_step, 6)]
    tname = tag(*TARGET)
    tgt = next((c for c in results if (c.tp, c.pp, c.cp, c.dp, c.zero) == TARGET), None)
    out = {
        "price_path": hw.get("_path"),
        "spec_in_tree": os.path.exists(HW["spec_path"]),
        "n_feasible": len(feasible),
        "f": F,
        "min_step_s": min_step,
        "tie_count": len(ties),
        "tie_count_exact": len(ties_exact),
        "ties": ties[:8],
        "tie_steps": [{"config": n, "step_f_s": s} for n, s, _ in ranked[:6]],
        "top3": [{"config": n, "step_f_s": s} for n, s, _ in ranked[:3]],
        "target": {"config": tname,
                   "compute_s": parts(tgt)[0] if tgt else None,
                   "comm_s": parts(tgt)[1] if tgt else None,
                   "step_sum_s": tgt.step_sum if tgt else None,
                   "step_f_s": step_f(*parts(tgt)) if tgt else None,
                   # getattr: the cp_grad term did not exist in older Config objects, and a
                   # historical price must not be reported as an error just because the field
                   # arrived later.
                   "terms_s": ({k: getattr(tgt, k) for k in
                                ("tp_comm", "cp_comm", "cp_grad", "pp_comm", "dp_comm")
                                if hasattr(tgt, k)} if tgt else None),
                   "rank_f": (names.index(tname) + 1) if tname in names else None,
                   "feasible": bool(tgt and tgt.feasible)},
    }
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
