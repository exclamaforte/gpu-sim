#!/usr/bin/env python3
"""Price the target config with BOTH engines, and say which one says what.

Run inside a disposable worktree (scripts/disposable_worktree.sh --commit <sha> -- ...).

WHY THERE ARE TWO ENGINES (reviewer verdict on 1da63c8d, 2026-11-29): the first version of this
file re-implemented `step_f` and reported FIVE ties at fa2d4113 where the artifact that measured
that tree -- experiments/gpu-sim-5o4.5/sensitivity.py -- reports TWO.  Chasing that found the
cause: the two engines disagree by exactly 2x on the LEGACY price path (the tree's own script
prices the same config at 8.0824 ms of comm, the record's formula at 4.0417 ms), and with comm
halved, three more configs fall under the overlap and look tied.  Neither number is "the" number;
they are two engines' prices, and a comparison across engines is not a finding.

So this probe reports BOTH, labelled, and refuses to pretend they are one:

  * "sensitivity" -- the tree's own experiments/gpu-sim-5o4.5/sensitivity.py, when it can be
    imported.  After the cp_grad term landed (gpu-sim-olg) its own invariant
    `step_f(c, 1.0) == step_max` fails and it REFUSES to import; the probe records that
    assertion instead of hiding it, and reports the record engine only.
  * "record" -- the formula the record's own code uses (scripts/cluster_step.py:
    compute = step_sum - (tp+cp+pp+dp); step_f = compute + max(0, comm - f*compute)).

Prints one JSON object.
"""
import importlib.util
import json
import os
import sys

sys.path.insert(0, ".")
from epic_cluster import parallelism_search as ps  # noqa: E402

F = 0.25
N_GPUS = 8
TARGET = (1, 1, 1, 8, 3)   # tp1-pp1-cp1-dp8-zero3: the bead's 5o4.5 target
SENS = os.path.join("experiments", "gpu-sim-5o4.5", "sensitivity.py")
SPEC = "specs/h100_rack_8node.json"


def tag(c):
    return f"tp{c.tp}-pp{c.pp}-cp{c.cp}-dp{c.dp}-z{c.zero}"


def target_key(c):
    return (c.tp, c.pp, c.cp, c.dp, c.zero)


def record_engine(c):
    """The record's convention (scripts/cluster_step.py)."""
    comm = c.tp_comm + c.cp_comm + c.pp_comm + c.dp_comm
    compute = c.step_sum - comm
    return compute, comm


def record_step_f(c):
    compute, comm = record_engine(c)
    return compute + max(0.0, comm - F * compute)


def load_sensitivity():
    if not os.path.exists(SENS):
        return None, f"{SENS} is not in this tree"
    spec = importlib.util.spec_from_file_location("sens5o45", SENS)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        return mod, None
    except AssertionError as exc:
        detail = str(exc).splitlines()[0][:160]
        return None, (f"the tree's script refuses to import: its invariant step_f(c,1)==step_max "
                      f"fails (cp_grad is in step_sum but not in its comm): {detail}")


def engine_report(feas, step_fn, key_fn, target_name):
    tname = target_name
    pairs = [(key_fn(c), step_fn(c)) for c in feas]
    lo = min(s for _, s in pairs)
    ranked = sorted(pairs, key=lambda t: t[1])
    names = [k for k, _ in ranked]
    tgt = next((c for c in feas if key_fn(c) == tname), None)
    return {
        "n_feasible": len(feas),
        "min_step_s": lo,
        "tie_count_1e9": sum(1 for _, s in pairs if abs(s - lo) < 1e-9),
        "tie_count_exact": sum(1 for _, s in pairs if s == lo),
        "ties": ["-".join(map(str, k)) for k, s in pairs if abs(s - lo) < 1e-9][:8],
        "top5": [{"config": "-".join(map(str, k)), "step_f_s": s} for k, s in ranked[:5]],
        "target": {"config": "-".join(map(str, TARGET)),
                   "step_f_s": step_fn(tgt) if tgt else None,
                   "rank_f": (names.index(tname) + 1) if tname in names else None,
                   "feasible": bool(tgt and tgt.feasible)} if tgt else None,
    }


def main():
    # ONE engine per process, and ONE ps.search per process.  Measured: two searches in one
    # process do not return the same prices at fa2d4113 (the first returns 8.0824 ms of comm for
    # the target, the second 4.0417) -- the id()-keyed cache hazard that gpu-sim-wknt fixed
    # LATER (c0d71aca).  So the engine is chosen before anything is priced, and a caller that
    # wants both runs this script twice.
    engine = "sensitivity" if "--engine=sensitivity" in sys.argv else "record"
    sens = None
    sens_err = None
    if engine == "sensitivity":
        sens, sens_err = load_sensitivity()
        if sens is None:
            print(json.dumps({"engine": "sensitivity", "error": sens_err}, sort_keys=True))
            return 0
    hw = {"peak_flops": 989e12, "mem_gb": 80.0, "fabric": "nvlink4_h100",
          "alpha_s": 1e-6, "bw_gbps": 900.0}
    if os.path.exists(SPEC) and "--legacy" not in sys.argv:
        hw["spec_path"] = SPEC
        path = f"topology spec {SPEC}"
    else:
        path = "legacy single-fabric (alpha_s/bw_gbps)"
    _, feas = ps.search(N_GPUS, hw)
    tgt = next((c for c in feas if target_key(c) == TARGET), None)
    out = {"engine": engine, "price_path": path, "f": F, "n_feasible": len(feas)}
    if engine == "sensitivity":
        # Ask the artifact's OWN public entry point instead of replicating it.  Replicating it
        # (a search here, then their step_f there) reproduces neither its ties (2) nor its
        # comm (8.0824) -- measured, twice -- because importing sensitivity.py runs its whole
        # study first and the tree prices differently after that.  winner_at_f is the function
        # that produced the published f_curve, so it is the function that must answer.
        w, tied, _ = sens.winner_at_f(N_GPUS, dict(sens.BASE), F)
        out["report"] = {"tie_count_1e9": tied,
                         "target": {"config": "-".join(map(str, sens.key(w))),
                                    "step_f_s": sens.step_f(w, F)},
                         "source": "sensitivity.winner_at_f (5o4.5's own f_curve entry point)"}
        out["target_parts"] = {"comm_s": w.tp_comm + w.cp_comm + w.pp_comm + w.dp_comm,
                               "compute_s": w.step_sum - (w.tp_comm + w.cp_comm + w.pp_comm
                                                          + w.dp_comm)}
    else:
        out["report"] = engine_report(
            feas, record_step_f, tag,
            f"tp{TARGET[0]}-pp{TARGET[1]}-cp{TARGET[2]}-dp{TARGET[3]}-z{TARGET[4]}")
        out["target_parts"] = {"comm_s": record_engine(tgt)[1] if tgt else None,
                               "compute_s": record_engine(tgt)[0] if tgt else None,
                               "step_sum_s": tgt.step_sum if tgt else None}
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
