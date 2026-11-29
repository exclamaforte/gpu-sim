#!/usr/bin/env python3
"""The (a) derivation, as a committed artifact: what the MODEL said before and after.

Each commit is priced in a disposable worktree (nothing is checked out here), and each price is
labelled with the engine that produced it, because the two engines DISAGREE and the disagreement
is the answer to the reviewer's item 1:

  * "sensitivity" -- the tree's own experiments/gpu-sim-5o4.5/sensitivity.py, asked through its
    published entry point winner_at_f.  This is the engine that produced 5o4.5's f_curve, so it
    is the only one whose tie count can confirm or refute that artifact's "tied": 2.
  * "record" -- the formula this record's own code uses (scripts/cluster_step.py:
    compute = step_sum - (tp+cp+pp+dp), step_f = compute + max(0, comm - f*compute)).

At fa2d4113 the sensitivity engine prices the target's comm at 8.0824 ms and finds 2 ties; the
record engine prices the same config at 4.0417 ms and finds 5, because comm at half the price
fits under the f=0.25 overlap for three more configs.  Both are right; comparing them is not.

    python3 experiments/gpu-sim-3v6d.4/derive_model_history.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROBE = HERE / "model_probe.py"
# (label, commit, engine, legacy) -- the engines are the two above; legacy forces the 900 GB/s
# path on a tree that also has the topology spec, so the RATE change can be isolated from the
# CODE change inside one engine.
PLAN = [
    ("5o4.5 tip", "fa2d4113", "sensitivity", False),
    ("5o4.5 tip", "fa2d4113", "record", False),
    ("6r5 payload convention", "3a40ca4c", "record", False),
    ("base", "94b1aa30", "record", False),
    ("base, forced legacy", "94b1aa30", "record", True),
]


def probe(sha, engine, legacy):
    env = dict(os.environ)
    args = [str(ROOT / "scripts" / "disposable_worktree.sh"), "--commit", sha, "--",
            "python3", str(PROBE), f"--engine={engine}"]
    if legacy:
        args.append("--legacy")
    out = subprocess.run(args, capture_output=True, text=True, env=env, check=False)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        return {"error": (out.stderr.strip().splitlines() or ["no output"])[-1][:200]}
    return json.loads(lines[-1])


def row(label, sha, engine, legacy, d):
    if "error" in d:
        return {"label": label, "commit": sha, "engine": engine, "error": d["error"]}
    t, r = d["target_parts"], d["report"]
    return {
        "label": label,
        "commit": sha,
        "engine": engine,
        "mode": ("legacy" if legacy or str(d["price_path"]).startswith("legacy") else "topology"),
        "price_path": d["price_path"],
        "target_comm_ms": round(t["comm_s"] * 1e3, 4),
        "target_compute_ms": round(t["compute_s"] * 1e3, 4),
        "ties": r.get("tie_count_1e9"),
        "winner_config": r["target"]["config"],
        "step_f_ms": round(r["target"]["step_f_s"] * 1e3, 4),
    }


def main():
    rows = []
    for label, sha, engine, legacy in PLAN:
        rows.append(row(label, sha, engine, legacy, probe(sha, engine, legacy)))
    by = {(r["label"], r["engine"], r["mode"]): r for r in rows if "target_comm_ms" in r}
    sens_old = by[("5o4.5 tip", "sensitivity", "legacy")]
    rec_old = by[("5o4.5 tip", "record", "legacy")]
    base_top = by[("base", "record", "topology")]
    base_leg = by[("base, forced legacy", "record", "legacy")]
    six_r5 = by[("6r5 payload convention", "record", "legacy")]
    hist = {
        "what": ("(a) derivation.  The target config is tp1-pp1-cp1-dp8-z3, priced at f=0.25 in a "
                 "disposable worktree at each commit, with the engine named on every row"),
        "target_config": "tp1-pp1-cp1-dp8-z3",
        "overlap_f": 0.25,
        "rows": rows,
        "engines_differ": {
            "at": "fa2d4113",
            "sensitivity_comm_ms": sens_old["target_comm_ms"],
            "record_comm_ms": rec_old["target_comm_ms"],
            "ratio": round(sens_old["target_comm_ms"] / rec_old["target_comm_ms"], 2),
            "sensitivity_ties": sens_old["ties"],
            "record_ties": rec_old["ties"],
            "why_it_matters": ("the artifact experiments/gpu-sim-5o4.5/metrics.json records "
                               "'tied': 2 at f=0.25, which is the SENSITIVITY engine's answer; "
                               "with the record engine's comm at half that price, three more "
                               "configs fall under the overlap and the count is 5.  Neither "
                               "engine's tie count refutes the other: they are different prices"),
        },
        "ratios_record_engine": {
            "total_x": round(base_top["target_comm_ms"] / rec_old["target_comm_ms"], 2),
            "model_code_x": round(base_leg["target_comm_ms"] / rec_old["target_comm_ms"], 2),
            "rate_convention_x": round(base_top["target_comm_ms"] / base_leg["target_comm_ms"], 2),
            "compute_change_pct": round(100 * (base_top["target_compute_ms"]
                                               / rec_old["target_compute_ms"] - 1), 1),
        },
    }
    (HERE / "model_history.json").write_text(json.dumps(hist, indent=2, sort_keys=True) + "\n")
    for r in rows:
        print(f"  {r['label']:24s} {r.get('engine',''):11s} {r.get('mode',''):8s} "
              f"comm {r.get('target_comm_ms')} compute {r.get('target_compute_ms')} "
              f"ties {r.get('ties')}")
    print(json.dumps(hist["ratios_record_engine"], indent=2, sort_keys=True))
    print(json.dumps(hist["engines_differ"], indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
