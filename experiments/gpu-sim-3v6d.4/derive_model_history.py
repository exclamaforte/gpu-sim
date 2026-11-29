#!/usr/bin/env python3
"""The (a) derivation, as a committed artifact: what the MODEL said before and after.

The reviewer's DUTY 3: the (a) explanation cited numbers that were not in the record, and
one premise was wrong ("same BASE" is not "same model" -- the model changed too).  This
script is that explanation's derivation, so the numbers stop being prose:

  * the target config is priced by the parallelism_search OF EACH COMMIT, in a disposable
    worktree (nothing is checked out here), and
  * each commit is priced TWICE where the spec exists -- through the topology path the
    record uses, and through the legacy single-fabric path at the same 900 GB/s the old
    trees used -- so the model's CODE changes and the RATE convention change are separated
    instead of being multiplied into one unexplained factor.

Writes model_history.json next to this script (deterministic: sorted keys, no timestamps),
which is committed and cited by the record.

    python3 experiments/gpu-sim-3v6d.4/derive_model_history.py
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROBE = HERE / "model_probe.py"
COMMITS = [
    # 5o4.5's validated tip, the tree the bead's target was read from.
    ("5o4.5 tip", "fa2d4113"),
    # The base this branch is measured against: the model the record prices today.
    ("base", "94b1aa30"),
]


def probe(sha, legacy):
    env_legacy = {"V6D4_FORCE_LEGACY": "1"} if legacy else {}
    import os
    env = dict(os.environ)
    env.update(env_legacy)
    out = subprocess.run(
        [str(ROOT / "scripts" / "disposable_worktree.sh"), "--commit", sha, "--",
         "python3", str(PROBE)],
        capture_output=True, text=True, env=env, check=False)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        return {"error": (out.stderr.strip().splitlines() or ["no output"])[-1]}
    return json.loads(lines[-1])


def row(label, sha, legacy, d):
    t = d.get("target") or {}
    return {
        "label": label,
        "commit": sha,
        # TWO modes only: a historical tree without the spec file IS the legacy path even
        # when this script did not force it, and a mode string that varies with the tree
        # cannot be looked up (the first version keyed on the full description and the
        # ratios came out empty).
        "mode": ("legacy" if (legacy or str(d.get("price_path")).startswith("legacy"))
                 else "topology"),
        "price_path": d.get("price_path"),
        "target_comm_ms": round(t.get("comm_s", 0) * 1e3, 4) if t.get("comm_s") is not None else None,
        "target_compute_ms": round(t.get("compute_s", 0) * 1e3, 4) if t.get("compute_s") is not None else None,
        "target_step_f_ms": round(t.get("step_f_s", 0) * 1e3, 4) if t.get("step_f_s") is not None else None,
        "target_rank_f": t.get("rank_f"),
        "n_feasible": d.get("n_feasible"),
        "min_step_f_ms": round(d.get("min_step_s", 0) * 1e3, 4) if d.get("min_step_s") is not None else None,
        "ties_exact": d.get("tie_count_exact"),
        "ties_1us": d.get("tie_count"),
        "tie_configs": d.get("ties", []),
    }


def main():
    rows = []
    for label, sha in COMMITS:
        for legacy in (False, True):
            d = probe(sha, legacy)
            if "error" in d:
                rows.append({"label": label, "commit": sha,
                             "mode": "legacy" if legacy else "tree default",
                             "error": d["error"]})
                continue
            # A forced-legacy run of a tree that has no spec is the same run twice.  The
            # test is whether the SPEC FILE EXISTS in that tree, not whether the price came
            # out legacy -- forcing legacy on a modern tree also reports "legacy", and the
            # first version then labelled the base row "no spec in tree" and lost the key
            # the ratios are read from.
            if legacy and not d.get("spec_in_tree"):
                rows.append(row(label + " (no spec in tree)", sha, legacy, d))
                break
            rows.append(row(label, sha, legacy, d))
    by = {(r["label"], r["mode"]): r for r in rows if "target_comm_ms" in r}
    hist = {
        "what": ("(a) derivation: the bead's target config (tp1-pp1-cp1-dp8-z3) priced by "
                 "each commit's own parallelism_search, at f=0.25, under the tree's path and "
                 "under the legacy 900 GB/s path"),
        "target_config": "tp1-pp1-cp1-dp8-z3",
        "overlap_f": 0.25,
        "rows": rows,
    }
    # The two ratios the (a) text is allowed to cite, computed here so they cannot drift.
    old = by.get(("5o4.5 tip (no spec in tree)", "legacy")) or by.get(("5o4.5 tip", "legacy"))
    base_topology = by.get(("base", "topology"))
    base_legacy = by.get(("base", "legacy"))
    if old and base_topology and base_legacy:
        hist["ratios"] = {
            "total_x": round(base_topology["target_comm_ms"] / old["target_comm_ms"], 2),
            "model_code_x": round(base_legacy["target_comm_ms"] / old["target_comm_ms"], 2),
            "rate_convention_x": round(base_topology["target_comm_ms"] / base_legacy["target_comm_ms"], 2),
            "compute_change_pct": round(100 * (base_topology["target_compute_ms"]
                                               / old["target_compute_ms"] - 1), 1),
        }
    (HERE / "model_history.json").write_text(json.dumps(hist, indent=2, sort_keys=True) + "\n")
    print(json.dumps(hist.get("ratios", {}), indent=2, sort_keys=True))
    for r in rows:
        print(f"  {r['label']:24s} {r['mode'][:34]:34s} comm={r.get('target_comm_ms')} "
              f"rank={r.get('target_rank_f')} ties={r.get('ties_exact')} "
              f"min={r.get('min_step_f_ms')}")


if __name__ == "__main__":
    sys.exit(main())
