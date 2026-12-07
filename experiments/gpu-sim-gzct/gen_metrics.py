#!/usr/bin/env python3
"""gpu-sim-gzct: one residual source, and what the four consumers say once they read it.

CPU only. Every number here is either read from a committed record (the BEFORE column, which is the
consumer's own landed output) or produced by running the consumer's own entry point against the
committed inputs (the AFTER column). The consumers are NOT asked to agree on a unit or a population:
each is reported in its own unit -- rows, cells, gate_decision calls -- and there is no total.

    python3 gen_metrics.py --write
    python3 gen_metrics.py --check
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "gpu-sim-8zqr"))
sys.path.insert(0, str(REPO))

import measure  # noqa: E402

TMP = REPO / ".lab" / "tmp" / "gzct"
PY = sys.executable


def _run(cmd):
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "", "HOME": str(Path.home())})
    if r.returncode != 0:
        raise SystemExit("%s failed rc=%d\n%s\n%s" % (" ".join(map(str, cmd)), r.returncode,
                                                     (r.stdout or "")[-800:], (r.stderr or "")[-800:]))
    return (r.stdout or "").strip().splitlines()


def _load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def consumer_1jf():
    """rows: one per (family, build) admission row; the entry point takes --out."""
    out = TMP / "1jf.json"
    _run([PY, "experiments/gpu-sim-1jf/compute_metrics.py", "--out", str(out)])
    after = json.loads(out.read_text())
    before = json.loads((REPO / "experiments/gpu-sim-1jf/metrics.json").read_text())
    ra, rb = after["rows"], before["rows"]
    return {"file": "experiments/gpu-sim-1jf/compute_metrics.py",
            "population": "admission rows", "unit": "rows",
            "before": {"n": len(rb), "usable": sum(1 for r in rb if r.get("target_usable"))},
            "after": {"n": len(ra), "usable": sum(1 for r in ra if r.get("target_usable"))}}


def consumer_bk9():
    """cells: one per (family, size); the record's own count is `usable_count`."""
    out = TMP / "bk9.json"
    _run([PY, "experiments/gpu-sim-bk9/compute_metrics.py", "--out", str(out)])
    after = json.loads(out.read_text())
    before = json.loads((REPO / "experiments/gpu-sim-bk9/metrics.json").read_text())
    ca, cb = after["cells"], before["cells"]
    return {"file": "experiments/gpu-sim-bk9/compute_metrics.py",
            "population": "admission cells", "unit": "cells",
            "before": {"n": len(cb), "usable": sum(1 for c in cb if c.get("target_usable"))},
            "after": {"n": len(ca), "usable": sum(1 for c in ca if c.get("target_usable"))}}


def consumer_parse_powered():
    """rows: build_rows() is pure; calling it in-process avoids rewriting 8zqr's landed jsonl."""
    sys.path.insert(0, str(REPO / "experiments" / "gpu-sim-8zqr"))
    import parse_powered  # noqa: E402
    # build_rows() resolves its traces through a path relative to the CWD, so it is called from the
    # repo root: from anywhere else it returns zero rows and the "after" column would read 0.
    import os
    here = os.getcwd()
    os.chdir(REPO)
    try:
        rows = parse_powered.build_rows()
    finally:
        os.chdir(here)
    committed = _load_jsonl(REPO / "experiments/gpu-sim-8zqr/powered_usable.jsonl")
    return {"file": "experiments/gpu-sim-8zqr/parse_powered.py",
            "population": "powered rows", "unit": "rows",
            "before": {"n": len(_load_jsonl(REPO / "experiments/gpu-sim-8zqr/powered_rows.jsonl")),
                       "usable": len(committed)},
            "after": {"n": len(rows), "usable": sum(1 for r in rows if r.get("target_usable"))}}


def _nlgf_rule(row, residual):
    """nlgf's admission rule (analyze_power.py new_usable), on a row and a residual.

    Re-implemented rather than imported because analyze_power.py is a SCRIPT: it censuses at import
    time and demands U5R4_OUT at the end, so importing it to borrow five lines would run an analysis.
    The copy is safe because it is CHECKED: applied with each row's own stored residual it must
    reproduce the committed target_usable for every row, and consumer_nlgf refuses if it does not.
    """
    family = row.get("family", "")
    compute_bound = family in ("gemm_naive", "matmul")
    if compute_bound and residual > 0:
        threshold = 5 * residual
    else:
        threshold = 5 * max(row["within_std_us"], residual) if (row["within_std_us"] > 0 or residual > 0) else 0.0
    return (row["kernel_us"] >= threshold) and (not bool(row.get("grid_capped"))) and (row["kernel_us"] > 0)


def consumer_nlgf():
    """rows: the committed rows carry within_std_us and residual_us, so the admission rule can be
    re-evaluated on the same rows without a device -- the measure entry needs one, this does not."""
    rows = _load_jsonl(REPO / "experiments/gpu-sim-nlgf/measured_rows_sizescale_power.jsonl")
    reproduced = sum(1 for r in rows if _nlgf_rule(r, r["residual_us"]) == bool(r["target_usable"]))
    if reproduced != len(rows):
        raise SystemExit("gzct: the nlgf rule re-applied does not reproduce the committed verdicts "
                         "(%d of %d); the rule here is not the rule that produced those rows"
                         % (reproduced, len(rows)))
    after = sum(1 for r in rows if _nlgf_rule(r, measure.RESIDUAL_US))
    return {"file": "experiments/gpu-sim-nlgf/measure_power.py",
            "population": "powered rows", "unit": "rows",
            "before": {"n": len(rows), "usable": sum(1 for r in rows if r.get("target_usable"))},
            "after": {"n": len(rows), "usable": after},
            "rule_reproduced_stored_verdicts": reproduced}


CONSUMERS = [consumer_1jf, consumer_bk9, consumer_parse_powered, consumer_nlgf]


def build_record():
    TMP.mkdir(parents=True, exist_ok=True)
    consumers = []
    for fn in CONSUMERS:
        c = fn()
        c["moved"] = {"usable": c["after"]["usable"] - c["before"]["usable"]}
        consumers.append(c)
    return {
        "bead": "gpu-sim-gzct",
        "one_source": {
            "path": "experiments/gpu-sim-8zqr/measure.py",
            "constant": "RESIDUAL_US",
            "value_us": measure.RESIDUAL_US,
            "provenance": measure.RESIDUAL_MEASURED_BY,
            "lookup": "nearest_residual(n=None) -- one value for every size, because the measurement "
                      "retired the size table",
        },
        "copies_removed": [
            {"file": "experiments/gpu-sim-1jf/compute_metrics.py", "was": "RESIDUAL_661 table + nearest()"},
            {"file": "experiments/gpu-sim-8zqr/parse_powered.py", "was": "RESIDUAL table + nearest()"},
            {"file": "experiments/gpu-sim-bk9/compute_metrics.py",
             "was": "RESIDUAL_661 table + .get(n, 0.027) fallback, exported into its record"},
            {"file": "experiments/gpu-sim-nlgf/measure_power.py", "was": "RESIDUAL table + nearest()"},
        ],
        "counts": {
            "private_copies_at_this_branch_point": 4,
            "private_copies_after": 0,
            "files_importing_the_source": len(consumers),
            "note": "four is the objective count (gpu-sim-6ofy found the fourth, gpu-sim-bk9, by "
                    "counting rather than reading prose); bk9 stays in the count",
        },
        "consumers": consumers,
        "no_total": "the consumers do not share a population or a unit -- rows, cells, rows, rows are "
                    "reported side by side and deliberately not added",
        "not_regenerated": "the four landed records are NOT rewritten here: their values are the "
                           "BEFORE column, and rewriting a landed record moves numbers that other "
                           "beads read (gpu-sim-fl42 exists because 4r9k reads a STORED residual). "
                           "Regenerating them is a decision with its own bead, not a side effect of "
                           "removing a copy.",
        "gate": "none -- this branch changes four generators and adds this record; the host's "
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
        print("wrote %s (%d bytes)" % (out, len(fresh)))
        for c in json.loads(fresh)["consumers"]:
            print("%-46s %-15s n=%-4d usable %d -> %d" % (c["file"], c["unit"], c["after"]["n"],
                                                          c["before"]["usable"], c["after"]["usable"]))
        return 0
    if not out.exists() or out.read_text() != fresh:
        raise SystemExit("metrics.json is not what these inputs derive (stale or hand-edited)")
    print("metrics.json matches a fresh re-derivation of the four consumers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
