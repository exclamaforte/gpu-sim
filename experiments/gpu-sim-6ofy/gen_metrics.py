#!/usr/bin/env python3
"""gpu-sim-6ofy: derive metrics.json from committed bytes. CPU only, no device, no clock.

INPUTS (both committed):
  * rows_residual.jsonl -- the device session's raw 20-trial series per (session, rep, grid), written
    by measure_residual.py inside one gpqueue job (id in queue_jobs.txt);
  * cells.json         -- the 56-cell corpus (pinned copy; provenance in the file);
  * queue_jobs.txt      -- the job id the queue assigned.

WHAT IS DERIVED HERE, AND WHY IT IS WRITTEN AS A VARIANT TABLE RATHER THAN ONE NUMBER: the bead
asks for admission "before vs after" the measured residual. There are two different residuals in
play and only one of them is measured at the corpus geometry:

  BEFORE  the RESIDUAL table's value at the cell's nearest key, read unit-correctly (us). Imported
          from experiments/gpu-sim-8zqr/measure.py -- the code under test -- never copied, so a
          change to that table changes this row (and the staleness stage fails until it is
          re-measured: acceptance item (v)).
  AFTER   the measured empty-kernel floor at the cell's OWN geometry (one geometry per corpus size,
          asserted in cells.json). This is the literal "re-derive with the measured values".
  LAUNCH  the measured floor at grid 1x1 (one block, empty body): the launch component alone. The
          grid drain is ALREADY subtracted from kernel_us in the same row (measure.py:58-59), so
          requiring kernel_us >= 5 * drain charges the cell for overhead twice; LAUNCH is the row
          that does not double-count, and it is labelled as an interpretation, not as the bead's
          primary answer.
  NONE    no residual term at all (threshold = 5*within_sigma_us). This row exists ONLY to name what the
          11/56 figure is: it is what the corpus admits when the residual is deleted, not what it
          admits against any measured launch.

45 of the 56 cells sit below 5x the *within-session sigma* already, so the admission count is not a
free parameter of this table -- the tests pin both the counts and the cells behind them.

Usage:
    python3 gen_metrics.py --write     # rewrite metrics.json from the inputs
    python3 gen_metrics.py --check     # recompute in memory, compare with the committed bytes
"""
import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WARM_LAUNCHES = 5              # measure.py:26 -- the same discard the artifact's estimator uses
COMPUTE_BOUND_FAMILIES = ("gemm_naive", "matmul")   # measure.py:122 gate_decision
METRICS = HERE / "metrics.json"


# ----------------------------------------------------------------------------- inputs

def load_rows():
    path = HERE / "rows_residual.jsonl"
    lines = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not lines:
        raise SystemExit(f"rows_residual.jsonl is empty: {path}")
    meta, runs = lines[0], [r for r in lines[1:] if r.get("kind") == "run"]
    if meta.get("kind") != "meta":
        raise SystemExit("rows_residual.jsonl does not start with its meta line")
    if not runs:
        raise SystemExit("rows_residual.jsonl carries no run rows")
    return meta, runs


def load_cells():
    return json.loads((HERE / "cells.json").read_text())


def load_job_id():
    ids = [l.strip() for l in (HERE / "queue_jobs.txt").read_text().splitlines() if l.strip()]
    if len(ids) != 1:
        raise SystemExit(f"queue_jobs.txt must name exactly the one job that produced the rows "
                         f"({len(ids)} ids found): {ids}")
    return ids[0]


def measure_module():
    """The code under test: the residual constant lives there, so it is IMPORTED, never copied."""
    path = ROOT / "experiments" / "gpu-sim-8zqr" / "measure.py"
    spec = importlib.util.spec_from_file_location("sixofy_measure_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)
    return mod


def residual_constant_us(mod, launch_us):
    """The AFTER quantity, and the ruling gpu-sim-6ofy implements: RESIDUAL := the measured launch floor.

    Three properties are asserted here rather than trusted, because each one is a defect this bead
    exists to remove:

      * the size TABLE is gone (`RESIDUAL` / `RESIDUAL_MS` must not exist) -- a size lookup cannot come
        back without this record failing;
      * the lookup is not a lookup: nearest_residual() returns the same value for every size;
      * the constant IS this measurement: it must equal the launch floor the committed rows produced,
        so a hand edit to the constant, or a re-measurement that moves the floor, fails here until the
        record and the code agree.
    """
    for dead in ("RESIDUAL", "RESIDUAL_MS"):
        if hasattr(mod, dead):
            raise SystemExit(
                f"measure.py still defines {dead}: the ruling deletes the size table (RESIDUAL := the "
                f"measured launch floor). If it was reinstated deliberately, this record's BEFORE row "
                f"and its provenance paragraph have to be rewritten with it.")
    const = float(mod.RESIDUAL_US)
    probes = {float(mod.nearest_residual(n)) for n in (1024, 16384, 262144, 4194304, 16777216)}
    if probes != {const}:
        raise SystemExit(f"nearest_residual() is still selecting on size: {sorted(probes)} for a "
                         f"constant of {const}")
    if abs(const - launch_us) > 1e-3:
        raise SystemExit(
            f"RESIDUAL_US is {const} us but the committed rows measured a launch floor of {launch_us} us: "
            f"the constant is supposed to BE this measurement, so one of the two is stale")
    return const


def load_consumers():
    """The CONSUMERS section (PI ruling 2026-12-07): who can see this constant and what it moves.

    Generated by scan_consumers.py from the tree (not hand-written), and re-checked by that scanner
    in `--check` and in the suite, so a consumer's code or rows changing cannot leave this section
    quietly out of date -- which would be this bead committing the offence it was filed against.
    """
    path = HERE / "consumers.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run python3 experiments/gpu-sim-6ofy/scan_consumers.py --write")
    doc = json.loads(path.read_text())
    import re as _re
    src = (ROOT / "experiments" / "gpu-sim-8zqr" / "measure.py").read_text()
    m = _re.search(r"^RESIDUAL_US = ([0-9.]+)$", src, _re.M)
    if not m:
        raise SystemExit("measure.py has no RESIDUAL_US assignment line")
    if doc.get("constant_us") != float(m.group(1)):
        raise SystemExit("consumers.json was computed for a different RESIDUAL_US than measure.py carries")
    if not doc.get("consumers"):
        raise SystemExit("consumers.json lists no consumers: an empty section is not an answer")
    return doc, hashlib.sha256(path.read_bytes()).hexdigest()


def superseded_table_us():
    """The BEFORE quantity: the DELETED table, pinned in this artifact so the comparison survives it.

    The old constant is not in the code any more (that is the ruling), so the historical row reads it
    from `superseded_table.json`, which carries the commit it stood at and the one commit that put it
    into main. The values are MILLISECONDS as written -- the unit the contract misread as us -- so the
    comparison above is done in the units the contract meant, not the ones it used.
    """
    doc = json.loads((HERE / "superseded_table.json").read_text())
    raw = {int(k): float(v) for k, v in doc["values_ms"].items()}
    return {k: v * 1000.0 for k, v in raw.items()}, doc


def warm_min_us(trials_ms):
    """measure.py floor_ms (:34-47): drop the cold launches, take the fastest warm one."""
    w = trials_ms[WARM_LAUNCHES:] if len(trials_ms) > 2 * WARM_LAUNCHES else list(trials_ms)
    if not w:
        raise SystemExit("a run carried no trials")
    return min(w) * 1000.0


def floor_stats(runs, grid):
    sel = [r for r in runs if r["grid"] == grid]
    if not sel:
        raise SystemExit(f"no runs for grid {grid}: the record would have a hole")
    per_run = [warm_min_us(r["trials_ms"]) for r in sel]
    per_session = {}
    for r in sel:
        per_session.setdefault(r["session"], []).append(warm_min_us(r["trials_ms"]))
    all_trials = [t for r in sel for t in r["trials_ms"][WARM_LAUNCHES:]] or \
                 [t for r in sel for t in r["trials_ms"]]
    s = sorted(all_trials)
    p05 = s[max(0, int(len(s) * 0.05))] * 1000.0
    p95 = s[min(len(s) - 1, int(len(s) * 0.95))] * 1000.0
    return {
        "grid": grid,
        "floor_us": round(min(per_run), 4),
        "median_run_floor_us": round(statistics.median(per_run), 4),
        "max_run_floor_us": round(max(per_run), 4),
        "p05_trial_us": round(p05, 4),
        "p95_trial_us": round(p95, 4),
        "session_launch_floor_us_by_session": {str(k): round(min(v), 4) for k, v in sorted(per_session.items())},
        "n_runs": len(per_run),
        "n_trials": len(all_trials),
    }


# ----------------------------------------------------------------------------- admission

def threshold_us(cell, residual_us):
    """The v2 contract's rule (measure.py:71-79), one residual argument instead of a table lookup."""
    within = float(cell["within_std_us"])
    res = float(residual_us)
    if cell["family"] in COMPUTE_BOUND_FAMILIES:
        return 5.0 * res if res > 0 else 0.0
    return 5.0 * max(within, res) if (within > 0 or res > 0) else 0.0


def admitted(cell, thr):
    return (float(cell["kernel_us"]) > 0 and not cell["grid_capped"]
            and float(cell["kernel_us"]) >= thr)


def admission_row(label, residual_of, cells, budget_us):
    thrs, adm = [], []
    for c in cells:
        t = threshold_us(c, residual_of(c))
        thrs.append(t)
        if admitted(c, t):
            adm.append(c)
    in_budget = [c for c in adm if float(c["kernel_us"]) <= budget_us]
    return {
        "label": label,
        "admitted": len(adm),
        "of": len(cells),
        "admitted_cells": [{"size": c["size"], "kernel_us": round(float(c["kernel_us"]), 3),
                            "threshold_us": round(threshold_us(c, residual_of(c)), 3)}
                           for c in sorted(adm, key=lambda c: (-c["size"], -float(c["kernel_us"])))],
        "threshold_us_min": round(min(thrs), 3),
        "threshold_us_max": round(max(thrs), 3),
        "admitted_within_40us_budget": len(in_budget),
    }


# ----------------------------------------------------------------------------- record

def build_record():
    meta, runs = load_rows()
    cells_in = load_cells()
    cells = cells_in["cells"]
    job_id = load_job_id()
    mod = measure_module()
    table, table_doc = superseded_table_us()          # BEFORE: the DELETED table, pinned
    consumers_doc, consumers_sha = load_consumers()

    grids = sorted({r["grid"] for r in runs})
    if grids != sorted(meta["grids"]):
        raise SystemExit(f"rows cover grids {grids}, meta declares {sorted(meta['grids'])}")
    curve = [floor_stats(runs, g) for g in grids]
    by_grid = {c["grid"]: c for c in curve}
    launch = by_grid[min(grids)]
    launch_x5_us = round(5.0 * launch["floor_us"], 3)
    residual_const = residual_constant_us(mod, launch["floor_us"])   # AFTER: RESIDUAL_US

    geoms = {int(k): v for k, v in cells_in["geometries"].items()}
    sizes = sorted(geoms)
    missing = [s for s in sizes if tuple(geoms[s]["grid"])[0] not in by_grid]
    if missing:
        raise SystemExit(f"corpus sizes {missing} have no measured geometry in the session: "
                         "a nearest-key borrow is the defect this bead exists to remove")

    corpus_rows = []
    for s in sizes:
        g = tuple(geoms[s]["grid"])[0]
        st = by_grid[g]
        cs = [c for c in cells if c["size"] == s]
        within = max(float(c["within_std_us"]) for c in cs)
        corpus_rows.append({
            "size": s,
            "grid": g,
            "block": geoms[s]["block"],
            "measured_floor_us": st["floor_us"],
            "measured_floor_median_run_us": st["median_run_floor_us"],
            "session_launch_floor_us_by_session": st["session_launch_floor_us_by_session"],
            "table_residual_us": round(table[min(table, key=lambda k: abs(k - s))], 4),
            "table_over_measured": round(table[min(table, key=lambda k: abs(k - s))] / st["floor_us"], 3),
            "within_sigma_us": round(within, 4),
            "within_sigma_population": ("the 56-cell corpus pinned in cells.json (%s @ %s, one session, "
                                        "session_mad_floor); max within_std_us over cells at this size"
                                        % (cells_in["source_path"], cells_in["source_commit"][:12])),
            "within_sigma_unit": "us",
            "within_sigma_note": ("SIGMA, not a threshold: launch_threshold_us = LAUNCH_FACTOR * "
                                  "max(within_sigma_us, residual_us); here sigma %.4f us %s residual %.3f us"
                                  % (round(within, 4), ">" if within > residual_const else "<", residual_const)),
            "measured_threshold_us": round(5.0 * max(within, st["floor_us"]), 3),
            "table_threshold_us": round(5.0 * max(within, table[min(table, key=lambda k: abs(k - s))]), 3),
            "launch_threshold_us": round(5.0 * max(within, launch["floor_us"]), 3),
            "corpus_dispatch_us_median": round(statistics.median([c["dispatch_us"] for c in cs]), 3),
            "corpus_kernel_us_median": round(statistics.median([c["kernel_us"] for c in cs]), 3),
            "corpus_kernel_us_min": round(min(c["kernel_us"] for c in cs), 3),
            "corpus_kernel_us_max": round(max(c["kernel_us"] for c in cs), 3),
            "cells": len(cs),
        })

    budget = 40.0
    measured_by_size = {r["size"]: r["measured_floor_us"] for r in corpus_rows}
    rows = [
        admission_row("BEFORE (superseded) the deleted size table", lambda c: table[min(table, key=lambda k: abs(k - c["size"]))], cells, budget),
        admission_row("AFTER THE RULING: measured launch residual (RESIDUAL_US)", lambda c: residual_const, cells, budget),
        admission_row("DRAIN COMPARISON (per-geometry empty floor; NOT the contract)", lambda c: measured_by_size[c["size"]], cells, budget),
        admission_row("REFERENCE: residual term deleted (5*within_sigma_us only)", lambda c: 0.0, cells, budget),
    ]

    # The PI's published re-derivation (bd gpu-sim-6ofy, 2026-12-06 23:36), reproduced from cells.json.
    published = {}
    for thr in (5.0, 5.5, 6.0, 6.405, 7.5, 78.0):
        published[str(thr)] = sum(1 for c in cells if admitted(c, thr))
    if published["6.405"] != 11 or published["78.0"] != 0 or published["5.0"] != 19:
        raise SystemExit(f"cells.json does not reproduce the published re-derivation {published}: "
                         "the copied corpus is not the corpus the bead's numbers were read from")

    # CROSS-CHECK AGAINST AN INDEPENDENT SESSION: the corpus's own rows carry the empty floor they
    # were measured against (dispatch_us, measure.py:99) from qfgy's session, days of work away.
    # Two sessions measuring the same quantity must agree; if they disagree the measurement (or
    # the host) is the suspect and this record must not be written as if it were a number.
    crosscheck = {}
    for r in corpus_rows:
        cs = [c for c in cells if c["size"] == r["size"]]
        other = statistics.median([c["dispatch_us"] for c in cs])
        crosscheck[str(r["size"])] = {
            "this_session_us": r["measured_floor_us"],
            "corpus_session_us": round(other, 4),
            "rel_diff": round(abs(r["measured_floor_us"] - other) / other, 4),
        }
    worst = max(v["rel_diff"] for v in crosscheck.values())
    if worst > 0.10:
        raise SystemExit(
            f"CROSS-SESSION CHECK FAILED: this session's floor and the corpus session's own "
            f"dispatch_us differ by up to {worst:.1%} ({crosscheck}); the two either measure "
            f"different quantities or one session ran on a contended device. Fix the measurement "
            f"before writing a record")

    device = meta.get("device")
    if not device:
        devs = sorted({r.get("device") for r in runs if r.get("device")})
        if len(devs) != 1:
            raise SystemExit(f"the runs do not name exactly one device: {devs}")
        device = devs[0]

    session_floors = {}
    for r in runs:
        session_floors.setdefault(r["session"], []).append(warm_min_us(r["trials_ms"]))
    session_floors = {str(k): round(min(v), 4) for k, v in sorted(session_floors.items())}
    _sf = list(session_floors.values())
    session_spread_pct = round((max(_sf) - min(_sf)) / min(_sf) * 100.0, 1)
    record = {
        "bead": "gpu-sim-6ofy",
        "schema": 1,
        "question": ("what is the launch residual AT the corpus sizes, and does the admission "
                     "figure follow it"),
        # check_gate_citations reads this field; the declared-none form is the honest one for a tip
        # whose pre-submit gate has not run. No host measurement is quoted here on purpose: a record
        # must not carry a number that changes because another tenant's process ran.
        "gate": ("none -- declared: no gate run is cited for this record, by explicit PI instruction on "
                 "this bead. The host's fs-metadata headroom guard is red, so a run there would be "
                 "DEFERRED at best and an ENOSPC risk mid-suite. Nothing in this record depends on a "
                 "gate having run; fire lab review-request when the host can hold one."),
        "definition": (
            "The launch residual of a cell is the empty-kernel launch floor at that cell's own "
            "launch geometry -- the warm minimum over 20 event-timed single launches of an empty "
            "kernel body on the cell's (grid, block) after 20 warm launches -- which is exactly what "
            "experiments/gpu-sim-8zqr/measure.py stores as dispatch_us (:99, floor_ms :34-47) and "
            "is the only launch quantity the artifact has ever MEASURED."),
        "method_citations": [
            "experiments/gpu-sim-8zqr/measure.py:34-47 (floor_ms: warm minimum of the empty series)",
            "experiments/gpu-sim-8zqr/measure.py:99 (dispatch_us = that floor, in us)",
            "experiments/gpu-sim-8zqr/build.py:87-118 (the empty-baseline binary and its 20 warm + 20 timed launches)",
            "experiments/gpu-sim-8zqr/measure.py:RESIDUAL_US (the constant this record measures; IMPORTED as the AFTER row)",
            "experiments/gpu-sim-6ofy/superseded_table.json (the DELETED size table, pinned for the BEFORE row)",
        ],
        "naming": {
            "rule": "every field names its QUANTITY (sigma vs threshold vs floor), its POPULATION and its UNIT (us); floors are never called sigmas and sigmas are never called floors",
            "within_sigma_us": ("SIGMA: 56-cell corpus pinned in cells.json (%s @ %s), one session; unit us; "
                                "the threshold beside it is launch_threshold_us, never this field"
                                % (cells_in["source_path"], cells_in["source_commit"][:12])),
            "launch_threshold_us": ("THRESHOLD: same 56-cell corpus; us = LAUNCH_FACTOR * "
                                    "max(within_sigma_us, residual_us)"),
            "session_launch_floor_us_by_session": ("FLOOR: grid 1x1 per session (5 sessions x 4 reps, "
                                                   "rows_residual.jsonl); unit us; NOT a sigma"),
            "session_sigma_us_by_session": ("null WITH note: no pooled per-session sigma exists in "
                                             "rows_residual.jsonl (empty-launch floors only)"),
            "residual_us": ("FLOOR: measured launch floor of the 6ofy device session, job %s; unit us"
                            % job_id),
            "launch_floor_x5_us": ("THRESHOLD: LAUNCH_FACTOR * RESIDUAL_US = 5 * %.3f = %.2f us"
                                   % (residual_const, launch_x5_us)),
        },
        "ruling": {
            "what": "PI ruling 2026-12-07: RESIDUAL := the measured launch floor (1.184 us), the size table is "
                    "DELETED, the per-geometry drains stay in the record as a labelled comparison.",
            "constant_us": residual_const,
            "constant_source": "experiments/gpu-sim-8zqr/measure.py:RESIDUAL_US (%s)" % getattr(mod, "RESIDUAL_MEASURED_BY", "n/a"),
            "why_launch": [
                "the drain double-counts: build_row subtracts the empty floor from kernel_us (measure.py:87), so 5*drain charges the same overhead twice, in the direction that suppresses admission",
                "the launch ties the independent row: launch residual and the deleted-residual reference both admit 11/56 -- two constructions agreeing on one population",
                "it is the quantity the name says: 1.184 us measured over 5 sessions with a 2.7% spread",
            ],
        },
        "drains": {
            "note": "a per-geometry floor is the DRAIN (the empty grid still has to be scheduled and retired) and must NOT be added to a kernel time that already had it subtracted -- it is recorded here as the labelled comparison the ruling keeps, never as a threshold term",
            "floor_us_by_size": {str(r["size"]): r["measured_floor_us"] for r in corpus_rows},
        },
        "table_provenance": {
            "finding": "no measurement record: the table entered main in 7f75f210 with no body text, "
                       "no job id, no session floor and no fit (PI, gpu-sim-6ofy 19:23); this record "
                       "therefore does not cite a method for the old five points -- it measures the "
                       "quantity those points are named after and prints both",
            "status": "DELETED from experiments/gpu-sim-8zqr/measure.py by this bead; the values are pinned in superseded_table.json for the BEFORE row only",
            "pinned_source": table_doc.get("source"),
            "table_unit_read_as": "values_ms_scaled_to_us (the contract read ms as us: gpu-sim-qfgy's unit fix)",
            "table_us": {str(k): round(v, 4) for k, v in sorted(table.items())},
            "table_raw_ms_as_written": {k: float(v) for k, v in table_doc["values_ms"].items()},
        },
        "session": {
            "job_id": job_id,
            "device": device,
            "sessions": meta["sessions"],
            "reps_per_session": meta["reps_per_session"],
            "warm_launches": meta["warm_launches"],
            "trials_per_run": meta["trials_per_run"],
            "grids": grids,
            "block": meta["block"],
            "rows_sha256": hashlib.sha256((HERE / "rows_residual.jsonl").read_bytes()).hexdigest(),
            "cells_sha256": hashlib.sha256((HERE / "cells.json").read_bytes()).hexdigest(),
            "n_runs": len(runs),
            "n_trials": sum(len(r["trials_ms"]) for r in runs),
            "launch_floor_x5_us": launch_x5_us,
            "started_utc": meta.get("started_utc"),
            "session_launch_floor_us_by_session": session_floors,
            "session_launch_floor_population": ("grid 1x1 (launch only), 5 sessions x 4 reps "
                                                 "(rows_residual.jsonl); each value is that session's "
                                                 "warm-minimum empty-launch floor"),
            "session_launch_floor_unit": "us",
            "session_launch_floor_quantity": "FLOOR (warm-minimum empty launch), NOT a sigma",
            "session_launch_floor_note": ("minimum of the five floors is RESIDUAL_US = %.3f us; "
                                           "LAUNCH_FACTOR * that = launch_floor_x5_us = %.2f us; no pooled "
                                           "per-session sigma is recorded in rows_residual.jsonl"
                                           % (residual_const, launch_x5_us)),
            "session_sigma_us_by_session": None,
            "session_sigma_note": ("NO POOLED PER-SESSION SIGMA IN THIS RECORD: rows_residual.jsonl are "
                                   "empty-launch series summarized by warm-minimum floors; the sigma named "
                                   "by this record is corpus_sizes[].within_sigma_us (one session, 56 "
                                   "cells), and qfgy's per-limb sigmas are derived in "
                                   "consumers[experiments/gpu-sim-qfgy/gen_metrics.py].mechanism"),
            "session_floor_spread_pct": session_spread_pct,
        },
        "grid_curve": curve,
        "corpus_sizes": corpus_rows,
        "admission": {
            "corpus": cells_in["source_path"] + " @ " + cells_in["source_commit"][:12] + " (56 cells, copied and pinned in cells.json)",
            "rule": "kernel_us > 0 and not grid_capped and kernel_us >= threshold, threshold = 5*max(within_sigma_us, residual_us) (compute-bound families: 5*residual_us)",
            "budget_us": budget,
            "budget_note": ("the 40 us figure is ptr5's cell-cost budget (K=32 x 1.298 us/pass = 39.424 us); "
                            "a cell above it cannot be afforded whatever its admission says, so every row is "
                            "counted both ways"),
            "rows": rows,
            "published_rederivation_reproduced": published,
        },
        "corpus_shape": {
            "cells_below_5x_within_sigma_us": sum(1 for c in cells if c["kernel_us"] < 5.0 * c["within_std_us"]),
            "cells_with_kernel_above_40us": sum(1 for c in cells if c["kernel_us"] > budget),
            "within_sigma_us": sorted({round(c["within_std_us"], 4) for c in cells}),
        },
        "consumers": {
            "sha256": consumers_sha,
            **consumers_doc,
        },
        "ptr5_next": {
            "what": ("where the multiplier bead actually lives after the ruling: the 45 cheap cells are "
                     "UNDER the 40 us budget and BELOW the floor, the 11 expensive ones are OVER the "
                     "budget and above it, so no multiplier can fix the expensive ones -- the job is to "
                     "lift the cheap ones"),
            "cheap_cells": {"sizes": [1048576, 2097152, 4194304, 8388608],
                            "kernel_us_min": round(min(c["kernel_us"] for c in cells if c["size"] != 16777216), 3),
                            "kernel_us_max": round(max(c["kernel_us"] for c in cells if c["size"] != 16777216), 3),
                            "count": sum(1 for c in cells if c["size"] != 16777216)},
            "floor_threshold_us": None,   # filled below, from the AFTER row's own thresholds
            "projection": {
                "inputs": ("us_per_pass 1.298 and K=16 are gpu-sim-21no's measured multiplier and a proposed "
                           "pass count; 2.0 us is the cheap-cell work scale -- the arithmetic is a PROJECTION, "
                           "not a measurement of this session"),
                "us_per_pass": 1.298,
                "passes": 16,
                "cheap_cell_us": 2.0,
                "projected_multiplication_us": round(1.298 * 16, 3),
                "projected_cell_total_us": round(1.298 * 16 + 2.0, 3),
                "above_floor": round(1.298 * 16, 3) >= round(5.0 * 1.281, 3),
                "within_budget": round(1.298 * 16 + 2.0, 3) <= budget,
            },
        },
        "crosscheck": {
            "what": ("the same quantity measured in an INDEPENDENT session: the corpus's own "
                     "dispatch_us column (per-cell empty floor, gpu-sim-qfgy job "
                     "20261206t144146-490d27ec), days of work away from this session"),
            "per_size": crosscheck,
            "max_rel_diff": round(worst, 4),
            "agrees_within_10pct": worst <= 0.10,
        },
    }
    record["ptr5_next"]["floor_threshold_us"] = rows[1]["threshold_us_min"]
    record["claims"] = claims(record)
    return record



def claims(rec):
    """Every load-bearing sentence of the record as a value a test can check."""
    by_size = {r["size"]: r for r in rec["corpus_sizes"]}
    rows = {r["label"]: r for r in rec["admission"]["rows"]}
    launch = rec["grid_curve"][0]
    biggest = rec["grid_curve"][-1]
    return {
        "measured_floor_us_by_size": {str(s): by_size[s]["measured_floor_us"] for s in sorted(by_size)},
        "table_us_by_corpus_size": {str(s): by_size[s]["table_residual_us"] for s in sorted(by_size)},
        "table_over_measured_by_size": {str(s): by_size[s]["table_over_measured"] for s in sorted(by_size)},
        "table_is_not_monotone_in_size_where_the_floor_is": (
            [by_size[s]["table_residual_us"] for s in sorted(by_size)]
            != sorted(by_size[s]["table_residual_us"] for s in sorted(by_size))
            and _floor_monotone(rec)),
        "table_over_or_under_by_size": {str(s): ("over" if by_size[s]["table_over_measured"] > 1.0 else "under")
                                        for s in sorted(by_size)},
        "launch_floor_us": launch["floor_us"],
        "largest_grid_floor_us": biggest["floor_us"],
        "largest_grid": biggest["grid"],
        "no_measured_floor_reaches_the_table_max": biggest["floor_us"] < rec["table_provenance"]["table_us"]["262144"],
        "admitted_by_label": {k: v["admitted"] for k, v in rows.items()},
        "admitted_within_budget_by_label": {k: v["admitted_within_40us_budget"] for k, v in rows.items()},
        "admitted_cells_are_all_the_16MiB_cells": {
            k: sorted({c["size"] for c in v["admitted_cells"]}) for k, v in rows.items()},
        "cells_below_launch_threshold_us": rec["corpus_shape"]["cells_below_5x_within_sigma_us"],
        "cells_that_must_cross_to_reach_43_of_56": 43 - rows["AFTER THE RULING: measured launch residual (RESIDUAL_US)"]["admitted"],
        "residual_constant_us": rec["ruling"]["constant_us"],
        "binds_to_this_measurement": abs(rec["ruling"]["constant_us"] - launch["floor_us"]) < 1e-3,
        "drain_note_is_labelled": bool(rec["drains"]["note"]),
        "grid_floor_is_monotone_increasing_with_grid": _floor_monotone(rec),
        "crosscheck_max_rel_diff": rec["crosscheck"]["max_rel_diff"],
        "crosscheck_agrees_within_10pct": rec["crosscheck"]["agrees_within_10pct"],
    }


def _floor_monotone(rec):
    """The measured floor must not fall as the grid grows: the whole claim is that it is a grid
    property (a drain), and a non-monotone curve would mean the measurement is picking up noise."""
    c = rec["grid_curve"]
    return all(c[i]["floor_us"] <= c[i + 1]["floor_us"] for i in range(len(c) - 1))


def dumps(record):
    return json.dumps(record, indent=2, sort_keys=True) + "\n"


def summary_text(record):
    """The transcript run.sh --measure commits as output.log: every line is read from the record
    that was just written, so the log cannot say something the artifact does not."""
    sess = record["session"]
    adm = record["admission"]
    out = ["gpu-sim-6ofy: the residual measured at the corpus geometries -- derivation transcript",
           "",
           "device run : %s (%s, %d runs, %d trials/geometry)"
           % (sess["job_id"], sess["device"], sess["n_runs"], sess["n_trials"]),
           "constant   : RESIDUAL_US = %.3f us, source %s"
           % (record["ruling"]["constant_us"], record["ruling"]["constant_source"]),
           "",
           "drains (empty-kernel launch, warm minimum, us) -- labelled comparison, never a threshold term:"]
    for size, us in sorted(record["drains"]["floor_us_by_size"].items(), key=lambda kv: int(kv[0])):
        out.append("  %8d B  %7.3f" % (int(size), us))
    out += ["",
            "admission on the %s corpus (budget %.1f us, counted separately):"
            % (adm["corpus"].split(" (")[0], adm["budget_us"])]
    for r in adm["rows"]:
        out.append("  %-46s %2d/%d admitted, %d within budget"
                   % (r["label"], r["admitted"], r["of"], r["admitted_within_40us_budget"]))
    moves = [c["path"] for c in record["consumers"]["consumers"] if c.get("moves_now")]
    out += ["",
            "consumers  : %d path(s) can see the residual; %d move under this change: %s"
            % (len(record["consumers"]["consumers"]), len(moves), ", ".join(moves)),
            ""]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--summary", action="store_true",
                    help="print the derivation this record makes, from the record itself (the "
                         "measuring mode's human-readable transcript; deterministic)")
    args = ap.parse_args()
    if sum([args.write, args.check, args.summary]) != 1:
        ap.error("exactly one of --write / --check / --summary")
    record = build_record()
    if args.summary:
        print(summary_text(record), end="")
        return
    fresh = dumps(record)
    if args.write:
        METRICS.write_text(fresh)
        print(f"wrote {METRICS} ({len(fresh)} bytes)")
        return
    committed = METRICS.read_text() if METRICS.exists() else ""
    if committed != fresh:
        import difflib
        diff = list(difflib.unified_diff(committed.splitlines(), fresh.splitlines(),
                                         "committed/metrics.json", "derived/metrics.json", lineterm=""))
        print("\n".join(diff[:80]))
        raise SystemExit("metrics.json is NOT what these inputs derive (stale or hand-edited)")
    print("metrics.json matches the inputs it claims to derive from")


if __name__ == "__main__":
    main()
