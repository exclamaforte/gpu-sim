"""gpu-sim-6ofy: the residual record must be DERIVED from the rows, not read from stored fields.

Each test recomputes its expected value from the committed device rows (rows_residual.jsonl) and the
pinned corpus (cells.json) by its own path, then compares with the committed metrics.json. The known
failure modes this is aimed at, all seen in this repo:

  * an admission count read back out of the file that is supposed to justify it (21no's ASK 4);
  * a residual borrowed from a NEAREST KEY for a size nobody measured -- the defect the bead exists
    to remove -- which is why the per-size check below pins each size to its OWN grid;
  * a record that cannot fail: the BEFORE row must follow the table in the code under test, so a
    table that changes without a re-measurement fails here.
"""
import importlib.util
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "experiments" / "gpu-sim-6ofy"
WARM_LAUNCHES = 5                     # measure.py:26 -- the estimator's own discard
BUDGET_US = 40.0                      # ptr5's cell-cost budget
SIZES = (1048576, 2097152, 4194304, 8388608, 16777216)
ROW_LABELS = {
    "before": "BEFORE table residual (unit-correct)",
    "after": "AFTER measured empty floor at the cell's own geometry",
    "launch": "LAUNCH measured pure-launch floor (grid 1x1; no double count)",
    "none": "NONE residual term removed (5*within_us only)",
}


# --------------------------------------------------------------------------- inputs

def _metrics():
    return json.loads((ART / "metrics.json").read_text())


def _rows():
    lines = [json.loads(l) for l in (ART / "rows_residual.jsonl").read_text().splitlines() if l.strip()]
    return lines[0], [r for r in lines[1:] if r.get("kind") == "run"]


def _cells():
    return json.loads((ART / "cells.json").read_text())


def _warm_min_us(trials_ms):
    w = trials_ms[WARM_LAUNCHES:] if len(trials_ms) > 2 * WARM_LAUNCHES else list(trials_ms)
    return min(w) * 1000.0


def _floor_us(runs, grid):
    sel = [r for r in runs if r["grid"] == grid]
    assert sel, f"no runs for grid {grid}"
    return min(_warm_min_us(r["trials_ms"]) for r in sel)


def _measure_mod():
    path = ROOT / "experiments" / "gpu-sim-8zqr" / "measure.py"
    spec = importlib.util.spec_from_file_location("sixofy_measure_under_test_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)
    return mod


def _table_us():
    """The table in the code under test, unit-corrected by magnitude (main: ms raw; qfgy: us)."""
    mod = _measure_mod()
    probe = mod.nearest_residual(262144)
    scale = 1000.0 if probe < 1.0 else 1.0
    return {s: mod.nearest_residual(s) * scale for s in (1024, 16384, 262144, 4194304, 16777216)}


def _threshold(cell, residual_us):
    within = float(cell["within_std_us"])
    res = float(residual_us)
    if cell["family"] in ("gemm_naive", "matmul"):
        return 5.0 * res if res > 0 else 0.0
    return 5.0 * max(within, res) if (within > 0 or res > 0) else 0.0


def _admitted(cell, thr):
    return float(cell["kernel_us"]) > 0 and not cell["grid_capped"] and float(cell["kernel_us"]) >= thr


# --------------------------------------------------------------------------- the rows

def test_rows_are_one_complete_session():
    meta, runs = _rows()
    assert meta["kind"] == "meta" and meta["bead"] == "gpu-sim-6ofy"
    assert meta["trials_per_run"] == 20 and meta["warm_launches"] == 20
    assert meta["sessions"] == 5 and meta["reps_per_session"] == 4
    seen = {}
    for r in runs:
        seen.setdefault(r["grid"], 0)
        seen[r["grid"]] += 1
        assert len(r["trials_ms"]) == meta["trials_per_run"], f"grid {r['grid']} short series"
        assert all(t > 0 for t in r["trials_ms"]), f"grid {r['grid']} carries a non-positive trial"
    assert seen == {g: meta["sessions"] * meta["reps_per_session"] for g in meta["grids"]}, seen
    job = (ART / "queue_jobs.txt").read_text().strip()
    assert re.fullmatch(r"\d{8}t\d{6}-[0-9a-f]{8}", job), job
    assert _metrics()["session"]["job_id"] == job


def test_measured_floors_recompute_from_the_rows():
    """metrics.json's per-size floors must be the rows', recomputed here by a second path."""
    _, runs = _rows()
    rec = _metrics()
    by_size = {r["size"]: r for r in rec["corpus_sizes"]}
    for size in SIZES:
        expect = _floor_us(runs, by_size[size]["grid"])
        got = by_size[size]["measured_floor_us"]
        assert abs(got - expect) < 1e-3, f"size {size}: metrics {got} != rows {expect}"
        assert by_size[size]["session_floors_us"], f"size {size} carries no per-session floors"
    assert rec["session"]["n_trials"] == 180 * 20
    assert rec["claims"]["measured_floor_us_by_size"] == {str(s): by_size[s]["measured_floor_us"] for s in SIZES}


def test_each_corpus_size_is_measured_at_its_own_geometry():
    """No nearest-key borrowing: the residual for a size comes from THAT size's (grid, block)."""
    cells = _cells()
    rec = _metrics()
    geom = {int(k): v for k, v in cells["geometries"].items()}
    assert sorted(geom) == list(SIZES)
    for row in rec["corpus_sizes"]:
        size = row["size"]
        assert size in geom, f"{size} has no measured geometry"
        assert row["grid"] == int(geom[size]["grid"][0]), (size, row["grid"], geom[size])
        assert row["block"] == int(geom[size]["block"])
    curve = {c["grid"]: c["floor_us"] for c in rec["grid_curve"]}
    for row in rec["corpus_sizes"]:
        assert curve[row["grid"]] == row["measured_floor_us"], row


def test_the_before_row_follows_the_table_in_the_code_under_test():
    table = _table_us()
    rec = _metrics()
    assert rec["table_provenance"]["table_us"] == {str(k): round(v, 4) for k, v in sorted(table.items())}
    for row in rec["corpus_sizes"]:
        nearest = min(table, key=lambda k: abs(k - row["size"]))
        assert row["table_residual_us"] == round(table[nearest], 4), row


def test_table_is_falsified_by_the_measurement_at_1_and_2_mib():
    rec = _metrics()
    by_size = {r["size"]: r for r in rec["corpus_sizes"]}
    for size in (1048576, 2097152):
        ratio = by_size[size]["table_over_measured"]
        assert ratio > 2.0, f"{size}: table/measured = {ratio} is not beyond the 2x the bead names"
    # and it is not merely "too big": at 4 and 8 MiB the table UNDER-measures the floor
    for size in (4194304, 8388608):
        assert by_size[size]["table_over_measured"] < 1.0, by_size[size]
    assert rec["claims"]["no_measured_floor_reaches_the_table_max"] is True
    assert rec["claims"]["grid_floor_is_monotone_increasing_with_grid"] is True
    assert rec["claims"]["table_is_not_monotone_in_size_where_the_floor_is"] is True


def test_launch_control_is_a_launch_and_not_a_drain():
    _, runs = _rows()
    rec = _metrics()
    launch = _floor_us(runs, 1)
    biggest = _floor_us(runs, 65536)
    assert abs(rec["claims"]["launch_floor_us"] - launch) < 1e-3
    assert launch < 5.0, f"grid 1x1 floor {launch} is not a launch"
    assert biggest > 10.0 * launch, f"16 MiB floor {biggest} does not separate from the launch {launch}"


def test_crosscheck_against_the_corpus_sessions_own_dispatch():
    """The same quantity measured in another session must agree within 10% (else the host is suspect)."""
    cells = _cells()["cells"]
    rec = _metrics()
    for row in rec["corpus_sizes"]:
        other = statistics.median([c["dispatch_us"] for c in cells if c["size"] == row["size"]])
        rel = abs(row["measured_floor_us"] - other) / other
        assert rel <= 0.10, f"size {row['size']}: sessions disagree by {rel:.1%}"
    assert rec["crosscheck"]["agrees_within_10pct"] is True


# --------------------------------------------------------------------------- the admission rows

def test_published_rederivation_reproduces_from_the_pinned_corpus():
    """The PI's numbers (bd gpu-sim-6ofy 23:36) must come out of cells.json, or the copy is wrong."""
    cells = _cells()["cells"]
    got = {thr: sum(1 for c in cells if _admitted(c, thr)) for thr in (5.0, 5.5, 6.0, 6.405, 7.5, 78.0)}
    assert got[5.0] == 19 and got[6.405] == 11 and got[78.0] == 0, got
    assert _metrics()["admission"]["published_rederivation_reproduced"] == {str(k): v for k, v in got.items()}


def test_admission_rows_recompute_from_rows_and_cells():
    _, runs = _rows()
    cells = _cells()["cells"]
    rec = _metrics()
    rows = {r["label"]: r for r in rec["admission"]["rows"]}
    table = _table_us()
    measured = {s: _floor_us(runs, int(_cells()["geometries"][str(s)]["grid"][0])) for s in SIZES}
    launch = _floor_us(runs, 1)
    sources = {
        "before": lambda c: table[min(table, key=lambda k: abs(k - c["size"]))],
        "after": lambda c: measured[c["size"]],
        "launch": lambda c: launch,
        "none": lambda c: 0.0,
    }
    for key, label in ROW_LABELS.items():
        got = sum(1 for c in cells if _admitted(c, _threshold(c, sources[key](c))))
        assert rows[label]["admitted"] == got, f"{label}: stored {rows[label]['admitted']} != recomputed {got}"
        assert rows[label]["of"] == 56
        in_budget = [c for c in cells
                     if _admitted(c, _threshold(c, sources[key](c))) and float(c["kernel_us"]) <= BUDGET_US]
        assert rows[label]["admitted_within_40us_budget"] == len(in_budget), label


def test_the_answer_is_zero_against_the_measured_floor_and_eleven_only_without_it():
    """The bead's central claim, as a value: measuring the residual does NOT restore the 11/56."""
    rec = _metrics()
    rows = {r["label"]: r for r in rec["admission"]["rows"]}
    assert rows[ROW_LABELS["before"]]["admitted"] == 0
    assert rows[ROW_LABELS["after"]]["admitted"] == 0
    assert rows[ROW_LABELS["launch"]]["admitted"] == 11
    assert rows[ROW_LABELS["none"]]["admitted"] == 11
    # the 11 that admit at a launch-scale threshold are the 16 MiB cells, and every one of them
    # is over the 40 us budget, so no row admits a cell that fits the budget
    for label, row in rows.items():
        assert {c["size"] for c in row["admitted_cells"]} <= {16777216}, (label, row["admitted_cells"])
        assert row["admitted_within_40us_budget"] == 0, label
    assert rec["claims"]["cells_that_must_cross_to_reach_43_of_56"] == 32


def test_record_is_reproducible_on_cpu():
    """The declared measuring mode must regenerate the committed bytes (the gate's staleness stage)."""
    r = subprocess.run([sys.executable, str(ART / "gen_metrics.py"), "--check"],
                       capture_output=True, text=True, timeout=300, cwd=str(ART))
    assert r.returncode == 0, f"gen_metrics --check failed:\n{r.stdout}\n{r.stderr}"
    decl = json.loads((ART / "measure.json").read_text())
    assert decl["gpu"] is False and decl["command"][-1] == "--measure"


def test_every_decimal_in_the_writeup_is_a_value_in_the_record():
    """Prose-number provenance, applied by hand: FINDINGS.md may not carry a number the record does
    not contain. The gate's lint only scans results.md/report.md, so nothing else would catch it."""
    import re
    metrics_text = (ART / "metrics.json").read_text()
    prose = (ART / "FINDINGS.md").read_text()
    decimals = sorted(set(re.findall(r"\d+\.\d+", prose)))
    assert decimals, "FINDINGS.md carries no numbers at all: the extraction is broken, not the prose"
    missing = [d for d in decimals if d not in metrics_text]
    assert not missing, f"FINDINGS.md states numbers absent from metrics.json: {missing}"
