#!/usr/bin/env python3
"""Derive experiments/gpu-sim-kme7/metrics.json from this artifact's own output.log.

One writer, one reader: every number here is parsed out of the log that run.sh produced, so the record is a
function of the run and nothing in it is retyped. --write stores, --verify recomputes and compares (and
never writes), which is what makes the record checkable after any rebase.
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
LOG = HERE / "output.log"
OUT = HERE / "metrics.json"

# The measured numbers this budget was sized from, and the rule the record is judged by. These are
# MEASUREMENTS (2026-12-01, cold disposable worktrees), not derived values, so they are stated here and
# cross-checked against the log line by line below.
# NOT a gate citation: this file records a wall budget, not a product measurement, so there is no run tip
# to cite. The "none -- ..." form is the declared-none convention scripts/check_gate_citations.py reads
# (reported, not failed); writing a tip hash here would be the derived-value-as-fact mistake this lab has
# already paid for twice.
GATE_RULE = (
    "none -- CPU-only budget artifact: this record is a pytest per-test wall budget, not a product "
    "measurement, so it cites no run; the walk test's own result is the record, and the harness "
    "re-executes this file's measuring mode through measure.json (gpu-sim-kme7)"
)

# The floor the walk's row count is asserted against. The COUNT ITSELF IS NOT RECORDED (gpu-sim-r4pp):
# the corpus grows with every land that appends a row -- 114 when this record was first measured, 221
# on 2026-12-13 -- so a pinned number stops reproducing on a later tree and the declaration would fail
# for a reason that is not its subject (gpu-sim-uei5, the same class). The observation stays in the
# transcript (caseD_rows_on_disk=...); the record keeps the floor, which no land can move.
ROW_FLOOR = 100


def field(text, name, default=None):
    m = re.search(r"^%s=(.*)$" % re.escape(name), text, re.M)
    return m.group(1).strip() if m else default


def number(text, name):
    v = field(text, name)
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def pytest_count(text, name):
    """'2 passed' / '6 passed, 1 warning' -> 2; anything else -> None (never a silent 0)."""
    v = field(text, name) or ""
    m = re.match(r"^(\d+) passed", v)
    return int(m.group(1)) if m else None


def build(path=None):
    text = (path or LOG).read_text(errors="replace")
    budget = number(text, "budget_in_force")
    default = number(text, "default_budget")
    under_budget = number(text, "caseB_under_budget") == 1
    plant_wall = number(text, "caseC_plant_wall_s")
    return {
        "bead": "gpu-sim-kme7",
        "subject": "the e2lf append-only walk's per-test budget, raised to a measured value",
        "cpu_only": True,
        "old_budget_s": 300,
        "budget": {
            "default_s": default,
            "walk_test_s": budget,
            "walk_test_name": "test_stage_fails_on_induced_violation_and_leaves_no_worktree",
            "floor_rule": "at least twice the cold measurement (358 s at main 6f5c414a), and above the "
                          "walk's own 900 s subprocess timeout so a stuck walk names itself",
            "rows_on_disk_floor": ROW_FLOOR,
            "rows_on_disk_floor_met": (number(text, "caseD_rows_on_disk") or 0) >= ROW_FLOOR,
            "no_row_filter": number(text, "caseD_row_filter_options") == 0,
            "walker_untouched": number(text, "caseD_walker_diff_lines") == 0,
            "walk_test_untouched": number(text, "caseD_e2lf_test_diff_lines") == 0,
        },
        "measured_here": {
            "walk_test_passed": pytest_count(text, "caseB"),
            # the wall clock is NOT recorded and NOT asserted: the same commit measured 350 s, 386 s and
            # under 300 s on different box loads, so a wall-clock predicate is a flaky test. The numbers
            # live in FINDINGS and the commit message; the budget is asserted against the MEASUREMENT
            # constant in tests/test_kme7_per_test_budget.py, which cannot move with the box.
            "walk_test_under_budget": under_budget,
            "budget_table_tests_passed": pytest_count(text, "caseA"),
        },
        "plant": {
            "what": "a stage that truly hangs, run at the budget the override puts in force (1200 s)",
            "measured_once": True,
            "why_not_in_the_gate": "it costs the full 1200 s; the number cannot change unless the budget "
                                   "does, so it is committed as real_budget_plant.log and re-read here",
            "exit_code": number(text, "caseC_plant_rc"),
            "wall_s": plant_wall,
            "named_the_budget": number(text, "caseC_plant_names_budget") == 1,
            "said_infrastructure": number(text, "caseC_plant_marker_present") == 1,
            "failed_by_timeout_error": number(text, "caseC_plant_failed_by_timeout_error") == 1,
        },
        "acceptance": {
            "walk_test_passes_at_this_tip": pytest_count(text, "caseB") == 2,
            "with_margin_under_the_budget": under_budget,
            "plant_times_out": number(text, "caseC_plant_rc") == 1
                               and number(text, "caseC_plant_marker_present") == 1,
            "plant_ran_the_full_budget": isinstance(plant_wall, int) and isinstance(budget, int)
                                         and plant_wall >= budget - 5,
            "default_budget_unchanged": default == 300,
            "walk_not_cheaper": number(text, "caseD_row_filter_options") == 0
                                and number(text, "caseD_walker_diff_lines") == 0
                                and (number(text, "caseD_rows_on_disk") or 0) >= ROW_FLOOR,
        },
        "gate": GATE_RULE,
    }


def main():
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--log", default=None,
                    help="the run to derive from (default: the committed output.log)")
    a = ap.parse_args()
    want = build(pathlib.Path(a.log) if a.log else None)
    if a.verify:
        have = json.loads(OUT.read_text())
        if have != want:
            diff = sorted(k for k in set(have) | set(want) if have.get(k) != want.get(k))
            print("metrics.json does not match %s; differing keys: %s"
                  % (a.log or "output.log", diff))
            return 1
        print("metrics.json matches %s" % (a.log or "output.log"))
        return 0
    OUT.write_text(json.dumps(want, indent=2, sort_keys=True) + "\n")
    print("wrote %s" % OUT.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
