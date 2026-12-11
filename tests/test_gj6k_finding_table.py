"""Pin FINDING.md's measured table to metrics.json (gpu-sim-joi8).

The gj6k FINDING's before/after table was kept by hand and drifted away from
`experiments/gpu-sim-gj6k/metrics.json` twice at the landed tip: the before-800
implied traffic read 3.87*S where the artifact's own enforced_s at eff_bw 50
GB/s is 4.73*S, and the before-1600 absolute read 0.000887668 where the formula
and the artifact both give 0.000892668 (that row's rel 3.36 was already computed
from 0.892668, so the cell and its own rel disagreed).  A reviewer caught it by
hand at 4061f011 (gpu-sim-reviewer 09:07Z).

This test parses the table and recomputes every numeric cell from the artifact
with the precision the cell prints, so the record fails here rather than
surviving into the next review.  The formulas are stated once in FINDING.md
("The pipelined price is stated once here"); this file checks that the artifact
is internally consistent with them and that the prose ratio sentence matches.
"""

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "experiments" / "gpu-sim-gj6k" / "metrics.json"
FINDING = ROOT / "experiments" / "gpu-sim-gj6k" / "FINDING.md"

ROW = re.compile(
    r"^\| (before|after) \| (800|1600) Gb/s \| ([0-9.]+) \| ([0-9.]+) "
    r"\| ([0-9.]+)% \| ([0-9.]+) \(rel ([0-9.eE+-]+)\) \| ([0-9.]+)\*S \|$"
)
RATIO = re.compile(
    r"Ratio doubled/base: before ([0-9]+(?:\.[0-9]+)?), "
    r"after ([0-9]+(?:\.[0-9]+)?)\b"
)
# The latency the RECORD declares for the hop, so a pin cannot keep recomputing
# with an alpha the artefact no longer uses (gpu-sim-cy5q).  FINDING states the
# floor as `2 * 5 us = 10 us`.
FLOOR = re.compile(r"latency\s+floor is `2 \* ([0-9.]+) us")

# The table prints the raw per-NIC line rate; metrics.json keys rows by GB/s
# (a b300 NIC is 800 Gb/s = 100 GB/s, and the analytical model halves it to the
# 50 GB/s per-direction share -- the factor-2 paragraph says why).
GBPS_TO_GB_S = {"800": 100, "1600": 200}


def _decimals(text):
    return len(text.split(".", 1)[1]) if "." in text else 0


def _sig_digits(text):
    return len(text.split("e")[0].split("E")[0].replace(".", "").lstrip("-"))


def _matches(printed, value):
    """True when `printed` is `value` rounded to the precision the cell prints."""
    if "e" in printed.lower():
        want = float("{0:.{1}e}".format(value, _sig_digits(printed) - 1))
    else:
        want = round(value, _decimals(printed))
    return math.isclose(float(printed), want, rel_tol=1e-12, abs_tol=1e-15)


def _metrics():
    return json.loads(METRICS.read_text())


def _artifact():
    return {(r["phase"], int(r["bw_gbs"])): r for r in _metrics()["rows"]}


def _recovered_rank_and_latency():
    """n and the hop latency recovered from the artifact's two AFTER rows.

    absolute_s = 2(n-1)/n*S/eff_bw + 2*lat, so the two after rows at different
    eff_bw solve the pair.  Nothing is typed in here: if the model's latency or
    the rank count moves, the pin follows the artifact instead of recomputing
    with a stale constant (gpu-sim-cy5q).
    """
    metrics = _metrics()
    source = metrics["payload"]["bytes"]
    rows = _artifact()
    slow, fast = rows[("after", 100)], rows[("after", 200)]
    share = (
        (slow["absolute_s"] - fast["absolute_s"])
        * fast["eff_bw_gbs"]
        * 1e9
        / (2.0 * source)
    )
    n = 1.0 / (1.0 - share)
    lat = (
        fast["absolute_s"]
        - 2.0 * share * source / (fast["eff_bw_gbs"] * 1e9)
    ) / 2.0
    return n, lat, source, rows


def _stated_latency():
    """The hop latency the RECORD states, or a refusal (gpu-sim-cy5q)."""
    m = FLOOR.search(FINDING.read_text())
    assert m, (
        "FINDING.md no longer states the hop latency as 'latency floor is "
        "`2 * <n> us`' -- the artifact's recovered alpha cannot be checked "
        "against the record"
    )
    return float(m.group(1)) * 1e-6


def _cells():
    cells = {}
    for line in FINDING.read_text().splitlines():
        m = ROW.match(line)
        if m:
            phase, gbps, pred, enf, delta, absolute, rel, traffic = m.groups()
            cells[(phase, GBPS_TO_GB_S[gbps])] = {
                "predicted_s": pred,
                "enforced_s": enf,
                "delta": delta,
                "absolute": absolute,
                "rel": rel,
                "traffic": traffic,
            }
    return cells


def test_finding_table_matches_metrics_with_the_printed_rounding():
    cells = _cells()
    artifact = _artifact()
    expected_keys = {(p, b) for p in ("before", "after") for b in (100, 200)}
    assert set(cells) == set(artifact) == expected_keys, (
        "the FINDING table and metrics.json must carry the same four rows; "
        "table={0} artifact={1}".format(sorted(cells), sorted(artifact))
    )
    for key, cell in sorted(cells.items()):
        row = artifact[key]
        for name, column in (
            ("predicted_s", "absolute_s"),
            ("enforced_s", "enforced_s"),
            ("delta", "delta_pct"),
            ("absolute", "absolute_s"),
            ("rel", "absolute_rel"),
            ("traffic", "implied_traffic_x_S"),
        ):
            assert _matches(cell[name], row[column]), (
                "FINDING row {0} {1} cell {2!r} is not metrics.json {3} "
                "{4!r} rounded to its printed precision".format(
                    key, name, cell[name], column, row[column]
                )
            )


def test_derived_columns_follow_the_stated_formulas():
    """rel, delta and implied traffic are recomputable from enforced/price/S/bw."""
    metrics = _metrics()
    source = metrics["payload"]["bytes"]
    for row in metrics["rows"]:
        rel = abs(row["enforced_s"] - row["absolute_s"]) / row["absolute_s"]
        traffic = row["enforced_s"] * row["eff_bw_gbs"] * 1e9 / source
        assert abs(rel - row["absolute_rel"]) <= 1e-12 * abs(row["absolute_rel"]), (
            "absolute_rel is not |enforced - price| / price"
        )
        assert abs(traffic - row["implied_traffic_x_S"]) <= 1e-12 * abs(
            row["implied_traffic_x_S"]
        ), (
            "implied_traffic_x_S is not enforced_s * eff_bw / S"
        )
        assert abs(100.0 * rel - row["delta_pct"]) <= 1e-6 * abs(row["delta_pct"]), (
            "delta_pct is not 100 * rel"
        )


def test_doubling_the_line_rate_halves_only_the_bandwidth_term():
    """The 1600 Gb/s row is the 800 Gb/s row with bw doubled and alpha unchanged."""
    n, lat, source, rows = _recovered_rank_and_latency()
    stated = _stated_latency()
    assert math.isclose(n, round(n), rel_tol=0, abs_tol=1e-9), (
        "the artifact's two after rows do not solve to an integer rank count: "
        "n={0!r}".format(n)
    )
    assert abs(lat - stated) <= 1e-6 * stated, (
        "the artifact's recovered hop latency {0:.6e}s disagrees with the "
        "latency the record states ({1:.6e}s): the table and the prose were "
        "not generated from one alpha".format(lat, stated)
    )
    for phase in ("before", "after"):
        slow, fast = rows[(phase, 100)], rows[(phase, 200)]
        assert abs(fast["eff_bw_gbs"] - 2.0 * slow["eff_bw_gbs"]) <= 1e-12 * (
            2.0 * slow["eff_bw_gbs"]
        )
        expected = (slow["absolute_s"] - 2.0 * lat) / 2.0 + 2.0 * lat
        assert abs(fast["absolute_s"] - expected) <= 1e-12 * abs(expected), (
            "the analytical price must halve only its T_bw = 2(n-1)/n*S/bw term"
        )


def test_finding_ratio_sentence_matches_metrics():
    text = FINDING.read_text()
    m = RATIO.search(text)
    assert m, "FINDING.md no longer states the doubled/base ratio"
    before, after = m.groups()
    metrics = _metrics()
    rows = _artifact()
    computed_before = (
        rows[("before", 200)]["enforced_s"] / rows[("before", 100)]["enforced_s"]
    )
    computed_after = (
        rows[("after", 200)]["enforced_s"] / rows[("after", 100)]["enforced_s"]
    )
    assert math.isclose(metrics["ratios"]["before"], computed_before, rel_tol=0)
    assert math.isclose(metrics["ratios"]["after"], computed_after, rel_tol=0)
    assert _matches(before, computed_before), (
        "FINDING's before ratio {0!r} is not the enforced-time ratio {1!r}".format(
            before, computed_before
        )
    )
    assert _matches(after, computed_after), (
        "FINDING's after ratio {0!r} is not the enforced-time ratio {1!r}".format(
            after, computed_after
        )
    )
    assert computed_after <= 0.55, "the calendar no longer halves the all-reduce"


def test_the_measured_rows_are_in_the_bandwidth_dominated_regime():
    """The two-regime statement must describe the rows it labels.

    The analytical path USED to switch at hop_s == alpha_s (the retired two-branch
    form, gpu-sim-xyy1); it now prices steps*(alpha+hop_s) in both regimes, and the
    enforced path reserves one window per ring step, so the two sides agree on
    either side of the switch.  The regime label still matters for this record's
    claim: its rows are bandwidth-dominated (hop >> alpha), which is what makes the
    5.86e-05% agreement a same-regime statement rather than an accident.  A third
    copy of the retired branch survives in experiments/gpu-sim-ae2v/check.py:36-41;
    it is the historical record's checker, named here and deliberately not edited.
    n ranks and the hop latency are recovered from the artifact itself -- the
    two "after" rows at different eff_bw solve
    absolute_s = 2(n-1)/n*S/eff_bw + 2*lat -- so neither is typed in, and the
    record's own statement of the latency is checked against that recovery
    (gpu-sim-cy5q).
    """
    n, lat, source, rows = _recovered_rank_and_latency()
    assert math.isclose(n, round(n), rel_tol=0, abs_tol=1e-9), (
        "the artifact's two after rows do not solve to an integer rank count: "
        "n={0!r}; the table's absolute column no longer follows "
        "2(n-1)/n*S/bw + 2*lat".format(n)
    )
    text = FINDING.read_text()
    assert "bandwidth-dominated" in text and "gpu-sim-ugo9" in text, (
        "the FINDING must state the two regimes and name the bead that owns the "
        "latency-dominated branch the enforced calendar lacks"
    )
    assert "5.86e-05%" in text, (
        "the 5.86e-05% agreement must be labelled as the bandwidth-dominated one"
    )
    for row in rows.values():
        hop_s = (source / n) / (row["eff_bw_gbs"] * 1e9)
        assert hop_s > lat, (
            "row {phase} at {bw_gbs:g} GB/s has hop_s={hop_s:.3e}s <= alpha="
            "{lat:.1e}s: that is the latency-dominated branch, where the enforced "
            "path undercharges and this record must not label the agreement "
            "bandwidth-dominated".format(hop_s=hop_s, lat=lat, **row)
        )
