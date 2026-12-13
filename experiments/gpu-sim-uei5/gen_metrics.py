#!/usr/bin/env python3
"""gpu-sim-uei5: the slice's own record, DERIVED from the two sub-artifacts it produced.

The bead asked for a science re-derivation (gpu-sim-hkkh's A6 fabric ratios priced before
gpu-sim-xyy1 collapsed the ring phase), one count-over-tree artifact as the pattern (gpu-sim-hyhk),
and an answer about the git_head trio.  This artifact does not restate those numbers: it READS the
two committed records and derives everything below from them, so a branch that moves either
sub-record without moving this one fails here (and the test that binds this record).

WHAT IS A CONSTANT HERE, AND WHY: the "before" ratio is not derivable from any tree -- it is what
gpu-sim-ae2v's landed record printed (0.5028158081803199 enforced / 0.5028163698047665 analytical,
FINDING.md of gpu-sim-hkkh and ae2v's metrics.json).  It is carried as a named constant with that
citation, because inventing it by re-running the retired price is exactly what gpu-sim-bbx5
retired.  Everything else is read or computed.
"""
import argparse
import json
import sys
from pathlib import Path

ART = Path(__file__).resolve().parent
ROOT = ART.parents[1]
HKKH = ROOT / "experiments" / "gpu-sim-hkkh" / "metrics.json"
HYHK = ROOT / "experiments" / "gpu-sim-hyhk" / "metrics.json"

# gpu-sim-ae2v's landed record, quoted in gpu-sim-hkkh/FINDING.md; the pair the first hkkh arm
# reproduced bit-for-bit when it was measured against the pre-xyy1 tree.
AE2V_RATIO_ENFORCED = 0.5028158081803199
AE2V_RATIO_ANALYTICAL = 0.5028163698047665
# The land that moved these numbers.  Named, because the bead's question is "why did it move".
MOVER_LAND = "322a25cb"
MOVER_BEAD = "gpu-sim-xyy1"


def derive():
    """(record, problems) -- every number below comes from the two committed sub-records."""
    problems = []
    try:
        h = json.loads(HKKH.read_text())
    except Exception as exc:                              # noqa: BLE001
        return {}, ["gpu-sim-hkkh/metrics.json is unreadable: %s" % exc]
    try:
        y = json.loads(HYHK.read_text())
    except Exception as exc:                              # noqa: BLE001
        return {}, ["gpu-sim-hyhk/metrics.json is unreadable: %s" % exc]

    after_e, after_a = h["ratio_enforced"], h["ratio_analytical"]
    delta_e = after_e - AE2V_RATIO_ENFORCED
    delta_a = after_a - AE2V_RATIO_ANALYTICAL
    pct = delta_e / AE2V_RATIO_ENFORCED * 100.0

    # The re-derivation's own invariants: they are what makes the numbers a MEASUREMENT rather than
    # a transcription, and a sub-record that stops satisfying them fails this artifact.
    if not h.get("a6_item1_halves"):
        problems.append("hkkh: the A6 halves invariant is not satisfied in its record")
    if not h.get("a6_item2_enforced_equals_model"):
        problems.append("hkkh: enforced != model in hkkh's record")
    if abs(h["latency_us_per_allreduce_enforced"] - 70.0) > 1e-9:
        problems.append("hkkh: the derived per-all-reduce latency is not 70 us")
    if delta_e <= 0:
        problems.append("the ratio did not move UP: the collapse was not the mover")
    if abs(h["ratio_legacy_model"] - 0.8151611326521709) > 1e-12:
        problems.append("hkkh: the legacy arm no longer reproduces ae2v's 0.8151611326521709, so "
                        "the two arms are not measuring the same thing")
    if not (0.4 < after_e < 0.6):
        problems.append("the new ratio left the band the repo treats as plausible")

    record = {
        "bead": "gpu-sim-uei5",
        "gate": "none -- CPU-only re-derivation; this artifact is derived from two committed "
                "sub-records and never from tree or host state",
        "ratio_before_enforced": AE2V_RATIO_ENFORCED,
        "ratio_after_enforced": after_e,
        "ratio_delta_enforced": delta_e,
        "ratio_pct_change": pct,
        "ratio_before_analytical": AE2V_RATIO_ANALYTICAL,
        "ratio_after_analytical": after_a,
        "ratio_delta_analytical": delta_a,
        "ratio_moved": int(abs(delta_e) > 1e-6),
        "mover_bead": MOVER_BEAD,
        "mover_land": MOVER_LAND,
        "latency_us_per_allreduce": h["latency_us_per_allreduce_enforced"],
        "legacy_ratio_bit_identical_to_ae2v": int(
            abs(h["ratio_legacy_model"] - 0.8151611326521709) <= 1e-12),
        "hyhk_tests_passed_floor": y["tests_passed_floor"],
        "hyhk_record_carries_a_floor_not_a_live_count": int(
            "tests_passed_floor" in y and "tests_passed" not in y),
        "hyhk_float_epsilon_clears_the_threshold": 1e-9,
        "sub_records_agree_with_this_derivation": 1 if not problems else 0,
        "band_cannot_discriminate_a_3pct_error": int(abs(pct) < 10.0 and 0.4 < after_e < 0.6),
    }
    return record, problems


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    record, problems = derive()
    for p in problems:
        print("UEI5: %s" % p, file=sys.stderr)
    if problems:
        raise SystemExit("UEI5: the sub-records do not support this record; nothing written")
    blob = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.write:
        (ART / "metrics.json").write_text(blob)
        print("UEI5: metrics.json written (ratio %r -> %r, %+.2f%%)"
              % (record["ratio_before_enforced"], record["ratio_after_enforced"],
                 record["ratio_pct_change"]))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
