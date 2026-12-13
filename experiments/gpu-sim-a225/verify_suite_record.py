#!/usr/bin/env python3
"""gpu-sim-a225: qlac's SUITE.md must quote its own operands and its own runs.

The bead corrects a landed record, so the record to prove is the DOCUMENT: the
segment arithmetic, the two runs it cites, and the timezone stamp. This module
is the one implementation of that proof; `tests/test_a225_suite_record_truth.py`
imports `check_text` so the gate and the test cannot drift apart, and
`experiments/gpu-sim-a225/run.sh --check` replays the transcript byte for byte.

Every claim is a function of COMMITTED bytes only (experiments/gpu-sim-qlac/
SUITE.md); the capture under .lab/runs is per-clone and is not read -- its
summary is pinned here as the constant it was quoted from (the capture's last
line was verified at authoring time: gpu-sim-a225 bead comment).

  python3 verify_suite_record.py            # print the transcript, verify
  python3 verify_suite_record.py --write    # ... and write metrics.json
  python3 verify_suite_record.py --check P  # derive into P and compare with P
"""
import argparse
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
DOC_REL = "experiments/gpu-sim-qlac/SUITE.md"
DOC = ROOT / DOC_REL

SEGMENTS = 170
SEGMENT_BYTES = 75_505_664
OWN_SUMMARY = "1391 passed, 21 skipped, 0 failed in 918.70 s (0:15:18)"
CAPTURE_SUMMARY = ("1 failed, 1390 passed, 17 skipped, 4 deselected, 4 warnings "
                   "in 982.51 s (0:16:22)")
FAILED_ID = ("tests/test_vuoq_collect_guard.py::"
             "test_checker_refuses_syntax_breaking_plant")
STAMP = "2026-11-30 15:53Z (07:53 PST)"
# What the pre-a225 record said; none may survive as current.
RETIRED = ("16.86 GB", "1388 passed", "898.92 s", "2026-11-30 07:53Z")


def derived():
    total = SEGMENTS * SEGMENT_BYTES
    return {
        "segments": SEGMENTS,
        "segment_bytes": SEGMENT_BYTES,
        "total_bytes": total,
        "gb_2dp": round(total / 1e9, 2),
        "gib_2dp": round(total / 2 ** 30, 2),
    }


def check_text(text):
    """(facts, problems) for the committed document's text."""
    d = derived()
    facts, problems = {}, []
    want = ("%d x %s B = %.2f GB = %.2f GiB"
            % (d["segments"], f'{d["segment_bytes"]:,}', d["gb_2dp"],
               d["gib_2dp"]))
    facts.update(d)
    facts["segment_line"] = want
    if want not in text:
        problems.append("the segment line does not state %r (the product of "
                        "its own operands)" % want)
    # the product is RE-computed, not read back from the doc
    if not (round(170 * 75_505_664 / 1e9, 2) == d["gb_2dp"] == 12.84
            and round(170 * 75_505_664 / 2 ** 30, 2) == d["gib_2dp"] == 11.95):
        problems.append("the derived arithmetic constants are inconsistent")
    facts["own_suite_quoted"] = OWN_SUMMARY in text
    if not facts["own_suite_quoted"]:
        problems.append("the serialized run is not quoted: %r" % OWN_SUMMARY)
    facts["capture_summary_quoted"] = CAPTURE_SUMMARY in text
    if not facts["capture_summary_quoted"]:
        problems.append("the pre-submit capture is not quoted: %r"
                        % CAPTURE_SUMMARY)
    facts["failed_id_named"] = FAILED_ID in text
    if not facts["failed_id_named"]:
        problems.append("the capture's one failing id is not named: %r"
                        % FAILED_ID)
    facts["stamp"] = STAMP
    facts["stamp_utc"] = "2026-11-30T15:53:00Z"
    if STAMP not in text:
        problems.append("the measurement stamp is not UTC-labelled: %r" % STAMP)
    facts["retired_present"] = [old for old in RETIRED if old in text]
    if facts["retired_present"]:
        problems.append("retired claim(s) still present: %r"
                        % facts["retired_present"])
    facts["claims_checked"] = 7
    return facts, problems


README = EXP / "README.md"
# 170 x 75,505,664 mis-multiplied; the rework verdict's block on the artifact's OWN README.
MIS_MULTIPLIED_TOTAL = 15_835_962_880


def check_readme(text):
    """(facts, problems) for this artifact's OWN README arithmetic (rework block, 2026-12-13).

    The bead's subject is a total that did not follow from its operands, and this artifact's
    README repeated the class: it wrote 15,835,962,880 B for 170 x 75,505,664 B. A record whose
    checker is green cannot leave its own prose uncomputed, so the README's product is checked
    here and the known mis-multiplied total is refused by name.
    """
    d = derived()
    facts, problems = {}, []
    want = "%d x %s B = %s B" % (d["segments"], f'{d["segment_bytes"]:,}',
                                 f'{d["total_bytes"]:,}')
    facts["readme_product"] = want
    facts["readme_arithmetic_ok"] = want in text
    if not facts["readme_arithmetic_ok"]:
        problems.append("the artifact's README does not state %r (the product of its own "
                        "operands)" % want)
    bad = "%s B" % f"{MIS_MULTIPLIED_TOTAL:,}"
    facts["readme_retired_total_present"] = bad in text
    if bad in text:
        problems.append("the artifact's README still carries the mis-multiplied total %r" % bad)
    return facts, problems


def check_all(doc_text, readme_text):
    """Everything this artifact measures: the document AND its own README."""
    facts, problems = check_text(doc_text)
    rfacts, rproblems = check_readme(readme_text)
    facts.update(rfacts)
    facts["claims_checked"] += 2          # the README's product and its retired total
    return facts, problems + rproblems


def transcript(facts):
    d = facts
    return "\n".join([
        "a225: qlac's SUITE.md -- the record checked against its own operands",
        "doc: " + DOC_REL,
        "segment arithmetic: %d x %s B = %d B = %.2f GB = %.2f GiB"
        % (d["segments"], f'{d["segment_bytes"]:,}', d["total_bytes"],
           d["gb_2dp"], d["gib_2dp"]),
        "own suite quoted: " + OWN_SUMMARY,
        "capture summary quoted: " + CAPTURE_SUMMARY,
        "failed id named: " + FAILED_ID,
        "stamp: " + STAMP,
        "retired claims present: %d (%s)"
        % (len(d["retired_present"]), ", ".join(RETIRED)),
        "readme arithmetic: " + ("ok (%s)" % d["readme_product"]
                                 if d["readme_arithmetic_ok"] else "NOT the product of its operands"),
        "readme retired total present: %s" % d["readme_retired_total_present"],
        "claims checked: %d" % d["claims_checked"],
    ])


def record(facts):
    return {
        "segments": facts["segments"],
        "segment_bytes": facts["segment_bytes"],
        "total_bytes": facts["total_bytes"],
        "gb_2dp": facts["gb_2dp"],
        "gib_2dp": facts["gib_2dp"],
        "own_suite_quoted": facts["own_suite_quoted"],
        "capture_summary_quoted": facts["capture_summary_quoted"],
        "capture_failed": 1,
        "capture_passed": 1390,
        "capture_skipped": 17,
        "capture_deselected": 4,
        "capture_seconds": 982.51,
        "failed_id_named": facts["failed_id_named"],
        "stamp": facts["stamp_utc"],
        "retired_claims_present": len(facts["retired_present"]),
        "readme_arithmetic_ok": facts["readme_arithmetic_ok"],
        "readme_retired_total_present": facts["readme_retired_total_present"],
        "claims_checked": facts["claims_checked"],
        # dliz: the citation field is DECLARED, not invented. No gate run is
        # baked into a record that must reproduce byte-for-byte; the pre-submit
        # gate for this branch is requested by lab review-request and its
        # outcome is cited in the bead's comment.
        "gate": ("none -- the pre-submit gate for this record is requested for "
                 "this branch by lab review-request; its outcome is cited in "
                 "this bead's comment"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json from the checked document")
    ap.add_argument("--check", metavar="PATH",
                    help="derive into PATH and compare with the committed record")
    args = ap.parse_args(argv)
    text = DOC.read_text()
    facts, problems = check_all(text, README.read_text())
    print(transcript(facts))
    if problems:
        for p in problems:
            print("a225 FAIL: " + p, file=sys.stderr)
        return 1
    rec = record(facts)
    if args.write:
        (EXP / "metrics.json").write_text(json.dumps(rec, indent=2, sort_keys=True)
                                          + "\n")
    if args.check:
        out = Path(args.check)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        committed = EXP / "metrics.json"
        if json.loads(out.read_text()) != json.loads(committed.read_text()):
            print("a225 FAIL: %s is not what the committed document derives"
                  % committed, file=sys.stderr)
            return 1
        print("metrics match the document")
    return 0


if __name__ == "__main__":
    sys.exit(main())
