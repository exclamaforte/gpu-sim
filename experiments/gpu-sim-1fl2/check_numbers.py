#!/usr/bin/env python3
"""gpu-sim-1fl2: the fabric-band paragraph's numbers, checked against the record.

Prints ONE stable line per fact (no clock, no path, no host value) and exits 1
when the paragraph quotes a number the landed record does not carry, or when a
pre-bbx5 claim survives. The landed record is the ONLY source: the paragraph
cites experiments/gpu-sim-bbx5/metrics.json.
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOC = REPO / "docs" / "training-parallelism-sim.md"
RECORD = REPO / "experiments" / "gpu-sim-bbx5" / "metrics.json"
MARKER = "**Fabric-band robustness (gpu-sim-bbx5"
RETIRED = ("5 of 12", "8.79", "2.58", "8.7891", "1110", "901/901", "388",
           "gpu-sim-bch9).**")
DECIMAL = re.compile(r"\d+\.\d+")


def paragraph(text):
    i = text.find(MARKER)
    if i < 0:
        raise SystemExit("FAIL: the bbx5 fabric-band paragraph is gone (marker %r)" % MARKER)
    end = text.find("\n\n", i)
    return text[i:end if end > 0 else len(text)]


def record_values():
    values = set()

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            values.add(float(node))

    walk(json.loads(RECORD.read_text()))
    return values


def main():
    para = paragraph(DOC.read_text())
    values = record_values()
    quoted = sorted(set(DECIMAL.findall(para)))
    unprovenanced = [q for q in quoted
                     if not any(round(v, len(q.split(".")[1])) == float(q) for v in values)]
    retired = [claim for claim in RETIRED if claim in para]
    print("paragraph: chars=%d decimals=%d" % (len(para), len(quoted)))
    print("decimals provenanced: %d/%d" % (len(quoted) - len(unprovenanced), len(quoted)))
    if unprovenanced:
        print("UNPROVENANCED: %s" % ",".join(unprovenanced))
    print("retired claims present: %d" % len(retired))
    if retired:
        print("RETIRED: %s" % ",".join(retired))
    print("cites record: %s" % ("yes" if "experiments/gpu-sim-bbx5/metrics.json" in para
                                else "no"))
    if not para.find("pareto.rows") >= 0 or "pareto.aggregates" not in para:
        print("FAIL: the paragraph does not name the record fields it draws from")
        return 1
    return 1 if (unprovenanced or retired) else 0


if __name__ == "__main__":
    sys.exit(main())
