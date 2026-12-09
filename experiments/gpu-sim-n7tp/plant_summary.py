#!/usr/bin/env python3
"""The PLANT's summary: read the capture this arm wrote and say whether the charge moved.

WHY THIS IS COMMITTED AND NOT SCRATCH (reviewer nit, 2026-12-06): the previous
version lived in .lab/tmp/n7tp_plant.sh, took its path from a QUOTED heredoc (so
the literal '$OUT' globbed nothing), printed calls=0 ns=0, and then printed the
BITE sentence UNCONDITIONALLY.  The log therefore looked like proof while
containing no data, and once scratch is reaped nobody could tell a conditional
sentence from an unconditional one.

So: the path is argv[1], the BITE line prints ONLY when all four comparisons are
equal, and the exit code is 1 when they are not.  `job.json` cites this file next
to the durable log, so the property stays checkable after .lab/tmp is reaped.

    python3 experiments/gpu-sim-n7tp/plant_summary.py <capture.jsonl>
"""
import json
import sys

REF = {"calls": 22848, "ns": 54432896, "bw_ps": 27021066240, "lat_ps": 27417600000}


def main(argv):
    if len(argv) != 2:
        sys.stderr.write("usage: plant_summary.py <capture.jsonl>\n")
        return 2
    ns = bw = lat = calls = 0
    rows = 0
    for line in open(argv[1]):
        d = json.loads(line)
        rows += 1
        ns += d.get("wire_charged_ns", 0)
        bw += d.get("wire_bw_ps", 0)
        lat += d.get("wire_lat_ps", 0)
        calls += d.get("wire_charge_calls", 0)
    if rows == 0:
        sys.stderr.write("NO DATA: the capture is empty; refusing to print a conclusion\n")
        return 1
    got = {"calls": calls, "ns": ns, "bw_ps": bw, "lat_ps": lat}
    print("plant (LABEL says 4to1, table is 1:1): rows=%d calls=%d ns=%d bw_ps=%d lat_ps=%d"
          % (rows, calls, ns, bw, lat))
    ok = True
    for k in ("calls", "ns", "bw_ps", "lat_ps"):
        same = got[k] == REF[k]
        ok = ok and same
        print("  %s == the 1:1 arm's %d: %s" % (k, REF[k], "YES" if same else "NO (delta %d)" % (got[k] - REF[k])))
    if ok:
        print("BITE: a record LABELLED 4:1 measures exactly the 1:1 charge -- the charge follows the "
              "DECLARATION, never the name.")
        return 0
    print("NO BITE: the plant moved the charge, which would mean the label is being read somewhere.")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
