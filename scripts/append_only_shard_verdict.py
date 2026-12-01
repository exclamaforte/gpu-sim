#!/usr/bin/env python3
"""Decide what a sharded append-only walk's shard results mean (gpu-sim-oui0, review item B1).

WHY THIS IS A SEPARATE, TESTABLE PROGRAM: the stage used to decide with a regex over the shards' combined
stdout -- if ANY shard printed a TIMEOUT line, it re-ran those rows and, if the re-run passed, exited 0. So a
shard that died with a traceback (rc=1, no matchable text) was discharged by somebody else's OK, and the
stage printed "OK: append-only check passed" with a whole shard's share of the ledger never walked. The
reviewer demonstrated it with a stand-in walker: shard A one TIMEOUT (rc=1) + shard B traceback (rc=1) +
re-run OK => STAGE RC=0.

The verdict is now a function of EXIT STATUS, and a shard is discharged through the retry only when its
failure is explained EXCLUSIVELY by its own TIMEOUT lines:

  rc != 0, its only FAIL lines are TIMEOUTs, and it printed at least one  ->  its rows go to the retry
  rc != 0 with any other explanation (a real FAIL, a crash with no FAIL)   ->  the stage fails, naming why
  rc == 0 but it never printed the walker's OK line                         ->  the stage fails, naming why

Printed as one line per problem on stderr, and one comma-joined list of retry rows on stdout (empty when
nothing may be retried).
"""
import argparse
import re
import sys

TIMEOUT_RE = re.compile(r"ledger row '([^']*)': TIMEOUT")
FAIL_RE = re.compile(r"^(FAIL: |REFUSE|RESTORE FAILED)")
OK_LINE = "OK: append-only check passed"


def verdict(shards):
    """shards: [(index, rc, text)]. Returns (retry_rows, problems)."""
    retry, problems = [], []
    for idx, rc, text in shards:
        lines = [ln for ln in text.splitlines() if FAIL_RE.match(ln)]
        unexplained = [ln for ln in lines if "TIMEOUT (infrastructure" not in ln]
        timeouts = []
        for m in TIMEOUT_RE.finditer(text):
            if m.group(1) not in timeouts:
                timeouts.append(m.group(1))
        if rc != 0:
            if timeouts and not unexplained:
                retry.extend(t for t in timeouts if t not in retry)
            elif unexplained:
                problems.append("shard %d exited %d with a failure the retry cannot explain: %s"
                                % (idx, rc, "; ".join(unexplained[:3])))
            else:
                problems.append("shard %d exited %d with no TIMEOUT to explain it and no FAIL line at all "
                                "-- its share of the ledger was never walked" % (idx, rc))
        elif OK_LINE not in text:
            problems.append("shard %d exited 0 without printing %r -- not a discharged shard" % (idx, OK_LINE))
    return retry, problems


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", action="append", default=[], metavar="RC:PATH",
                    help="one per shard: its exit status and the file its output was captured to")
    a = ap.parse_args(argv)
    shards = []
    for i, spec in enumerate(a.shard, start=1):
        rc_s, _, path = spec.partition(":")
        try:
            rc = int(rc_s)
        except ValueError:
            print("append-only stage: shard %d has a non-numeric exit status %r" % (i, rc_s), file=sys.stderr)
            return 2
        try:
            text = open(path, errors="replace").read()
        except OSError as exc:
            print("append-only stage: shard %d output unreadable (%s)" % (i, exc), file=sys.stderr)
            return 2
        shards.append((i, rc, text))
    retry, problems = verdict(shards)
    for p in problems:
        print("append-only stage: " + p, file=sys.stderr)
    print(",".join(retry))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
