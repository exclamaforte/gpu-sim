#!/usr/bin/env python3
"""A post-land suite run must leave a durable record a HUMAN AND THE GATE can read (gpu-sim-hkro).

WHY: `scripts/gate.sh --fast` skips the suite, so the only thing that runs the suite on a landed tip
is a person remembering to. When gpu-sim-vuoq landed at fc19b058 with 15/15 static stages green, the
post-land suite was 4 failed / 1333 passed -- and that fact lived in a chat transcript, not
anywhere a reader could check. A record of (tip, rc, counts, when) turns "main was red at X" into
something a stranger can check.

WHO READS IT: the gate's ADVISORY stage 'suite record' (gate.sh's run_advisory) and a human. The LAND
does not: the land does not run gate.sh, and lab.py in the harness repo has ZERO references to
suite_record (reviewer verdict on 7cb0578c, item 2). "The next land can read it" was an overclaim
this docstring used to make; the harness-side land reader is filed as gpu-sim-viic. Until that lands,
nothing refuses on this record.

WHAT IT WRITES (`docs/suite_record.json`, committed by whoever ran it):

    {"tip": "<full sha>", "rc": 0, "passed": 1500, "failed": 0, "skipped": 21,
     "elapsed_s": 1039.0, "command": "python3 -m pytest tests/ -q",
     "recorded_at": "<utc>"}

MODES
  --write            run the suite here (CPU-only; pins the BLAS threads, hides CUDA) and record it
  --from-log <path>  parse a suite run that already happened (recorded by the land or by hand) and record it
  --check            report what the committed record says about THIS branch; exit 1 when there is no
                     record, when it records a failure, or when its tip is not in this branch's
                     history (a record from a rewritten tip is not evidence)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs" / "suite_record.json"
PINS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
COUNT_RE = re.compile(r"(\d+)\s+(passed|failed|skipped|errors?|xfailed|xpassed|deselected)")
ELAPSED_RE = re.compile(r"in\s+([0-9.]+)s")


def _git(*args):
    return subprocess.run(("git",) + args, cwd=str(ROOT), capture_output=True, text=True).stdout.strip()


def parse_pytest_output(text):
    """(counts dict, elapsed_s or None) from pytest's last summary line; None when there is none."""
    counts, elapsed = {}, None
    lines = [ln for ln in text.splitlines() if ln.strip()]
    for line in reversed(lines[-8:]):
        found = COUNT_RE.findall(line)
        if not found:
            continue
        for n, what in found:
            key = "error" if what in ("error", "errors") else what
            counts[key] = int(n)
        m = ELAPSED_RE.search(line)
        if m:
            elapsed = float(m.group(1))
        break
    return (counts or None), elapsed


def current_load():
    """The load average this box was carrying, in the record.

    PI ruling item 3 asked for 'tip + rc + counts + LOAD + wall'. Wall is elapsed_s; load was missing, so a
    green record could not say whether it was measured on an idle box or next to three other labs' suites --
    and this box runs ~20 under other projects' queue work, which is exactly the condition that makes a suite
    green for the wrong reason (gpu-sim-hkro).
    """
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except (OSError, AttributeError):
        return None


def _record(tip, counts, elapsed, command, recorded_at=None, load=None):
    failures = counts.get("failed", 0) + counts.get("error", 0)
    return {
        "tip": tip,
        "rc": 1 if failures else 0,
        "passed": counts.get("passed", 0),
        "failed": counts.get("failed", 0),
        "errors": counts.get("error", 0),
        "skipped": counts.get("skipped", 0),
        "elapsed_s": elapsed,
        # None means UNKNOWN (a parsed log does not carry the load), never "0": those are different claims.
        "load_1_5_15": load if load is not None else current_load(),
        "command": command,
        "recorded_at": recorded_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def write_record(doc):
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return RECORD


def do_write():
    env = dict(os.environ)
    env.update(PINS)
    env["CUDA_VISIBLE_DEVICES"] = ""
    started = time.time()
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"],
                          cwd=str(ROOT), env=env, capture_output=True, text=True)
    elapsed = round(time.time() - started, 2)
    out = proc.stdout + proc.stderr
    counts, parsed = parse_pytest_output(out)
    if counts is None:
        print("record_suite: the suite produced no summary line, so nothing is recorded",
              file=sys.stderr)
        print(out[-2000:], file=sys.stderr)
        return 1
    doc = _record(_git("rev-parse", "HEAD"), counts, parsed if parsed is not None else elapsed,
                  "python3 -m pytest tests/ -q")
    doc["rc"] = proc.returncode
    write_record(doc)
    print("record_suite: wrote %s (tip %s, rc %d, %d passed / %d failed / %d skipped)"
          % (RECORD.relative_to(ROOT), doc["tip"][:8], doc["rc"], doc["passed"], doc["failed"],
             doc["skipped"]))
    return 0


LOAD_ARG = None


def do_from_log(path):
    try:
        text = Path(path).read_text(errors="replace")
    except OSError as exc:
        print("record_suite: cannot read %s: %s" % (path, exc), file=sys.stderr)
        return 1
    counts, elapsed = parse_pytest_output(text)
    if counts is None:
        print("record_suite: no pytest summary line in %s, so nothing is recorded" % path,
              file=sys.stderr)
        return 1
    # A PARSED LOG DOES NOT CARRY THE LOAD, so --from-log records it as UNKNOWN unless the caller passes
    # --load (the human's ruling allowed either; silently omitting the field is what was blocking).
    doc = _record(_git("rev-parse", "HEAD"), counts, elapsed,
                  "python3 -m pytest tests/ -q (recorded from %s)" % path,
                  load=LOAD_ARG if LOAD_ARG is not None else [None, None, None])
    write_record(doc)
    print("record_suite: wrote %s from %s (tip %s, rc %d, %d passed / %d failed)"
          % (RECORD.relative_to(ROOT), path, doc["tip"][:8], doc["rc"], doc["passed"], doc["failed"]))
    return 0


def do_check():
    if not RECORD.exists():
        print("suite record: MISSING -- no post-land suite has been recorded (docs/suite_record.json)."
              "\n  a --fast gate says nothing about the suite; after landing, run"
              "\n  'python3 scripts/record_suite.py --write' (or --from-log <pytest log>) and commit it")
        return 1
    try:
        doc = json.loads(RECORD.read_text())
    except (ValueError, OSError) as exc:
        print("suite record: UNREADABLE (%s)" % exc)
        return 1
    tip = str(doc.get("tip", ""))
    if not tip or subprocess.run(["git", "cat-file", "-e", tip + "^{commit}"], cwd=str(ROOT),
                                 capture_output=True).returncode != 0:
        print("suite record: names tip %r, which is not a commit in this repository" % tip)
        return 1
    if subprocess.run(["git", "merge-base", "--is-ancestor", tip, "HEAD"], cwd=str(ROOT),
                      capture_output=True).returncode != 0:
        print("suite record: names tip %s, which is NOT in this branch's history (a rewritten tip is "
              "not evidence)" % tip[:8])
        return 1
    behind = int(_git("rev-list", "--count", "%s..HEAD" % tip) or 0)
    summary = ("suite record: tip %s rc=%s, %s passed / %s failed / %s skipped, recorded %s "
               "(%d commit(s) back)"
               % (tip[:8], doc.get("rc"), doc.get("passed"), doc.get("failed"), doc.get("skipped"),
                  doc.get("recorded_at", "?"), behind))
    if doc.get("rc", 1) != 0:
        print(summary)
        print("suite record: that run FAILED -- main was red at that tip; fix forward before stacking")
        return 1
    print(summary)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--from-log", dest="from_log", default=None)
    g.add_argument("--check", action="store_true")
    g.add_argument("--load", dest="load", default=None,
                   help="load average to record with --from-log (a parsed log cannot carry it); "
                        "omitted means UNKNOWN, recorded as [null, null, null]")
    a = ap.parse_args(argv)
    if a.write:
        return do_write()
    global LOAD_ARG
    LOAD_ARG = ([float(x) for x in a.load.split(",")] if a.load else None)
    if a.from_log:
        return do_from_log(a.from_log)
    return do_check()


if __name__ == "__main__":
    sys.exit(main())
