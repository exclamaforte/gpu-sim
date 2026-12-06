#!/usr/bin/env python3
"""A gate citation must not claim more than the run it cites (gpu-sim-hkro).

WHY: `scripts/gate.sh --fast` runs every static stage and SKIPS the pytest suite. A gate directory
from that mode is a perfect record of the static stages and no evidence at all about the suite, and
nothing in it used to say which of the two it was: gpu-sim-vuoq landed at fc19b058 with a green
15/15 --fast gate while the post-land suite was 4 failed / 1333 passed (gpu-sim-als2 repaired it).
`scripts/gate_record.py` now writes RUN.json and, in fast mode, a `skipped_suite` marker; this check
holds citations to what those say.

THE RULE: if an artifact's `gate` field points at a gate-log directory
(`.lab/gate-logs/<handle>`) and that directory carries the `skipped_suite` marker, the field must say
the suite did not run -- "suite" plus one of NOT RUN / not run / skipped. Otherwise the citation is
refused, the marker named, and the remedy printed.

LEGACY IS NOT FAILED: a gate directory written before gpu-sim-hkro has neither RUN.json nor the
marker, so nothing is known about its suite; it is reported as UNVERIFIABLE (like the citation
checker's other declared-unknown forms), never silently passed and never blamed.

COVERAGE BOUNDARY, STATED ON EVERY RUN (reviewer verdict on dbb04ed2, item 3): this stage reads
the `gate` FIELD of artifact metrics.json files. It does NOT read bead comments or verdicts --
the surface where the four measured 15/15 citations lived. That surface is inherently post-gate
(the reviewer writes the verdict AFTER this stage runs), so it cannot be enforced here; the
land/harness is where it must be checked. The output says so on every run, including the
zero-citation case, so a green line is never read as coverage of a surface this stage did not
read.

Usage:
  python3 scripts/check_gate_citation_scope.py              # artifacts this branch touches
  python3 scripts/check_gate_citation_scope.py --all        # every artifact in the tree
  python3 scripts/check_gate_citation_scope.py --base main   # explicit base
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE_DIR_RE = re.compile(r"\.lab/gate-logs/([A-Za-z0-9._-]+)")
SAYS_NOT_RUN = re.compile(r"not\s+run|skipped|did\s+not\s+run", re.I)


def _git(*args):
    return subprocess.run(("git",) + args, cwd=str(ROOT), capture_output=True, text=True).stdout


def _base(arg):
    if arg:
        return arg
    try:
        out = subprocess.run([sys.executable, str(ROOT / "scripts" / "resolve_trunk.py")],
                             cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        return (out.stdout.strip().splitlines() or ["main"])[-1].strip() or "main"
    except Exception:                                    # noqa: BLE001 - fall back, never crash
        return "main"


def _touched(base):
    out = _git("diff", "--name-only", "%s...HEAD" % base)
    return {line for line in out.splitlines() if line.startswith("experiments/")}


def _scope(base, everything):
    if everything:
        return sorted(str(p.relative_to(ROOT)) for p in (ROOT / "experiments").glob("*/metrics.json"))
    touched = _touched(base)
    if not touched:
        return []
    return sorted({p for p in touched if p.endswith("metrics.json")})


def _suite_ran(directory):
    """True/False when the directory says so, None when it predates the marker (legacy)."""
    d = ROOT / directory
    if (d / "skipped_suite").exists():
        return False
    run = d / "RUN.json"
    if run.exists():
        try:
            return bool(json.loads(run.read_text()).get("suite_ran", True))
        except (ValueError, OSError):
            return False           # an unreadable record is not evidence of a suite run
    return None


def _record(directory):
    """The RUN.json of a gate dir, or None when it predates the record (legacy)."""
    run = ROOT / directory / "RUN.json"
    if not run.exists():
        return None
    try:
        return json.loads(run.read_text())
    except (ValueError, OSError):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--all", action="store_true", dest="everything")
    a = ap.parse_args(argv)
    base = _base(a.base)

    checked = 0
    bad, unverifiable = [], []
    for rel in _scope(base, a.everything):
        path = ROOT / rel
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except (ValueError, OSError):
            bad.append((rel, "metrics.json is not readable JSON"))
            continue
        gate = data.get("gate")
        if not isinstance(gate, str):
            continue
        for handle in GATE_DIR_RE.findall(gate):
            checked += 1
            doc = _record(".lab/gate-logs/%s" % handle)
            if doc is not None and doc.get("aborted_early"):
                if not re.search(r"abort|refus", gate, re.I):
                    bad.append((rel, "cites gate dir %s, whose record says the gate ABORTED (%s), "
                                     "but the citation does not say so (add 'gate aborted' and the "
                                     "reason to the gate field)" % (handle, doc["aborted_early"])))
                continue
            ran = _suite_ran(".lab/gate-logs/%s" % handle)
            if ran is None:
                unverifiable.append((rel, "gate dir %s predates the RUN.json marker, so whether its "
                                          "suite ran is unknown" % handle))
                continue
            if ran:
                continue
            # gpu-sim-hkro: a 0-stage record with no reason is UNVERIFIABLE -- a stopped gate and an
            # empty run look identical, and the 18:48 records were exactly that shape.
            if doc is not None and int(doc.get("stages_passed") or 0) == 0:
                unverifiable.append((rel, "gate dir %s has stages_passed 0 and no aborted_early "
                                          "reason, so whether the gate ran anything is unknown" % handle))
                continue
            if "suite" not in gate.lower() or not SAYS_NOT_RUN.search(gate):
                bad.append((rel, "cites gate dir %s, whose record says the pytest suite did NOT run, "
                                 "but the citation does not say so (add 'suite NOT RUN' or "
                                 "'suite skipped' to the gate field)" % handle))

    for rel, msg in unverifiable:
        print("UNVERIFIABLE: %s: %s" % (rel, msg))
    for rel, msg in bad:
        print("FAIL: %s: %s" % (rel, msg))
    scope = ("scope: artifact metrics.json 'gate' fields only; bead comments and "
             "verdicts are NOT read by this stage (they are post-gate and are the "
             "land/harness's surface)")
    if bad:
        print("\ngate citation scope: %d citation(s) overclaim their run; %d dir(s) checked"
              % (len(bad), checked))
        print(scope)
        return 1
    if checked == 0:
        # A vacuous pass is the defect this bead is about: say NOTHING was checked
        # instead of printing an OK line a reader will quote as coverage.
        print("OK (VACUOUS): gate citation scope: 0 citation(s) in scope -- nothing was checked")
        print(scope)
        return 0
    print("OK: gate citation scope: %d citation(s) checked against what their runs recorded"
          % checked)
    print(scope)
    return 0


if __name__ == "__main__":
    sys.exit(main())
