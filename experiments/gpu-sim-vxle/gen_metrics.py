#!/usr/bin/env python3
"""gpu-sim-vxle: the record derived from the env-sensitive list verification.

`verify_env_sensitive.sh` MEASURES THE COST ARM WITH THE GATE'S OWN CODE
(verify_gate_map.py imports the executing lab.py and calls
reviewed_environment_sensitive_map + suite_new_failure_ids on a shared
no-checkout clone), then runs the guard tests and the workspace test on this
clean tree. This module turns that transcript into `metrics.json` -- and
REFUSES to write when a case did not come out as the bead's acceptance
requires.

  python3 gen_metrics.py                  # print the record
  python3 gen_metrics.py --write          # write metrics.json from output.log
  python3 gen_metrics.py --check [path]   # derive into scratch, diff committed

The record is a function of the COMMITTED output.log alone (no clock, no host
value, no scratch path), so it reproduces byte-for-byte in a fresh clone.
"""
import ast
import json
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
OUT = EXP / "output.log"
METRICS = EXP / "metrics.json"
LIST_PATH = ROOT / "tests" / "environment_sensitive_ids.txt"
WORKSPACE_TEST = ROOT / "tests" / "test_94pp_read_only_integration.py"

WORKSPACE_DOTTED = ("test_94pp_read_only_integration."
                    "test_read_only_mode_is_not_refused_in_the_integration_tree")
WORKSPACE_CANONICAL = ("tests/test_94pp_read_only_integration.py"
                       "::test_read_only_mode_is_not_refused_in_the_integration_tree")
WORKSPACE_HARDCODE = 'INTEGRATION = Path("/home/gabe/Documents/gpu-sim")'
PRE_VXLE = "7c6528cf"
WINDOW = "2026-12-12"

GATE_MAP = re.compile(r"^GATE-MAP (without \(main (\S+)\)|with \(head\)): "
                      r"map_keys (\d+) window (\S+) candidates (\d+)$")
SPELLINGS = re.compile(r"^GATE-MAP both spellings: without candidates=(\[.*?\]) "
                       r"with candidates=(\[\])$")
LINES = {
    "window": re.compile(r"^reviewed-window: (\d{4}-\d{2}-\d{2})$"),
    "guard": re.compile(r"^guard: (\d+) passed$"),
    "workspace_test": re.compile(r"^workspace-test: (\d+) passed$"),
}

# What the transcript MUST say for this record to be honest. The cost arm is
# the gate's own decision: pre-vxle both id spellings are candidates (the list
# did not exist), with the entry neither is (both spellings are mapped).
EXPECT_GUARD = 3
EXPECT_WORKSPACE_TEST = 2


def parse(path):
    got = {"gate_map": {}, "spellings": None}
    problems = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        m = GATE_MAP.match(line)
        if m:
            side = "without" if m.group(1).startswith("without") else "with"
            got["gate_map"][side] = {
                "map_keys": int(m.group(3)),
                "window": m.group(4),
                "candidates": int(m.group(5)),
            }
            if side == "without":
                got["gate_map"][side]["main"] = m.group(2)
            continue
        m = SPELLINGS.match(line)
        if m:
            try:
                got["spellings"] = {"without": ast.literal_eval(m.group(1)),
                                    "with": ast.literal_eval(m.group(2))}
            except (ValueError, SyntaxError):
                problems.append("unparseable spellings line: %r" % line[:120])
            continue
        for name, rx in LINES.items():
            m = rx.match(line)
            if m:
                got[name] = int(m.group(1)) if name in ("guard", "workspace_test") else m.group(1)
                break
        else:
            problems.append("unrecognised transcript line: %r" % line[:120])
    return got, problems


def acceptance(got, problems):
    bad = list(problems)
    gm = got.get("gate_map") or {}
    without, with_entry = gm.get("without"), gm.get("with")
    if not without or not with_entry:
        bad.append("the gate's own map measurement is missing (need both sides)")
    else:
        if without.get("main") != PRE_VXLE:
            bad.append("the pre-vxle side is not pinned to %s (got %r)"
                       % (PRE_VXLE, without.get("main")))
        if without["map_keys"] != 0 or without["candidates"] != 2 \
                or without["window"] != "none":
            bad.append("pre-vxle side is %r; acceptance requires an empty map and "
                       "both id spellings as candidates" % (without,))
        if (with_entry["map_keys"] != 2 or with_entry["candidates"] != 0
                or with_entry["window"] != WINDOW):
            bad.append("with-entry side is %r; acceptance requires both spellings "
                       "mapped (window %s) and zero candidates" % (with_entry, WINDOW))
    if got.get("window") != WINDOW:
        bad.append("reviewed-window is %r, acceptance requires %r"
                   % (got.get("window"), WINDOW))
    if got.get("guard") != EXPECT_GUARD:
        bad.append("guard is %r, acceptance requires %d passed"
                   % (got.get("guard"), EXPECT_GUARD))
    if got.get("workspace_test") != EXPECT_WORKSPACE_TEST:
        bad.append("workspace-test is %r, acceptance requires %d passed"
                   % (got.get("workspace_test"), EXPECT_WORKSPACE_TEST))
    sp = got.get("spellings") or {}
    if sorted(sp.get("without") or []) != sorted([WORKSPACE_DOTTED, WORKSPACE_CANONICAL]) \
            or (sp.get("with") or []) != []:
        bad.append("the both-spellings line is %r; acceptance requires both ids "
                   "candidate without the entry and none with it" % (sp,))
    if not LIST_PATH.is_file():
        bad.append("tests/environment_sensitive_ids.txt is missing")
    else:
        text = LIST_PATH.read_text()
        if WORKSPACE_DOTTED not in text:
            bad.append("the list no longer declares %s" % WORKSPACE_DOTTED)
        if "(%s)" % WINDOW not in text:
            bad.append("the entry carries no (%s) window" % WINDOW)
    if WORKSPACE_HARDCODE not in WORKSPACE_TEST.read_text():
        bad.append("%s no longer hardcodes the workspace path, so the entry is stale"
                   % WORKSPACE_TEST.name)
    return bad


def record(got):
    gm = got["gate_map"]
    return {
        "bead": "gpu-sim-vxle",
        "what": ("a test that reads the DEVELOPER'S checkout is declared environment-"
                 "sensitive, so the gate stops treating one tracked edit in that checkout "
                 "as a verdict about the branch (no candidate, no forced paired base side)"),
        "gate": ("none -- CPU-only list verification; no gate run is claimed by this record "
                 "(the pre-submit gate is requested for this branch separately and its "
                 "outcome is cited in the bead comment)"),
        "shape": {
            "option": ("1 -- the bead's REQUIRED lists it first: declare the test "
                       "environment-sensitive in the reviewed list; the test is NOT "
                       "rewritten and no workspace file is committed"),
            "not_claimed": ("the bead's AC 1-3 describe option 2 (a disposable-copy "
                            "fixture that makes the test independent of the developer's "
                            "checkout). This branch does not take option 2 and the "
                            "artifacts do not evidence AC 1-3; the PI was asked to rule "
                            "on the AC/REQUIRED conflict (reviewer, 2026-12-12 21:30)"),
            "artifacts_evidence": [
                "the reviewed entry: id, kind location-dependent, dated window 2026-12-12, reason naming the hardcoded path and check_append_only.py:1328",
                "the guard's both-way bite: removing the entry fails 2 guard tests; removing the hardcoded INTEGRATION line fails the staleness test",
                "the cost arm: the GATE's own candidate count 2 -> 0 (this field)",
                "the workspace test still green on a clean checkout (the entry hides no branch failure)",
            ],
        },
        "cost_arm": {
            "measured_with": ("lab.py reviewed_environment_sensitive_map + "
                              "suite_new_failure_ids, in a git clone --shared --no-checkout "
                              "whose refs/heads/main is %s (pre-vxle) vs this branch's HEAD"
                              % PRE_VXLE),
            "without_entry": {"map_keys": gm["without"]["map_keys"],
                              "candidates": gm["without"]["candidates"],
                              "candidate_ids": got["spellings"]["without"]},
            "with_entry": {"map_keys": gm["with"]["map_keys"],
                           "window": gm["with"]["window"],
                           "candidates": gm["with"]["candidates"]},
            "meaning": ("pre-vxle the workspace test was an ordinary NEW-failure "
                        "id (both spellings), which is what forces the paired "
                        "base-side suite; with the entry there is no candidate"),
        },
        "mechanism": {
            "file": "tests/environment_sensitive_ids.txt",
            "read_by": ("the gate reads MAIN's copy (lab.py reviewed_environment_sensitive_map: "
                        "'git show main:tests/environment_sensitive_ids.txt'), never the "
                        "branch's own"),
            "entry": {
                "id": WORKSPACE_DOTTED,
                "kind": "location-dependent",
                "window": WINDOW,
            },
            "parse": ("one id per line; first token is the id (dotted OR canonical); a "
                      "(YYYY-MM-DD) window is the last date on the line"),
        },
        "measured_cost_of_the_defect": (
            "2026-12-05T09:33Z, implementer + PI: main carried ' M lab.config.json' (a key no "
            "code reads); the test failed on branch AND base; base side 1413s against "
            "presubmit.timeout 3000 -> GATE-DEFERRED with nothing latched; branch suite "
            "1491.75s"),
        "clean_tree": {"guard": got["guard"], "workspace_test": got["workspace_test"],
                       "why": ("on a clean checkout the workspace test still passes; the entry "
                               "does not hide a real branch failure, it stops the HOST's tree "
                               "from deciding the verdict")},
        "transcript": "experiments/gpu-sim-vxle/output.log",
        "binding": {
            "test": "tests/test_vxle_env_sensitive_ids.py",
            "mutation": "scripts/fs2y_mutations.d/vxle_undeclared_workspace_test.py",
            "ledger_row": "tests/fs2y_ledger.d/vxle_workspace_test_declared.json",
            "note": ("the mutation removes the entry (the pre-vxle state): the guard tests "
                     "FAIL by assertion; the staleness test independently refuses an entry "
                     "whose hardcoded path is gone"),
        },
    }


def main(argv):
    write = "--write" in argv
    check = "--check" in argv
    if not OUT.exists():
        print("gen_metrics: missing %s" % OUT, file=sys.stderr)
        return 2
    got, problems = parse(OUT)
    bad = acceptance(got, problems)
    if bad:
        print("gen_metrics: REFUSING -- the transcript does not meet the acceptance:",
              file=sys.stderr)
        for b in bad:
            print("  - %s" % b, file=sys.stderr)
        return 1
    text = json.dumps(record(got), indent=1, sort_keys=True) + "\n"
    if write:
        METRICS.write_text(text)
        print("wrote %s" % METRICS.relative_to(ROOT), file=sys.stderr)
        return 0
    if check:
        rest = argv[argv.index("--check") + 1:]
        if rest and not rest[0].startswith("--"):
            target = Path(rest[0])
            if not target.is_absolute():
                target = (Path.cwd() / target).resolve()
            target.write_text(text)
            print("wrote %s (derived)" % target, file=sys.stderr)
            return 0
        if METRICS.exists() and METRICS.read_text() != text:
            print("gen_metrics: %s is not what the committed transcript derives"
                  % METRICS.relative_to(ROOT), file=sys.stderr)
            return 1
        print("metrics match the transcript", file=sys.stderr)
        return 0
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
