#!/usr/bin/env python3
"""gpu-sim-vxle: the record derived from the env-sensitive list verification.

`verify_env_sensitive.sh` A/B-tests the LIST ITSELF (the gate's own parse: first
token, dotted or canonical id, a (YYYY-MM-DD) window), then runs the guard tests
and the workspace test on this clean tree. This module turns that transcript
into `metrics.json` -- and REFUSES to write when a case did not come out as the
bead's acceptance requires.

  python3 gen_metrics.py                  # print the record
  python3 gen_metrics.py --write          # write metrics.json from output.log
  python3 gen_metrics.py --check [path]   # derive into scratch, diff committed

The record is a function of the COMMITTED output.log alone (no clock, no host
value, no scratch path), so it reproduces byte-for-byte in a fresh clone.
"""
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

WORKSPACE_ID = ("test_94pp_read_only_integration."
                "test_read_only_mode_is_not_refused_in_the_integration_tree")
WORKSPACE_HARDCODE = 'INTEGRATION = Path("/home/gabe/Documents/gpu-sim")'
WINDOW = "2026-12-12"

LINES = {
    "without": re.compile(r"^without \(pre-vxle\): (\d+) entries name the workspace test$"),
    "with": re.compile(r"^with \(committed\):\s+(\d+) entries name the workspace test$"),
    "window": re.compile(r"^reviewed-window: (\d{4}-\d{2}-\d{2})$"),
    "guard": re.compile(r"^guard: (\d+) passed$"),
    "workspace_test": re.compile(r"^workspace-test: (\d+) passed$"),
}

# What the transcript MUST say for this record to be honest: the A/B really
# moves (0 -> 1), the window is the entry's date, and both suites are green on
# this tree. A verification that cannot show the "without" side is not the
# measurement the entry's reason cites.
EXPECT = {"without": 0, "with": 1, "window": WINDOW,
          "guard": 3, "workspace_test": 2}


def parse(path):
    got, problems = {}, []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        for name, rx in LINES.items():
            m = rx.match(line)
            if m:
                got[name] = int(m.group(1)) if name in ("without", "with", "guard",
                                                         "workspace_test") else m.group(1)
                break
        else:
            problems.append("unrecognised transcript line: %r" % line[:120])
    return got, problems


def acceptance(got, problems):
    bad = list(problems)
    for name, want in EXPECT.items():
        if got.get(name) != want:
            bad.append("%s is %r, acceptance requires %r" % (name, got.get(name), want))
    if not LIST_PATH.is_file():
        bad.append("tests/environment_sensitive_ids.txt is missing")
    else:
        text = LIST_PATH.read_text()
        if WORKSPACE_ID not in text:
            bad.append("the list no longer declares %s" % WORKSPACE_ID)
        if "(2026-12-12)" not in text:
            bad.append("the entry carries no (2026-12-12) window")
    if WORKSPACE_HARDCODE not in WORKSPACE_TEST.read_text():
        bad.append("%s no longer hardcodes the workspace path, so the entry is stale"
                   % WORKSPACE_TEST.name)
    return bad


def record(got):
    return {
        "bead": "gpu-sim-vxle",
        "what": ("a test that reads the DEVELOPER'S checkout is declared environment-"
                 "sensitive, so the gate stops treating one tracked edit in that checkout "
                 "as a verdict about the branch (no candidate, no forced paired base side)"),
        "gate": ("none -- CPU-only list verification; no gate run is claimed by this record "
                 "(the pre-submit gate is requested for this branch separately and its "
                 "outcome is cited in the bead comment)"),
        "mechanism": {
            "file": "tests/environment_sensitive_ids.txt",
            "read_by": ("the gate reads MAIN's copy (lab.py reviewed_environment_sensitive_map: "
                        "'git show main:tests/environment_sensitive_ids.txt'), never the "
                        "branch's own"),
            "entry": {
                "id": WORKSPACE_ID,
                "kind": "location-dependent",
                "window": WINDOW,
            },
            "parse": ("one id per line; first token is the id (dotted OR canonical); a "
                      "(YYYY-MM-DD) window is the last date on the line"),
        },
        "ab": {
            "without_entry": got["without"],
            "with_entry": got["with"],
            "meaning": ("0/1: before this bead the workspace test was an ordinary id, so it "
                        "was a CANDIDATE and the gate measured the paired base side too"),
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
