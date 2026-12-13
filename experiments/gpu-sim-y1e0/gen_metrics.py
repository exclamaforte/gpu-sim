#!/usr/bin/env python3
"""gpu-sim-y1e0: derive metrics.json from the COMMITTED transcript.

Every number below is parsed out of experiments/gpu-sim-y1e0/output.log, so the
record is a function of committed bytes and of nothing else. --write emits the
record; --check re-derives it and REFUSES when the committed file differs (the
staleness stage runs the --measure mode of run.sh).

The counters are asserted against the SUMMARY line too: a transcript whose
per-run lines and summary disagree is an error, never a smaller number.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "output.log"
OUT = HERE / "metrics.json"


def fail(msg):
    print("GEN-METRICS FAIL: %s" % msg, file=sys.stderr)
    raise SystemExit(1)


def parse(text):
    runs, mutant, shape, summary = [], None, 0, ""
    for line in text.splitlines():
        if line.startswith("SHAPE:"):
            if line.endswith(" present") or line.endswith(" yes"):
                shape += 1
        elif line.startswith("RUN "):
            head, _, rest = line.partition(": ")
            if not rest.startswith("exit="):
                fail("unparseable run line: %r" % line)
            exit_part, _, facts_part = rest.partition(" facts=")
            try:
                exit_code = int(exit_part.split("=", 1)[1])
            except (IndexError, ValueError):
                fail("unparseable exit code in: %r" % line)
            facts = None
            if facts_part != "NONE":
                try:
                    facts = json.loads(facts_part)
                except ValueError:
                    fail("unparseable facts in: %r" % line)
            runs.append((exit_code, facts))
        elif line.startswith("MUTANT:"):
            _head, _, _rest = line.partition(": exit=")
            _exit_s, _, _repro = _rest.partition(" reproduced=")
            mutant = (int(_exit_s), _repro.strip())
        elif line.startswith("SUMMARY:"):
            summary = line
    if not runs:
        fail("no RUN lines in output.log")
    if mutant is None:
        fail("no MUTANT line in output.log")
    ok_runs = [r for r in runs
               if r[0] == 0 and r[1] is not None and all(r[1].values())]
    facts_asserted = len(runs[0][1]) if ok_runs else 0
    metrics = {
        "bead": "gpu-sim-y1e0",
        "gate": "none -- the pre-submit gate for this record is requested for "
                "this branch by lab review-request; its outcome is cited in "
                "this bead's comment",
        "source": "experiments/gpu-sim-y1e0/output.log",
        "reproduction_runs": len(runs),
        "reproduced_runs": len(ok_runs),
        "reproduction_rate_pct": round(100.0 * len(ok_runs) / len(runs), 1),
        "facts_asserted_per_run": facts_asserted,
        "root_identity_changes": sum(
            1 for r in ok_runs if r[1].get("root_saw_identity_change")),
        "live_gate_sentinels_gone": sum(
            1 for r in ok_runs if r[1].get("live_gate_sentinel_is_gone")),
        "shared_roots_gone": sum(1 for r in ok_runs if r[1].get("root_is_gone")),
        "bystanders_were_real_dirs": sum(
            1 for r in ok_runs if r[1].get("root_and_live_were_real_dirs_before")),
        "mutant_runs": 1,
        "mutant_kills": 1 if (mutant[0] != 0 and mutant[1] == "False") else 0,
        "shape_checks_passed": shape,
    }
    expected = ("SUMMARY: reproduced=%d/%d mutant_killed=%d/1"
                % (metrics["reproduced_runs"], metrics["reproduction_runs"],
                   metrics["mutant_kills"]))
    if summary.strip() != expected:
        fail("SUMMARY %r does not agree with the parsed counters (%r)"
             % (summary, expected))
    if metrics["reproduced_runs"] != metrics["reproduction_runs"]:
        fail("not every run reproduced: %d/%d"
             % (metrics["reproduced_runs"], metrics["reproduction_runs"]))
    if metrics["mutant_kills"] != 1:
        fail("the mutant was not killed")
    if metrics["reproduction_runs"] == 0 or metrics["facts_asserted_per_run"] == 0:
        fail("a measured zero is a failure, not a comparison")
    return metrics


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write metrics.json")
    ap.add_argument("--out", help="write there instead of the committed record")
    ap.add_argument("--check", nargs="?", const=str(OUT),
                    help="re-derive and compare with this file (default: committed)")
    args = ap.parse_args(argv[1:])
    if not LOG.is_file():
        fail("%s is missing; run `bash run.sh` first" % LOG)
    metrics = parse(LOG.read_text())
    body = json.dumps(metrics, indent=2) + "\n"
    if args.write:
        dest = Path(args.out) if args.out else OUT
        dest.write_text(body)
        print("WROTE %s" % dest)
        return 0
    target = Path(args.check) if args.check else OUT
    if not target.is_file():
        fail("%s is missing" % target)
    if target.read_text() != body:
        fail("%s is not what the committed transcript derives" % target)
    print("OK: %s is what the committed transcript derives" % target)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
