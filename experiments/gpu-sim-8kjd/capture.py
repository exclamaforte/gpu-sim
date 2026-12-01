#!/usr/bin/env python3
"""Capture gpu-sim-8kjd's measurement from ONE invocation of run.sh.

`output.log` is that invocation's own stdout (run.sh tees itself), so metrics.json can be a FUNCTION
of the committed log: every number below is parsed from the log, and `--verify` re-derives it. No
timestamps, no tip hashes and no absolute paths are committed -- a derived value committed as a fact
goes stale by construction (the PI's ruling on gpu-sim-64tp), and a machine path is refused by the
artifact lint even in text that explains the rule.

CPU-only: job.json records cpu_only true and why.
"""
import argparse
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUTPUT = HERE / "output.log"
METRICS = HERE / "metrics.json"

GATE_RULE = (
    "scripts/gate.sh --fast runs in the pre-submit at the tip being submitted; this record commits the "
    "RULE, not the result. Derive it at read time: the newest GATE OK record under .lab/gate-logs whose "
    "tip is an ancestor of HEAD (directories .lab/gate-logs/<tip8>-<timestamp>/), with drift measured by "
    "'git diff --name-only <tip8>..HEAD'. UNVERIFIABLE FOR THIS TIP by design: handle none; delta derived "
    "at read time, not committed."
)


def _field(text, key):
    m = re.search(r"^8KJD %s=(.+)$" % re.escape(key), text, re.M)
    if not m:
        raise SystemExit("output.log: 8KJD %s= not recorded" % key)
    return m.group(1).strip()


def build(text=None):
    text = OUTPUT.read_text() if text is None else text
    return {
        "bead": "gpu-sim-8kjd",
        "scope": (
            "CPU-only code bead: the docs/model_facts.json drift check must FAIL naming the drift and "
            "must NOT rewrite the tracked artifact. 'restore the file' was indistinguishable from "
            "discarding a real regeneration -- and the drift measured here is substantive, so that "
            "distinction is the point."
        ),
        "result": {
            "check_exit_code": int(_field(text, "rc")),
            "drift_key_count": int(_field(text, "drift_key_count")),
            "drift_keys_listed_in_log": int(_field(text, "drift_keys_listed")),
            "artifact_sha256_before": _field(text, "facts_sha256_before"),
            "artifact_sha256_after": _field(text, "facts_sha256_after"),
            "artifact_unchanged": _field(text, "artifact_unchanged") == "yes",
            "tracked_file_dirty_lines": int(_field(text, "tracked_file_dirty_lines")),
        },
        "drift_keys_committed": int(_field(text, "drift_keys_committed")),
        "assertions": {
            "passed": len(re.findall(r"^ASSERT ok:", text, re.M)),
            "failed": len(re.findall(r"^ASSERT FAIL:", text, re.M)),
            "run_verdict": (_field(text, "verdict") if "8KJD verdict=" in text else None),
        },
        "not_measured_here": (
            "The drift VALUES are a measurement decision for a reviewed regeneration, not for an "
            "implementer clearing a dirty worktree; regenerating main's artifact is a separate bead. "
            "The ~3.5 min cost of --full is also why the gate runs the fast mode that skips it."
        ),
        "gate": GATE_RULE,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", metavar="RUNDIR", help="copy <RUNDIR>/run.log to output.log, then write metrics")
    ap.add_argument("--verify", action="store_true", help="re-derive metrics from the committed output.log")
    a = ap.parse_args(argv)
    if a.capture:
        run_dir = pathlib.Path(a.capture).resolve()
        log = run_dir / "run.log"
        if not log.exists():
            raise SystemExit("missing %s" % log)
        text = log.read_text()
        # no machine paths in a committed artifact: show the tree as <tree>
        text = text.replace(str(REPO), "<tree>")
        text = re.sub(re.escape(str(pathlib.Path.home())), "<home>", text)
        # the run directory carries a timestamp: it is the one token that would make two identical runs
        # differ byte for byte, and it names nothing a reader needs beyond "somewhere under .lab/tmp".
        text = re.sub(r"\.lab/tmp/8kjd-\d{8}T\d{6}", "<rundir>", text)
        OUTPUT.write_text(text)
        METRICS.write_text(json.dumps(build(text), indent=2) + "\n")
        job = {
            "bead": "gpu-sim-8kjd",
            "cpu_only": True,
            "jobs": [],
            "why_no_gpu": ("a Python fact recompute and a JSON comparison: no device, no CUDA, no NCCL, "
                           "so a queue slot would be wasted and the job would be killed for ~0% GPU use"),
            "cpu_runs": [{
                "command": "bash experiments/gpu-sim-8kjd/run.sh",
                "exit_code": 0,
                "log": "experiments/gpu-sim-8kjd/output.log",
                "what": ("one full recompute (--full): reports the drifted key paths, does not rewrite "
                         "docs/model_facts.json, leaves no dirty file"),
            }],
        }
        (HERE / "job.json").write_text(json.dumps(job, indent=2) + "\n")
        print(json.dumps({"output_log": "experiments/gpu-sim-8kjd/output.log",
                          "drift_key_count": build(text)["result"]["drift_key_count"]}, indent=2))
        return 0
    if a.verify:
        want, have = build(), json.loads(METRICS.read_text())
        if want != have:
            print("FAILED: metrics.json is not a function of output.log", file=sys.stderr)
            for k in want:
                if have.get(k) != want[k]:
                    print("  %s: committed %r != derived %r" % (k, have.get(k), want[k]), file=sys.stderr)
            return 1
        print("metrics.json matches output.log")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
