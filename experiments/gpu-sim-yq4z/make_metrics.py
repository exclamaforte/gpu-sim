#!/usr/bin/env python3
"""gpu-sim-yq4z metrics: derived from output.log only (one writer; --verify writes nothing)."""
import argparse
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
LOG, METRICS = HERE / "output.log", HERE / "metrics.json"

GATE_RULE = (
    "scripts/gate.sh --fast runs in the pre-submit at the tip being submitted; this record commits the "
    "RULE, not the result. Derive it at read time: the newest GATE OK record under .lab/gate-logs whose "
    "tip is an ancestor of HEAD (records are directories .lab/gate-logs/<tip8>-<timestamp>/), with drift "
    "measured by 'git diff --name-only <tip8>..HEAD'. UNVERIFIABLE FOR THIS TIP by design: handle none; "
    "delta derived at read time, not committed."
)


def build():
    text = LOG.read_text()
    g = lambda k: int((re.search(r"^%s=(\d+)$" % k, text, re.M) or [None, 0])[1])
    return {
        "bead": "gpu-sim-yq4z",
        "subject": "the mutation registry must never load EMPTY under the pre-submit's bare exec",
        "cpu_only": True,
        "shards_on_disk": g("shards_on_disk"),
        "bare_exec_repo_root_loaded": g("caseA"),
        "bare_exec_subdir_loaded": g("caseB"),
        "refuses_without_a_tree": bool(g("caseC")) and bool(g("caseC_searched")),
        "refuses_on_a_zero_shard_directory": bool(g("caseD")),
        "tests_passed": g("caseE"),
        "registry_via_normal_import": g("registry"),
        "acceptance": {
            "bare_exec_loads_the_real_registry": g("caseA") == g("shards_on_disk") > 0,
            "no_silent_empty_registry": bool(g("caseC")) and bool(g("caseD")),
        },
        "gate": GATE_RULE,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    want = build()
    if a.verify:
        have = json.loads(METRICS.read_text())
        if have != want:
            print("FAILED: metrics.json is not a function of output.log", file=sys.stderr)
            return 1
        print("metrics.json matches output.log")
        return 0
    METRICS.write_text(json.dumps(want, indent=2) + "\n")
    print("wrote metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
