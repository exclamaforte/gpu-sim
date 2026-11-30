#!/usr/bin/env python3
"""gpu-sim-pt0n's metrics: derived from output.log only, one writer, byte-comparable.

PI ruling (carried from gpu-sim-64tp): a DERIVED value is not committed as a fact. The gate citation
here is the RULE plus the record's path shape, and `--cite` derives the answer at read time.
"""
import argparse
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
LOG = HERE / "output.log"
METRICS = HERE / "metrics.json"

GATE_RULE = (
    "scripts/gate.sh --fast runs in the pre-submit at the tip being submitted; this record commits "
    "the RULE, not the result. Derive it at read time: the newest GATE OK record under .lab/gate-logs "
    "whose tip is an ancestor of HEAD (records are directories .lab/gate-logs/<tip8>-<timestamp>/), "
    "with the drift measured by 'git diff --name-only <tip8>..HEAD'. Declared UNVERIFIABLE FOR THIS "
    "TIP on purpose: handle none; delta derived at read time, not committed -- a copied derived value "
    "goes stale by construction. 'python3 make_metrics.py --cite' prints it now."
)


def _derive_citation():
    import subprocess as sp
    repo = HERE.parents[1]
    common = sp.run(["git", "-C", str(repo), "rev-parse", "--path-format=absolute",
                     "--git-common-dir"], capture_output=True, text=True).stdout.strip()
    roots = [repo / ".lab" / "gate-logs"]
    if common:
        roots.append(pathlib.Path(common).parent / ".lab" / "gate-logs")
    best = None
    for logs in roots:
        if not logs.is_dir():
            continue
        for d in logs.iterdir():
            if not d.is_dir():
                continue
            sha, _, stamp = d.name.partition("-2026")
            if len(sha) < 7 or not stamp:
                continue
            if sp.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", sha, "HEAD"],
                      capture_output=True).returncode == 0:
                if best is None or d.stat().st_mtime > best[0]:
                    best = (d.stat().st_mtime, sha, d.name)
    if best is None:
        return ("UNVERIFIABLE FOR THIS TIP: handle none, delta: no GATE OK record under "
                ".lab/gate-logs is an ancestor of this tip")
    _, sha, name = best
    files = sp.run(["git", "-C", str(repo), "diff", "--name-only", "%s..HEAD" % sha],
                   capture_output=True, text=True).stdout.split()
    return ("scripts/gate.sh --fast GATE OK (tip %s, record %s); UNVERIFIABLE FOR THIS TIP: handle "
            "none, delta %d file(s) after the gated tip: %s"
            % (sha[:8], name, len(files), ", ".join(files)))


def build():
    text = LOG.read_text()
    cases = {k: v for k, v in re.findall(r"^(case[1-4])=(\S+)$", text, re.M)}
    if set(cases) != {"case1", "case2", "case3", "case4"}:
        raise SystemExit("output.log: the four cases are not all recorded: %r" % cases)
    m = re.search(r"^case4=(\d+)passed$", text, re.M)
    return {
        "bead": "gpu-sim-pt0n",
        "subject": "a spawn guard must judge the command position, not a token that looks like a binary",
        "cpu_only": True,
        "cases": cases,
        "guard_tests_passed": int(m.group(1)) if m else None,
        "shm_segments_on_box_at_measure": int(re.search(r"^shm_segments=(\d+)$", text, re.M).group(1))
        if re.search(r"^shm_segments=(\d+)$", text, re.M) else None,
        "false_positive_cases": ["[ -x BIN ] (a POSIX test)", "echo \"...missing...\" (a message)",
                                 "gcc -o BIN (a compiler flag naming its own output)"],
        "routing_rule_kept": "a wrapper's command is still the command: timeout/bash/env/xargs/sudo pass through",
        "gate": GATE_RULE,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--cite", action="store_true")
    a = ap.parse_args()
    if a.cite:
        print(_derive_citation())
        return 0
    want = build()
    if a.verify:
        have = json.loads(METRICS.read_text())
        if have != want:
            print("FAILED: metrics.json is not a function of output.log", file=sys.stderr)
            for k in want:
                if have.get(k) != want[k]:
                    print("  %s: committed %r != derived %r" % (k, have.get(k), want[k]),
                          file=sys.stderr)
            return 1
        print("metrics.json matches output.log")
        return 0
    if a.write:
        METRICS.write_text(json.dumps(want, indent=2) + "\n")
        print("wrote", METRICS.relative_to(HERE.parents[1]))
        return 0
    print("nothing to do: pass --verify, --write or --cite", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
