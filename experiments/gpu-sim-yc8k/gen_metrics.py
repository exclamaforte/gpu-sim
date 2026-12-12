#!/usr/bin/env python3
"""gpu-sim-yc8k: the record derived from the post-fix checker verification.

`verify_postfix.sh` drives experiments/gpu-sim-ae2v/check.py with run sets built
from the landed record itself and prints one stable summary line per case. This
module turns that transcript into `metrics.json` -- and REFUSES to write when a
case did not come out as the bead's acceptance requires, so the record cannot
certify a failed verification.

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
CHECK = ROOT / "experiments" / "gpu-sim-ae2v" / "check.py"
RECORD = ROOT / "experiments" / "gpu-sim-ae2v" / "metrics.json"

RECORD_SHA256 = "562b449e3072ced5374848cc756353040feabc77a150a07c8bc35a51ff0121e7"
MEASURED_AT = "3169b308"
SUPERSEDED_BY = ["gpu-sim-hkkh", "gpu-sim-xyy1"]

# The transcript this record is ABOUT: one stable line per case, in order.
LINE_RE = {
    "record_sha": re.compile(r"^record sha256: ([0-9a-f]{64})$"),
    "case": re.compile(
        r"^(recorded|postfix): rc=(\d+) post_fix=(True|False) ok=(True|False) "
        r"problems=(\d+) verdict=(\S+) superseded=(\S+)$"),
    "record_target": re.compile(r"^record_target: rc=(\d+) not_rewriting=(\w+)$"),
    "unchanged": re.compile(r"^record sha256 after: ([0-9a-f]{64}) unchanged=(\w+)$"),
}

# What each case MUST say for this record to be honest. A checker that reports
# the recorded numbers as post-fix would pass a weaker test; one that reports a
# post-fix tree as ok/clean would pass the retired assertion back. Neither may
# write a record.
EXPECT = {
    "recorded": {"post_fix": False, "ok": True, "problems": 0,
                 "verdict": "json-doc"},
    "postfix": {"post_fix": True, "ok": False, "problems": 0,
                "verdict": "POST-FIX"},
    "record_target": {"rc": 0, "not_rewriting": "yes"},
}


def parse(path):
    sha = None
    cases = {}
    target = None
    unchanged = None
    order = []
    problems = []
    for raw in path.read_text().splitlines():
        line = raw.rstrip("\n")
        m = LINE_RE["record_sha"].match(line)
        if m:
            sha = m.group(1)
            continue
        m = LINE_RE["case"].match(line)
        if m:
            name, rc, pf, ok, probs, verdict, sup = m.groups()
            cases[name] = {"rc": int(rc), "post_fix": pf == "True",
                           "ok": ok == "True", "problems": int(probs),
                           "verdict": verdict,
                           "superseded_by": sup.split(",") if sup != "-" else []}
            order.append(name)
            continue
        m = LINE_RE["record_target"].match(line)
        if m:
            target = {"rc": int(m.group(1)), "not_rewriting": m.group(2)}
            continue
        m = LINE_RE["unchanged"].match(line)
        if m and unchanged is None:
            unchanged = {"sha256": m.group(1), "unchanged": m.group(2)}
            continue
        problems.append("unrecognised transcript line: %r" % line[:120])
    if sha is None:
        problems.append("no record sha256 line")
    if order != ["recorded", "postfix"]:
        problems.append("case order is %r, expected ['recorded', 'postfix']" % order)
    if target is None:
        problems.append("no record_target line")
    if unchanged is None:
        problems.append("no 'record sha256 after' line")
    return {"record_sha256_before": sha, "cases": cases, "record_target": target,
            "record_after": unchanged, "problems": problems}


def acceptance(doc):
    """Everything the bead's acceptance requires; empty list means PASS."""
    bad = list(doc["problems"])
    before = doc["record_sha256_before"]
    after = doc["record_after"] or {}
    if before != RECORD_SHA256:
        bad.append("transcript measured the record at %s, pinned %s"
                   % (before, RECORD_SHA256))
    if after.get("unchanged") != "yes":
        bad.append("the transcript did not confirm the record is unchanged")
    if after.get("sha256") != RECORD_SHA256:
        bad.append("the record's sha256 after the run is %s, pinned %s"
                   % (after.get("sha256"), RECORD_SHA256))
    for name, want in EXPECT.items():
        got = doc["cases"].get(name) if name in doc["cases"] else doc["record_target"]
        got = got or {}
        for key, val in want.items():
            if got.get(key) != val:
                bad.append("%s: %s is %r, acceptance requires %r"
                           % (name, key, got.get(key), val))
    for name in ("recorded", "postfix"):
        got = doc["cases"].get(name) or {}
        if got.get("superseded_by") != SUPERSEDED_BY:
            bad.append("%s: superseded_by is %r, expected %r"
                       % (name, got.get("superseded_by"), SUPERSEDED_BY))
    # The record's own provenance must still be what this checker is for.
    if RECORD.exists():
        import hashlib
        got = hashlib.sha256(RECORD.read_bytes()).hexdigest()
        if got != RECORD_SHA256:
            bad.append("the landed record is %s, pinned %s" % (got, RECORD_SHA256))
    text = CHECK.read_text(errors="replace")
    if not re.search(r"""MEASURED_AT = ["']%s["']""" % re.escape(MEASURED_AT), text):
        bad.append("check.py no longer names MEASURED_AT %r" % MEASURED_AT)
    if "POST-FIX: the current tree no longer produces this record" not in text:
        bad.append("check.py no longer prints the POST-FIX report")
    if "not rewriting the landed record" not in text:
        bad.append("check.py no longer refuses to rewrite the record when --out names it")
    return bad


def record(doc):
    before = doc["record_sha256_before"]
    cases = []
    for name in ("recorded", "postfix"):
        c = doc["cases"][name]
        cases.append({
            "name": name,
            "post_fix": c["post_fix"],
            "ok": c["ok"],
            "problems": c["problems"],
            "verdict": c["verdict"],
            "exit_code": c["rc"],
            "superseded_by": c["superseded_by"],
        })
    t = doc["record_target"] or {}
    return {
        "bead": "gpu-sim-yc8k",
        "what": ("ae2v's checker reports a post-fix tree instead of failing it: it verifies "
                 "the RECORD is unchanged and internally consistent and prints POST-FIX "
                 "when today's code no longer produces the historical numbers"),
        "gate": ("none -- CPU-only checker verification; no gate run is claimed by this "
                 "record (the pre-submit gate is requested for this branch separately and "
                 "its outcome is cited in the bead comment)"),
        "record_pinned": {
            "path": "experiments/gpu-sim-ae2v/metrics.json",
            "sha256": RECORD_SHA256,
            "measured_at": MEASURED_AT,
            "superseded_by": SUPERSEDED_BY,
        },
        "inputs": ("run sets DERIVED FROM THE LANDED RECORD itself: its `runs` (recorded) "
                   "and the same cells with enforced_s moved 2% (postfix, what a post-fix "
                   "tree produces), plus its `d1` spec; no scratch inputs from another "
                   "bead's run are needed"),
        "transcript": "experiments/gpu-sim-yc8k/output.log",
        "cases": cases,
        "record_target": {"exit_code": t.get("rc"),
                          "not_rewriting": t.get("not_rewriting") == "yes"},
        "record_unchanged": (doc["record_after"] or {}).get("unchanged") == "yes",
        "binding": {
            "test": "tests/test_yc8k_postfix.py",
            "mutation": "scripts/fs2y_mutations.d/yc8k_postfix_red_exit.py",
            "ledger_row": "tests/fs2y_ledger.d/yc8k_postfix_reported.json",
            "note": ("the mutation restores the retired red exit (a post-fix tree exits "
                     "nonzero; --out naming the record returns nonzero) and the two "
                     "post-fix tests then FAIL by assertion while the control passes"),
        },
    }


def main(argv):
    write = "--write" in argv
    check = "--check" in argv
    if not OUT.exists():
        print("gen_metrics: missing %s" % OUT, file=sys.stderr)
        return 2
    doc = parse(OUT)
    bad = acceptance(doc)
    if bad:
        print("gen_metrics: REFUSING -- the transcript does not meet the acceptance:",
              file=sys.stderr)
        for b in bad:
            print("  - %s" % b, file=sys.stderr)
        return 1
    out = record(doc)
    text = json.dumps(out, indent=1, sort_keys=True) + "\n"
    if write:
        METRICS.write_text(text)
        print("wrote %s" % METRICS.relative_to(ROOT), file=sys.stderr)
        return 0
    if check:
        rest = argv[argv.index("--check") + 1:]
        if rest and not rest[0].startswith("--"):
            # Derive into a SCRATCH path: the caller compares it with the
            # committed record (so38's --check contract).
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
