#!/usr/bin/env python3
"""gpu-sim-injp: the record derived from the copy-safety audit's transcript.

`run.sh` writes ONE transcript: the guard arms' summary line and the audit's
per-artifact rows. This module turns that transcript into `metrics.json`, and
REFUSES to write when the transcript does not say what the acceptance requires
(audited every artifact that declares a measure.json, zero FAIL rows, the guard
arms green). So the record cannot certify an audit that did not happen.

  python3 gen_metrics.py                  print the record
  python3 gen_metrics.py --write          write metrics.json from output.log
  python3 gen_metrics.py --check [FILE]   derive (from FILE or output.log) and
                                          diff the committed bytes

The record is a function of the COMMITTED transcript alone -- no clock, no host
value, no timing -- so it reproduces byte for byte.
"""
import json
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
OUT = EXP / "output.log"
METRICS = EXP / "metrics.json"

ROW = re.compile(r"^(PASS|FAIL|SKIP|STALE|COPY-UNSAFE|EXCLUDED)\s+(\S+)\s+(.*)$")
AUDITED = re.compile(
    r"^AUDITED (\d+) artifact\(s\) with a measure\.json: (\d+) PASS, (\d+) FAIL, "
    r"(\d+) SKIP, (\d+) STALE, (\d+) COPY-UNSAFE, (\d+) EXCLUDED$")
GUARD = re.compile(r"^injp guard: (\d+) passed")


class Refuse(Exception):
    pass


def derive(text):
    rows, counts, audited, guard = [], None, None, None
    for line in text.splitlines():
        if m := GUARD.match(line):
            guard = int(m.group(1))
        if m := AUDITED.match(line):
            audited = tuple(int(x) for x in m.groups())
        if m := ROW.match(line):
            rows.append({"id": m.group(2), "verdict": m.group(1)})
    if audited is None:
        raise Refuse("the transcript has no AUDITED line: no audit happened")
    n, npass, nfail, nskip, nstale, nunsafe, nexcl = audited
    if guard is None:
        raise Refuse("the transcript has no 'injp guard: N passed' line: the guard arms "
                     "did not run, so nothing proves the corpus shape")
    if guard < 4:
        raise Refuse("the guard reported %d passed (the four arms must all pass)" % guard)
    if nfail or nunsafe:
        raise Refuse("%d artifact(s) FAIL the copy audit (%d COPY-UNSAFE, %d FAIL): a "
                     "measuring mode does not produce its declared output in a copy"
                     % (nunsafe + nfail, nunsafe, nfail))
    if len(rows) != n:
        # a row per artifact is the whole point; a count that disagrees means rows were
        # dropped (truncated output) and the table is not the table.
        raise Refuse("the AUDITED line says %d artifact(s) but the transcript carries %d "
                     "row(s): the table is incomplete" % (n, len(rows)))
    if npass + nskip + nstale + nexcl != n:
        raise Refuse("PASS(%d) + SKIP(%d) != audited(%d)" % (npass, nskip, n))
    return {
        "artifact": "gpu-sim-injp",
        "claim": ("every artifact that declares a measure.json survives the staleness "
                  "stage's COPY procedure: the declared command produces its declared "
                  "output inside the copy and writes none of the real record"),
        "audit": {
            "artifacts_with_measure_json": n,
            "pass": npass,
            "fail": nfail,
            "skip": nskip,
            "stale": nstale,
            "copy_unsafe": nunsafe,
            "excluded": nexcl,
            "excluded_ids": [r["id"] for r in rows if r["verdict"] == "EXCLUDED"],
            "stale_ids": [r["id"] for r in rows if r["verdict"] == "STALE"],
            "rows": rows,
        },
        "stale_records": {
            "count": nstale,
            "ids": [r["id"] for r in rows if r["verdict"] == "STALE"],
            "why_they_are_NOT_this_bead": (
                "a STALE row reached the record: the copy produced a metrics.json and it "
                "DISAGREES with the committed one, so the path question is answered and the "
                "disagreement belongs to that artifact's own measurement (the yq4z class: a "
                "record measured on an older tree). They are named here, never exempted: "
                "the guard refunds nothing for them, and the audit's open count is zero "
                "COPY-UNSAFE rows."),
        },
        "guard": {"arms_passed": guard,
                  "checks": ["no measure-reachable script asks git where the tree is",
                             "no measure-reachable script builds its own dir from the root",
                             "the declared outputs appear in a copy of the example",
                             "the old shape is CAUGHT by the same harness (negative control)"]},
        "fixed_artifacts": FIXED,
    }


# The 30 scripts whose artifact dir (or tree) came from git/the root before this
# bead; named here so the record says WHAT was changed, not just that a table is
# green. Kept in the record because a reader asking "was MY artifact touched?"
# should not have to diff a branch.
FIXED = [
    "gpu-sim-0bxq", "gpu-sim-2z4x", "gpu-sim-43hn", "gpu-sim-7q3w.1", "gpu-sim-7q3w.3",
    "gpu-sim-7q3w.4", "gpu-sim-7q3w.6", "gpu-sim-89mu", "gpu-sim-9hvm", "gpu-sim-9pa0",
    "gpu-sim-a71c", "gpu-sim-ae2v", "gpu-sim-c55k", "gpu-sim-eedx", "gpu-sim-gj6k",
    "gpu-sim-hc4w", "gpu-sim-hkkh", "gpu-sim-hqxw", "gpu-sim-jg22", "gpu-sim-ntf6",
    "gpu-sim-o4ke", "gpu-sim-oui0", "gpu-sim-smhb", "gpu-sim-so38", "gpu-sim-ugo9",
    "gpu-sim-xyy1", "gpu-sim-y9or", "gpu-sim-yesa", "gpu-sim-0fr1", "gpu-sim-3s8w",
    "gpu-sim-64tp", "gpu-sim-k3gb", "gpu-sim-mve4", "gpu-sim-p3cu", "gpu-sim-qlac",
    "gpu-sim-sun6", "gpu-sim-u2o.11.3", "gpu-sim-vmq2",
]


def main(argv):
    text_path = OUT
    if "--check" in argv:
        i = argv.index("--check")
        if len(argv) > i + 1 and not argv[i + 1].startswith("-"):
            text_path = Path(argv[i + 1])
        text = text_path.read_text()
        mine = json.dumps(derive(text), indent=1, sort_keys=True) + "\n"
        committed = METRICS.read_text() if METRICS.exists() else ""
        if mine != committed:
            print(REFUSE_TAIL % text_path, file=sys.stderr)
            print("record this transcript derives:\n" + mine, file=sys.stderr)
            return 1
        print("metrics.json reproduces from %s" % text_path)
        return 0
    rec = derive(OUT.read_text())
    if "--write" in argv:
        METRICS.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        print("wrote %s" % METRICS)
        return 0
    print(json.dumps(rec, indent=1, sort_keys=True))
    return 0


REFUSE_TAIL = ("REFUSE: %s does not derive the committed metrics.json -- the record was "
               "not produced by the transcript it claims (gpu-sim-injp)")


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Refuse as exc:
        print("REFUSE: %s" % exc, file=sys.stderr)
        sys.exit(1)
