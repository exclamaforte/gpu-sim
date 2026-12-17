#!/usr/bin/env python3
"""gpu-sim-injp: the record derived from the copy-safety audit's transcript.

`run.sh` writes ONE transcript: the guard arms' summary line and the audit's
per-artifact rows. This module turns that transcript into `metrics.json`, and
REFUSES to write when the transcript does not say what the acceptance requires
(audited every artifact that declares a measure.json, zero FAIL/COPY-UNSAFE
rows, the guard arms green). The record's claim distinguishes measured PASS from
gpu:true SKIP (static-guard-verified, NOT a measured pass) and EXCLUDED (with
observed checker detail); it does not claim equal-byte identity of the real
record from a git-status diff. So the record cannot certify an audit that did not
happen.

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
    rows, audited, guard = [], None, None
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
    skip_ids = [r["id"] for r in rows if r["verdict"] == "SKIP"]
    claim = (
        "%d of %d artifacts that declare a measure.json: %d PASS measured by the gate's "
        "copy-based checker (the declared command produced its declared output inside a "
        "copy), %d SKIP gpu:true static-guard-verified (%s -- declared gpu:true; the "
        "CPU-only audit cannot dispatch the GPU queue, so the copy run was not executed "
        "and a SKIP is NOT a measured pass; the static guard verified its declaration "
        "and invoked scripts are copy-safe), %d EXCLUDED with sanitized observed "
        "checker failure detail and follow-up gpu-sim-uei5; %d FAIL, %d STALE, %d "
        "COPY-UNSAFE. This audit does not claim every declared mode was measured, nor "
        "does it claim equal-byte identity of the real record from a status diff: its "
        "before/after git-status signal sees visible tracked/untracked STATUS changes "
        "only (not identical-byte rewrites), and the checker restores tracked outside "
        "side effects before the after-snapshot; direct byte comparison of the real "
        "example is done only by the guard's dynamic arm for gpu-sim-so38."
        % (n, n, npass, nskip, ", ".join(skip_ids) or "none", nexcl,
           nfail, nstale, nunsafe))
    return {
        "artifact": "gpu-sim-injp",
        "gate": ("none -- CPU-only copy-safety audit record; the pre-submit gate is "
                 "requested separately and its outcome is cited in the bead comment"),
        "claim": claim,
        "audit": {
            "artifacts_with_measure_json": n,
            "pass": npass,
            "fail": nfail,
            "skip": nskip,
            "stale": nstale,
            "copy_unsafe": nunsafe,
            "excluded": nexcl,
            "skip_ids": skip_ids,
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
                "the audit refunds nothing for them, and the audit's open count is zero "
                "COPY-UNSAFE rows."),
        },
        "guard": {"arms_passed": guard,
                  "checks": ["no measure-reachable file or declared inline command asks git where the tree is",
                             "no measure-reachable file or declared inline command builds its own dir from the root",
                             "the declared outputs appear in a copy of the example",
                             "the old shape is CAUGHT by the same harness (negative control)"]},
        "fixed_artifacts": FIXED,
    }


# The 48 artifacts whose scripts this branch changes relative to main 0a235add
# (copy-safety fixes); named here so the record says WHAT was changed, not just
# that a table is green. Kept in the record because a reader asking "was MY
# artifact touched?" should not have to diff a branch.
FIXED = [
    "gpu-sim-0bxq", "gpu-sim-0fr1", "gpu-sim-1fl2", "gpu-sim-2z4x", "gpu-sim-3s8w",
    "gpu-sim-43hn", "gpu-sim-64tp", "gpu-sim-7q3w.1", "gpu-sim-7q3w.3", "gpu-sim-7q3w.4",
    "gpu-sim-7q3w.6", "gpu-sim-89mu", "gpu-sim-8kjd", "gpu-sim-9hvm", "gpu-sim-9pa0",
    "gpu-sim-a225", "gpu-sim-a71c", "gpu-sim-ae2v", "gpu-sim-eedx", "gpu-sim-fwc6",
    "gpu-sim-gj6k", "gpu-sim-hkro", "gpu-sim-hqxw", "gpu-sim-jg22", "gpu-sim-k3gb",
    "gpu-sim-kk5b", "gpu-sim-lx7h", "gpu-sim-mve4", "gpu-sim-ntf6", "gpu-sim-o4ke",
    "gpu-sim-oui0", "gpu-sim-ox7m", "gpu-sim-p3cu", "gpu-sim-qf7c", "gpu-sim-qlac",
    "gpu-sim-smhb", "gpu-sim-so38", "gpu-sim-sun6", "gpu-sim-t108", "gpu-sim-u2o.11.3",
    "gpu-sim-ugo9", "gpu-sim-vmq2", "gpu-sim-vxle", "gpu-sim-xyy1", "gpu-sim-y1e0",
    "gpu-sim-y9or", "gpu-sim-yc8k", "gpu-sim-yesa",
]


def check_sample(committed_text, replay_text, ids):
    """Every sampled artifact's COMMITTED verdict must be reproduced by replay.

    The gate's artifact --check runs under a 180s timeout; the full audit includes
    kme7's ~484s walk, so `run.sh --check` replays a representative sample and asks
    this function to prove those rows match the committed transcript byte-for-value
    (a sample that silently disagreed would make the transcript a stale record).
    """
    def verdicts(text):
        out = {}
        for line in text.splitlines():
            m = ROW.match(line)
            if m:
                out[m.group(2)] = m.group(1)
        return out
    committed, replay = verdicts(committed_text), verdicts(replay_text)
    problems = []
    for sid in ids:
        if sid not in committed:
            problems.append("%s: no committed row" % sid)
        elif sid not in replay:
            problems.append("%s: no replay row" % sid)
        elif committed[sid] != replay[sid]:
            problems.append("%s: committed %s vs replay %s"
                            % (sid, committed[sid], replay[sid]))
        elif replay[sid] != "PASS":
            problems.append("%s: replay verdict is %s, not PASS" % (sid, replay[sid]))
    if problems:
        raise Refuse("sample verdicts do not reproduce: " + "; ".join(problems))
    return len(ids)


def main(argv):
    text_path = OUT
    if "--check-sample" in argv:
        i = argv.index("--check-sample")
        if len(argv) <= i + 2:
            print("usage: gen_metrics.py --check-sample IDS FILE", file=sys.stderr)
            return 2
        ids = [s.strip() for s in argv[i + 1].split(",") if s.strip()]
        replay_path = Path(argv[i + 2])
        n = check_sample(OUT.read_text(), replay_path.read_text(), ids)
        print("sample verdicts reproduce from %s: %d artifact(s) PASS"
              % (replay_path, n))
        return 0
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
