#!/usr/bin/env python3
"""gpu-sim-1fl2: the record derived from the doc-number verification.

`verify_doc_numbers.sh` prints one stable line per fact (record sha, paragraph
size, decimals provenanced, retired claims, the citation, and the section-0
gate). This module turns that transcript into `metrics.json` and REFUSES to
write unless every fact is what the bead requires.

  python3 gen_metrics.py                  # print the record
  python3 gen_metrics.py --write          # write metrics.json from output.log
  python3 gen_metrics.py --check [path]   # derive into scratch, diff committed
"""
import json
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
OUT = EXP / "output.log"
METRICS = EXP / "metrics.json"
RECORD = ROOT / "experiments" / "gpu-sim-bbx5" / "metrics.json"

RECORD_SHA256 = "d8faa4eb75a1a5340dd7caf7c3e1e3c09057f6ad0c1d298aa452051b87b0df87"
DOCS_GATE_OK = "OK: every decimal in section 0 is a value computed from the current model"

LINES = {
    "record_sha": re.compile(r"^record sha256: ([0-9a-f]{64})$"),
    "paragraph": re.compile(r"^paragraph: chars=(\d+) decimals=(\d+)$"),
    "provenanced": re.compile(r"^decimals provenanced: (\d+)/(\d+)$"),
    "retired": re.compile(r"^retired claims present: (\d+)$"),
    "cites": re.compile(r"^cites record: (yes|no)$"),
    "docs_gate": re.compile(r"^docs-model gate: (.+)$"),
}


def parse(path):
    got, problems = {}, []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        for name, rx in LINES.items():
            m = rx.match(line)
            if m:
                if name == "paragraph":
                    got[name] = (int(m.group(1)), int(m.group(2)))
                elif name == "provenanced":
                    got[name] = (int(m.group(1)), int(m.group(2)))
                elif name == "retired":
                    got[name] = int(m.group(1))
                else:
                    got[name] = m.group(1)
                break
        else:
            problems.append("unrecognised transcript line: %r" % line[:120])
    return got, problems


def acceptance(got, problems):
    bad = list(problems)
    if got.get("record_sha") != RECORD_SHA256:
        bad.append("the transcript measured the record at %r, pinned %s"
                   % (got.get("record_sha"), RECORD_SHA256))
    chars, decimals = got.get("paragraph") or (0, 0)
    if chars < 1500:
        bad.append("the paragraph is %d chars: the rewrite is missing" % chars)
    if decimals < 10:
        bad.append("only %d decimals quoted: the paragraph no longer carries the record's numbers"
                   % decimals)
    proven = got.get("provenanced") or (0, 0)
    if proven[0] != proven[1] or proven[1] != decimals:
        bad.append("decimals provenanced %d/%d, quoted %d" % (proven[0], proven[1], decimals))
    if got.get("retired") != 0:
        bad.append("retired claims still present: %r" % got.get("retired"))
    if got.get("cites") != "yes":
        bad.append("the paragraph does not cite the landed record")
    if got.get("docs_gate") != DOCS_GATE_OK:
        bad.append("the docs-model gate line is %r" % got.get("docs_gate"))
    if RECORD.exists():
        import hashlib
        got_sha = hashlib.sha256(RECORD.read_bytes()).hexdigest()
        if got_sha != RECORD_SHA256:
            bad.append("the landed record is %s, pinned %s" % (got_sha, RECORD_SHA256))
    return bad


def record(got):
    return {
        "bead": "gpu-sim-1fl2",
        "what": ("the fabric-band paragraph in docs/training-parallelism-sim.md quotes the "
                 "LANDED bbx5 record instead of the pre-rework analysis: 6 of 12 rows flip "
                 "(6 invariant), 3.3176% worst-case regret on 405b/default/batch=1 (margin "
                 "8.59%), and the one moved base winner (llama3-8b/ring all_to_all/batch=1: "
                 "tp=5 pp=10 cp=16, margin 1.57 -> tp=2 pp=20 cp=20, margin 2.30)"),
        "gate": ("none -- CPU-only documentation change; no gate run is claimed by this record "
                 "(the pre-submit gate is requested for this branch separately and its outcome "
                 "is cited in the bead comment)"),
        "source_record": {
            "path": "experiments/gpu-sim-bbx5/metrics.json",
            "sha256": RECORD_SHA256,
            "why": ("bbx5 re-derived bch9+elq2 on the collapsed-mirror pricing and LANDED at "
                    "main 7c6528cf; the doc's previous paragraph quoted the pre-rework table"),
        },
        "paragraph": {"chars": got["paragraph"][0], "decimals_quoted": got["paragraph"][1],
                      "decimals_provenanced": got["provenanced"][0],
                      "retired_claims_present": got["retired"],
                      "cites_record": got["cites"] == "yes"},
        "withdrawn_from_the_paragraph": [
            "5 of 12 -> 6 of 12 rows flip (6 invariant)",
            "8.79% worst-case regret -> 3.3176%",
            "2.58% flipped-row margin -> the flipped 405b/default/batch=1 row carries 8.59%",
            "minimax search counts (1110/1110/901/901/388 configs) and 8.7891%: NOT DERIVABLE "
            "from the landed record, so the claim is withdrawn rather than restated",
        ],
        "section0_gate": got["docs_gate"],
        "transcript": "experiments/gpu-sim-1fl2/output.log",
        "binding": {
            "test": "tests/test_1fl2_doc_numbers.py",
            "mutation": "scripts/fs2y_mutations.d/1fl2_retired_table_restored.py",
            "ledger_row": "tests/fs2y_ledger.d/1fl2_paragraph_quotes_landed_record.json",
            "note": ("the plant restores '5 of 12' and '8.79%' in the paragraph: the "
                     "retired-claims test and the provenance control then FAIL by assertion"),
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
