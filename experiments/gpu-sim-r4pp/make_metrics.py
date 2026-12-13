#!/usr/bin/env python3
"""Derive experiments/gpu-sim-r4pp/metrics.json from this artifact's own output.log.

The record is a FUNCTION of the committed transcript: run_all() prints one R4PPDECL line per
declaration and two R4PPCTL control lines, and every number below is parsed from those lines.
--check re-derives it and compares bytes, so a hand-edited metrics.json fails by construction.
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_declarations as V                                    # noqa: E402

LOG, OUT = HERE / "output.log", HERE / "metrics.json"

GATE = ("none -- this record audits nine measure.json declarations and re-executes their measuring "
        "modes in the stage's copy; the branch that carries it is reviewed through the lab's "
        "pre-submit and the outcome is cited in the bead's comment (gpu-sim-r4pp)")


def build(log=None):
    text = (log or LOG).read_text()
    declarations = []
    for m in re.finditer(r"^R4PPDECL id=(\S+) kind=(\S+) status=(\S+) detail=(.*)$", text, re.M):
        try:
            detail = json.loads(m.group(4))
        except Exception:                                               # noqa: BLE001
            detail = m.group(4)
        declarations.append({"id": m.group(1), "kind": m.group(2),
                             "status": m.group(3), "detail": detail})
    controls = {m.group(1): m.group(2)
                for m in re.finditer(r"^R4PPCTL name=(\S+) status=(\S+)$", text, re.M)}
    gen = sum(d["kind"] == "generator" for d in declarations)
    hist = sum(d["kind"] == "historical" for d in declarations)
    ok = sum(d["status"] == "ok" for d in declarations)
    kinds_ok = all(d["kind"] == V.EXPECTED.get(d["id"], ("?",))[0] for d in declarations)
    ids_ok = sorted(d["id"] for d in declarations) == sorted(V.EXPECTED)
    rec = {
        "bead": "gpu-sim-r4pp",
        "subject": ("nine measure.json declarations that could not produce what they declared: the "
                    "legacy schema migrated, the copy-only path and TMPDIR defects fixed, and four "
                    "records that are correct as history declared as such"),
        "declarations": declarations,
        "controls": {
            "negative": controls.get("negative"),
            "positive": controls.get("positive"),
            "must": ("a command that does not write a declared output is REFUSED by name; the same "
                     "declaration is ACCEPTED once the command writes it -- so the refusals below "
                     "cannot come from a stage that refuses everything"),
        },
        "counts": {"total": len(declarations), "generator": gen, "historical": hist, "ok": ok},
        "acceptance": {
            "all_nine_declarations_verified": ids_ok and kinds_ok and ok == 9,
            "generator_declarations_reproduce_in_a_copy": gen == 5 and
                all(d["status"] == "ok" for d in declarations if d["kind"] == "generator"),
            "historical_records_verified_by_the_landed_checker": hist == 4 and
                all(d["status"] == "ok" for d in declarations if d["kind"] == "historical"),
            "both_controls_behave": controls.get("negative") == "ok" and
                controls.get("positive") == "ok",
        },
        "gate": GATE,
    }
    rec["all_declarations_truthful"] = all(rec["acceptance"].values())
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    rec = build(a.log)
    blob = json.dumps(rec, indent=2, sort_keys=True) + "\n"
    if a.check:
        want = OUT.read_text()
        if want != blob:
            print("metrics.json is STALE against output.log: re-derive it (make_metrics.py --write)")
            return 1
        print("metrics.json matches the committed transcript")
        return 0
    if a.write:
        OUT.write_text(blob)
        print("wrote %s: %d declarations (%d generator, %d historical), %d ok"
              % (OUT, len(rec["declarations"]), rec["counts"]["generator"],
                 rec["counts"]["historical"], rec["counts"]["ok"]))
        if not rec["all_declarations_truthful"]:
            print("R4PP RECORD SAYS NOT ALL DECLARATIONS HOLD: %s"
                  % [k for k, v in rec["acceptance"].items() if not v])
            return 1
        return 0
    print(blob)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
