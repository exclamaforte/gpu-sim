#!/usr/bin/env python3
"""Derive experiments/gpu-sim-a71c/metrics.json (and its transcript) from a live run.

WHAT IS DERIVED AND FROM WHAT -- nothing here is typed:

  arms           the ARM-JSON rows rework/run_arms.sh emits from the run that just
                 happened (the real checker against the REAL experiments/gpu-sim-ae2v
                 tree, with the restore assertion after every arm);
  unit_arms      `python3 -m unittest test_a71c_staleness_scope` (the 19 in-process arms);
  measured_at    experiments/gpu-sim-ae2v/historical_record.json, the artifact's own
                 declaration of the commit its record was measured at;
  record_sha256  sha256 of the REAL experiments/gpu-sim-ae2v/metrics.json, checked
                 against the declaration rather than copied from it -- if the two
                 disagree the record is not verified and the run fails.

The transcript (--transcript) and metrics.json carry no commit sha and no clock: a
record that names the commit that contains it can never be committed. The
code-under-test sha belongs to rework/arms.log, which the driver writes at the
commit it names.

  python3 derive_metrics.py <arms.log> <unit.log> --metrics <path> --transcript <path>
"""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AE2V = ROOT / "experiments" / "gpu-sim-ae2v"
ARTIFACT = "experiments/gpu-sim-ae2v"

# gpu-sim-gate: every metrics.json must cite a gate run, and the citation checker's
# declared form is a string starting "none -- <reason>" (reported UNVERIFIABLE, not
# failed). This record claims no gate: the branch's pre-submit gate is fired by the
# PI, and a run handle baked into a record that run.sh must reproduce byte-for-byte
# would be exactly the hand-copied field the artifact exists to prevent.
GATE = ("none -- the record is re-derived by experiments/gpu-sim-a71c/run.sh, the "
        "artifact's measuring mode; the pre-submit gate for this branch is fired "
        "by the PI and its handle is cited in the bead's comment, not baked into a "
        "record that must reproduce byte-for-byte")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arm_rows(text):
    rows = []
    for m in re.finditer(r"^ARM-JSON (\{.*\})$", text, re.M):
        rows.append(json.loads(m.group(1)))
    return rows


def unit_summary(text):
    ran = re.search(r"Ran (\d+) tests?", text)
    ok = re.search(r"^OK(\s|\(|$)", text, re.M)
    failed = re.search(r"^FAILED \(", text, re.M)
    return {"module": "test_a71c_staleness_scope",
            "ran": int(ran.group(1)) if ran else 0,
            "rc": 0 if (ok and not failed) else 1}


def render(rows, unit, measured_at, record_sha, verified, status):
    lines = [
        "# gpu-sim-a71c: the artifact's record, re-derived from a live run",
        "# artifact: %s, measured_at %s, metrics.json sha256 %s"
        % (ARTIFACT, measured_at, record_sha),
        "# arms: real-tree arms from rework/run_arms.sh (the checker against the REAL",
        "#       %s tree); unit arms from tests/test_a71c_staleness_scope.py" % ARTIFACT,
        "",
    ]
    for r in rows:
        lines.append("arm %-3s %-42s rc=%s want=%s %s"
                     % (r["n"], r["arm"], r["rc"], r["want_rc"],
                        "PASS" if r["status"] == "pass" else "FAIL"))
    passed = sum(1 for r in rows if r["status"] == "pass")
    lines.append("")
    lines.append("arms: %d/%d passed" % (passed, len(rows)))
    lines.append("unit arms: %d ran, rc=%d" % (unit["ran"], unit["rc"]))
    lines.append("record: %s sha256 verified against the declaration: %s"
                 % (ARTIFACT, "yes" if verified else "NO"))
    # run.sh prints the byte verdict (fresh metrics.json vs the committed one); this
    # transcript can only speak for the run it saw.
    lines.append("RESULT: %s" % ("every arm and the record check passed"
                                 if status == "pass" else
                                 "an arm or the record check FAILED (see the rows)"))
    return "\n".join(lines) + "\n"


def main(argv):
    if len(argv) != 6 or argv[2] != "--metrics" or argv[4] != "--transcript":
        print(__doc__, file=sys.stderr)
        return 2
    arms_log, unit_log = Path(argv[0]).read_text(), Path(argv[1]).read_text()
    metrics_out, transcript_out = Path(argv[3]), Path(argv[5])
    decl = json.loads((AE2V / "historical_record.json").read_text())
    declared = decl["record_sha256"]["metrics.json"]
    actual = sha256(AE2V / "metrics.json")
    rows = arm_rows(arms_log)
    unit = unit_summary(unit_log)
    passed = sum(1 for r in rows if r["status"] == "pass")
    verified = actual == declared
    status = "pass" if (rows and passed == len(rows) and unit["rc"] == 0
                        and verified) else "fail"
    doc = {
        "bead": "gpu-sim-a71c",
        "artifact": ARTIFACT,
        "measured_at": decl["measured_at"],
        "record_sha256": actual,
        "record_sha256_verified": verified,
        "arms": rows,
        "arms_passed": passed,
        "arms_total": len(rows),
        "unit_arms": unit,
        "gate": GATE,
        "status": status,
    }
    metrics_out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    transcript_out.write_text(render(rows, unit, decl["measured_at"], actual,
                                     verified, status))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
