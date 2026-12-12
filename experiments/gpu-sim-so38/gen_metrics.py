#!/usr/bin/env python3
"""gpu-sim-so38: the record derived from the arm's rc-assertion verification.

`verify_rc_assert.sh` exercises the 7q3w.3 arm's OWN launcher and assertion
lines (drift-guarded) with a stubbed rank, and prints one summary line per case.
This module turns that transcript into `metrics.json` -- and REFUSES to write
when a case did not come out as the acceptance requires, so the record cannot
certify a failed verification.

  python3 gen_metrics.py                  # print the record
  python3 gen_metrics.py --write          # write metrics.json from output.log
  python3 gen_metrics.py --check          # derive into scratch, diff committed bytes

The record is a function of the COMMITTED output.log alone (no clock, no host
value), so it reproduces byte-for-byte in a fresh clone.
"""
import json
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
OUT = EXP / "output.log"
METRICS = EXP / "metrics.json"
VERIFY = EXP / "verify_rc_assert.sh"
ARM = ROOT / "experiments" / "gpu-sim-7q3w.3" / "gpu_arm.sh"

# The arm's fixed launcher/assertion lines this record is ABOUT.  A drift here
# means the verification script is exercising a shape the arm no longer has.
ARM_LINES = (
    'rc=0; run_rank 1 || rc=$?; echo "rank1 rc=$rc" > "$RUN/rank1.rc"',
    'rc=0; run_rank 0 || rc=$?; echo "rank0 rc=$rc" > "$RUN/rank0.rc"',
    "chk \"grep -qx 'rank0 rc=0' '$RUN/rank0.rc'\"",
    "chk \"grep -qx 'rank1 rc=0' '$RUN/rank1.rc'\"",
)
OLD_FORMS = (
    "chk \"[[ ! -e '$RUN/rank0.rc' ]]\"",
    "chk \"[[ ! -e '$RUN/rank1.rc' ]]\"",
)

SUMMARY_RE = re.compile(r"^(FIXED/[a-z0-9-]+|OLD predicate on a rank1 crash): failures=(\d+)")
WANT_RE = re.compile(r"\(want (\d+)\)")
RC_RE = re.compile(r"rank([01])\.rc=(?:rank[01] )?rc=(\d+|MISSING)")


def blocks(text):
    """Split the transcript into (case name, its lines, summary fields) blocks."""
    out, cur = [], []
    for line in text.splitlines():
        m = SUMMARY_RE.match(line)
        if m:
            want = WANT_RE.search(line)
            codes = {int(k): v for k, v in RC_RE.findall(line)}
            out.append((m.group(1), list(cur), int(m.group(2)),
                        int(want.group(1)) if want else None,
                        codes.get(0), codes.get(1)))
            cur = []
        else:
            cur.append(line)
    return out


def derive():
    """The record, or SystemExit(1) when a case did not come out as required."""
    text = OUT.read_text()
    arm = ARM.read_text()
    problems = []
    for line in ARM_LINES:
        if line not in arm:
            problems.append("the arm no longer contains the fixed line: %s" % line)
    for line in OLD_FORMS:
        if line in arm:
            problems.append("the arm still carries the absence predicate: %s" % line)
    if problems:
        for problem in problems:
            print("SO38 RECORD REFUSED (drift): %s" % problem)
        raise SystemExit(1)

    cases = []
    for name, lines, observed, want, rank0_rc, rank1_rc in blocks(text):
        case = {
            "name": name,
            "observed_failures": observed,
            "expected_failures": want,
            "rank0_rc": rank0_rc,
            "rank1_rc": rank1_rc,
            "assert_fail_lines": [ln for ln in lines if ln.startswith("ASSERT FAIL:")],
        }
        cases.append(case)
    problems = []
    by = {c["name"]: c for c in cases}
    if "OLD predicate on a rank1 crash" not in by:
        problems.append("the OLD inversion case is missing from the transcript")
    else:
        old = by["OLD predicate on a rank1 crash"]
        if old["observed_failures"] != 0:
            problems.append("the OLD predicate no longer reads a rank1 crash GREEN "
                            "(observed %d failures): the inversion this bead fixes "
                            "is no longer reproduced" % old["observed_failures"])
    fixed_pass = by.get("FIXED/pass")
    if not fixed_pass:
        problems.append("the FIXED/pass case is missing")
    elif fixed_pass["observed_failures"] != 0 or (fixed_pass["rank0_rc"], fixed_pass["rank1_rc"]) != ("0", "0"):
        problems.append("FIXED/pass is not a clean run: %s" % fixed_pass)
    fixed_crash = by.get("FIXED/crash")
    if not fixed_crash:
        problems.append("the FIXED/crash case is missing")
    else:
        if fixed_crash["observed_failures"] != 2:
            problems.append("FIXED/crash did not report exactly 2 failures: %s" % fixed_crash)
        else:
            names = " | ".join(fixed_crash["assert_fail_lines"])
            for rank, code in (("0", "1"), ("1", "1")):
                want = "rank%s exited 0 (recorded: rank%s rc=%s)" % (rank, rank, code)
                if want not in names:
                    problems.append("FIXED/crash does not NAME %r: %s" % (want, names))
    only = by.get("FIXED/rank1-only")
    if not only:
        problems.append("the FIXED/rank1-only case is missing (acceptance 2: rank1 "
                        "forced to exit 3 must be named ALONE)")
    else:
        if only["observed_failures"] != 1:
            problems.append("FIXED/rank1-only did not report exactly 1 failure: %s" % only)
        elif only["rank0_rc"] != "0" or only["rank1_rc"] != "3":
            problems.append("FIXED/rank1-only recorded the wrong codes: %s" % only)
        else:
            want = "rank1 exited 0 (recorded: rank1 rc=3)"
            if not any(want in ln for ln in only["assert_fail_lines"]):
                problems.append("FIXED/rank1-only does not name %r: %s"
                                % (want, only["assert_fail_lines"]))
            if any("rank0" in ln for ln in only["assert_fail_lines"]):
                problems.append("FIXED/rank1-only reports a rank0 failure too: %s"
                                % only["assert_fail_lines"])
    if "SO38 VERIFY OK" not in text:
        problems.append("the transcript has no 'SO38 VERIFY OK' verdict line")
    if problems:
        for problem in problems:
            print("SO38 RECORD REFUSED: %s" % problem)
        raise SystemExit(1)

    return {
        "bead": "gpu-sim-so38",
        "what": ("the 7q3w.3 arm's rank exit-status assertion is read from the "
                 "RECORDED code, never from a file's absence; the verification "
                 "exercises the arm's own launcher/assertion lines with a stubbed rank"),
        "gate": ("none -- CPU-only shell verification; no gate run is claimed by this "
                 "record (the pre-submit gate is requested for this branch separately "
                 "and its outcome is cited in the bead comment)"),
        "predicate": "grep -qx 'rankN rc=0' \"$RUN/rankN.rc\"",
        "old_predicate": "[[ ! -e \"$RUN/rankN.rc\" ]]",
        "arm": "experiments/gpu-sim-7q3w.3/gpu_arm.sh",
        "transcript": "experiments/gpu-sim-so38/output.log",
        "cases": cases,
        "assertions": {
            "old_form_reads_a_crash_green": "OLD predicate on a rank1 crash" in by
            and by["OLD predicate on a rank1 crash"]["observed_failures"] == 0,
            "clean_run_zero_failures": bool(fixed_pass)
            and fixed_pass["observed_failures"] == 0,
            "rank1_crash_reports_two_named_failures": bool(fixed_crash)
            and fixed_crash["observed_failures"] == 2,
            "rank1_only_crash_named_alone": bool(only) and only["observed_failures"] == 1,
        },
    }


def main(argv):
    if "--write" in argv:
        METRICS.write_text(json.dumps(derive(), indent=2) + "\n")
        print("wrote %s" % METRICS)
        return 0
    if "--check" in argv:
        out = Path(argv[argv.index("--check") + 1]) if "--check" in argv[:-1] else None
        record = json.dumps(derive(), indent=2) + "\n"
        if out is not None:
            out.write_text(record)
            print("wrote %s" % out)
            return 0
        if not METRICS.exists() or METRICS.read_text() != record:
            print("SO38 CHECK FAIL: %s is not what the committed transcript derives" % METRICS)
            return 1
        print("SO38 CHECK OK: %s reproduces from the committed transcript" % METRICS)
        return 0
    print(json.dumps(derive(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
