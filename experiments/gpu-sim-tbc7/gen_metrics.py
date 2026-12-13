#!/usr/bin/env python3
"""gpu-sim-tbc7: metrics.json is a FUNCTION of the recorded control log, so the record cannot drift."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build():
    log = (HERE / "output.log").read_text()
    ok = [ln.strip() for ln in log.splitlines() if "ASSERT ok:" in ln]
    bad = [ln.strip() for ln in log.splitlines() if "ASSERT FAIL:" in ln]
    verdict = next((ln.strip() for ln in log.splitlines() if "NUMERICS RUN" in ln), "")
    return {
        "bead": "gpu-sim-tbc7",
        "claim": ("the validated 7q3w.5 NCCL demo runs to completion on the alias-free vdev template; on main "
                  "before the fix the same control segfaults with cudaSetDevice calling itself"),
        "control_job": "20261204t001259-d82769bb",
        "control_commit": "b63c77ae",
        "asserts_ok": len(ok),
        "asserts_failed": len(bad),
        "verdict": verdict,
        "passed": bool(verdict.startswith("NUMERICS RUN OK") and not bad and len(ok) >= 18),
        # The record's own citation, carried as a CONSTANT: it is history about
        # this measurement (a gate was never produced at a tip; the device
        # evidence below is separate and substantive), not tree state, so the
        # generator can reproduce it and the citation checker keeps its receipt.
        "gate": ("UNVERIFIABLE FOR THIS TIP: the branch gate was DEFERRED twice by host contention "
                 "(load 18-25 from other labs' queue jobs) and never produced a record at a tip, so "
                 "there is no gate result to cite -- this is NOT a pass. handle none delta: none (no "
                 "gate measured this tip). The device evidence is separate and substantive and is "
                 "recorded here as data, not as a gate: fix tip 90598b18 run 20261204t054832-6f30023f "
                 "PASS 18/18 asserts bad=0; pre-fix dee7293a run 20261204t054832-dc51d0dc segfaults "
                 "on both ranks."),
        "tip": "90598b18",
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rec = build()
    out = HERE / "metrics.json"
    if "--check" in argv:
        want = json.loads(out.read_text())
        if want != rec:
            print("metrics.json is STALE: recorded %r, recomputed %r" % (want, rec))
            return 1
        print("metrics.json matches the recorded control log (%d asserts ok)" % rec["asserts_ok"])
        return 0
    out.write_text(json.dumps(rec, indent=2) + "\n")
    print("wrote %s: %d asserts ok, verdict %r" % (out, rec["asserts_ok"], rec["verdict"][:40]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
