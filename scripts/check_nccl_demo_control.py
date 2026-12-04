#!/usr/bin/env python3
"""gpu-sim-tbc7: the NCCL demo control must be RE-RUN whenever the shim layer changes (hkro's shape).

The regression this bead fixes is the kind no suite can see: the python suite stayed green while the
GPU-path demo broke, because the demo needs the queue and the suite does not. So the gate cannot RUN the
demo -- but it can refuse to let the shim layer change without a recorded demo run afterwards.

The record (experiments/gpu-sim-7q3w.5/control_record.json) names the job id, the commit, the date and a
digest of every input that can change the shim or the template. If the digest of the working tree differs
from the recorded one, the gate stage fails with the exact command to re-run.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "experiments" / "gpu-sim-7q3w.5" / "control_record.json"

# Everything whose change can alter what the demo loads. Deliberately source-level: the built .so files are
# not in git, and a digest over sources is the thing a reviewer can reproduce.
INPUTS = [
    "experiments/gpu-sim-7q3w.4/probe_vdev.py",
    "experiments/gpu-sim-7q3w.4/shim/vdev.c",
    "experiments/gpu-sim-7q3w.4/shim/cudart.c",
    "experiments/gpu-sim-7q3w.5/run.sh",
    "experiments/gpu-sim-7q3w.5/nccl_numerics.c",
]


def digest(root: Path = REPO) -> str:
    h = hashlib.sha256()
    for rel in INPUTS:
        p = root / rel
        h.update(rel.encode())
        h.update(b"\0")
        h.update(p.read_bytes() if p.exists() else b"<missing>")
        h.update(b"\0")
    return h.hexdigest()


def verdict(root: Path = REPO, record: Path | None = None) -> tuple[bool, str]:
    record = record if record is not None else (root / RECORD.relative_to(REPO))
    if not record.exists():
        return False, ("no demo control record at %s: run the NCCL demo control through the queue and record it"
                       % record)
    try:
        rec = json.loads(record.read_text())
    except ValueError as e:
        return False, "demo control record is not JSON: %s" % e
    want = digest(root)
    got = rec.get("inputs_digest")
    if got == want:
        return True, ("demo control on record: job %s at %s (%s), inputs %s"
                      % (rec.get("job_id"), rec.get("commit"), rec.get("date"), want[:12]))
    changed = [rel for rel in INPUTS
               if hashlib.sha256((root / rel).read_bytes() if (root / rel).exists() else b"<missing>").hexdigest()
               != (rec.get("per_input") or {}).get(rel)]
    return False, ("the demo control's inputs CHANGED since it was last run (recorded %s, now %s); changed: %s.\n"
                   "Re-run it through the queue and update %s:\n"
                   "  python3 /home/gabe/Documents/gpqueue/gpqueue.py submit --max-runtime 10m \\\n"
                   "      --description 'NCCL demo control' -- bash experiments/gpu-sim-7q3w.5/run.sh"
                   % (str(got)[:12], want[:12], ", ".join(changed) or "(per-input list missing)", RECORD.relative_to(REPO)))


def main(argv=None):
    ok, msg = verdict()
    print(("nccl demo control: PASS -- " if ok else "nccl demo control: FAIL -- ") + msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
