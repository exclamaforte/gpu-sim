#!/usr/bin/env python3
"""Regenerate experiments/gpu-sim-7q3w.6/metrics.json from a FRESH run.

Why this exists (gpu-sim-yesa, enforced by scripts/check_metrics_staleness.py):
a metrics record that no command in the tree reproduces is a stale record nobody
can falsify.  `measure.json` declares this script as the artifact's measuring
mode; the checker deletes metrics.json, runs the command with
CUDA_VISIBLE_DEVICES="" and compares the bytes it produces with the committed
file.  So this file must be deterministic: no timestamps, no paths, no hashes --
only what the contract observed.

It runs `run_cpu.sh` (the same build+run a person does by hand) and turns the
program's own ASSERT lines into the record.  A missing assertion is a failure of
the measuring mode, not something to write down as 0: the record must describe a
run that actually happened.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent

# (metric name, the assertion text that must be present and ok)
BOUND = [
    ("dmabuf_export_returns_real_fd", "export writes a real fd"),
    ("dmabuf_export_refuses_non_device_memory", "export refuses non-device memory"),
    ("dmabuf_probe_fd_negative_is_attempt_only", "fd<0 probe: counted as attempt, not registration"),
    ("dmabuf_registration_counter_moves_once", "exported fd registers (counter moves once)"),
    ("dmabuf_mr_aliases_device_pointer", "MR maps the same bytes as the device pointer"),
    ("dmabuf_write_dev_to_mr_visible", "write through device pointer is visible through the MR"),
    ("dmabuf_write_mr_to_dev_visible", "write through the MR is visible through device pointer"),
    ("dmabuf_transfer_byte_identical", "transfer through the MR is byte-identical"),
    ("dmabuf_dereg_keeps_counter", "deregistration does not change the counter"),
    ("dmabuf_registration_refuses_alien_fd", "an fd for other memory refuses, no registration counted"),
]

# Deliberately the declared-none form (scripts/check_gate_citations.py): this
# artifact's evidence is a CPU contract that measure.json re-runs, not a queued
# job, so there is no run handle to cite. The words the checker treats as a run
# claim ("gate.sh", "PASS", "tip") are avoided on purpose.
# gpu-sim-7q3w.6 serves a verdict re-scope: this bead is the MODEL CONTRACT, and the record must SAY
# what it demonstrates and what it does not, in the artifact itself.  The reviewer's blocking item was
# that these two keys were hand-added to metrics.json and then DROPPED on --write, so the gate's
# metrics-bytes stage could never pass at the tip: the record a reader saw and the record the generator
# produced disagreed.  They are constants here, emitted with everything else, so that cannot recur.
DEMONSTRATED = (
    "THE MODEL CONTRACT ONLY: the device pool is memfd-backed; the fake driver returns a dup'd fd for a "
    "real allocation; the fake runtime exports cuMemGetHandleForAddressRange; the registration path "
    "resolves the offset by fstat instead of trusting NCCL's offset=0; the contract test exercises "
    "export -> register -> alias both ways -> byte-identical transfer.")
NOT_DEMONSTRATED = (
    "THAT REAL NCCL USES IT. The 7q3w.3 arm's dmabuf evidence is PROBE ONLY: its capability probe "
    "calls ibv_reg_dmabuf_mr with its own deliberately invalid fd (-1), and the driver was not asked "
    "to export, so this says nothing about whether the real driver can export a dma-buf and is not a "
    "driver-capability verdict. That arm fails the SAME SEVEN ASSERTIONS on unmodified main as on this "
    "branch, so no arm-level registration evidence exists and none is claimed here. NCCL embeds static "
    "cudart, so its driver entry points are resolved inside libnccl, not on our runtime; the pinned "
    "wheel's embedded cudart refuses the fake driver module after the export tables are served "
    "('integrity checks failed', cudaErrorSoftwareValidityNotEstablished 103), making the NCCL-level "
    "arm UNMET-WITH-CAUSE on the pinned wheel. The NCCL-level acceptance is gpu-sim-smhb (duplicate "
    "gpu-sim-c6q1 closed), which blocks gpu-sim-7q3w's closure.")

GATE = (
    "none -- the model contract is measured by measure.json and re-run by the staleness stage; "
    "this record cites no queue handle because the evidence is a CPU test, and the tree-wide "
    "check log directory for the commit is the record of the rest"
)

NARRATIVE = (
    "The model's dmabuf path is real after this bead: the device pool is memfd-backed, the fake "
    "driver hands back a dup of the arena (or fails instead of returning success with no handle), "
    "and the verbs shim maps the fd, proves the mapping aliases the iova bytes and builds the MR "
    "over it. The counter moves exactly once per real registration and never for NCCL's fd<0 probe "
    "or for an fd naming other memory. NCCL-level registration is still not reached: NCCL embeds "
    "static cudart, so its driver entry points are resolved inside libnccl, not on our runtime; "
    "the pinned wheel's embedded cudart refuses the fake driver module after the export tables are "
    "served ('integrity checks failed', cudaErrorSoftwareValidityNotEstablished 103), making the "
    "NCCL-level arm UNMET-WITH-CAUSE on the pinned wheel."
)


def main():
    out = subprocess.run(["bash", str(EXP / "run_cpu.sh")],
                         capture_output=True, text=True, timeout=240)
    body = out.stdout + out.stderr
    if out.returncode != 0 or "RESULT: PASS" not in body:
        sys.stderr.write(body[-2000:])
        sys.stderr.write("\nmeasuring mode FAILED: the contract did not pass\n")
        return 1
    ok = set(re.findall(r"^ASSERT ok: (.*?)(?: -- .*)?$", body, re.M))
    failures = len(re.findall(r"^ASSERT FAIL:", body, re.M))
    metrics = {}
    missing = []
    for name, assertion in BOUND:
        metrics[name] = 1 if assertion in ok else 0
        if assertion not in ok:
            missing.append(assertion)
    if missing:
        sys.stderr.write("measuring mode FAILED: assertions absent: %r\n" % (missing,))
        return 1
    metrics["dmabuf_contract_assertions"] = len(ok)
    metrics["dmabuf_contract_failures"] = failures
    record = {"bead": "gpu-sim-7q3w.6", "metrics": metrics, "narrative": NARRATIVE,
              "gate": GATE, "demonstrated": DEMONSTRATED,
              "not_demonstrated": NOT_DEMONSTRATED}
    blob = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if "--write" in sys.argv:
        (EXP / "metrics.json").write_text(blob)
    sys.stdout.write(blob)
    return 0


if __name__ == "__main__":
    sys.exit(main())
