"""Mutation for vpyz_driver_export_claim (gpu-sim-vpyz).

Restores the pre-fix 7q3w.3 dmabuf assertion block in gpu_arm.sh: it saw only
dmabuf_attempts>0 / dmabuf_registrations==0 and printed "NOT EXERCISED ...
needs a driver that exports dma-buf; the capability probe returned fd<0 ...
owner: gpu-sim-7q3w.6".  The arm itself passed fd=-1, so that text turned its
own invalid input into a claim about the driver's export capability.

tests/test_vpyz_dmabuf_probe_evidence.py::
TestProbeOnlyArtifact::test_artifact_reports_own_probe_and_quotes_call_time_values
must fail by ASSERTION when this plant is applied.
"""
import os

MUTATIONS = {
    "vpyz_driver_export_claim":
        "vpyz: restore the pre-fix dmabuf message that blamed the driver for the arm's own fd=-1 probe",
}

NEW = r'''    # Arm (c) is PROBE ONLY on this box: NCCL's net_ib capability probe calls
    # ibv_reg_dmabuf_mr with its OWN deliberately invalid fd (-1).  The driver
    # was never asked to export a dma-buf, so this line says nothing about
    # whether it can.  The shim records the call-time evidence (last fd, last
    # errno, probe calls, attempts, registrations); the assertions quote those
    # recorded values instead of repeating a hardcoded sentence.  A real
    # registration (fd >= 0) would move dmabuf_registrations and turn the second
    # predicate red.
    dmabuf_evidence() {
        python3 -c 'import errno,json,sys; d=json.load(open(sys.argv[1])); e=d.get("dmabuf_last_errno"); print("fd=%s errno=%s(%s) probe_calls=%s attempts=%s registrations=%s" % (d.get("dmabuf_last_fd"), errno.errorcode.get(e, "?"), e, d.get("dmabuf_probe_calls"), d.get("dmabuf_attempts"), d.get("dmabuf_registrations")))' "$1"
    }
    chk "python3 -c 'import errno,json,sys; d=json.load(open(\"$C\")); sys.exit(0 if d[\"dmabuf_probe_calls\"]>0 and d[\"dmabuf_attempts\"]==d[\"dmabuf_probe_calls\"] and d[\"dmabuf_last_fd\"]==-1 and d[\"dmabuf_last_errno\"]==errno.EBADF else 1)'" \
        "rank$r: PROBE ONLY: NCCL's capability probe called ibv_reg_dmabuf_mr with its own deliberately invalid fd (-1); recorded at call time: $(dmabuf_evidence "$C") -- the driver was not asked to export and this line says nothing about whether it can"
    chk "python3 -c 'import json,sys; d=json.load(open(\"$C\")); sys.exit(0 if d[\"dmabuf_registrations\"]==0 else 1)'" \
        "rank$r: PROBE ONLY: recorded dmabuf_registrations=0; $(dmabuf_evidence "$C") -- the probe registered nothing; this is not a driver export outcome"
'''

OLD = r'''    # Arm (c) is NOT reachable on this box: the real libcuda cannot export
    # dma-bufs for memory the fake cudart allocated, so NCCL never gets a real
    # fd.  The honest assertion is therefore that the counter stays 0 -- it now
    # counts only real registrations (fd >= 0), so a 1 here would mean something
    # we did not model started working, and that must be looked at, not ignored.
    # arm (c): TWO predicates, because "registered nothing" is only meaningful if
    # something was actually TRIED. The attempt counter makes a run that silently
    # never calls ibv_reg_dmabuf_mr FAIL instead of printing a green line.
    chk "python3 -c 'import json,sys; d=json.load(open(\"$C\")); sys.exit(0 if d[\"dmabuf_attempts\"]>0 else 1)'" \
        "rank$r: dmabuf capability probe was ATTEMPTED (dmabuf_attempts>0; 0 means the arm never tried)"
    chk "python3 -c 'import json,sys; d=json.load(open(\"$C\")); sys.exit(0 if d[\"dmabuf_registrations\"]==0 else 1)'" \
        "rank$r: NOT EXERCISED: dmabuf registration needs a driver that exports dma-buf; the capability probe returned fd<0, so nothing was registered (NOT a red and NOT an ok -- owner: gpu-sim-7q3w.6)"
'''


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.3", "gpu_arm.sh")
    backup = open(path).read()
    if backup.count(NEW) != 1:
        raise RuntimeError("vpyz_driver_export_claim: the PROBE ONLY assertion block moved")
    mutated = backup.replace(NEW, OLD, 1)
    if mutated == backup:
        raise RuntimeError("vpyz_driver_export_claim: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
