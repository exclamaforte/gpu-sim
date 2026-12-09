"""gpu-sim-smhb: the GDR/dmabuf path END-TO-END THROUGH THE RUNTIME, with the negative control.

7q3w.6 closed the bridge: the fake runtime forwards `cudaGetDriverEntryPoint("cuMemGetHandleForAddressRange")`
(src/fakecuda.c:658 through fc_lookup) and that handler writes a REAL memfd for pool memory (:486-500). 7q3w.3's
arm still says NOT EXERCISED because it never ASKS -- measured: zero `cudaGetDriverEntryPoint` asks and zero
handler invocations in its whole log -- and its fd<0 is its own deliberately invalid probe (ibverbs_shim.c:530).
The contract test proves driver+shim in isolation; this test proves the path a caller actually takes, and the
assertions are the PI's four:

 1. the LINE naming the entry point appears (not the word GDR anywhere in a log);
 2. the registration counter moves FOR MEMORY THE FAKE RUNTIME ALLOCATED (the fake runtime's cuMemAlloc, asserted in the same run);
 3. a transfer through that MR is byte-identical, on non-trivial contents;
 4. NEGATIVE CONTROL: with forwarding disabled by a preload, (1) and (2) FAIL and (3) is never reached.

The build+run recipe is `experiments/gpu-sim-smhb/arm.py` -- ONE copy, shared with run.sh (the artifact's
declared measuring mode), because a second copy is how an artifact stops being a function of the code.

CPU-only, no timing, no device: this never holds the GPU queue and cannot perturb a timing-derived measurement.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "gpu-sim-smhb"))

import arm  # noqa: E402


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    return arm.build(tmp_path_factory.mktemp("smhb-build"))


def test_the_runtime_forwards_the_export_and_the_bytes_survive(build):
    rc, out, err = arm.run_forwarded(build)
    both = out + err

    # (1) the LINE, asserted on the line rather than on a word somewhere in the log
    assert "cudaGetDriverEntryPoint cuMemGetHandleForAddressRange" in both, both[-2000:]
    assert "supported=1" in both, both[-2000:]

    # (2) the counter moved for runtime-allocated memory
    assert "the buffer came from the fake RUNTIME's pool (cuMemAlloc)" in out, out[-2000:]
    assert "the forwarded entry point hands back a REAL fd" in out, out[-2000:]
    assert "registering THAT fd moves the dmabuf counter" in out, out[-2000:]

    # (3) the bytes
    assert "transfer through the MR is byte-identical" in out, out[-2000:]
    assert rc == 0 and "RESULT: PASS" in out, both[-3000:]


def test_with_forwarding_disabled_the_export_assertions_fail_and_the_transfer_never_runs(build):
    rc, out, err = arm.run_negative(build)
    assert rc != 0, "an arm that passes without the export is not measuring the export"
    assert "ASSERT FAIL: cudaGetDriverEntryPoint forwards cuMemGetHandleForAddressRange" in out, out[-2000:]
    assert "registering THAT fd moves the dmabuf counter" not in out, (
        "the registration assertion must NOT be reached when there is no fd to register")
    assert "transfer through the MR is byte-identical" not in out
