"""gpu-sim-s2vc: cuInit's verdict is the VIEW's, not the real driver's answer.

The rule this binds was measured inside the namespace, twice:

  * before the fix, in the same 8-rank process: `drv count_rc=0 count=8` next to
    `cuInit rc=100` (CUDA_ERROR_NO_DEVICE) -- the identity layer answered the
    spec's count while the real driver refused the process, and torch refuses
    the whole cluster on that one rc;
  * after the fix: `drv init_rc=0, count 8` -- vdev.c keeps the real init as
    best-effort (its side effects are real) but returns the VIEW's verdict.

A test that greps the C source for that ordering would pass on a build where the
real rc wins again.  So this compiles `shim/vdev.c` and CALLS it, with the real
driver replaced by a stub the test builds: the stub answers
CUDA_ERROR_NO_DEVICE (100) and records every call.  Both arms are then decidable
on a CPU with no GPU and no namespace:

  * four modelled devices + a refusing driver  -> CUDA_SUCCESS   (the rule)
  * the same binary + a zero-device spec       -> CUDA_ERROR_NO_DEVICE
  * invalid flags                              -> CUDA_ERROR_INVALID_VALUE,
                                                  and the driver is not called

The stub's call log is what makes the first arm a measurement of the RULE rather
than of "the driver was never asked": the shim must still make its best-effort
call, and must still disagree with it.
"""
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SHIM = REPO / "experiments" / "gpu-sim-7q3w.4" / "shim"
VDEV_C = SHIM / "vdev.c"
# Same include the build uses (probe_vdev.py:inc): one source of truth for the
# CUDA headers this box compiles the shims against.
CUDA_INC = Path.home() / ".local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include"

CUDA_SUCCESS = 0
CUDA_ERROR_INVALID_VALUE = 1
CUDA_ERROR_NO_DEVICE = 100

# A driver that refuses the process, which is what the real one does inside the
# modelled namespace (measured: init_rc=100 with the count answering 8).
STUB = r"""
#include <stdio.h>
#include <stdlib.h>

int cuInit(unsigned flags) {
    (void)flags;
    const char *log = getenv("S2VC_STUB_CALL_LOG");
    if (log) {
        FILE *f = fopen(log, "a");
        if (f) { fprintf(f, "cuInit\n"); fclose(f); }
    }
    return 100; /* CUDA_ERROR_NO_DEVICE */
}
"""

# The header gen_spec.py emits, with only the fields vdev.c reads.  The test asks
# gen_spec.py itself for the real thing in test_header_shape_matches_the_generator.
HEADER = """/* synthetic, tests only -- shape is the parameter here */
#ifndef B300_SPEC_H
#define B300_SPEC_H
#define B300_NAME "NVIDIA B300"
#define B300_NVDEV {nvdev}
#define B300_NODES {nodes}
#define B300_NVDEV_TOTAL ({nodes} * {nvdev})
#define VDEV_NODE_OF(i)  ((unsigned)(i) / (B300_NVDEV))
#define VDEV_LOCAL_OF(i) ((unsigned)(i) % (B300_NVDEV))
#define B300_TOTAL_MEM_BYTES (288ULL << 30)
#define B300_PCI_BUS_BASE 11
#define B300_PCI_BUS_NODE_STRIDE 32
#endif
"""


def _cc(*args):
    return subprocess.run(["gcc", *args], capture_output=True, text=True)


def _build(tmp_path, nvdev, nodes):
    """Compile the shim against a refusing stub driver; return (so, stub, callog)."""
    if not VDEV_C.exists():
        pytest.fail(f"shim source missing: {VDEV_C}")
    if not (CUDA_INC / "cuda.h").exists():
        pytest.skip(f"CUDA headers not present at {CUDA_INC}; cannot compile the shim")
    if shutil.which("gcc") is None:
        pytest.skip("gcc not on PATH")

    (tmp_path / "b300_spec.h").write_text(HEADER.format(nvdev=nvdev, nodes=nodes))
    (tmp_path / "stub_driver.c").write_text(STUB)

    stub = tmp_path / "libcuda-stub.so"
    cp = _cc("-shared", "-fPIC", "-O1", "-o", str(stub), str(tmp_path / "stub_driver.c"))
    assert cp.returncode == 0, f"stub build failed: {cp.stderr}"

    so = tmp_path / "libcuda-vdev-test.so"
    cp = _cc("-shared", "-fPIC", "-O1", f"-I{CUDA_INC}", f"-I{tmp_path}",
             "-o", str(so), str(VDEV_C), "-ldl")
    assert cp.returncode == 0, f"vdev.c build failed: {cp.stderr}"
    return so, stub, tmp_path / "stub_calls.log"


def _load(so, stub, callog):
    """Load the shim with the stub as the 'real' driver; return its cuInit."""
    os.environ["VDEV_REAL_CUDA"] = str(stub)
    os.environ["S2VC_STUB_CALL_LOG"] = str(callog)
    # the shim's constructor dlopens the stub; RTLD_LOCAL keeps the stub's cuInit
    # out of the global scope so the call below is unambiguously the SHIM's.
    lib = ctypes.CDLL(str(so))
    fn = lib.cuInit
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_uint]
    return fn


def _calls(callog):
    return callog.read_text().split() if callog.exists() else []


def test_view_verdict_beats_the_real_driver(tmp_path):
    """Four modelled devices and a refusing driver: cuInit must say SUCCESS.

    This is the rule the bead's GPU runs paid for.  The second assert is the half
    that keeps it honest: the shim still ASKS the real driver (best-effort side
    effects), and then overrules it -- "never called it" would also answer 0 and
    would be a different, worse behaviour.
    """
    so, stub, callog = _build(tmp_path, nvdev=2, nodes=2)
    cuInit = _load(so, stub, callog)
    assert cuInit(0) == CUDA_SUCCESS, "the view has 4 devices; the driver's refusing rc must not win"
    assert _calls(callog) == ["cuInit"], f"the real init must run best-effort, saw {_calls(callog)}"


def test_zero_device_view_reports_no_device(tmp_path):
    """The other arm of the same line: with an EMPTY view the verdict is NO_DEVICE.

    A shim that returned the view's verdict only in the permissive direction
    would pass the test above, so the empty view is asked as well (the spec can
    be any shape; 0 nodes is the degenerate one the model still answers).
    """
    so, stub, callog = _build(tmp_path, nvdev=2, nodes=0)
    cuInit = _load(so, stub, callog)
    assert cuInit(0) == CUDA_ERROR_NO_DEVICE, "an empty view has no device to present"


def test_invalid_flags_refused_without_calling_the_driver(tmp_path):
    """Flags are rejected before the driver is touched (the shim's own contract)."""
    so, stub, callog = _build(tmp_path, nvdev=2, nodes=2)
    cuInit = _load(so, stub, callog)
    assert cuInit(7) == CUDA_ERROR_INVALID_VALUE
    assert _calls(callog) == [], f"invalid flags must not reach the driver, saw {_calls(callog)}"


def test_header_shape_is_the_generators_own():
    """The synthetic header above tracks gen_spec.py's, or this test measures a fiction.

    gen_spec.py is the ONE writer of b300_spec.h; if it starts emitting a macro
    vdev.c reads and this file does not, the compiled shim would carry a default
    instead of the spec's value and every arm above would be answering the wrong
    header.  Cheap: the four fields vdev.c uses must appear in the generator's
    output.
    """
    src = (SHIM / "gen_spec.py").read_text()
    for macro in ("B300_NVDEV ", "B300_NODES ", "B300_NVDEV_TOTAL", "VDEV_NODE_OF",
                  "VDEV_LOCAL_OF", "B300_PCI_BUS_BASE", "B300_PCI_BUS_NODE_STRIDE",
                  "B300_TOTAL_MEM_BYTES"):
        assert f"#define {macro}" in src, f"gen_spec.py no longer emits {macro!r}"


def test_run_sh_inner_script_has_no_apostrophe():
    """run.sh builds its namespace body inside SINGLE quotes; one apostrophe ends it.

    Measured twice (PI at 07:45, and again by this rework at 21:52): the whole
    quoted blob is passed to `bash -c`, so a possessive in a COMMENT closes the
    quote early, the remaining lines become outer-script text, and the run dies
    within a second with `line 5: 1: parameter null or not set` -- after the
    shims are built and before a single rank starts.  It cost a GPU job each
    time and nothing in the gate could see it, so it is pinned here: the blob
    must parse on its own and must contain no apostrophe at all.
    """
    import tempfile

    # The blob moved out of the entry point when run.sh became the GPU submitter:
    # the pre-submit gate executes any run.sh it cannot recognise as GPU work, and
    # that CPU-side re-execution rewrote this bead's committed record (2026-11-29).
    exp = REPO / "experiments" / "gpu-sim-s2vc"
    text = (exp / "run_one.sh").read_text()
    head = "exec unshare -m -r bash -c '"
    tail = "' bash \"$W\" \"$B\" \"$VIEWS\" \"$HERE\" \"$RANKS\" \"$DEVS\" \"$OUT\""
    assert head in text, "run_one.sh no longer execs unshare with a bash -c blob; update this guard"
    entry = (exp / "run.sh").read_text()
    assert "ts -L" in entry and "GPU_HINT" in entry, (
        "run.sh must SUBMIT the GPU job itself: the pre-submit gate executes any "
        "run.sh it cannot tell is GPU work, and that rewrite dirties the record")
    assert "ts -w" in entry, "run.sh must wait for the job before recording it"
    assert "run_one.sh" in (exp / "run_all.sh").read_text(), (
        "run_all.sh must invoke the measurement, not the entry point")
    start = text.index(head) + len(head)
    stop = text.index(tail, start)
    blob = text[start:stop]
    assert "'" not in blob, (
        "apostrophe inside the single-quoted script: "
        + repr([line for line in blob.splitlines() if "'" in line]))
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
        f.write(blob)
        path = f.name
    try:
        cp = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
    finally:
        os.unlink(path)
    assert cp.returncode == 0, f"the quoted body is not valid bash: {cp.stderr}"
