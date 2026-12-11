#!/usr/bin/env python3
"""Does the fake runtime tell the truth when told to copy into REAL device memory?

gpu-sim-ntf6, PI 2026-12-11T11:50Z.  The 2-rank arm has TWO heaps: cudaMalloc (the
fake runtime) hands out fake-pool host memory (0x700000000000), while cuMemAlloc
(the real driver, reached through the forwarder) hands out real device memory
(NCCL's comm at 0x12d8c00000 is in that one).  So the fake runtime's cudaMemcpy can
be handed a destination that is not its own pool.

What SHOULD happen: it refuses (cudaErrorInvalidValue) or it really copies.
What must never happen: it reports success without producing the bytes (the
fakenccl defect this epic exists to remove) or it faults inside memcpy while
looking like a normal call.

Two cases, each in its OWN child process so a fault is a measurement, not a dead
experiment:

  A (positive control): host -> fake-pool buffer.  Must copy and the bytes must
    land in the pool.
  B (the question): host -> REAL device buffer.  Refusal is fine; faulting or
    silently dropping is a defect.

    python3 experiments/gpu-sim-ntf6/two_heap_probe.py [a|b]
    (no argument: runs A then B as children and prints the verdicts)
"""
import ctypes
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FAKE_RT = os.path.join(ROOT, "libfakegpu.so")
REAL = os.environ.get("FG_CUDA_REAL_LIB", "/usr/lib/libcuda.so.1")
PATTERN = b"\x5a" * 4096
H2D = 1


def _real_device_buffer(real):
    """A 4 KiB buffer in REAL device memory, and the readback step."""
    real.cuInit(0)
    dev = ctypes.c_int()
    real.cuDeviceGet(ctypes.byref(dev), 0)
    ctx = ctypes.c_void_p()
    rc = real.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)
    if rc != 0:
        raise SystemExit(f"FG-TWO-HEAP setup: cuCtxCreate rc={rc}")
    buf = ctypes.c_ulonglong()
    rc = real.cuMemAlloc_v2(ctypes.byref(buf), len(PATTERN))
    if rc != 0:
        raise SystemExit(f"FG-TWO-HEAP setup: cuMemAlloc rc={rc}")
    return buf.value


def case(kind: str) -> int:
    rt = ctypes.CDLL(FAKE_RT)
    real = ctypes.CDLL(REAL)
    src = ctypes.create_string_buffer(PATTERN, len(PATTERN))

    if kind == "a":
        dst = ctypes.c_void_p()
        rc = rt.cudaMalloc(ctypes.byref(dst), ctypes.c_size_t(len(PATTERN)))
        print(f"FG-TWO-HEAP A cudaMalloc_rc={rc} dst={dst.value:#x}")
        rc = rt.cudaMemcpy(dst, src, ctypes.c_size_t(len(PATTERN)), H2D)
        landed = ctypes.string_at(dst.value, len(PATTERN)) == PATTERN
        print(f"FG-TWO-HEAP A cudaMemcpy_rc={rc} bytes_landed={int(landed)}")
        print("FG-TWO-HEAP A VERDICT: " + ("COPIED-CORRECTLY" if rc == 0 and landed
                                           else "WRONG"))
        return 0

    addr = _real_device_buffer(real)
    print(f"FG-TWO-HEAP B real_device_dst={addr:#x}")
    rc = rt.cudaMemcpy(ctypes.c_void_p(addr), src, ctypes.c_size_t(len(PATTERN)), H2D)
    back = ctypes.create_string_buffer(len(PATTERN))
    rb = real.cuMemcpyDtoH_v2(back, ctypes.c_ulonglong(addr), len(PATTERN))
    landed = rb == 0 and back.raw == PATTERN
    print(f"FG-TWO-HEAP B cudaMemcpy_rc={rc} readback_rc={rb} bytes_landed={int(landed)}")
    if rc != 0:
        verdict = "REFUSED"
    elif landed:
        verdict = "COPIED-CORRECTLY"
    else:
        verdict = "REPORTS-SUCCESS-WITHOUT-PRODUCING-IT"
    print(f"FG-TWO-HEAP B VERDICT: {verdict}")
    return 0


def run_child(kind: str) -> None:
    cp = subprocess.run([sys.executable, os.path.abspath(__file__), kind],
                        capture_output=True, text=True)
    for line in cp.stdout.splitlines():
        print(line)
    if cp.returncode < 0:
        print(f"FG-TWO-HEAP {kind.upper()} VERDICT: FAULTED-SIGNAL={-cp.returncode}")
    elif cp.returncode != 0:
        print(f"FG-TWO-HEAP {kind.upper()} VERDICT: EXITED-{cp.returncode}")
    else:
        for line in cp.stderr.splitlines():
            if "FG-TWO-HEAP" in line:
                print(line)


def main() -> int:
    if len(sys.argv) > 1:
        return case(sys.argv[1].lower())
    print("FG-TWO-HEAP case: A) host -> fake pool (control)")
    run_child("a")
    print("FG-TWO-HEAP case: B) host -> REAL device memory through the fake runtime")
    run_child("b")
    return 0


if __name__ == "__main__":
    sys.exit(main())
