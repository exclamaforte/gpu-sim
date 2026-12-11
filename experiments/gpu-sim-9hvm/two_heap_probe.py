#!/usr/bin/env python3
"""gpu-sim-9hvm: does the fake runtime refuse a copy it cannot serve?

The defect (measured on gpu-sim-ntf6's two-heap arm): libfakegpu.so's cudaMemcpy
did a plain memcpy into any destination.  Handed a REAL device pointer (from the
real driver's cuMemAlloc -- NCCL's device comm lives in that heap), it reported
rc=0 and died with a bare SIGSEGV inside memcpy: no attribution, no error, the
process gone.  The fix is a range check against the runtime's own pool before the
dereference, returning cudaErrorInvalidValue and naming the pointer.

This probe runs every case in its OWN child process, so a fault is a measurement
rather than a dead experiment.  Verdicts the run.sh asserts:

  A host -> fake pool (cudaMemcpy)              COPIED-CORRECTLY
  B host -> REAL device (cudaMemcpy)            REFUSED   (rc!=0, nothing landed)
  C pool start + 1 TiB count (range overrun)    REFUSED   (the range, not just the start)
  D host -> REAL device (cudaMemcpyAsync)       REFUSED
  E fake -> fake (cudaMemcpyDtoD)               COPIED-CORRECTLY  (no over-refusal)
  F fake -> host (cudaMemcpyDefault)            COPIED-CORRECTLY  (D2H stays legal)
  G fake -> REAL device (cudaMemcpyDefault)     REFUSED   (the reviewed Default hole)

The fix is DESTINATION-side: it refuses a destination outside the pool that
it cannot serve.  A DtoH from a real device pointer still reads foreign
memory, and cudaMemcpyToSymbol/FromSymbol are the same class out of scope.

B and D need a real device.  On the CPU-only gate host there is none, so they
fall back to a foreign HOST pointer and say so (`dst_kind=host-fallback`); the
refusal is about pool membership, which is the same property, and the committed
GPU-host artifact shows `dst_kind=real-device`.  G cannot be faked on a CPU
host (a mapped host destination is exactly what must stay legal in default
mode), so it reports `UNAVAILABLE` there and the GPU-host run asserts REFUSED.
The probe never silently skips: it prints which destination it used.

    python3 experiments/gpu-sim-9hvm/two_heap_probe.py          # all cases
    python3 experiments/gpu-sim-9hvm/two_heap_probe.py b        # one case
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
D2D = 3
DEFAULT = 4


def _real_driver():
    try:
        return ctypes.CDLL(REAL)
    except OSError:
        return None


def _real_device_buffer(real, nbytes):
    """(address, 'real-device') or (None, 'unavailable') -- never raises."""
    if real is None:
        return None, "unavailable"
    try:
        if real.cuInit(0) != 0:
            return None, "unavailable"
        dev = ctypes.c_int()
        if real.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None, "unavailable"
        ctx = ctypes.c_void_p()
        if real.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) != 0:
            return None, "unavailable"
        buf = ctypes.c_ulonglong()
        if real.cuMemAlloc_v2(ctypes.byref(buf), nbytes) != 0:
            return None, "unavailable"
        return buf.value, "real-device"
    except (OSError, AttributeError):
        return None, "unavailable"


def _fake_pool_buffer(rt, nbytes):
    dst = ctypes.c_void_p()
    rc = rt.cudaMalloc(ctypes.byref(dst), ctypes.c_size_t(nbytes))
    if rc != 0 or not dst.value:
        raise SystemExit(f"FG-9HVM setup: cudaMalloc rc={rc}")
    return dst


def case(kind: str) -> int:
    rt = ctypes.CDLL(FAKE_RT)
    src = ctypes.create_string_buffer(PATTERN, len(PATTERN))

    if kind == "a":
        dst = _fake_pool_buffer(rt, len(PATTERN))
        rc = rt.cudaMemcpy(dst, src, ctypes.c_size_t(len(PATTERN)), H2D)
        landed = ctypes.string_at(dst.value, len(PATTERN)) == PATTERN
        print(f"FG-9HVM A cudaMemcpy_rc={rc} bytes_landed={int(landed)}")
        print("FG-9HVM A VERDICT: " + ("COPIED-CORRECTLY" if rc == 0 and landed
                                        else "WRONG"))
        return 0

    if kind == "b":
        real = _real_driver()
        addr, dst_kind = _real_device_buffer(real, len(PATTERN))
        if addr is None:
            host = ctypes.create_string_buffer(b"\x00" * len(PATTERN), len(PATTERN))
            addr, dst_kind = ctypes.addressof(host), "host-fallback"
        print(f"FG-9HVM B dst_kind={dst_kind} foreign_dst={addr:#x}")
        rc = rt.cudaMemcpy(ctypes.c_void_p(addr), src, ctypes.c_size_t(len(PATTERN)), H2D)
        if dst_kind == "real-device":
            back = ctypes.create_string_buffer(len(PATTERN))
            rb = real.cuMemcpyDtoH_v2(back, ctypes.c_ulonglong(addr), len(PATTERN))
            landed = rb == 0 and back.raw == PATTERN
        else:
            rb, landed = -1, host.raw == PATTERN
        print(f"FG-9HVM B cudaMemcpy_rc={rc} readback_rc={rb} bytes_landed={int(landed)}")
        if rc != 0:
            verdict = "REFUSED"
        elif landed:
            verdict = "COPIED-CORRECTLY"
        else:
            verdict = "REPORTS-SUCCESS-WITHOUT-PRODUCING-IT"
        print(f"FG-9HVM B VERDICT: {verdict}")
        return 0

    if kind == "c":
        # The start IS in the pool; only a range check can refuse this before
        # memcpy runs off the end.  1 TiB cannot fit in the pool by construction.
        dst = _fake_pool_buffer(rt, len(PATTERN))
        big = 1 << 40
        rc = rt.cudaMemcpyHtoD(dst, src, ctypes.c_size_t(big))
        print(f"FG-9HVM C pool_start={dst.value:#x} count={big} cudaMemcpyHtoD_rc={rc}")
        print("FG-9HVM C VERDICT: " + ("REFUSED" if rc != 0 else "ACCEPTED"))
        return 0

    if kind == "d":
        real = _real_driver()
        addr, dst_kind = _real_device_buffer(real, len(PATTERN))
        if addr is None:
            host = ctypes.create_string_buffer(b"\x00" * len(PATTERN), len(PATTERN))
            addr, dst_kind = ctypes.addressof(host), "host-fallback"
        print(f"FG-9HVM D dst_kind={dst_kind} foreign_dst={addr:#x}")
        rc = rt.cudaMemcpyAsync(ctypes.c_void_p(addr), src,
                                ctypes.c_size_t(len(PATTERN)), H2D, None)
        print(f"FG-9HVM D cudaMemcpyAsync_rc={rc}")
        print("FG-9HVM D VERDICT: " + ("REFUSED" if rc != 0 else "ACCEPTED"))
        return 0

    if kind == "e":
        a = _fake_pool_buffer(rt, len(PATTERN))
        b = _fake_pool_buffer(rt, len(PATTERN))
        rc1 = rt.cudaMemcpy(a, src, ctypes.c_size_t(len(PATTERN)), H2D)
        rc2 = rt.cudaMemcpyDtoD(b, a, ctypes.c_size_t(len(PATTERN)))
        landed = ctypes.string_at(b.value, len(PATTERN)) == PATTERN
        print(f"FG-9HVM E h2d_rc={rc1} d2d_rc={rc2} bytes_landed={int(landed)}")
        print("FG-9HVM E VERDICT: " + ("COPIED-CORRECTLY" if rc1 == 0 and rc2 == 0 and landed
                                        else "WRONG"))
        return 0

    if kind == "f":
        # cudaMemcpyDefault with a fake SOURCE and a CPU destination is the
        # legitimate D2H case; the rework must not over-refuse it.
        dst = _fake_pool_buffer(rt, len(PATTERN))
        rc1 = rt.cudaMemcpy(dst, src, ctypes.c_size_t(len(PATTERN)), H2D)
        out = ctypes.create_string_buffer(len(PATTERN))
        rc2 = rt.cudaMemcpy(out, dst, ctypes.c_size_t(len(PATTERN)), DEFAULT)
        landed = out.raw == PATTERN
        print(f"FG-9HVM F h2d_rc={rc1} default_d2h_rc={rc2} bytes_landed={int(landed)}")
        print("FG-9HVM F VERDICT: " + ("COPIED-CORRECTLY" if rc1 == 0 and rc2 == 0 and landed
                                       else "WRONG"))
        return 0

    if kind == "g":
        # The reviewed Default hole: a fake device source copied to REAL device
        # memory.  The kernel refuses CPU access to it (process_vm_writev
        # returns EFAULT), so the runtime must refuse it before memcpy.  On a
        # CPU-only host there is no device
        # memory to point at and a host destination MUST stay legal, so this arm
        # reports UNAVAILABLE (never a pass).
        real = _real_driver()
        addr, dst_kind = _real_device_buffer(real, len(PATTERN))
        if addr is None:
            print("FG-9HVM G dst_kind=unavailable (no real device; Default device-"
                  "destination arm not exercisable on this host)")
            print("FG-9HVM G VERDICT: UNAVAILABLE")
            return 0
        fake = _fake_pool_buffer(rt, len(PATTERN))
        rc0 = rt.cudaMemcpy(fake, src, ctypes.c_size_t(len(PATTERN)), H2D)
        print(f"FG-9HVM G dst_kind={dst_kind} foreign_dst={addr:#x}")
        rc = rt.cudaMemcpy(ctypes.c_void_p(addr), fake, ctypes.c_size_t(len(PATTERN)), DEFAULT)
        back = ctypes.create_string_buffer(len(PATTERN))
        rb = real.cuMemcpyDtoH_v2(back, ctypes.c_ulonglong(addr), len(PATTERN))
        landed = rb == 0 and back.raw == PATTERN
        print(f"FG-9HVM G h2d_rc={rc0} cudaMemcpyDefault_rc={rc} readback_rc={rb} "
              f"bytes_landed={int(landed)}")
        if rc != 0 and not landed:
            verdict = "REFUSED"
        elif landed:
            verdict = "COPIED-CORRECTLY"
        else:
            verdict = "REPORTS-SUCCESS-WITHOUT-PRODUCING-IT"
        print(f"FG-9HVM G VERDICT: {verdict}")
        return 0

    raise SystemExit(f"usage: {sys.argv[0]} [a|b|c|d|e|f|g]")


def run_child(kind: str) -> None:
    cp = subprocess.run([sys.executable, os.path.abspath(__file__), kind],
                        capture_output=True, text=True)
    for line in cp.stdout.splitlines():
        print(line)
    # The refusal line names the pointer; that is evidence, so echo it too.
    for line in cp.stderr.splitlines():
        if "FG-9HVM" in line or "FG-RT-COPY-REFUSED" in line:
            print(f"stderr | {line}")
    if cp.returncode < 0:
        print(f"FG-9HVM {kind.upper()} VERDICT: FAULTED-SIGNAL={-cp.returncode}")
    elif cp.returncode != 0:
        print(f"FG-9HVM {kind.upper()} VERDICT: EXITED-{cp.returncode}")


def main() -> int:
    if len(sys.argv) > 1:
        return case(sys.argv[1].lower())
    for kind, what in (("a", "host -> fake pool (control)"),
                       ("b", "host -> REAL device memory (the measured defect)"),
                       ("c", "fake pool start + 1 TiB count (range overrun)"),
                       ("d", "host -> REAL device memory, cudaMemcpyAsync"),
                       ("e", "fake -> fake DtoD (no over-refusal)"),
                       ("f", "fake -> host, cudaMemcpyDefault (D2H stays legal)"),
                       ("g", "fake -> REAL device, cudaMemcpyDefault (review item 4)")):
        print(f"FG-9HVM case: {kind.upper()}) {what}")
        run_child(kind)
    return 0


if __name__ == "__main__":
    sys.exit(main())
