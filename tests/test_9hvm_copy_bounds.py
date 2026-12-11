"""gpu-sim-9hvm: the fake runtime must refuse a copy it cannot serve.

Measured defect (gpu-sim-ntf6's two-heap probe): libfakegpu.so's cudaMemcpy did
a plain memcpy into any destination.  Handed a REAL device pointer (cuMemAlloc),
it accepted the call and died with a bare SIGSEGV inside memcpy -- no
attribution, no error.  The fix checks the whole [dst, dst+count) range against
the runtime's own pool and returns cudaErrorInvalidValue naming the pointer.

These arms are deliberately CPU-only: a foreign HOST pointer is just as outside
the pool as a real device pointer, and refusing it exercises the same check
without initializing CUDA in the test process.  The real-device case that
measured the fault lives in experiments/gpu-sim-9hvm/two_heap_probe.py.

The fix is DESTINATION-side (scope named in the record): a DtoH from a real
device pointer still reads foreign memory, and ToSymbol/FromSymbol are the same
class out of scope.  cudaMemcpyDefault is covered for its device-destination
arm by the GPU probe case G, and its legitimate fake->host arm by the last test
here (it must not be over-refused).
"""
import ctypes
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIB = REPO / "libfakegpu.so"
cudaErrorInvalidValue = 1
H2D, D2H, D2D = 1, 2, 3
DEFAULT = 4


def _lib():
    lib = ctypes.CDLL(str(LIB))
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.cudaMemcpy.restype = ctypes.c_int
    lib.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                    ctypes.c_int, ctypes.c_void_p]
    lib.cudaMemcpyAsync.restype = ctypes.c_int
    lib.cudaMemcpyHtoD.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.cudaMemcpyHtoD.restype = ctypes.c_int
    lib.cudaMemcpyDtoD.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.cudaMemcpyDtoD.restype = ctypes.c_int
    return lib


def _fake(lib, n):
    p = ctypes.c_void_p()
    assert lib.cudaMalloc(ctypes.byref(p), n) == 0 and p.value
    return p


def test_fake_pool_roundtrip_still_works():
    """The check must not refuse the heap it exists to serve."""
    lib = _lib()
    n = 4096
    a, b = _fake(lib, n), _fake(lib, n)
    src = ctypes.create_string_buffer(b"\x5a" * n, n)
    assert lib.cudaMemcpy(a, src, n, H2D) == 0
    assert lib.cudaMemcpyDtoD(b, a, n) == 0
    assert ctypes.string_at(b.value, n) == b"\x5a" * n
    # ... and D2H into host memory is still allowed (dst is not a device heap).
    out = ctypes.create_string_buffer(n)
    assert lib.cudaMemcpy(out, b, n, D2H) == 0
    assert out.raw == b"\x5a" * n


def test_foreign_destination_refused_not_dereferenced():
    """cudaMemcpy into a host pointer must FAIL, not write it and not fault."""
    lib = _lib()
    n = 4096
    fake = _fake(lib, n)
    src = ctypes.create_string_buffer(b"\x5a" * n, n)
    foreign = ctypes.create_string_buffer(b"\x00" * n, n)
    rc = lib.cudaMemcpy(fake, src, n, H2D)  # seed fake memory
    assert rc == 0
    rc = lib.cudaMemcpy(foreign, fake, n, H2D)
    assert rc == cudaErrorInvalidValue, f"foreign H2D dst accepted: rc={rc}"
    assert foreign.raw == b"\x00" * n, "refused copy still wrote the destination"


def test_foreign_async_destination_refused():
    lib = _lib()
    n = 4096
    fake = _fake(lib, n)
    src = ctypes.create_string_buffer(b"\x5a" * n, n)
    foreign = ctypes.create_string_buffer(b"\x00" * n, n)
    rc = lib.cudaMemcpyAsync(foreign, src, n, H2D, None)
    assert rc == cudaErrorInvalidValue, f"foreign async H2D dst accepted: rc={rc}"
    assert foreign.raw == b"\x00" * n


def test_range_overrun_refused():
    """The START is a valid pool pointer; only a whole-range check refuses this."""
    lib = _lib()
    n = 4096
    fake = _fake(lib, n)
    src = ctypes.create_string_buffer(b"\x5a" * n, n)
    rc = lib.cudaMemcpyHtoD(fake, src, ctypes.c_size_t(1 << 40))
    assert rc == cudaErrorInvalidValue, f"range overrun accepted: rc={rc}"


def test_default_fake_to_host_allowed():
    """cudaMemcpyDefault with a fake source and a CPU destination is legal D2H.

    The Default arm refuses a destination the CPU cannot write (device memory);
    a writable host destination is exactly the case that must keep working, so
    this test guards
    against over-refusal when the review's Default hole is closed.
    """
    lib = _lib()
    n = 4096
    fake = _fake(lib, n)
    src = ctypes.create_string_buffer(b"\x5a" * n, n)
    assert lib.cudaMemcpy(fake, src, n, H2D) == 0
    out = ctypes.create_string_buffer(n)
    rc = lib.cudaMemcpy(out, fake, n, DEFAULT)
    assert rc == 0, f"legal fake->host Default copy refused: rc={rc}"
    assert out.raw == b"\x5a" * n
