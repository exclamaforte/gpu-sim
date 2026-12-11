"""gpu-sim-ntf6 S1: a driver-API launch reaches an EXECUTOR by name.

The defect this guards: cuModuleGetFunction discarded the name NCCL passes and
cuLaunchKernel passed NULL to the cost resolver, so the interposer timed kernels
it never ran. gpu-sim-i46j measured the consequence (two ranks: post_send=0,
bytes_written=0, bad=1048576). These arms drive the driver API directly, so they
fail if the name is dropped again, if the pinned table is bypassed, or if an
unknown collective kernel is silently timed instead of refused.

No pytest fixture loads at import time: the library is a process-global fake
runtime, and every arm allocates and frees through it.
"""
import ctypes
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIB = REPO / "libfakegpu.so"

CUDA_SUCCESS = 0
CUDA_ERROR_INVALID_VALUE = 1
CUDA_ERROR_NOT_FOUND = 35  # shim/cuda_runtime.h: cudaErrorNotFound (matches real CUDA)


@pytest.fixture(scope="module")
def fg():
    if not LIB.exists():
        pytest.skip("libfakegpu.so not built (run make)")
    os.environ.setdefault("FAKEGPU_NUM_DEVICES", "1")
    lib = ctypes.CDLL(str(LIB))
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaMemcpyDtoH.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.cudaMemcpyDtoH.restype = ctypes.c_int
    lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    lib.cuModuleLoadData.restype = ctypes.c_int
    lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                        ctypes.c_void_p, ctypes.c_char_p]
    lib.cuModuleGetFunction.restype = ctypes.c_int
    lib.cuLaunchKernel.argtypes = [ctypes.c_void_p,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_uint, ctypes.c_void_p,
                                   ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.POINTER(ctypes.c_void_p)]
    lib.cuLaunchKernel.restype = ctypes.c_int
    lib.fg_kernel_exec_version.restype = ctypes.c_char_p
    lib.fg_kernel_exec_last_unknown.restype = ctypes.c_char_p
    lib.fg_kernel_exec_seen_count.restype = ctypes.c_int
    lib.fg_kernel_exec_seen.argtypes = [ctypes.c_int]
    lib.fg_kernel_exec_seen.restype = ctypes.c_char_p
    return lib


def _module_function(fg, name):
    module = ctypes.c_void_p()
    assert fg.cuModuleLoadData(ctypes.byref(module), ctypes.c_char_p(b"ptx")) == CUDA_SUCCESS
    fn = ctypes.c_void_p()
    assert fg.cuModuleGetFunction(ctypes.byref(fn), module, name.encode()) == CUDA_SUCCESS
    return fn


def _launch(fg, fn, params):
    n = len(params)
    arr = (ctypes.c_void_p * n)(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params])
    return fg.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, None, arr, None)


def test_pinned_table_keys_off_the_so_build_string_not_the_headers(fg):
    """The drift key is the .so's build string. The pip headers on this box say
    2.32.3 while the shipped library is 2.32.6; a header-keyed table would pass
    its drift test while testing the wrong version."""
    pinned = fg.fg_kernel_exec_version().decode()
    assert "2.32.6" in pinned, pinned
    assert "cuda13.5" in pinned, pinned


def test_probe_kernel_runs_by_name_and_its_write_is_visible(fg):
    """Name capture -> parameter decode -> writes device memory -> cuMemcpyDtoH
    sees it. This is the whole of S1: the path, proved end to end."""
    fn = _module_function(fg, "fg_probe_kernel")
    n_floats = 1024
    dev = ctypes.c_void_p()
    assert fg.cudaMalloc(ctypes.byref(dev), n_floats * 4) == CUDA_SUCCESS
    value = ctypes.c_int32(7)
    count = ctypes.c_uint64(n_floats)
    assert _launch(fg, fn, [value, dev, count]) == CUDA_SUCCESS
    out = (ctypes.c_float * n_floats)()
    assert fg.cudaMemcpyDtoH(out, dev, n_floats * 4) == CUDA_SUCCESS
    assert set(out) == {7.0}, "the kernel's write never reached device memory"
    fg.cudaFree(dev)


def test_unknown_collective_kernel_is_recorded_by_default_and_refused_when_strict(
        fg, monkeypatch):
    """TWO modes, because NCCL launches variant kernels: an unknown name must be
    DISCOVERABLE (recorded + named on stderr, launch still succeeds as today) so an
    incomplete table cannot masquerade as a broken design; and it must FAIL under
    FAKEGPU_KERNELEXEC_STRICT=1, because a timed no-op answers wrong while looking
    fine. The drift test and the acceptance arm run strict; exploration does not."""
    fn = _module_function(fg, "ncclDevKernel_Bogus_f32_RING24")
    value = ctypes.c_int32(0)

    monkeypatch.delenv("FAKEGPU_KERNELEXEC_STRICT", raising=False)
    assert _launch(fg, fn, [value]) == CUDA_SUCCESS
    seen = [fg.fg_kernel_exec_seen(i).decode() for i in range(fg.fg_kernel_exec_seen_count())]
    assert "ncclDevKernel_Bogus_f32_RING24" in seen

    monkeypatch.setenv("FAKEGPU_KERNELEXEC_STRICT", "1")
    assert _launch(fg, fn, [value]) == CUDA_ERROR_NOT_FOUND
    assert fg.fg_kernel_exec_last_unknown() == b"ncclDevKernel_Bogus_f32_RING24"


def test_probe_kernel_refuses_a_host_pointer(fg):
    """A launch parameter is not a licence to write the test process's memory."""
    fn = _module_function(fg, "fg_probe_kernel")
    host = (ctypes.c_float * 16)()
    value = ctypes.c_int32(1)
    count = ctypes.c_uint64(16)
    rc = _launch(fg, fn, [value, ctypes.cast(host, ctypes.c_void_p), count])
    assert rc == CUDA_ERROR_INVALID_VALUE, rc
    assert set(host) == {0.0}, "the probe wrote host memory it was told to refuse"


def test_a_non_collective_name_keeps_the_timing_only_behaviour(fg):
    """Other libraries' kernels are not ours to execute or refuse: the launch
    must still succeed (timing only), or every torch kernel in the simulation
    would start failing."""
    fn = _module_function(fg, "cutlass_something_else")
    assert _launch(fg, fn, [ctypes.c_int32(0)]) == CUDA_SUCCESS
