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


# The layout below is the MEASURED one, not a guess: every offset comes from
# experiments/gpu-sim-ntf6/nccl_layout_probe.cc compiled against the pinned
# source (v2.32.6-1). A test that invented its own idea of the struct would
# pass while the executor read the wrong bytes.
_KERNEL_ARGS_COMM = 0        # struct ncclDevKernelArgs.comm
_KERNEL_ARGS_MASK = 8        # ... .channelMask
_COMM_RANK = 0
_COMM_NRANKS = 4
_COMM_BUFFSIZES = 16         # int[NCCL_NUM_PROTOCOLS]
_COMM_CHANNELS = 56          # struct ncclDevChannel*
_CHANNEL_SIZE = 400

M_BOGUS = ("_Z32ncclDevKernel_Bogus_f32_RING24"
           "24ncclDevKernelArgsStorageILm4096EE")


def _fake_launch_args(fg, nranks=1, channels=1):
    """A fake-pool kernel-argument block plus the comm it points at, in the form
    NCCL really uses (a param BUFFER, not kernelParams)."""
    import struct

    blob = ctypes.c_void_p()
    comm = ctypes.c_void_p()
    chans = ctypes.c_void_p()
    assert fg.cudaMalloc(ctypes.byref(blob), 4096) == CUDA_SUCCESS
    assert fg.cudaMalloc(ctypes.byref(comm), 256) == CUDA_SUCCESS
    assert fg.cudaMalloc(ctypes.byref(chans), _CHANNEL_SIZE * channels) == CUDA_SUCCESS
    # device memory of the fake pool is host memory by construction, which is
    # exactly why the executor can read it without a driver.
    ctypes.memmove(comm.value, struct.pack("<ii", 0, nranks) + b"\0" * 8, 16)
    ctypes.memmove(comm.value + _COMM_BUFFSIZES,
                   struct.pack("<iii", 524288, 4915200, 4194304), 12)
    ctypes.memmove(comm.value + _COMM_CHANNELS, struct.pack("<Q", chans.value), 8)
    ctypes.memmove(blob.value + _KERNEL_ARGS_COMM, struct.pack("<Q", comm.value), 8)
    ctypes.memmove(blob.value + _KERNEL_ARGS_MASK,
                   struct.pack("<Q", (1 << channels) - 1), 8)
    return blob, comm, chans


def _launch_with_buffer(fg, fn, blob):
    """cuLaunchKernel's CU_LAUNCH_PARAM_BUFFER form: the one NCCL uses
    (src/enqueue/enqueue.cc:1963), and the one that made kernelParams NULL on
    every launch this bead exists for."""
    size = ctypes.c_size_t(4096)
    extra = (ctypes.c_void_p * 5)(
        ctypes.c_void_p(1), ctypes.c_void_p(blob.value),
        ctypes.c_void_p(2), ctypes.cast(ctypes.byref(size), ctypes.c_void_p),
        ctypes.c_void_p(0))
    return fg.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, None, None, extra)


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
    name = "ncclDevKernel_Bogus_f32_RING24"
    fn = _module_function(fg, name)
    blob, comm, chans = _fake_launch_args(fg)

    monkeypatch.delenv("FAKEGPU_KERNELEXEC_STRICT", raising=False)
    assert _launch_with_buffer(fg, fn, blob) == CUDA_SUCCESS
    seen = [fg.fg_kernel_exec_seen(i).decode() for i in range(fg.fg_kernel_exec_seen_count())]
    assert name in seen

    monkeypatch.setenv("FAKEGPU_KERNELEXEC_STRICT", "1")
    assert _launch_with_buffer(fg, fn, blob) == CUDA_ERROR_NOT_FOUND
    assert fg.fg_kernel_exec_last_unknown() == name.encode()


def test_probe_kernel_refuses_a_host_pointer(fg):
    """A launch parameter is not a licence to write the test process's memory."""
    fn = _module_function(fg, "fg_probe_kernel")
    host = (ctypes.c_float * 16)()
    value = ctypes.c_int32(1)
    count = ctypes.c_uint64(16)
    rc = _launch(fg, fn, [value, ctypes.cast(host, ctypes.c_void_p), count])
    assert rc == CUDA_ERROR_INVALID_VALUE, rc
    assert set(host) == {0.0}, "the probe wrote host memory it was told to refuse"


def test_the_name_nccl_actually_passes_is_recognised(fg, monkeypatch):
    """THE FAILS-OPEN BUG (reviewer, 2026-12-11). NCCL's kernel is a template
    instantiation, so the name that arrives is MANGLED:
      _Z32ncclDevKernel_AllReduce_f32_RING24ncclDevKernelArgsStorageILm4096EE
    A strncmp against the unmangled prefix missed it, the executor answered
    NOT_OURS, and under strict -- the mode whose entire purpose is to refuse
    what it does not understand -- the REAL driver was handed the launch. This
    test launches exactly that shape; a strict test that only ever sees
    unmangled names tests the wrong string."""
    fn = _module_function(fg, M_BOGUS)
    blob, comm, chans = _fake_launch_args(fg)

    monkeypatch.setenv("FAKEGPU_KERNELEXEC_STRICT", "1")
    assert _launch_with_buffer(fg, fn, blob) == CUDA_ERROR_NOT_FOUND, \
        "a mangled collective was NOT refused under strict: it reached the real driver"
    assert fg.fg_kernel_exec_last_unknown() == M_BOGUS.encode()

    monkeypatch.delenv("FAKEGPU_KERNELEXEC_STRICT", raising=False)
    assert _launch_with_buffer(fg, fn, blob) == CUDA_SUCCESS
    seen = [fg.fg_kernel_exec_seen(i).decode() for i in range(fg.fg_kernel_exec_seen_count())]
    assert M_BOGUS in seen


def test_a_mangled_lookalike_is_not_claimed_by_the_prefix(fg, monkeypatch):
    """Recognition is a parsed mangle, not a strstr: another library's symbol
    that merely contains the text must keep the timing-only behaviour even under
    strict, or every torch kernel with a similar substring would start failing."""
    fn = _module_function(fg, "_Z13not_nccl_x_at_all")
    monkeypatch.setenv("FAKEGPU_KERNELEXEC_STRICT", "1")
    assert _launch(fg, fn, [ctypes.c_int32(0)]) == CUDA_SUCCESS


def test_strict_refuses_a_collective_whose_arguments_cannot_be_decoded(fg, monkeypatch):
    """Names are not enough: a launch whose argument block is absent cannot be
    executed, and under strict it must be REFUSED rather than forwarded -- the
    dangerous case is a real driver running a NCCL kernel against addresses it
    was never given."""
    fn = _module_function(fg, M_BOGUS)
    monkeypatch.setenv("FAKEGPU_KERNELEXEC_STRICT", "1")
    assert _launch(fg, fn, [ctypes.c_int32(0)]) == CUDA_ERROR_INVALID_VALUE
    assert fg.fg_kernel_exec_last_unknown() == M_BOGUS.encode()


def test_a_non_collective_name_keeps_the_timing_only_behaviour(fg):
    """Other libraries' kernels are not ours to execute or refuse: the launch
    must still succeed (timing only), or every torch kernel in the simulation
    would start failing."""
    fn = _module_function(fg, "cutlass_something_else")
    assert _launch(fg, fn, [ctypes.c_int32(0)]) == CUDA_SUCCESS
