# Interposer model semantics (gpu-sim-ntf6)

What the CUDA forwarder and the kernel executor *model*, and what they do not.
Every claim here has a control that fails when the claim is false; the controls
are in `experiments/gpu-sim-ntf6/` and run by `run.sh`.

## 1. An intercepted launch is stream-synchronous

An intercepted launch (`cuLaunchKernel`, `cuLaunchKernelEx`, and their `_ptsz`
siblings) reads the launch's arguments -- NCCL's `ncclDevKernelArgs`, the
`ncclKernelComm` it points at, and the per-peer connections -- **on the launch's
own stream**, after synchronising that stream. It therefore sees the effects of
all prior work on that stream, which is what a kernel launched there would see.

**Not modelled: overlap.** Work queued on *other* streams is not awaited and not
observed. A copy pending on stream B is invisible to a launch on stream A, even
though a real device could have ordered the two through events. This is a timing
claim, not a numerics one: the values a launch reads are the values its stream
had produced, and no attempt is made to reproduce real overlap.

Control: `stream_order_probe.c`
* phase A -- a copy queued on S, read on S, is visible;
* phase B -- a copy *pending* on S1 (held behind a host callback) is NOT visible
  to a launch on S2, and that launch returns in ~1 ms. If it saw the copy, or if
  it blocked waiting for S1, the implementation would be a device-wide flush;
* phase C -- after the stream settles, the same read sees the copy.

A device-wide flush would be worse than a performance bug: it would make a
deadlock look like correctness, because every read would wait for the whole
device to quiesce.

## 2. The wait is bounded and announced

The synchronise has no timeout, so a stream that cannot progress would hang the
application *inside this library* and look exactly like a NCCL deadlock. The
interposer therefore watches its own wait: after 5 s it prints

    FG-KERNEL-SYNC-SLOW: the INTERPOSER (not NCCL) has been waiting 5 s for
    launch <name> on stream <stream>; the launch is stream-synchronous by design

and keeps waiting (abandoning the wait would forward a launch whose inputs were
never read, i.e. answer wrong while looking fine). The message names the
interposer on purpose: a reader who finds this line must not go looking for a
NCCL bug.

Control: `stream_order_probe.c` phase D -- a launch on a stream held behind a
host callback for 7 s must produce that exact warning, must say INTERPOSER, and
must still complete correctly once the stream is released.

## 3. Device memory is read through the driver, not behind it

NCCL launches with the `CU_LAUNCH_PARAM_BUFFER` form, so the kernel's arguments
are a device-memory structure, not `kernelParams`. The executor reads them with
`cuMemcpyDtoH`, resolved from the real driver **by absolute path** -- the name
`libcuda.so.1` is this library's own shadow install, and `RTLD_DEFAULT` resolves
to the fake runtime, which memcpy's its own host-backed pool and faults on a real
device address. Both of those mistakes produced crashes before they produced
this sentence.

Fake-pool memory (the simulation's own device) is host memory by construction and
is read directly; that is what lets the unit tests run without a driver.

## 4. Names are compared in the form NCCL passes them

NCCL's collective kernels are template instantiations, so the symbol that
arrives is **mangled**:

    _Z32ncclDevKernel_AllReduce_f32_RING24ncclDevKernelArgsStorageILm4096EE

Recognition parses the mangle (`_Z<len><identifier>`, identifier of exactly that
length starting with `ncclDevKernel_`) rather than searching for the substring,
so another library's symbol cannot claim to be a collective. Getting this wrong
is not cosmetic: with the unmangled prefix only, an unknown collective under
`FAKEGPU_KERNELEXEC_STRICT=1` was answered `NOT_OURS` and handed to the **real
driver**, which is the one outcome that mode exists to prevent.

## 5. Strict and exploration modes

* `FAKEGPU_KERNELEXEC_STRICT=1` (drift test, acceptance arm): an unrecognised
  collective name, or a launch whose arguments cannot be decoded, is **refused**
  (`cudaErrorNotFound` / `cudaErrorInvalidValue`) and named via
  `fg_kernel_exec_last_unknown()`.
* default (exploration): the name is recorded (`FG-KERNEL-SEEN`) and the launch
  proceeds as before. This is how the kernel table is discovered; a missing entry
  must be discoverable from a run log rather than fatal at the first launch.

## 6. Cost parity

A launch this library did not execute keeps the NULL name the cost resolver has
always been given; only EXECUTED kernels hand their name to
`fg_simulate_kernel_resolved`. Handing every library's kernel name to the cost
model would silently re-key launches this work has no business touching.
