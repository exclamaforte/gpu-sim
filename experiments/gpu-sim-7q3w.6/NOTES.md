# gpu-sim-7q3w.6 — GDR/dmabuf registration for fake-runtime memory

## The defect (measured, before the change)

`src/fakecuda.c` exported `cuMemGetHandleForAddressRange` and answered
`CUDA_SUCCESS` while writing **nothing** into the caller's handle.  A caller read
an uninitialised `int` as an fd.  The ibverbs shim's
`fakeib_dmabuf_registrations` counter could therefore never move honestly for a
real fd, and the 7q3w.3 arm compensated by asserting the counter stays **0**
("not reachable on this box").  Honest, but the path was never exercised at all:
the model had no idea what a dmabuf *is*.

## What changed

1. `src/fakegpu_pool.c` — each device pool is now a **memfd-backed arena**
   (`memfd_create` + `ftruncate` + `mmap(MAP_SHARED)`), same addresses and same
   bump allocator.  Anonymous mapping remains as the fallback (export then
   refuses, honestly).  Two helpers:
   * `fg_pool_dmabuf_fd(ptr, len, &fd, &off)` — dup of the arena's memfd + the
     file offset of the range;
   * `fg_pool_offset_for_fd(fd, iova, len, &off)` — matches an fd back to an
     arena by `fstat` (st_dev/st_ino), so a caller-supplied `offset` is never
     trusted (NCCL passes 0).
2. `src/fakecuda.c` — `cuMemGetHandleForAddressRange` writes a **real fd** into
   `*(int*)handle` for `CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD`, and returns
   `CUDA_ERROR_INVALID_VALUE` for a range that is not device memory.  No more
   success-with-no-handle.
3. `experiments/gpu-sim-7q3w.3/ibverbs_shim.c` — `ibv_reg_dmabuf_mr`:
   * `fd < 0` is still NCCL's capability **probe**: `EBADF`, attempts only;
   * otherwise resolve the real file offset, `mmap` the fd, **memcmp the mapping
     against the iova** (an fd for other memory is refused without counting),
     and build the MR **over the mapping** — so a transfer through the MR moves
     the dmabuf's bytes, not a copy;
   * `ibv_dereg_mr` unmaps it.

## Evidence (CPU, reproducible)

`tests/test_7q3w6_dmabuf_contract.py` (gate) and
`experiments/gpu-sim-7q3w.6/run_cpu.sh` (by hand) drive the same program:
export → register → alias both ways → byte-identical transfer → two refusals.
Result: `RESULT: PASS (0 failures)`, 12 assertions, including

    export writes a real fd -- rc=0 fd=4
    export refuses non-device memory -- rc=1 fd=-1
    fd<0 probe: counted as attempt, not registration -- attempts 0->1 regs 0->0
    exported fd registers (counter moves once) -- attempts +1 regs +1
    write through device pointer is visible through the MR -- map[0]=0xa5
    transfer through the MR is byte-identical
    an fd for other memory refuses, no registration counted -- attempts +1 regs +0

## What this does NOT show (the honest limit)

NCCL still never holds a real fd, so the 7q3w.3 arm's `registrations == 0`
assertion is unchanged.  The reason is not the counter any more: NCCL calls the
**real** libcuda for the driver API (deliberately — the fake driver fails NCCL's
`cuDriverGetVersion` init check), and the real driver cannot export a dma-buf for
memory the fake runtime allocated.  Taking the NCCL path needs a fake driver
that serves NCCL's init surface **and** shares the runtime's pool; that is a
driver-surface project, filed as **gpu-sim-c6q1** ("Bridge the fake runtime's
driver-entry surface so NCCL's dmabuf registration is OURS"), which blocks
gpu-sim-7q3w's closure.  It is filed, not implied: an earlier draft of this line
said "filed separately" while no such bead existed, and the reviewer was right
to refuse a record that cites a bead it never filed.

The CPU program uses `libfakecuda.so` alone (driver + pool in one library) as a
self-consistent model; the arm keeps the real driver and therefore keeps its
"NOT EXERCISED" predicate.

## The NCCL-level mechanism (found while trying to run the arm)

NCCL v2.32.6 does not `dlsym` the driver: every driver function is loaded through
`cudaGetDriverEntryPointByVersion()` **on the runtime** (`src/misc/cudawrap.cc`,
`LOAD_SYM(cuMemGetHandleForAddressRange, 11070, 1)` included).  That makes the
fake RUNTIME the single place a dmabuf-capable driver could be injected — and
our runtime does not implement `cudaGetDriverEntryPoint*`, `cudaDriverGetVersion`
or `cudaRuntimeGetVersion` (the real libcudart exports all of them).  So today
NCCL's `cuMemGetHandleForAddressRange` is the real driver's, which refuses fake
memory; that is why the arm's registration count stays 0.  This is the concrete
bridge for a follow-up: implement the driver-entry-point API in the fake runtime
and answer it with the pool's export, and NCCL's GDR path becomes ours.

## The arm itself is currently red on unmodified main (not this bead)

`bash experiments/gpu-sim-7q3w.3/gpu_arm.sh` fails on **main with no changes**
(17 assertions, `ARM_RC=1`) with `misc/cudawrap.cc:370 (initOnceFunc) NCCL WARN
Cuda failure 'no CUDA-capable device is detected'`; the recorded good
`output.log` has **0** occurrences of that message and is dated Nov 22.  The
same 17 failures reproduce from this worktree, so the arm breakage predates this
bead and is environmental (driver/runtime/libnccl change).  Baseline log:
`.lab/tmp/7q3w6_arm_main_baseline.log`.  Until it is fixed, no arm-level
dmabuf evidence is obtainable — which is why this bead's claim is the model
contract, pinned by `tests/test_7q3w6_dmabuf_contract.py`, and not a green arm.
