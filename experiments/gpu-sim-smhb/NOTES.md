# gpu-sim-smhb -- NCCL's GDR/dmabuf export: what is OURS, and the wall

State: **partial, measured**, not a green arm. Acceptance 1-3 are unmet on this
NCCL build with a cause that is not a bug in our code; see "Verdict".

## What the bead asked

1. The NCCL_DEBUG=INFO line naming the GDR/dmabuf path is in the arm log.
2. The registration counter is > 0 for memory allocated by the fake runtime
   (asserted, not printed).
3. A transfer through that registered MR is byte-identical to the source.

## Mechanism correction (measured, not assumed)

7q3w.6's NOTES say NCCL "loads every driver function through
cudaGetDriverEntryPointByVersion on the runtime". That is **false for this
wheel**, and the correction changes the shape of the work:

* `libnccl.so.2` (v2.32.6-1, sha256 ea1c4825918f5eb4) has **no libcudart
  dependency** (`readelf -d`: libpthread/librt/libdl/libstdc++/libm/libgcc_s/
  libc only) and no undefined `cuda*` symbols. `nm` shows **local** symbols
  `t cudaGetDriverEntryPointByVersion`, `t cudaMalloc`, `t cudaGetDevice`, and
  `strings` shows a `libcudart_static_<sha>` table: **NCCL embeds static
  cudart**.
* The runtime's request log (`SMHB_REQ`) contains **only the arm's own asks**
  while NCCL init issues ~30 driver asks; those arrive in the fake DRIVER's
  log as `cuGetProcAddress`. So NCCL's driver entry points come from the
  **driver**, never from our runtime.

Consequence: the bead's "fake-runtime cudaGetDriverEntryPoint* forwarding" is
the **app-facing half** (implemented and proven below); NCCL's half is the
**fake-driver surface** (also the bead's words: "fake-driver init surface").

## Implemented

### Runtime half (ours, proven at arm level)

* `src/fakegpu_driverentry.c`: exports `cudaGetDriverEntryPoint`,
  `cudaGetDriverEntryPointByVersion`, `cudaDriverGetVersion`,
  `cudaRuntimeGetVersion`. Self-answers the pool-owning symbols
  (`cuMemGetHandleForAddressRange` via `fg_pool_dmabuf_fd`; `cuMemAlloc/Free`,
  `cuMemAllocHost`, copies, `cuMemsetD8*`), forwards everything else to
  `$FAKEGPU_DRIVER_DSO`, and logs one line per ask:
  `SMHB_REQ fn=<get|getver> symbol=... ver=... source=<self|driver|none> supported=<0|1>`
  plus `SMHB_DRIVER` / `SMHB_INIT` lines to stderr and
  `$FAKEGPU_DRIVER_REQ_LOG`.
* `experiments/gpu-sim-smhb/entrypoint_smoke.c` (11 assertions, direct run):
  `cudaMalloc` -> ask -> `cuMemGetHandleForAddressRange` answered
  `source=self` -> export of THAT memory -> real fd (fstat 268435456 bytes =
  the pool arena) -> unknown symbol refused (`ptr=NULL supported=0`).

### Driver half (ours, each step forced by a measurement)

`src/fakecuda.c`:

* `cuGetErrorString` / `cuGetErrorName`: NCCL's `cudaPfnFuncLoader` asks both
  with `ignore=0`; without them init dies at cudawrap.cc:370
  `Cuda failure 'named symbol not found'`.
* `cuGetExportTable` serves **the REAL driver's** tables (device
  `/usr/lib/libcuda.so.1`) loaded with `dlmopen(LM_ID_NEWLM)` -- a private
  namespace. Two measured recursion sources closed: the old by-name
  `dlopen("libcuda.so.1")` resolved through LD_LIBRARY_PATH to the fake itself
  (130k uuid lines, rank rc=139), and RTLD_GLOBAL scope let the real driver's
  table calls bind back to the fake.
* Device/context **identity** delegates to the real driver
  (`fc_delegate_names`): cudart validates its device/context handles against
  the real tables, and model-owned handles made it fail 3
  (`initialization error`) or 103 (`integrity checks failed`).
* `cuDeviceGetAttribute`: real values, with two deliberate overrides --
  `CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` and `..._DMA_BUF_MMAP_SUPPORTED`
  forced to 1, because NCCL arms its dmabuf path only when they say 1
  (init.cc:`dmaBufSupported`, misc/gdrwrap.cc:`ncclGdrDmaBufSupported`) and
  the pool CAN export a real memfd (7q3w.6).
* `cuGetProcAddress`: names it does not model are delegated to the real
  driver (cudart needs `cuLibraryLoadData` and friends; a refusal is a failed
  init). `GPUSIM_DELEGATE_ALL=1` delegates everything except the pool set
  (used to test what cudart validates). `GPUSIM_EXPORT_REFUSE=1` is the
  negative control for the pool export.

### The arm

`experiments/gpu-sim-smhb/nccl/{nccl_gdr_arm.c,run_nccl_gdr_arm.sh}`: two
ranks in UTS namespaces, real NCCL v2.32.6, the 7q3w.3 ibverbs shim
**unmodified**, fake runtime (`libcudart.so.13` -> `libfakegpu.so`) and the
hybrid fake driver (`libcuda.so.1` -> `libfakecuda.so`). Asserts the NCCL
`DMA-BUF` INFO line, the driver-side export call, the shim's
`dmabuf_registrations`, the p2p byte-identity, and the runtime request log.

## Measured results

| configuration | cudart used | init result |
|---|---|---|
| hybrid fake driver + REAL driver tables | system libcudart 13.3.29 (dynamic) | **FULL init**: `cudaGetDeviceCount -> 0` n=1, `cudaSetDevice -> 0`, `cudaMalloc -> 0` (pool 0x700000000000) |
| hybrid fake driver + real tables | NCCL's embedded cudart (13.0) | **103** `Cuda failure 'integrity checks failed'` at cudawrap.cc:370, after all SEVEN real export tables were served |
| same with `GPUSIM_DELEGATE_ALL=1` (every resolved pointer is the real driver's) | NCCL's embedded cudart | still **103** -- so it is not a pointer-identity check |
| REAL driver (7q3w.3 record) | NCCL's embedded cudart | init passes |

Disassembly of the system `libcudart.so.13.3.29`: the code that returns 103
is an HMAC-style verification (0x5c pad loop, XOR-fold compare against a
32-byte value at +0x20) -- an NVIDIA-signed **software-validity** check of the
driver, not a resolvable-symbol check. A fake driver module cannot establish
it; the system's newer cudart passes the same fake driver, so the check is
version-dependent (13.0 strict, 13.3 lenient/absent for this input).

Logs: `.lab/tmp/build-smhb-nccl/run-*/rank{0,1}.log` (gitignored), driver
request log in the same run dir; probe runs in `.lab/tmp/cudartprobe/`.

## Verdict (PI ruling 2026-12-09T11:24Z: option (c) is the record)

* **(i) The below-NCCL bridge is unchanged and keeps its own claim.** 7q3w.6's
  model contract (the pool exports a real memfd; the shim registers it
  byte-identically) is not weakened or strengthened by anything here.
* **(ii) Measured record produced by this bead.** The runtime forwarding
  (`cudaGetDriverEntryPoint*`, per-ask `SMHB_REQ` log, pool-owned answers) is
  implemented and proven at arm level: an ask for
  `cuMemGetHandleForAddressRange` returns `source=self`, and the export of
  `cudaMalloc` memory is a real fd (fstat = the pool arena). On the driver
  side, the system libcudart 13.3.29 initialises FULLY against the hybrid fake
  driver (device count/attrs/malloc from the pool), the rc=139
  `cuGetExportTable` self-recursion is closed by `dlmopen(LM_ID_NEWLM)`, and
  the mechanism claim in 7q3w.6's NOTES was corrected in place.
* **(iii) The pinned NCCL-level arm is UNMET-WITH-CAUSE.** NCCL v2.32.6-1's
  embedded cudart 13.0 returns `cudaErrorSoftwareValidityNotEstablished`
  (103, "integrity checks failed") at `cudawrap.cc:370` after all seven real
  export tables, even with `GPUSIM_DELEGATE_ALL=1`; the 103 path in the
  system libcudart is an HMAC-style module verification. A fake driver cannot
  sign itself, so acceptance 1-3 cannot be met on the pinned wheel -- this is
  a measured vendor property, not a defect in the harness.
* **(iv) Successor:** the bounded version-isolation probe is its own bead
  (filed with this close), with the falsifier in its description. It must not
  be reported as the pinned stack's NCCL-level arm, and its result may not
  move the v2.32.6-1 pin or the 7q3w.3 shim ABI premise.

## Committed logs (the live runs behind the numbers above)

* `entrypoint-smoke.log` — the runtime forwarding surface, 11/11 asserts, exit 0
  (per-ask `SMHB_REQ`, `source=self` for the export ask, real fd for pool memory).
* `nccl/nccl-arm-103.log` — the decisive pinned-wheel run (v2.32.6-1): the nine
  real-driver export-table handshakes, `NCCL WARN Cuda failure 'integrity checks
  failed'` at `cudawrap.cc:370`, and the `ncclCommInitRank` failure. Counters are
  absent because the arm never reached registration — that is the measured wall.
* `suite-arm.log` — the same two bridge arms as suite tests (`2 passed`).
