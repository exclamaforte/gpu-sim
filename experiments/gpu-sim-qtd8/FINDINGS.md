# gpu-sim-qtd8 -- which layer refuses a modelled device

Question (PI): is `cudaErrorSoftwareValidityNotEstablished` OUR libcuda shim answering
inconsistently, or a check inside NCCL that would need an NCCL source build?

Probe: `probe_layers.py` asks the SAME stack through the DRIVER API (ctypes) and then the
RUNTIME (torch), records every return code and the file that answered, and prints a
verdict. Three arms, one queue job (`20261129t054516-83a75ad4`, exit 0), 8 modelled
devices from `specs/b300_8x8.json`:

| arm | driver preloaded | runtime that answered | result |
|---|---|---|---|
| A | our NVML + our cudart, our driver reachable via LD_LIBRARY_PATH | ours | contradiction |
| B | our libcuda | REAL torch/cudart | contradiction |
| C | our libcuda + our cudart + our NVML | ours | contradiction |

**Verdict: OUR SHIM, not NCCL.** No source build is needed. Two measured inconsistencies,
both ours:

1. **The reverse PCI lookup rejects bus ids we report.** `cuDeviceGetPCIBusId` returns
   `0000:0b:00.0` ... `0000:12:00.0` for devices 0..7, and `cuDeviceGetByPCIBusId` on the
   same string returns `CUDA_ERROR_INVALID_DEVICE` (101) for every one of them. A stack
   that cannot resolve its own reported identity is exactly what a validity check catches.
2. **The runtime counts 1 device while the driver counts 8.** `cuDeviceGetCount` = 8 and
   `cudaGetDeviceCount` = 1 in the same process, and in arm B the runtime properties for
   device 0 say `NVIDIA GeForce RTX 5090` (the real card) while the driver says `NVIDIA B300`.
   The runtime resolves the real device by a path our shim does not answer.

What is NOT wrong (checked so it does not get "fixed"): the per-device UUIDs are distinct
(`...D00`, `...D01`, ... -- the shared `GUP-` prefix is not a collision), and every driver
call other than the reverse lookup returns success.

Caveat, recorded rather than papered over: arm A was meant to be the s2vc configuration
(driver NOT visible). It set `LD_LIBRARY_PATH` to the build dir for every arm, which makes
`libcuda.so.1` resolve to our link for anything that dlopens it, so A is really a fourth
"our driver visible" arm. The s2vc refusal remains s2vc own evidence; it is not reproduced here.

Next, cheapest first: give the shim a working `cuDeviceGetByPCIBusId` (it is the same identity
it already publishes) and make the driver count agree with what the runtime sees, then re-run
this probe. Only if the contradiction is gone and the runtime STILL refuses is the check above
libcuda, and only then does an NCCL source build become the answer.
