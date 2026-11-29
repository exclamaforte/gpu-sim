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

## Round 2 (after PI ruling, 2026-11-29): the fix, and where it stops

**Fixed and pinned: the reverse lookup.** `cuDeviceGetByPCIBusId` is now implemented in the
shim (`experiments/gpu-sim-7q3w.4/shim/vdev.c`), spec-derived and view-aware: domain 0,
slot 0, function 0, `bus = VDEV_BUS_BASE + device`, so the accepted range moves with
`VDEV_NODE` exactly as the published range does, both spellings resolve, and anything else
is forwarded to the real driver. It is registered in `override_for` (torch resolves the
driver through `cuGetProcAddress`) and in `gen_forwarders.py`'s OVERRIDES. Measured after
the fix, arms A-D: **8/8 published bus ids resolve back to their own device** (was 0/8,
`CUDA_ERROR_INVALID_DEVICE`).

Pinned by `tests/test_qtd8_shim_consistency.py` (4 tests, behavioural, no GPU) and ledger
row `qtd8_shim_consistency` with a plant that turns the range check `>=` into `>` and makes
device 0's own published bus unresolvable -- the measured defect, reintroduced as a single
character.

**Count agreement: the mechanism works, the device-use path does not yet.** For the runtime
to answer from our library it has to BE `libcudart.so.13` (torch's `DT_NEEDED`), which the
shim's own header comment had ruled out ("install with LD_PRELOAD, not as libcudart.so.13").
Arm D does it anyway and the pieces are in `run_arms.sh` + `gen_cudart_forwarders.py`:
soname `libcudart.so.13`, version node `libcudart.so.13` (libtorch asks for
`cudaDriverGetVersion@libcudart.so.13`, which an unversioned export does not satisfy), 445
generated trampolines, and `dlmopen(LM_ID_NEWLM)` for the real runtime (a plain dlopen
matches our own map by soname and recurses). Measured: **`cudaGetDeviceCount()` = 8 while
`cuDeviceGetCount` = 8, in one process** -- the contradiction the ruling names is gone.

What does NOT work yet: touching a device SIGSEGVs (`get_device_properties`, `torch.zeros`),
because the overrides' forward path now reaches the real runtime inside a second link
namespace, and that namespace loads its own libcuda -- a second driver instance beside the
shimmed one. The next hypothesis, cheapest first: make the new namespace resolve libcuda to
the SAME shim (so there is one driver instance, not two) before touching anything else.

So the ruling's three criteria stand as: reverse lookup DONE and pinned; counts agree
MEASURED in arm D but on a configuration whose device-use path crashes; modelled properties
MEASURED (`get_device_properties(0)` = `NVIDIA B300`, bus 11, sm 160) in arms A/C and in
arm D before the crash. Not claimed as done.

## Round 3: arm D is not reproducible between shells, so criterion 2 stays OPEN

The same arm-D command (our libcuda + our libcudart.so.13, LD_LIBRARY_PATH to the build dir,
QTD8_COUNT_ONLY=1) reports **cudaGetDeviceCount() = 8 in a local shell and 1 inside the
queue job**, with the same binaries. `/proc/self/maps` in the job shows the REAL wheel
libcudart answering (our preloaded file is not in the map at all), so in the queue the
interposer is not binding for torch; locally it is. That is a difference in the environment I
have not explained yet, and an unexplained difference is not a measurement.

Therefore, in `metrics.json`:
  reverse_lookup_accepts_published: true   (8/8 in every arm that sees the modelled driver)
  properties_are_modelled:          true   (device 0 = NVIDIA B300, bus 11 in arms A and C)
  counts_agree_in_one_process:      false  (arm D is 8 locally, 1 in the queue -- open)

The next step is to explain THAT, not to add mechanism: a stack that behaves differently
inside the queue than outside cannot be trusted to price anything, and the lab's own rule is
that a queue job is the unit of evidence.

## Round 4: the queue/shell split, named and fixed (reviewer checklist 1-3)

**The one difference is `CUDA_VISIBLE_DEVICES=0`, which the QUEUE sets to allocate a GPU.**
Measured in the queue itself (job `20261129t080303-9e2687c2`, `arms/env-cvd.txt`):

    queue CUDA_VISIBLE_DEVICES=[0]
    with the queue's filter: 1
    with it unset:           8

So the modelled stack answered eight devices all along; the CUDA runtime applied the queue's
device filter on top and reported one. Nothing about the loader differed: `LD_LIBRARY_PATH`,
`LD_PRELOAD`, `PYTHONPATH`, `sys.prefix`, the mapped `libcudart` objects and libtorch's
`DT_RPATH` are identical in both environments, and `LD_DEBUG=bindings` shows the same binding
to our library in both (`cudaGetDeviceCount` -> `vdev-build/libcudart.so.13`). The filter, not
the load, decided the number. Artifact: `loads_diag.py` prints exactly those facts from either
environment.

**Fix:** every arm runs with the filter unset (`env -u CUDA_VISIBLE_DEVICES`), and the arm log
records the queue's value and both counts, so the reason travels with the record instead of
living in a comment. With that, all three criteria are true in `metrics.json`:

    reverse_lookup_accepts_published  true    8/8 in every arm that sees the modelled driver
    counts_agree_in_one_process       true    C and D: cuDeviceGetCount 8, cudaGetDeviceCount 8
    properties_are_modelled           true    device 0 = NVIDIA B300, bus 11, sm 160

The arm matrix now reads as a table rather than a puzzle: A (real driver, our cudart) reports
driver 1 / runtime 8 -- the runtime believing eight where the driver has one, which is the
alias illusion itself; B (our driver, real cudart) reports 8 / 1, the opposite; C and D have
both sides ours and agree at 8.

**The SIGSEGV finding stays recorded, as required.** Device USE on the arm-D configuration
still segfaults with the filter unset (`get_device_properties`, `torch.zeros`), so it is not a
CVD artefact: the forwarded path reaches a real runtime whose new link namespace loads its own
libcuda, and two driver instances coexist. Arm D therefore runs `QTD8_COUNT_ONLY=1` and says
so in its record; the criterion it carries is the COUNT, and the device-use limitation is a
constraint on this capability, not a closed item.

## Jobs this record cites (and what each one established)

A citation that does not resolve is a claim with no evidence behind it: the first version of
this file cited `20261129t080307` for the CVD measurement, and no such job exists -- the job is
`20261129t080303-9e2687c2`. Corrected here and in `run_arms.sh`, and listed so the next reader
does not have to trust a number in prose.

| job | what it established | where the evidence is |
|---|---|---|
| `20261129t054429-ddf3b9be` | first arm run: the builder's output dir is `probe_vdev.BUILD`, not one this script invents -- an empty preload dir, three "cannot be preloaded ... ignored" lines, real card in every arm | this file, "Round 3" |
| `20261129t054456-ef244dc1` | the wheel's libcudart answers with the real runtime unless it is preloaded; `torch.cuda.get_device_properties` returned the real card | "Round 3" |
| `20261129t054516-83a75ad4` | THE probe: bus ids published then refused (101), count 8 vs 1 in one process; 8/8 round trips after the fix | this file + `arms/*.json` |
| `20261129t080208-26e7bf3d` | queue vs shell diagnostic: env, maps, `DT_RPATH`, device count from both sides | `arms/D-loaded-libs.txt` |
| `20261129t080233-33e11393` | `LD_DEBUG=bindings`: the SAME binding to our library in BOTH environments -- rules out the loader | this file, "Round 4" |
| `20261129t080249-37863f6c` | the queue's own environment: `CUDA_VISIBLE_DEVICES=0` | "Round 4" |
| `20261129t080303-9e2687c2` | the deciding measurement: with the queue's filter 1 device, unset 8 | `arms/env-cvd.txt` |
| `20261129t080317-8ea8d878` | the record itself: four arms with the filter unset, all three criteria true | `arms/*.json`, `metrics.json` |

## Citations are checkable now

`jobs.json` is built by `index_jobs.py`, which reads the ids out of this file and the scripts
and resolves each against the queue store -- so an id can only be in it if the store had it.
`tests/test_qtd8_shim_consistency.py::TestCitedJobsResolve` then refuses any citation that is
not in the index, and requires every index entry to carry a terminal state and an exit code.
Both bad ids this record produced (`...080307`, `...054429-ddf3b9df`) would have failed that
test; they were found by hand, one commit apart, which is exactly the argument for the test.
