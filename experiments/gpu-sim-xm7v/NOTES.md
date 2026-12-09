# gpu-sim-xm7v -- version-isolation probe (bounded): budget exhausted

This is a **separate `version-isolation probe` arm**, created by the PI ruling
of 2026-12-09T11:24Z on gpu-sim-smhb (option (c) + this bounded probe). Its
numbers may never be reported as the pinned stack's NCCL-level arm, and it
does not move the v2.32.6-1 pin or the 7q3w.3 shim ABI premise.

## Hypothesis (written to the bead before the search)

"cudart 13.3 does not verify the driver module the way cudart 13.0 does."
Concretely: a NCCL v2.32.6 built with a **dynamically linked libcudart (>= 13.3)**
would initialise against the hybrid fake driver, where the pinned wheel's
embedded cudart 13.0 returns `cudaErrorSoftwareValidityNotEstablished` (103,
"integrity checks failed") at `cudawrap.cc:370`.

## Falsifier (declared before the search)

Falsified if a dynamically-linked-cudart build of the **same** NCCL version
also returns 103. If falsified, signing is not version-specific, the probe
closes as a negative kept result, and gpu-sim-smhb's UNMET-WITH-CAUSE stands
alone.

## Budget (hard, per the ruling)

One wheel/package search plus at most one build attempt; **no NCCL source
build**. If neither yields a dynamically-linked-cudart NCCL of this version,
stop and report the budget as exhausted.

## Search performed (single pass)

| where | result |
|---|---|
| `ldconfig -p \| grep nccl` | nothing |
| `dpkg -l \| grep -i nccl` | nothing |
| `apt-cache policy libnccl2 libnccl-dev` | nothing (no candidate) |
| `pip list \| grep -i nccl` | `nvidia-nccl-cu13 2.32.3` only (the pinned family) |
| bounded find of the six roots named in search.log:31-45 for `libnccl.so*` | five paths, THREE distinct binaries (pip 2.32.3, pi-research-lab 2.32.3, repo pinned 2.32.6); a home-wide `find /home/gabe /usr /opt` hit its 120 s cap and is not evidence |
| other Python envs / conda pkgs / pip cache | none with a libnccl |

Linkage of the three distinct libnccl binaries found in the permitted search roots (`readelf -d` + `strings`):

* pip `nvidia-nccl-cu13 2.32.3`
  (`/home/gabe/.local/lib/python3.14/site-packages/nvidia/nccl/lib/libnccl.so.2`):
  **no `libcudart` NEEDED**; `libcudart_static_<sha>` strings present -> static
  cudart.
* repo pinned `2.32.6`
  (`experiments/gpu-sim-7q3w.1/libs/cu13/libnccl.so.2`): **no `libcudart`
  NEEDED**; `libcudart_static_<sha>` strings present -> static cudart.

No dynamically-linked-cudart NCCL was found in the permitted search roots (the
scope is that search, not the whole box; the home-wide find was capped and is
not evidence), and a source build of NCCL is excluded by the ruling. The "one
build attempt" therefore has nothing legitimate to build: re-linking the
pinned `.so` is not possible, and building from the 2.32.6 source tree is
explicitly forbidden.

## Result

**BUDGET EXHAUSTED.** The hypothesis is **UNTESTED**: neither supported nor
falsified by this probe. Consequence, per the ruling: the probe stops here;
gpu-sim-smhb's pinned conclusion (the embedded cudart 13.0 rejects an unsigned
driver module with 103, measured with all seven real export tables served and
every resolved pointer the real driver's) is unaffected, and no follow-up bead
is filed from this probe.

The already-measured version-shaped discriminator remains on the record in
`experiments/gpu-sim-smhb/NOTES.md`: the system's dynamic libcudart 13.3.29
initialises fully against the same hybrid fake driver, while NCCL's embedded
13.0 gives 103. That is a difference between two cudart versions in different
host programs, **not** the falsifier's test (same NCCL version, dynamic
cudart), so it is not reported as the probe's answer.

## Verification at submission (2026-12-09T17:24Z; no new search question)

A bounded re-enumeration for the submission record (`search.log`, committed
beside this file) found a THIRD distinct binary the first pass did not name:
the harness venv's `nvidia-nccl-cu13 2.32.3+cuda13.4`
(`/home/gabe/pi-research-lab/lib/...`). It is also static-cudart
(`readelf -d`: no `libcudart` NEEDED; `libcudart_static_*` strings present), as
are the other two: the `.local` environment's binary (`NCCL 2.32.3+cuda12.9`,
whose dist-info metadata is 2.30.7) and the repo's pinned `2.32.6+cuda13.5`.
Result unchanged and strengthened: 3 distinct binaries, 0 dynamic-cudart,
nothing legitimate to build.

## Retest condition (for a future worker -- this is the successor)

The probe is conditional on an ARTIFACT, not on more effort: **a NCCL build
whose cudart is dynamically linked (or a 13.3-based release) appears in the
permitted space**. Then re-run this probe unchanged. If it still returns 103
(`cudaErrorSoftwareValidityNotEstablished`, "integrity checks failed"), the
hypothesis is falsified: signing is not version-specific and gpu-sim-smhb's
UNMET-WITH-CAUSE stands alone. If it initialises, the hypothesis survives and
the version-shaped discriminator is the cause. No follow-up bead is needed
until that artifact exists; this section is the findable trigger.
