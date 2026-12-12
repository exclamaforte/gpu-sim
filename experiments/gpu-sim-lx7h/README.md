# gpu-sim-lx7h: the GPU preflight reads the quantity that actually fails

Cross-bead citations: experiments/gpu-sim-z8ux/README.md

## The defect (measured 2026-12-07T05:10Z)

`scripts/gpu_run.sh`'s quota preflight read `df -kP <dir>`'s `$4` -- 156,324,536
KiB = 149 GiB available -- and passed at any threshold. At that same moment the
filesystem's btrfs METADATA was 96.80% used (519-525 MiB free), the device was
fully allocated, and 16-17 processes sat in D state, including the lab daemon
(blocked 4.2 h). Writes were BLOCKING, not erroring: a GPU run started under that
reading would hang on its own log write and read as a hung job rather than a
refused one.

## The fix

`gpu_run_preflight` now reads BOTH profiles and prints BOTH numbers on every
refusal, naming which one tripped:

  * data: `df -kP` `$4`, floor 1048576 KiB -- unchanged from gpu-sim-u6j5 (right
    for non-btrfs and quota'd dirs); an empty/non-numeric reading also fails
    closed as DATA (`avail=unknown`), rather than passing silently;
  * metadata: `python3 scripts/check_fs_headroom.py --path <dir>` -- the same
    checker the gate runs as a hard stage, so the GPU lane and the gate agree.
    Its 1.05 GiB free-metadata floor is the measured one: 0.512 GiB free was the
    measured `rename()` failure point and the lab suite's peak is 0.542 GiB, so
    free minus peak must stay above the failure point (>= 1.054 GiB; the checker
    uses 1.05 -- gpu-sim-cywp2/36ug). The floor is NOT re-guessed in gpu_run.sh;
  * a checker that cannot RUN (rc not 0/1) is a separate refusal, with both
    lines printed and neither quantity claimed tripped (the o4ke lesson);
  * no production test hook: the positive arm constructs the filesystem itself.

The remedies differ and the message says so: data means "use a project-local dir,
not /tmp"; metadata means user-space reclaim is measurably insufficient
(gpu-sim-z8ux) and the fix needs root.

## Bound

`tests/test_lx7h_gpu_preflight.py` (9 passed) EXTRACTS the function from the
script (drift guard: it must still consult the checker, keep the 1 GiB data
floor, and name both profiles), then pins nine cases:

  * healthy 1.5 GiB **loopback btrfs image** (mkfs.btrfs, mounted directly as
    root or through udisksctl as a user): real `df` >= 1 GiB and real checker rc
    0 -> rc 0, both numbers printed (negative control);
  * metadata-low 256 MiB **loopback btrfs image**: real xattr writes fill
    metadata until the real checker refuses (measured: metadata ~86.5 MiB/96 MiB,
    free ~9.5 MiB, device unallocated 40 MiB), while `df` is stubbed to the
    incident's 156,324,536 KiB -> rc 2, named METADATA, both numbers printed
    (positive arm; does not depend on the host's metadata state);
  * data shortfall on healthy loopback btrfs -> rc 2, named DATA, metadata
    number still printed;
  * unreadable `df` (header only) -> rc 2, named DATA with `avail=unknown`;
  * the existing 1 GiB data floor boundary (1048576 passes, 1048575 refuses);
  * warm-but-writable 92.5% metadata (checker rc 0) -> preflight follows rc and
    passes (gpu-sim-cywp2 regression guard);
  * unrunnable checker (exit 2) -> separate refusal with both lines;
  * real non-btrfs target (/dev/shm) -> rc 0, "not btrfs";
  * the preflight is CALLED before argument parsing.

A non-root host without `udisksctl` has no loopback btrfs mount path; that one
conditional skip is registered in `tests/skip_allowlist.json`, and `gen_metrics.py`
requires exactly "9 passed" (a skipped arm prints "8 passed, 1 skipped" and
cannot produce metrics.json). On this box the loopback arms ran.

The plant `scripts/fs2y_mutations.d/lx7h_df_only_preflight.py` restores the
df-only block: the extraction drift guard fails by assertion (checker/name/floor
checks), so 8 of 9 arms fail (only the call-order source check still passes).
Restored, 9 passed. Ledger row:
`lx7h_preflight_reads_metadata`. The deletion of the old block names its land
(gpu-sim-u6j5, `0bf57ce9`) in the commit message.

## Verification (`bash run.sh`)

`verify_preflight.sh` prints: the script parses; nine preflight cases pass (the
loopback positive and negative arms included); a real non-btrfs target is
accepted cleanly. `output.log` is the transcript; `metrics.json` is derived from
it and refuses to be written on any miss or skip.
