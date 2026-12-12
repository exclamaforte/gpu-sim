# ox7m: the per-node vdev view is wired wherever a record asserts it

## Finding

`s2vc` (9acafbe5, 2026-11-30) redesigned the shim identity contract: the
per-node view became **opt-in**. `shim/vdev.c`'s `vdev_view_count` returns 8
when `VDEV_VIEW_NODE` is set and **64 otherwise** ("the earlier behaviour, the
whole cluster"). The 7q3w.4 probes set only `VDEV_NODE`, so on current main a
child enumerates all 64 devices. Measured at this branch's base, A1 alone:

    python3 experiments/gpu-sim-7q3w.4/probe_vdev.py --node 3
    FAIL: device_count_is_N, cudart_count_is_N, nvml_count_is_N,
          nvml_private_count_is_N, nvml_uuids_distinct

With `VDEV_VIEW_NODE = VDEV_NODE` the same probe passes 14/14 checks and prints
`VDEV OK: node=3 device_count=8 nvml_private=8 name=NVIDIA B300 total=288.0 GiB`.

## What changed

* `experiments/gpu-sim-7q3w.4/probe_vdev.py`: the A1 child now gets
  `VDEV_VIEW_NODE = args.node` next to `VDEV_NODE` (the missed consumer the
  reviewer named). jg22 already wired the four launchers the 8-node deliverable
  runs; A1 was the one left.
* `tests/test_ox7m_vdev_view_wiring.py`: the outright guard. It fails against
  the old form, and it makes every `experiments/*/run.sh` that sets `VDEV_NODE`
  either set `VDEV_VIEW_NODE` too or stand on a **measured** allowlist entry.
* `scripts/fs2y_mutations.d/ox7m_probe_vdev_unwired.py` + ledger row
  `ox7m_vdev_view_wiring`: the plant that bites (remove the line -> the guard
  fails by assertion).

## The two run.sh arms that do NOT need the view (measured, not prose)

Both are allowlisted in the test with their measured reason; neither asserts a
device count, bus id, name or uuid:

| arm | what it reads | what it asserts |
| --- | --- | --- |
| `experiments/gpu-sim-7q3w.5/run.sh` | `nccl_numerics.c:122-126`: `cudaGetDeviceCount` for `CHECK(ndev >= 1)`, then device 0 | numerics bytes |
| `experiments/gpu-sim-9pa0/run.sh` | `nccl_allreduce_bw.c:85-86`: prints `ndev`, then device 0 | busbw numbers + the spec model |

So a re-run of either today takes the whole-cluster view but does **not**
silently move a per-node claim: their assertions never read one. If either
later gains a per-node assertion, the test's allowlist entry must be removed
and the arm wired (the `test_the_allowlist_is_live_and_still_the_measured_shape`
test refuses a stale exemption). The stored records for both predate s2vc, so
they are not retroactively wrong; the hazard is a re-run, and it is now guarded.

## The A1 record (`metrics.json`)

A1 was re-run at this tip through gpqueue (the probe's alias matmul is one real
512x512 kernel, so it goes through `scripts/gpu_run.sh`, never a direct spawn):

    bash scripts/gpu_run.sh 10m --job-file ... -L ox7m-a1-probe-vdev-node3-unmasked -- \
        env -u CUDA_VISIBLE_DEVICES python3 experiments/gpu-sim-7q3w.4/probe_vdev.py --node 3

* job `20261212t143926-6b329107`, exit 0, `VDEV OK node=3`.
* The **masked control** is recorded too: the same probe without `env -u` (job
  `20261212t143859-b6c8288a`) measures `device_count=1, nvml_private=1` while
  the shim's cudart count is still 8 -- the queue's `CUDA_VISIBLE_DEVICES` mask,
  not a wiring failure. That is why the capture unsets the mask inside the job.
* `metrics.json` records the **claims** (identity + 14 checks) and excludes the
  host observations (peak RSS, MemAvailable, free memory, matmul error, torch
  version, the real libcudart path); `gen_metrics.py` refuses to write unless
  all 14 checks are true and the identity is D1's.

**Delta vs the stored claim** (`experiments/gpu-sim-7q3w.4/metrics.json`
`a_item_map/A1`): **identical on every identity field** once the view is wired
-- device_count 8, nvml_private 8, name `NVIDIA B300`, total 288.0 GiB, uuids
`GPU-VDEV-N3-D00..D07`. The stored claim's "VDEV OK node=3" was true only for
the pre-s2vc tree it was measured on; on main before this fix the record's own
re-run fails the five count/uuid checks. `stored_claim.check_name_map` maps the
record's older check names onto today's.

## Committed transcript

`output.log` is the queue log with the RUNNING TREE PATH scrubbed to `<tree>`
(gfs7m): the capture necessarily names the worktree it ran in, and that path is
deleted by the land, so a committed artifact must not depend on it.
`gen_metrics.py` refuses to derive a record from a transcript that still cites
the prunable path, so a forgotten scrub cannot be committed.

## Reproduce

    bash experiments/gpu-sim-ox7m/run.sh --check     # CPU: record reproduces byte-for-byte
    bash experiments/gpu-sim-ox7m/run.sh --measure   # CPU: re-derive metrics.json
    python3 -m pytest tests/test_ox7m_vdev_view_wiring.py -q

## Rework after the first review (2026-12-12)

The reviewer's probes found the guard's criterion was still prose: an allowlist
entry was a REASON STRING (`"<rel>": "nccl_numerics.c:122-126 reads ..."`) and
`_sets()` matched `VDEV_VIEW_NODE=` anywhere in the file. Two holes, both
reproduced by the reviewer in a disposable tree:

  (a) a future arm (`experiments/gpu-sim-zvoid/run.sh`, `VDEV_NODE=1` only) was
      exempted by adding one word: `".../run.sh": "ok"`;
  (b) a COMMENT (`# VDEV_VIEW_NODE=0`) counted as wiring, so a run.sh that never
      sets the view passed the guard.

Both are now impossible, and the criterion's own negatives are tested:

  * each ALLOW entry is a structured measured citation `{reads, asserts, cite:
    (path, first, last), why}`; the test READS the cited lines and requires the
    declared `reads` to be present in them (so a void reason, a bare string, or a
    cite that does not carry the read fails);
  * `_sets()` strips comment tails before matching, so a commented-out
    assignment is not wiring;
  * `test_a_void_reason_or_an_uncited_entry_is_rejected` and
    `test_a_comment_only_view_is_not_wiring` pin both negative directions, while
    the live allowlist must pass the same criterion.

MEASURED after the rework (all 5 tests in `tests/test_ox7m_vdev_view_wiring.py`):
the reviewer's arm (b) as a real file fails the scanning test (1 failed / 4
passed); the reviewer's arm (a) is rejected by name ("entry is not a measured
citation ('ok')", and a structured-but-void entry reports each empty field); the
A1 plant (`ox7m_probe_vdev_unwired`) still fails `test_probe_vdev_wires_the_view_
to_its_own_node` (1 failed / 4 passed) and the tree is green when restored.

Nothing in the record moved: `experiments/gpu-sim-7q3w.4/` is byte-identical to
jg22's land (the reviewer confirmed this is the same capture, not a second
delta), and `experiments/gpu-sim-ox7m/metrics.json` still derives from
`output.log` + `job.json` (A1 re-measurement: 14/14 checks, identity fields
identical to the a_item_map/A1 claim).
