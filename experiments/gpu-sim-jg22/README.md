# gpu-sim-jg22: the 7q3w.4 8-node deliverable re-measured on current main

## Why

7q3w.4 is the epic's headline deliverable (8 concurrent node processes each
seeing 8 B300s; gloo world_size 8 all-reduce agreement; a 12.6M transformer
with 3 real DDP steps and an equal canonical checkpoint hash on all 8 ranks).
Its record was captured on 2026-11-22 (commit `9d5fa522`); the enforcement
changed twice after it (gj6k pipelining, ugo9 latency branch), and tbc7 fixed
the libcudart alias that SEGFAULTED this arm on main. This is the retroactive-
damage re-check: re-run the same deliverable on current main, diff field by
field, classify.

## Result

**The record was re-measured on main `1b4f1f80` and every increment PASSES**
(a2_node_isolation, increment_1_concurrent_nodes, increment_2_torch_distributed,
increment_3_training, a5_reference, refuse_control). The modelled claim is
**identical** to the stored record; what moved is environment and capture
identity only.

* `checkpoint_agreement.agrees = true`, the canonical hash
  `f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555` on all 8
  ranks -- the SAME hash as the stored record;
* the increment-2 checks dict (8 ranks, each rank its own node, 64 distinct D1
  bus ids, `bus_set_is_d1_exact`, `all_reduce_agrees`, ...) -- identical;
* `d1_latency` (nvlink 1.0 us, nic 5.0 us, MODELLING CHOICE) -- identical;
* the A5 losses/parameter deltas -- identical;
* `error_budget` policy fields -- identical; only `this_run_mem_available_*`
  moved (host memory, not a claim);
* `NCCL_DEBUG` plugin/ABI lines: none in either record.

`delta.md` is the generated table, and `metrics.json` is the same comparison as
a record: **19 leaves moved, all classified environment (or host-only OK-line
text); 0 claims moved**. That last number is ASSERTED, not observed: the
generator refuses to write a delta whose claims moved (see `delta.py`).

**Classification: the stored record is SUPERSEDED because the code legitimately
changed; the modelled numbers did not move.**

## The first run DID fail -- and why (the regression this re-check found)

The first capture on `1b4f1f80` failed **every** increment:

```
"every_node_sees_8": false, "each_child_has_8_ids": false,
"bus_set_is_d1_exact": false, "nodes_have_distinct_first_bus": false,
"node_n_first_bus": false
```

with each node printing **64** PCI bus ids instead of its own 8 (stored record:
`NODE 0 pci_bus_ids: 0x0b 0x0c ... 0x12`). The witness is kept as
`witness-increment1-unwired.log` (reproduced from the pristine probe at HEAD:
`FAIL: every_process_sees_8`).

Cause: s2vc (`9acafbe5`, 2026-11-30) redesigned the shim's identity contract so
the per-node view is **opt-in** via `VDEV_VIEW_NODE` (`shim/nvml.c`,
`shim/cudart.c`: unset means "the whole cluster, the earlier behaviour").
s2vc updated the shims but never the 7q3w.4 probes, which still set only
`VDEV_NODE` -- so every child saw all 64 devices and the deliverable's
isolation checks could not pass. This was invisible to the stored record
because that record predates s2vc.

Fix: the four launchers that build a child environment set `VDEV_VIEW_NODE` per
child alongside `VDEV_NODE` -- `probe_nodes.py`, `probe_concurrent.py`,
`probe_distributed.py`, `probe_training.py` (`probe_a2.py` drives
`probe_nodes.py --all-node 0`, so the A2 negative control pins BOTH values and
still fails its isolation checks, as required). The wiring is asserted by
`tests/test_jg22_vdev_view_node.py` (structural AST check) and the ledger row
`jg22_view_node_wiring` plants its removal. Filed as **gpu-sim-ox7m** (P1,
discovered-from jg22); the fix rides in this branch with the record.

`capture.py` also stamps `captured_at_utc` into `job.json` from the same value
it writes into `metrics.json`, so a CPU-only capture (no gpqueue job id:
`ts_jobs: []` is the contract) has an unambiguous run identity.

## Reproducibility: the record is a function of the run's own bytes

The re-measured record carries host observations (`captured_at_utc`,
MemAvailable, RSS) because the probes report them; a second capture can never
be byte-identical. So the artifact declares its measuring mode
(`experiments/gpu-sim-7q3w.4/measure.json`): `capture.py --rebuild` re-emits
`metrics.json` from the committed `output.log` (the probes' JSON blocks and OK
lines) and `job.json` (the run identity), and REFUSES when the transcript does
not parse into five PASS increments plus a PASS REFUSE control, or when
`job.json`'s ATTEMPT lines are not in the transcript. The full five-increment
capture remains the way to produce a NEW record; `--rebuild` is how the
committed one is verified at the tip.

`experiments/gpu-sim-jg22/metrics.json` is this bead's record, and it is purer:
its inputs are the PINNED stored record (`old-record.json` pins the sha256 of
the record at the branch point, read out of git) and the fresh record. No host
clock or memory value enters it, so its measuring mode (`bash run.sh --measure`)
reproduces it byte for byte.

## How to reproduce

```
bash experiments/gpu-sim-jg22/run.sh           # THE EXPERIMENT: re-run the
                                               # five-increment capture (~80 s)
                                               # and regenerate this bead's record
bash experiments/gpu-sim-jg22/run.sh --check   # replay: delta vs the pinned
                                               # stored record, the 7q3w.4
                                               # record's own reproducibility, and
                                               # the three negative controls
```

CPU-only (torch CPU float32 + gloo); no gpqueue submission. Captured on a
2-core box; the per-increment preflight floors are in `capture.py` and the RAM
numbers in `job.json`.
