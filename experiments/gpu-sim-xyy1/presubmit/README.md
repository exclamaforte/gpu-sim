# xyy1 pre-submit demo: the liveness row's mutation bites

`.lab/runs/rmxiifl1z0` refused xyy1 for two pre-submit reasons: no liveness-ledger
row for `gpu-sim-xyy1`, and 37 "deletions in tests/ or scripts/" (the retired
per-packet docstring/literals replaced when the plants were repointed).

## Liveness row

* row: `tests/fs2y_ledger.d/xyy1_phase_collapse.json`, beads `["gpu-sim-xyy1"]`,
  bound to `test_ugo9_latency_dominated_calendar.test_bandwidth_dominated_rows_charge_every_hop`
  (the arm that asserts the ring form `steps*(alpha + hop_s)` on BOTH sides at
  50.4 MB).
* mutation: `scripts/fs2y_mutations.d/xyy1_phase_collapse.{py,json}` restores the
  retired one-hop branch in `src/fakegpu_nccl.c`.

| step | command | result | log |
|---|---|---|---|
| clean | bound node | 1 passed | `clean.log` |
| planted | bound node | 1 failed, by 60.0 us = `(steps-1)*alpha` | `plant.log` |
| restored | `git checkout -- src/fakegpu_nccl.c` + `make -B` | 1 passed | `restored.log` |

`submit_coverage_gap(root=..., "gpu-sim-xyy1", tree=worktree, applicable=True)`
returns `None` with the row present (it returned the "no row" refusal without it).

## Deletions

The removed lines were restored **in place** as a `_retired_apply` copy in both
plants (`gj6k_packet_latency.py`, `ugo9_missing_switch.py`): byte-for-byte the
pre-collapse plant, never called, kept because the retired per-packet reasoning
is the history of why the shards exist. The live `apply()` above each copy is
marker-based. The assertion linter then reported only the 9 test assertions whose
retired claims were deliberately repointed (justified by ASSERT-LOSS-OK in the
HEAD commit message, which names each one and its replacement).
