# gpu-sim-fl42: 4r9k admission and thresholds re-derived from kernel_us / within_std_us / size

## The defect (filed from gpu-sim-6ofy)

`experiments/gpu-sim-4r9k` computed admission from a STORED `residual_us` column instead of
re-deriving it from `kernel_us` / `within_std_us` / `size` -- the pattern qfgy's ASK 4 punishes.

* `gen_ac3.py` imported `nearest_residual` and **never called it** (a dead import); its
  `old_usable` / `new_usable` read `row["residual_us"]`.
* `run.sh` imported `gate_decision` + `nearest_residual` and asserted `usable == 24` over
  `measured_gemm.jsonl`, whose rows carried `residual_us = 0.078` -- the DELETED size table's
  262144 value read as us. The compute-bound branch therefore fixed the threshold at
  `5 * 0.078 = 0.39` us and every one of the 24 rows cleared that 0.39 us bar.
* Under the live contract (`nearest_residual(size)` = `RESIDUAL_US` = `1.184` us), the
  compute-bound bar is `5 * 1.184 = 5.92` us and the same 24 rows re-derive to **20/24 usable,
  4 moved**. The old `usable == 24` assertion becomes false the moment the rows are re-derived.

## The fix

1. **`experiments/gpu-sim-8zqr/measure.py::gate_decision`** now derives
   `residual = nearest_residual(size)` (never a stored residual column) and computes
   `grid_capped(grid)` from the actual grid; the old comment claiming the stored column was an
   unfixed filed defect is replaced by the live rule.
2. **`experiments/gpu-sim-4r9k/gen_ac3.py`** is no longer dead: `new_usable` calls
   `nearest_residual(row["size"])` and derives the family-aware threshold from
   kernel_us / within_std_us / size. `old_usable` reads the legacy stored residual only for the
   labelled BEFORE comparison. It re-derives 1jf `400/807` (old 673, 273 flips), powered
   `289/539` (old 430, 141 flips) and leaves the 16kb corpus `38/38` rejected both ways.
3. **`experiments/gpu-sim-4r9k/gen_decision_table.py`** (rewritten by gpu-sim-fl42; it existed
   on main, while `gen_metrics.py` is the new file) publishes `decision_table.json` by re-deriving
   every live threshold and admission from the committed raw columns and the actual grid, checking
   agreement with `gate_decision` within tolerance `1e-9` us. The superseded deleted-table result
   is kept labelled BEFORE.
4. **`experiments/gpu-sim-4r9k/measured_gemm.jsonl`**: the stored `residual_us`, `threshold_us`,
   `grid_capped` and `target_usable` columns are renamed
   `stored_residual_us_provenance_only`, `stored_threshold_us_provenance_only`,
   `stored_grid_capped_provenance_only`, `stored_target_usable_provenance_only`: labelled
   provenance-only, NEVER live admission inputs. A test moves them and proves `gate_decision`
   does not move.
5. **`experiments/gpu-sim-4r9k/run.sh`** stops asserting `usable == 24` against stored fields:
   it re-derives live admission from kernel_us/within_std_us/size, asserts agreement with
   `gate_decision` within `1e-9` us, asserts the live count `20/24`, prints the superseded
   deleted-table `24/24` only as a labelled BEFORE comparison, and asserts the moved cells.

## What moved, and why (cells 0-3)

Live computed `grid_capped(grid)` is False on all 24 rows (the stored `grid_capped` column was
stale True on 20 of them); the moved cells are all blocked by the live compute-bound threshold:

| build_idx | size | block | grid | kernel_us | live threshold_us | BEFORE deleted-table threshold_us | live reason |
|---|---|---|---|---|---|---|---|
| 0 | 262144 | 256 | [4, 4, 1] | 2.9760000000000004 | 5.92 | 0.39 | below_threshold |
| 1 | 262144 | 256 | [2, 8, 1] | 2.704 | 5.92 | 0.39 | below_threshold |
| 2 | 2097152 | 256 | [8, 8, 1] | 4.768 | 5.92 | 0.39 | below_threshold |
| 3 | 2097152 | 256 | [4, 16, 1] | 4.255999999999999 | 5.92 | 0.39 | below_threshold |

Each cleared the deleted size table's `0.39` us bar derived from its stored `0.078` us residual,
and each is below the live `5.92` us bar (`5 * nearest_residual(size)`). Cells 4-23 stay live
usable. **The old number stays labelled as the deleted table's output:** `BEFORE (superseded
deleted size table): 24/24`; it is not silently replaced by 20/24, and the old pre-4r9k gate's
`0/24` (`stored_target_usable_provenance_only`) is also labelled. The record in `metrics.json`
carries the four moved cells with their `why` strings; `output.log` prints the same.

## Consumer inventory (gpu-sim-6ofy)

Because fl42 changes files that can see the residual, `experiments/gpu-sim-6ofy/scan_consumers.py`
CONSUMERS was updated for `4r9k/gen_ac3.py`, `4r9k/run.sh`, the rewritten
`4r9k/gen_decision_table.py` and the new `4r9k/gen_metrics.py`, and `consumers.json` plus 6ofy's
`metrics.json`/`output.log` were
regenerated (never hand-edited). The 4r9k gate_decision entries now report live `20` usable,
re-derived at `1.184` = `20`, zero flips; 6ofy's residual-floor tests stay green.

## Record and checks

* `experiments/gpu-sim-fl42/measure.json` declares the measuring mode; `run.sh --measure`
  writes `metrics.json` and its transcript `output.log`; `run.sh --verify` checks both.
* `metrics.json` re-derives every threshold/admission from the committed rows with tolerance
  `1e-9` us and asserts the provenance columns are not read by live admission.
* `tests/test_ac3_plant.py` (4 tests) plants a synthetic matmul row that the old stored-residual
  gate accepts and the live contract rejects, re-derives every decision-table threshold with
  tolerance and verifies the moved cells, the AC3 real-corpus counts, and that mutating the
  stored provenance columns cannot move `gate_decision`.
* `tests/test_fl42_4r9k_record.py` (4 tests) checks the record is reproducible, names the moved
  cells and why, keeps the BEFORE label, and that FINDINGS decimals live in `metrics.json`.
* `tests/test_6ofy_residual_floor.py` (19 tests) stays green after the consumer-inventory
  regeneration (including the scanner `--check`).

Reproduce: `bash experiments/gpu-sim-fl42/run.sh --measure` (CPU only, no device), then
`bash experiments/gpu-sim-fl42/run.sh --verify`.
