# gpu-sim-fwc6 — the suite has a budget now, and two lanes

**Bead:** gpu-sim-fwc6. **Measurement:** `durations.json` (per-test wall + CPU) and
`conditions.json` (the host conditions it was taken under).

## The problem, stated as cost

The suite was 22.5 minutes when this bead was filed and ~25 minutes when it was measured.
Every submission paid it, every time, on a 2-core box that is cgroup-limited to a 200% CPU
quota and shared with another project. It grew by minutes per bead (oi4m ~+140 s, wty2
+274 s, u5r4 +70 s were named at filing). A slow suite gets sampled rather than run, and
sampling is how gpu-sim-1486's five unregistered skips survived two lands (gpu-sim-u5q0).

## The measurement

One full-lane suite run (1651 test items, 1610 functions) on this host: **1453.1 s of
per-test wall time**, 320.6 s of CPU in the test processes, in a suite whose own wall
clock was 1483 s (the difference is collection and session fixtures, which no test window
covers). Conditions during the run (`conditions.json`): idle 47%, MemAvailable 7243 MiB,
load1 22.3, with a foreign project's suite holding the other core for part of it.

The distribution is a long tail, not a curve:

| bucket | tests | | bucket | tests |
|---|---|---|---|---|
| < 1 s | 1562 | | 20–60 s | 10 |
| 1–5 s | 57 | | 60–300 s | 3 |
| 5–20 s | 18 | | ≥ 300 s | 1 |

**The 20 slowest tests are 80.6 % of the measured per-test wall time.** The median test is
13 ms. The 20 slowest (wall / CPU, CPU includes waited children):

| wall | cpu | test |
|---|---|---|
| 409.4 s | (child-bound) | `test_e2lf_gate_append_only.py::test_stage_fails_on_induced_violation_and_leaves_no_worktree` |
| 197.5 s | 195.0 s | `test_error_budget_ranking.py::TestErrorBudgetRanking::test_bw_anchor` |
| 68.8 s | | `test_hsuv_manifest_relative.py::TestHsuvBuildScratch::test_build_into_scratch_produces_byte_identical_manifest` |
| 65.2 s | | `test_ledger_node_ids.py::TestLedgerNodeIds::test_all_rows_resolve` |
| 56.6 s | | `test_bch9.py::TestBch9::test_metrics_reproducible` |
| 56.5 s | | `test_bch9.py::TestBch9::test_elq2_cross_check_zero_mismatches` |
| 54.1 s | | `test_4j4u_close_audit_skip.py::test_close_audit_audits_with_db` |
| 35.2 s | | `test_bd_ready_filter.py::TestAgainstTheRealDatabase::test_a_bead_blocked_by_an_OPEN_issue_stays_hidden` |
| 33.8 s | 32.1 s | `test_overfit_111.py::TestOverfitSanity::test_overfits_fixed_real_subset` |
| 27.1 s | 26.8 s | `test_training_loop_96.py::TestLoopOnRealData::test_train_eval_checkpoint_resume` |
| 24.9 s | 18.6 s | `test_96uk_mutation_byte_length.py::MutationByteLengthTest::test_every_mutation_changes_byte_length` |
| 24.8 s | | `test_bd_ready_filter.py::TestStatusLookupFailsLoudly::test_the_live_map_is_not_all_closed` |
| 21.8 s | | `test_close_requires_artifact.py::TestCoverageMustBeProven::test_a_fully_covering_query_is_proven` |
| 21.1 s | 19.9 s | `test_3v6d3_nccl_enforce.py::test_allreduce_trace_has_enforced_within_5pct` |
| 15.4 s | | `test_append_only.py::TestLedgerNodeIds::test_ledger_node_ids_resolve` |
| 13.6 s | | `test_sensitivity_radius.py::test_script_runs` |
| 13.0 s | | `test_qpzu_ci_gates_budget.py::test_a_hang_above_the_old_plant_value_still_names_itself` |
| 11.7 s | | `test_6f9q_collect_ignore.py::test_collect_only_clean` |
| 10.6 s | | `test_g8wc_gqa.py::test_train_accepts_n_kv_heads` |
| 10.4 s | | `test_s11n_stage_teardown.py::TestStageTeardown::test_the_stage_refuses_to_remove_a_tree_whose_job_cannot_be_settled` |

Why WALL and CPU are both recorded: this box is shared. A foreign job can make an honest
70 s test take 301 s (gpu-sim-u5r4's row test under cclm's 51-thread `sample_gate`). CPU
barely moves with a noisy neighbour, so the pair separates "expensive test" from "busy
box". The CPU column also says something about the TEST: the e2lf walk's wall is spent in
a child process, `test_bw_anchor` genuinely burns 195 s of CPU, and a test with a large
wall and no CPU is waiting on something (a subprocess, the database, the queue).

## The policy

**Threshold: 60 s. Fast lane: the gate. Slow lane: `GPUSIM_FULL_SUITE=1`.**

The measured distribution has one clean structural break: two tests cost 409 s and 197 s,
then four cost 69/65/57/57 s, then everything else is under a minute. At 60 s the fast lane
keeps every test that fits a minute-scale gate and moves the four that cost more than a
minute — 51.0 % of the measured per-test wall. The resulting fast lane is **712 s** of
per-test wall (measured), inside a **1000 s budget**.

The curve is in `metrics.json` (`threshold_curve`), because the threshold is a choice on a
curve, not a fact: at 30 s nine functions leave the lane and it drops to 476 s, but the
extra five are real-database and manifest checks (bch9 ×2, 4j4u, bd_ready, overfit) that
the gate should keep; at 120 s only the two dominant tests leave and the lane is 846 s.
60 s is where the lane stops being "everything" without becoming "everything cheap".

What leaves the fast lane, by file (`excluded_by_file`): the append-only walk (e2lf; the
gate also runs that walk as its own hard stage), the error-budget ranking sweep
(error_budget_ranking), a byte-identical-manifest build (hsuv), and the ledger node-id
resolution (ledger_node_ids). The last two are gate-relevant checks that now run nightly:
that is the cost of this threshold and it is stated here rather than discovered later.

- `scripts/suite_lanes.py` holds the numbers the suite uses; `policy.json` records the
  rule, the two commands and the number it was derived from.
- A test carries `@pytest.mark.slow` iff its MEASURED wall time is at or above the
  threshold. `conftest.py` deselects those in the fast lane, and prints which lane ran and
  what THIS run measured at/over the threshold (report only — never a pass/fail).
- `tests/test_fwc6_slow_lane.py` refuses drift in both directions: an unmarked test over
  the threshold (the gate would keep paying) and a marked test under it (the gate would
  skip work for no measured reason). It also refuses the recorded policy disagreeing with
  the constants, and refuses a fast lane over its budget. Plant: `fwc6_policy_threshold`
  (mutating the recorded threshold must turn that test red).

## On `SUITE_HARD_CAP`

The cap does not move. The measured fast lane is 712 s of per-test wall (+ ~30 s of
collection), against `SUITE_HARD_CAP` 1800 s and `SUITE_TIMEOUT` 1200 s, so the gate runs
the suites it is asked to run without being sampled. The paired arithmetic that motivated
this bead also resolves: 712 × 2 = 1424 s < `ci_gates` `TIMEOUT_S` 2400, where the
pre-lane suite was 1483 × 2 = 2966 s. Nothing is raised to make a slow suite fit; the suite
is split so that a gate pays for what a gate needs.

## What is NOT claimed

- Not claimed: the four slow tests are "slow for a bad reason". The lane split is a cost
  decision and says nothing about whether their work is duplicated. wty2 re-running the
  full stageD analysis per plant and oi4m spawning the full append-only checker per test
  (both named at filing) are still worth fixing — that is how the slow lane itself shrinks.
- Not claimed: the threshold is stable. It comes from one committed measurement whose
  conditions are recorded; a new measurement is taken with `--measure` and compared, never
  silently substituted.
- Not claimed: the fast lane covers what the slow lane covers. Anything that needs the
  slow tests must run `GPUSIM_FULL_SUITE=1`; the gate log prints the lane and the count.

## Reproduce

```bash
bash experiments/gpu-sim-fwc6/run.sh            # regenerate metrics.json; refuse on drift
bash experiments/gpu-sim-fwc6/run.sh --measure  # new ~25-minute measurement into .lab/tmp
GPUSIM_FULL_SUITE=1 python -m pytest -m "not multiproc" tests/   # the full lane
```
