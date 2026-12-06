# gpu-sim-fwc6 — the suite has a budget now, and two lanes

**Bead:** gpu-sim-fwc6. **Measurement:** `durations.json` (per-test wall + CPU) and
`conditions.json` (the host conditions it was taken under).

## The problem, stated as cost

The suite was 22.5 minutes when this bead was filed and ~26 minutes when it was measured.
Every submission paid it, every time, on a 2-core box cgroup-limited to a 200% CPU quota
and shared with another project. It grew by minutes per bead (oi4m ~+140 s, wty2 +274 s,
u5r4 +70 s were named at filing). A slow suite gets sampled rather than run, and sampling
is how gpu-sim-1486's five unregistered skips survived two lands (gpu-sim-u5q0).

## The measurement

One full-lane suite run: 1651 test items (1610 functions) on this host, **1532.7 s of
per-test wall time** and **1355.5 s of CPU inside the test processes** (children
included), in a suite whose own wall clock was 1569 s — the difference is collection and
session fixtures, which no test window covers. Conditions (`conditions.json`): idle 59.1 %,
MemAvailable 11404 MiB, load1 26.1, with a foreign project's suite on the other core.

The distribution is a long tail, not a curve: 1563 items under 1 s, 58 at 1–5 s, 18 at
5–20 s, 5 at 20–60 s, 6 at 60–300 s, 1 above 300 s. The median test is 14 ms.
**The 20 slowest items are 80.8 % of the measured per-test wall time.**

| wall | cpu | test |
|---|---|---|
| 412.0 s | 565.3 s | `test_e2lf_gate_append_only.py::test_stage_fails_on_induced_violation_and_leaves_no_worktree` |
| 185.7 s | 184.3 s | `test_error_budget_ranking.py::TestErrorBudgetRanking::test_bw_anchor` |
| 134.6 s | 19.6 s | `test_4j4u_close_audit_skip.py::test_close_audit_audits_with_db` |
| 75.9 s | 70.5 s | `test_ledger_node_ids.py::TestLedgerNodeIds::test_all_rows_resolve` |
| 62.1 s | 53.1 s | `test_hsuv_manifest_relative.py::TestHsuvBuildScratch::test_build_into_scratch_produces_byte_identical_manifest` |
| 61.1 s | 59.9 s | `test_bch9.py::TestBch9::test_elq2_cross_check_zero_mismatches` |
| 60.5 s | 60.1 s | `test_bch9.py::TestBch9::test_metrics_reproducible` |
| 35.2 s | 33.6 s | `test_overfit_111.py::TestOverfitSanity::test_overfits_fixed_real_subset` |
| 33.5 s | 25.3 s | `test_96uk_mutation_byte_length.py::MutationByteLengthTest::test_every_mutation_changes_byte_length` |
| 30.2 s | 29.9 s | `test_training_loop_96.py::TestLoopOnRealData::test_train_eval_checkpoint_resume` |
| 27.0 s | 6.6 s | `test_6f9q_collect_ignore.py::test_collect_only_clean` |
| 20.4 s | 20.0 s | `test_3v6d3_nccl_enforce.py::test_allreduce_trace_has_enforced_within_5pct` |
| 19.4 s | 19.2 s | `test_pin_coverage.py::TestPinCoverage::test_all_run_sh_pinned` |
| 18.5 s | 18.1 s | `test_98mp_nat_offload.py` (small/medium/large items) |
| 17.3 s | 16.9 s | `test_4j4u_close_audit_skip.py::TestCloseAuditSkip::test_passes_where_close_is_unproven` |
| 15.2 s | 14.8 s | `test_7lq9_suite_capture.py::SuiteCaptureTest::test_capture_is_written_for_a_completed_run` |
| 14.9 s | 2.1 s | `test_bch9.py::TestBch9::test_cross_check_is_not_vacuous` |
| 14.4 s | 3.6 s | `test_append_only.py::TestLedgerNodeIds::test_ledger_node_ids_resolve` |
| 9.6 s | 9.2 s | `test_error_budget_ranking.py::TestErrorBudgetRanking::test_the_ranking_is_stable` |
| 9.3 s | 0.2 s | `test_hsuv_manifest_relative.py::TestHsuvBuildScratch::test_scratch_build_is_not_the_tree` |

Why WALL and CPU are both recorded: this box is shared, and a foreign job can make an
honest 70 s test take 301 s (gpu-sim-u5r4's row test under cclm's 51-thread
`sample_gate`). CPU barely moves with a noisy neighbour, so the pair separates "expensive
test" from "busy box". The CPU column also says something about the TEST: the e2lf walk
burns 565 s of CPU and the close-audit test spends 135 s of wall on 20 s of CPU (it waits
on the queue), while `test_bw_anchor` is genuinely 184 s of arithmetic.

The first pass of this instrument reported `cpu 0.0` for the e2lf walk: `os.times()`
excludes waited children and the expensive tests are subprocess-driven. The record is the
second pass, with children counted.

## The policy

**Threshold: 90 s. Fast lane: the gate. Slow lane: `GPUSIM_FULL_SUITE=1`.**

The measured distribution has a wide gap between 75.9 s and 134.6 s. A 90 s threshold takes
exactly the three tests that cost more than two minutes (412 s, 186 s, 135 s — **47.8 %**
of the measured per-test wall) and keeps every test that fits a minute-scale gate,
including the four 60–76 s checks the gate should not lose (ledger node-id resolution, a
byte-identical manifest build, bch9 ×2). The resulting fast lane is **800.3 s** of per-test
wall inside a **1100 s budget**; with ~30 s of collection that is ~830 s against
`SUITE_TIMEOUT` 1200 s and `SUITE_HARD_CAP` 1800 s.

60 s was the first candidate and is recorded in `threshold_curve`: it moves seven functions
and cuts the lane to 541 s, but it sits INSIDE the 60–76 s cluster, so which of those
checks the gate runs would be decided by the next measurement rather than by the rule.
90 s and 120 s select the same three tests; 90 is the lower edge of the gap.

What leaves the fast lane, by file (`excluded_by_file`): the append-only walk (e2lf; the
gate also runs that walk as its own hard stage), the error-budget ranking sweep, and the
close-audit-with-db check. Unlike the 60 s alternative, nothing gate-critical leaves.

- `scripts/suite_lanes.py` holds the numbers the suite uses; `policy.json` records the
  rule, the two commands and the measurement it was derived from.
- A test carries `@pytest.mark.slow` iff its MEASURED wall time is at or above the
  threshold. `conftest.py` deselects those in the fast lane and prints which lane ran plus
  what THIS run measured at/over the threshold (report only — never a pass/fail).
- `tests/test_fwc6_slow_lane.py` refuses drift in both directions: an unmarked test over
  the threshold (the gate would keep paying) and a marked test under it (the gate would
  skip work for no measured reason). It also refuses the recorded policy disagreeing with
  the constants, and refuses a fast lane over its budget. Plant: `fwc6_policy_threshold`
  (mutating the recorded threshold turns that test red).

## On `SUITE_HARD_CAP`

The cap does not move. The measured fast lane is 800.3 s of per-test wall (~830 s with
collection) against `SUITE_HARD_CAP` 1800 s and `SUITE_TIMEOUT` 1200 s, so a gate runs the
suite it is asked to run without being sampled. The paired arithmetic that motivated this
bead also resolves: 800 × 2 = 1600 s < `ci_gates` `TIMEOUT_S` 2400, where the pre-lane
suite was 1533 × 2 = 3066 s. Nothing is raised to make a slow suite fit; the suite is split
so that a gate pays for what a gate needs.

## What is NOT claimed

- Not claimed: the three slow tests are "slow for a bad reason". The split is a cost
  decision; it says nothing about whether their work is duplicated. wty2 re-running the
  full stageD analysis per plant and oi4m spawning the full append-only checker per test
  (both named at filing) are still worth fixing — that is how the slow lane shrinks.
- Not claimed: the threshold is stable. It comes from one committed measurement whose
  conditions are recorded; a new measurement is taken with `--measure` and compared, never
  silently substituted.
- Not claimed: the fast lane covers what the slow lane covers. Anything that needs the slow
  tests must run `GPUSIM_FULL_SUITE=1`; the gate log prints the lane and the count.
- Not claimed: the measurement's suite run was green. It exited 1 on ONE id,
  `test_dliz_gate_citations.py::test_gate_citations_green`, because this record's own
  `metrics.json` did not yet carry the `gate` citation that `scripts/check_gate_citations.py`
  requires of every `experiments/*/metrics.json` (the other UNVERIFIABLE lines are
  reported, not failed). It now declares `gate: none -- ...` and the check is green; the
  timings were never affected.

## Reproduce

```bash
bash experiments/gpu-sim-fwc6/run.sh            # regenerate metrics.json; refuse on drift
bash experiments/gpu-sim-fwc6/run.sh --measure  # new ~26-minute measurement into .lab/tmp
GPUSIM_FULL_SUITE=1 python -m pytest -m "not multiproc" tests/   # the full lane
```
