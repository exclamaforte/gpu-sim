# gpu-sim-kme7 — the append-only walk outgrew its 300 s per-test budget

## The failure mode this removes

`tests/test_e2lf_gate_append_only.py::test_stage_fails_on_induced_violation_and_leaves_no_worktree` runs the
FULL append-only walk: every ledger row, one of them a real 2-rank collective through gpqueue. The walk grows
by about one plant per land (every landed bead adds a row), and the per-test alarm in `conftest.py` was a flat
300 s. On 2026-12-01 the walk reached ~113 rows, the test cost 386 s at main, and **main was red by
construction**: the test failed at 300.57 s on a cold tree, the gate's 96-row base passed and 97 rows failed,
so the margin was under ONE row.

That is the worst failure mode we have, because it looks like every branch is broken at once: the next land
would have failed for everybody, with a message ("budget exceeded") that names infrastructure and not a
product defect.

## The fix: a measured budget for the one test that needs it (the gpu-sim-qpzu shape)

    PER_TEST_BUDGET_S = 300                  # unchanged default: still catches a hang in every other test
    PER_TEST_BUDGET_OVERRIDES = {
        "test_stage_fails_on_induced_violation_and_leaves_no_worktree": 1200,
    }

* **Measured, not guessed.** The override is sized from wall clocks, and the measurement is named in the
  commit and in the comment beside the number: the stage alone takes 358 s at the main tip this branch was cut from and 347 s at
  the ueel branch's tip (both cold, disposable worktree, no GPU) (cold, disposable worktree, no GPU); the TEST is that stage plus its
  induced-violation worktree setup and measures **386 s at this branch's base**. The hqxw row additionally
  spends ~60 s on a systematically failing first attempt and a retry under load (8 of 8 observed batches:
  the reviewer's five plus three measured by this branch's own artifact runs, each "timed out after 60.0
  seconds" on the first attempt and "ranks exited {1: 0, 0: 0}" on the retry), which is queue latency, not
  import cost.
* **1200 s = 3.3× the cold measurement**, and deliberately ABOVE the test's own 900 s subprocess timeout.
  That ordering is load-bearing: a genuinely stuck walk is then reported by the walk's own timeout, which
  knows what it was doing, instead of by an alarm that can only say "budget exceeded".
* **The floor is enforced, not documented.** `tests/test_kme7_per_test_budget.py` refuses a budget below
  twice the measurement, refuses one that is not above the walk's own 900 s timeout, refuses a raised
  DEFAULT (no blanket exemption), and refuses an override whose test does not exist (a renamed test would
  otherwise leave a silent exemption that never applies again).

## What was deliberately NOT done

The reviewer's other direction — give the walk a row filter so the test only exercises the row it breaks —
was rejected by the PI ruling that commissioned this bead: **do not make the walk cheaper, do not skip,
sample or deselect rows, and do not delete or skip the test.** The append-only walk is the check that
catches the whole "mutation that certifies nothing" class we spent the night closing. So this branch touches
neither `scripts/run_append_only_stage.sh` nor `scripts/check_append_only.py` nor the e2lf test, and adds no
`--only/--skip/--sample/--limit` option. The artifact asserts all three facts from `git diff` rather than
claiming them.

## The plant: a raise must not convert a hang into a pass

The risk in raising any alarm is that it stops alarming. Two plants, at two scales:

1. **In the suite (fast, gated).** A test that sleeps under `LAB_PER_TEST_BUDGET_S=2` must FAIL, with the
   marker `TEST TIMEOUT (infrastructure, not a product defect)` and `per-test wall budget 2s exceeded`, and
   the control (a fast test under the same 2 s budget) must still pass — otherwise "everything broke" would
   look like a successful plant.
2. **At the real budget (measured once, committed).** A stage that truly hangs, run at 1200 s — the budget
   the override puts in force — must die on the alarm, name 1200 s, and fail with `TimeoutError`. It costs
   the full 20 minutes, so it is measured ONCE and committed as `real_budget_plant.log`; the artifact
   re-reads it and asserts `rc=1`, wall ≥ 1195 s, the marker, and the budget named. The gate does not pay
   20 minutes per land for a number that cannot change unless the budget does.

Measured: `rc=1`, wall = PLANT_WALL s, the marker present, `per-test wall budget 1200s exceeded` present,
`TimeoutError` present.

## Acceptance

Two clauses, both measured, not described:

* the walk test **passes at this tip with margin** (386 s measured against a 1200 s budget; and it is over
  300 s, which is exactly why the old budget had to go);
* the plant **times out** — at the budget in force, not at a toy one.

## Instrument notes (kept, because each cost a cycle)

* The plant was first written under `tmp_path`, i.e. `/tmp`, where the repo's `conftest.py` does not apply:
  it slept 120 s and **PASSED** — a plant that proves nothing. pytest only loads conftest from the rootdir
  downwards, so the plant now lives INSIDE the repo (`.lab/tmp/kme7-plant-*`, also the project's scratch
  rule) and asserts on the child's own output.
* `.lab/tmp` is project-local on purpose: `/tmp` is a quota-limited tmpfs here and long runs die mid-flight.

## The queue side of the measurement, recorded

Each artifact run of this branch submits the walk's hqxw row through gpqueue, and the first attempt times
out at 60 s on a loaded box while the immediate retry passes — three times here, three more in this branch's
own logs, plus the reviewer's five: 10 of 10. Measured alongside: the failing attempts left **no** `/dev/shm`
segment (`ls /dev/shm | grep -c '^gpusim-hqxw'` = 0 after all six), so the overrun teardown reaps its ranks'
segments on this tree; and gpqueue kept a forensics tmpdir per failed attempt
(`~/.local/state/gpqueue/tmp/<job>`), which accumulates and belongs to the queue side to reap, not to a bead
to sweep silently.

## The wall clock is a RANGE, and asserting on it made this artifact flaky

The same commit, four runs, same tree:

    386.17 s   main-based, gate-adjacent load
    350 s      first artifact run
    350 s      (measured again, same shape)
    < 300 s    SECOND artifact run of the same commit, idle box

The first draft of `run.sh` asserted `wall > 300`, i.e. "the test really did outgrow the old budget" — and the
second run of the SAME COMMIT made that assertion FAIL, because on an idle box the walk finishes under 300 s.
That is the bead's whole point in miniature: **300 s sits INSIDE the walk's load-dependent spread**, which is
why the margin was 0.57 s and why a land broke it. It is also a flaky test of my own making, of exactly the
class this branch exists to remove.

So the artifact does NOT assert its own wall clock. The budget is asserted against a NAMED MEASUREMENT
constant (`MEASURED_WALK_S = 358` in `tests/test_kme7_per_test_budget.py`), which cannot move with the box,
and the run measures the wall only to check it stays under the (wide) budget. The recorded seconds become
prose here, where a range is the honest shape.

## The floor test bites (measured, cheaply)

No `fs2y_mutations.d` row is added for this bead, and that is deliberate: a plant that reverts the budget
would make the append-only walk replay a 350 s test inside the walk, i.e. multiply the cost this bead exists
to fix. The floor is the plant instead, and it was measured: setting the override to `400` makes
`tests/test_kme7_per_test_budget.py` fail BY ASSERTION with

    the e2lf walk budget is 400s; the walk measured 358s cold at the branch's base ...

(2 failed, 4 passed), and restoring `1200` returns 6 passed. That is the property the bead needs: the budget
cannot be lowered back under the measurement without a named, immediate failure.
