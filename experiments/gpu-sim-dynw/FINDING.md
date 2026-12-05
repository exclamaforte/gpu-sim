# gpu-sim-dynw: a suite timeout discarded its own evidence

## The defect, measured

gpu-sim-9jpn attempt 6 at `6e583a49` ended with exactly this, and nothing else:

```
FAIL: GATE-DEFERRED: unit suite timed out after 1800s CPU-side
```

No count, no last test name, no log tail. The suite had run for 30 minutes and the gate could not say
whether it needed 5 more seconds or was wedged on one test. That is the difference between "the suite is
too large for the cap, and the cap or the suite budget is wrong" (gpu-sim-fwc6) and "one test hangs"
(a defect in that test) -- two different owners, two different fixes.

The cause is in the harness (`pi-research-lab/lab.py`, `run_unit_suite`):

```python
except subprocess.TimeoutExpired as exc:
    if not require_green:
        return ("timeout", f"unit suite timed out after {timeout}s CPU-side")
    suite_timeout = exc
    output = "\n".join(...)          # exc.stdout/exc.stderr
...
    # 7lq9: capture the child's full stdout/stderr to a stable path ...
    _cp.write_text(output, ...)
```

The early return happens BEFORE the capture block, and `output` is only assembled on the
non-timeout path. The gate that timed out was the non-`require_green` caller, i.e. exactly the path that
returned first. `TimeoutExpired` already carries `exc.stdout`/`exc.stderr`, so this was discarded
evidence, not unavailable evidence: the one case where "how far did it get?" matters most was the case
that wrote nothing.

## The fix (harness branch `lab/gpu-sim-dynw` in `pi-research-lab`)

1. Both callers assemble the partial output; the early return is gone.
2. A killed run writes the SAME stable capture path a completed run uses, with a `PARTIAL:` header naming
   the wall budget that was exceeded, so a reader cannot mistake it for a finished run.
3. The refusal text names the capture path, and names the capture error when the write itself failed
   (a remedy nobody can follow is worse than no remedy).
4. Timeout semantics are unchanged, and the completed path is byte-identical: no header, no reformatting.

## The arms (tests in the harness branch; results committed here)

| arm | what it pins |
|---|---|
| `test_1_timeout_leaves_the_partial_log_and_names_it` | the partial log exists at the capture path and holds the child's own output; the refusal strings it |
| `test_2_capture_is_marked_partial_and_carries_the_budget` | the file starts `PARTIAL:` and its header carries the 1800s budget |
| `test_3_completed_run_is_captured_byte_identically` | a normal completion is captured byte-for-byte, for both `require_green` values |
| `test_4_plant_restoring_the_early_return_makes_arm_1_fail` | with the early return put back, no capture is written and the old message returns -- the arm is red for the defect |

`arm_results.json` is derived from the harness run's verbose log (`output.log`) by `gen_arm_results.py`
(no hand-typed verdicts, no timings read); `metrics.json` is derived from it by `gen_metrics.py`. The
chain is auditable end to end: `output.log` -> `arm_results.json` -> `metrics.json`.

The log is written with the harness checkout and the interpreter replaced by `$HARNESS_ROOT` and
`$HARNESS_PYTHON`, because an artifact may not cite a prunable worktree: this bead's first submission
was refused for exactly that, and the substitution is the fix (every test id and verdict is untouched).

## Not claimed

* The cap is untouched. `SUITE_HARD_CAP` stays 1800s; this change only stops discarding the evidence that
  shows whether the cap was the cause. The budget question belongs to gpu-sim-fwc6.
* The ABSOLUTE-cap stall return (the `killed_at_cap` branch) still returns before the capture and still
  discards its `_out`. It is the same class in a sibling branch; it is left as it was so this change does
  not move any timeout semantics, and it is named here rather than silently fixed.
* This record does not prove the harness change. The harness branch's own arms do; loading the new
  `lab.py` into the running daemons is the PI's restart.

## Reproduce

```bash
HARNESS_ROOT=<checkout of pi-research-lab at branch lab/gpu-sim-dynw> \
  bash experiments/gpu-sim-dynw/run.sh
```

re-runs the four arms, regenerates `arm_results.json` from the (path-sanitized) log and refuses if it differs
from the committed bytes. "Sanitized" means PATHS only: the checkout and the interpreter are replaced by
`$HARNESS_ROOT`/`$HARNESS_PYTHON`, while the tool versions and the `4 passed in Xs` line stay as the tools
printed them. Reproducibility is asserted on `arm_results.json` (test ids + verdict tokens), never on the
timing line, which is why the log keeps it honestly instead of being scrubbed to look deterministic., then regenerates `metrics.json` and refuses on any difference. Without
`HARNESS_ROOT` it still regenerates the record, which is what the gate's staleness stage asks of it.
Nothing tracked is written: every intermediate goes to `.lab/tmp/dynw-record/`.

## Interaction with the candidate-suite cache (observed 2026-12-05T19:47Z)

A timeout now leaves a PARTIAL capture that names its budget. The gate must not certify
one as a green suite verdict, and this bead's runs showed the same shape from the other
side: at 19:47Z this branch's gate REUSED a cached green verdict for its tree
(`.lab/candidate-suite-cache.json` key `bfadb6c348e0`, tree `29b28d26344f`) whose stored
entry has fields `[delta, detail, outcome, tree, ts]` and no `summary_present`, so the id
set could not be recovered and the delta was refused as INCOMPLETE. That is gpu-sim-9jpn
(live until its writer fix lands), and it is the same rule the partial capture needs: a
capture that does not carry the summary/id set is PARTIAL, and a partial capture is never
a pass.

The 29 pre-fix entries were evicted (`kept 0, dropped 29`; backup under `.lab/tmp/`) so
the gate takes a cache MISS and judges the live capture. The eviction is a stopgap; the
fix is 9jpn's writer, which stores `summary_present` so absence stays INCOMPLETE.

## The neighbouring harness test (the reviewer's NEEDS-REWORK blocker)

The harness's own `tests/test_lab.py::UnitSuiteConfigTest::test_timeout_reports` asserted the exact
pre-fix string, so the first version of the fix left the harness suite red. The rework updates that
assertion deliberately (the exact new string, with the capture path; the file exists and starts
`PARTIAL:`), adds the `partial log UNAVAILABLE` case, and keeps the timeout outcome independent of
whether the diagnostic could be saved.

Evidence, recomputed in this environment at the reworked harness tip: `tests/test_lab.py` plus the six
neighbouring files (`test_5ggi_quota_defer`, `test_63lc_stale_close_expiry`, `test_dhvr_suite_budget`,
`test_n43l_paired_host`, `test_qilx_gate_deferral`, `test_se8m_gate_abort`) plus these four arms =
**1198 passed / 2 skipped / 0 failed**; at the pre-fix parent, in a disposable worktree,
`tests/test_lab.py` alone = **1104 passed / 2 skipped / 0 failed**. Zero failing ids at both tips, so
the delta is empty: no id is new and none was resolved. (The reviewer measured 14 pre-existing failures
at both tips in their environment; the delta is empty in both accounts, which is the property that
matters -- this record cannot see that suite, so the delta, not the record, is the evidence.)
