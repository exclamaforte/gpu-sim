# gpu-sim-9jpn: the candidate-suite cache is judged on a field it never wrote

## The defect, measured

One gate run contradicted itself in adjacent lines:

```
PASS: candidate suite REUSED: green verdict for tree fca3921b6232 measured 08:02:45Z (cache key 87ae78a91411); the suite was NOT re-executed
FAIL: the BRANCH side's suite measurement is INCOMPLETE (candidate suite REUSED: ...)
```

`suite_measurement_complete()` (lab.py) requires `outcome == 'pass'` **and** `delta['summary_present']`, while
`candidate_suite_delta_snapshot()` wrote entries whose delta carried only `baseline`, `current`,
`current_ids`, `env_ids` — **19/19 gpu-sim entries and 31/31 harness-root entries had no `summary_present`
key at all**. So every cache REUSE was judged incomplete: the better the cache worked, the more gates failed.
Mirror of gpu-sim-ddo0, where a cached base was reported as *measured fresh* — same missing field, opposite lie.

## The fix: the cache RECORDS completeness (ruling (a))

Chosen and recorded: completeness is a property of the MEASUREMENT, so the producer stores it. (b) — relaxing
the checker — was NOT taken: the checker still requires the field, so the protection cannot widen. Nothing
defaults a missing key to `True`; that default is how the ddo0 lie happened.

Two edits in the harness (`/home/gabe/pi-research-lab`, branch `lab/gpu-sim-9jpn`):
`CANDIDATE_DELTA_KEYS` gains `summary_present`, `summary_zero`, `summary_line` so the snapshot keeps them, and
`run_unit_suite` writes them into the caller's delta at the measurement, before any return.

## Arms, executed

| arm | what it requires | result |
|---|---|---|
| 1 a complete cached delta is judged COMPLETE | reuse proceeds | pass |
| 2 an entry with NO `summary_present` is still INCOMPLETE | the protection does not regress | pass |
| 3 the snapshot keeps the field the checker reads | the mechanical link | pass |
| 4 the plant, executed as a TEST | a copy of `lab.py` with only the whitelist reverted must make arm 1 FAIL | pass |

4 new tests plus 35 neighbouring suite-delta tests, on the harness branch. A plant nobody executes is a
comment, so arm 4 runs the reverted copy rather than describing it.

## Why this bead blocks landing

Until it is in the running `lab.py`, any bead whose gate reuses a cached candidate suite is refused as
"INCOMPLETE" no matter what its tree does — gpu-sim-7q3w.6 is green at 18/18 and refused exactly that way.
