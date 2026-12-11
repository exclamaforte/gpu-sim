# yc8k — ae2v's checker must stop asserting the record reproduces on ANY tree

`experiments/gpu-sim-ae2v/check.py` did three things at once: it was the record's
generator, its checker, and an assertion that the current tree still prices the same
way. The third is the defect: on any tree after gj6k/ugo9/xyy1 the record is *supposed*
to have moved, so the checker exited 1 with three `problems` for a record that is
correct as history.

## What changed (check.py only; no metrics change)

| before | after |
|---|---|
| `ring_formula` claims to be "the analytical ring model in src/fakegpu_nccl.c" | `historical_ring_formula` says it is the model the RECORD was measured with (two-branch, pre-xyy1), kept so the record's arithmetic is re-derivable without asserting today's code |
| formula/predicted mismatch >1% → `problems` → exit 1 | recorded as `formula_rel`, not a problem |
| `legacy pred vs enforced delta > 1%` → `problems` → exit 1 | removed as a claim: the recorded agreement was a property of the pre-gj6k enforcement, where both sides shared the packet term |
| no record identity | `MEASURED_AT = "3169b308"`, `RECORD_SHA256 = 562b449e…`; a changed record is the one real failure (exit 2) |
| `--out` writes wherever it is told, including the landed record | on POST-FIX, if `--out` names the landed record it is **not written**; pass another path to keep the fresh numbers for inspection |
| exit 1 when the tree moved on | **POST-FIX**, exit 0, printing the measured commit and pointing at `gpu-sim-hkkh` and `gpu-sim-xyy1` |

`tests/test_ae2v_negative_result.py` and `scripts/fs2y_mutations.d/ae2v_negative_result.py`
are untouched (they pin the historical numbers, which were true when measured), and
`experiments/gpu-sim-ae2v/metrics.json` is byte-identical throughout.

## Verification

On the current tree, fed the post-fix runs captured for xyy1's STEP 2:

```
$ python3 experiments/gpu-sim-ae2v/check.py --runs <runs.jsonl> --spec <spec.json> \
      --out .lab/tmp/yc8k-postfix.json
POST-FIX: the current tree no longer produces this record (measured at 3169b308); the
record is UNCHANGED and remains the historical negative.  Why it moved: gpu-sim-hkkh
(experiments/gpu-sim-hkkh/FINDING.md) and gpu-sim-xyy1 (experiments/gpu-sim-xyy1/FINDING.md).
rc=0, problems=[], post_fix=true, superseded_by=[gpu-sim-hkkh, gpu-sim-xyy1]
```

(`post_fix.log` is the full transcript.) Naming the landed record as `--out`:

```
not rewriting the landed record (--out names it); pass another --out to keep the fresh numbers for inspection
rc=0, record sha256 unchanged
```

(`record_target.log`.) And the record's own pinned test is untouched and passes:

```
$ python3 -m pytest -q tests/test_ae2v_negative_result.py
1 passed in 0.05s
```

## Not in scope

How the gate's staleness stage should treat a pinned historical record is
`gpu-sim-a71c`; no `measure.json` knob was added here.
