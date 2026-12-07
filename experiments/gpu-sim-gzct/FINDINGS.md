# gpu-sim-gzct: one residual source, four consumers, and the test that keeps it that way

## The defect

gpu-sim-6ofy measured the launch residual (1.184 us) and **deleted the size table**: it was wrong in
both directions, non-monotone, and double-counted a floor the measurement already subtracts. The
table was deleted from `experiments/gpu-sim-8zqr/measure.py`. It was **not** deleted from the four
files that had copied it:

| file | what it carried |
|---|---|
| `experiments/gpu-sim-1jf/compute_metrics.py` | `RESIDUAL_661` five-entry table + nearest() |
| `experiments/gpu-sim-8zqr/parse_powered.py` | `RESIDUAL` five-entry table + nearest() |
| `experiments/gpu-sim-bk9/compute_metrics.py` | `RESIDUAL_661` + `.get(n, 0.027)` fallback, exported into its record |
| `experiments/gpu-sim-nlgf/measure_power.py` | `RESIDUAL` five-entry table + nearest() |

**Four**, not three or nine: the count came from counting (`consumers.json`, and the fourth was found
by scanning rather than reading prose), and bk9 stays in it. A deleted measurement living in four
private copies is how a retired number survives its own retirement.

## The fix

All four now import the one source:

```python
sys.path.insert(0, str(<this file's experiments/> / "gpu-sim-8zqr"))
from measure import RESIDUAL_US, RESIDUAL_MEASURED_BY, nearest_residual
```

bk9 additionally stops exporting its own dict into its record: it now records
`"residual_us": RESIDUAL_US` and `"residual_source": RESIDUAL_MEASURED_BY`, so its provenance is a
pointer to the measurement instead of a copy of it. `nearest_residual(n)` returns the constant for
every size, which is what "the table was deleted" means arithmetically.

## What moves, per consumer, in each consumer's own unit

BEFORE is each consumer's committed record (its own landed output). AFTER is a fresh run of the
consumer's own entry point against the same committed inputs.

| consumer | population | BEFORE usable | AFTER usable |
|---|---|---|---|
| 1jf `compute_metrics.py` | rows (n=807) | 673 | 400 |
| bk9 `compute_metrics.py` | cells (n=25) | 8 | 4 |
| 8zqr `parse_powered.py` | rows (n=539) | 430 | 289 |
| nlgf `measure_power.py` | rows (n=168) | 39 | 33 |

No total: rows, cells, rows, rows are four populations in two units, and adding them is the
counts-must-name-their-unit defect that made this count drift twice in an hour. The same four pairs
appear in 6ofy's rederivation column as a labelled projection; here they are **derived**, not
projected.

## What was NOT done, on purpose

**The four landed records were not regenerated.** Their values are the BEFORE column; rewriting a
landed record moves numbers other beads read. In particular `8zqr/powered_rows.jsonl` and
`powered_usable.jsonl` are 4r9k's input, and 4r9k's `usable == 24` becomes 20 on re-derived rows --
that is **gpu-sim-fl42**, whose whole subject is the difference between re-deriving and reading a
stored column. gzct removes the copies; it does not move a record.

## The test (5 arms, no device)

* the one source is `experiments/gpu-sim-8zqr/measure.py`, `RESIDUAL_US == 1.184`, provenance names
  gpu-sim-6ofy, and the lookup returns the same value at 1 KiB and 16 MiB;
* a scan of every `.py` in the tree finds **no** `RESIDUAL = {`-shaped definition left;
* all four consumers import from `measure` and define no table -- and the list is asserted to be
  exactly four, with bk9 in it, so shrinking the count fails the test;
* **the anti-drift arm**: set the one constant to 1.281 and every consumer's lookup must move with it.
  A private copy keeps returning the old value here, which is precisely how a deleted table outlives
  its measurement. Passing this requires there to be nothing to drift;
* bk9's record names the source, not a dict.

Ledger row `gzct_no_private_residual_copy`, mutation `gzct_private_residual_copy_returns` (put the
table back in `parse_powered.py`): the bound test fails under it (2 failed) and passes on the tree
(5 passed).

## One method note worth keeping

`parse_powered.build_rows()` resolves its trace directory through a CWD-relative path, so calling it
from anywhere but the repo root returns zero rows. The record's measuring mode therefore calls it
from the repo root; a "after usable = 0" column would have been a measurement of the working
directory, not of the consumer.

## Why a closed bead's consumer inventory moved (PI ruling, 2026-12-07)

6ofy's `CONSUMERS` section is a census of every file that can see the launch residual, and 6ofy's own
reproducibility arm re-runs that census against the tree. This branch changed the tree in exactly the
way that arm watches, so the section had to be **regenerated** (`scan_consumers.py --write`, then
6ofy's own `run.sh --measure`) — never hand-edited. Four entries moved because their files stopped
carrying copies and started importing the source: `own_table_copy` → `imports_constant`, with prose
that now says what they import. The rows those files produced are untouched; only their future runs
change, which is what `rederived_at_1_184` already described.

**The verifying bead is itself a consumer.** `experiments/gpu-sim-gzct/gen_metrics.py` re-derives
nlgf's admission rule (`_nlgf_rule(row, residual)`) against nlgf's stored rows in order to prove the
importing consumer agrees with the one source. A file that reads the constant to check another
consumer is, unavoidably, a file that reads the constant. The scanner refused to ignore it, which is
the correct behaviour: an inventory with a hole where its own verifier sits is not an inventory.

**The recursion, stated once so the next reader does not have to ask:** the inventory's own verifier
appears in the inventory. It is *listed* rather than exempted so the count stays honest in both
directions — complete enough to see every reader of the constant, and classified so it cannot inflate
the number that matters. That is why it carries a distinct kind, `verification_replica`: it re-derives
a rule to check it and decides no admission in any published artifact, so production consumers
(`code_under_test`, `imports_constant`, `row_column_reader`, `cli_invoker`) are counted separately
from verification replicas.

**Known limitation, deliberately not fixed here:** the census's detection is a substring test
(`nearest_residual|RESIDUAL_661|RESIDUAL\s*=|gpu-sim-8zqr/measure\.py|from measure import`), so a file
that reads `measure.RESIDUAL_US` after a plain `import measure` is invisible to it — which is the case
for `experiments/gpu-sim-ptr5/gen_metrics.py`. Widening the detection is a change to the check that
grades branches (and it would require ptr5's entry on ptr5's branch); narrowing it, or exempting this
branch's file, would be the "a branch cannot fix the stage that grades it" defect. Neither is done
here.
