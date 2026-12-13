# gpu-sim-a225 -- qlac's SUITE.md checked against its own operands

The bead corrects three lines of the **landed** record
`experiments/gpu-sim-qlac/SUITE.md` (artifact-only; no test or code movement
in the product). The record to prove is the DOCUMENT, so this directory is a
checker of that document, and every claim it makes is a function of the
committed bytes of `SUITE.md` alone -- `.lab/runs/...` is per-clone and is
never read.

## The three defects and the corrected text

1. **The segment total did not follow from its operands.** The record said
   `170 segments, 16.86 GB`. 170 x 75,505,664 B = 12,835,962,880 B =
   **12.84 GB = 11.95 GiB**, which is exactly the record's own measured line
   (`170 segments, 170 x 75,505,664 B = 12.84 GB = 11.95 GiB, zero live
   owners, /dev/shm at 80%`). 16.86 GB would be 223 segments. (This README
   itself carried the mis-multiplied total -- the rework verdict has the
   digits -- until the rework; the checker now computes it, so the document
   cannot regress behind a green run.)
2. **The record quoted only the author's clean run.** The pre-submit capture
   that GATED the submission is `.lab/runs/gpu-sim-qlac/unit-suite.log`
   (16:14Z), whose last line is
   `1 failed, 1390 passed, 17 skipped, 4 deselected, 4 warnings in 982.51 s
   (0:16:22)` and whose single failure is
   `tests/test_vuoq_collect_guard.py::test_checker_refuses_syntax_breaking_plant`.
   The record now names both runs, one number per fact. The two summaries say
   `4 deselected` and `21 skipped` respectively because they run different
   lanes; the EXECUTED set is the same 1391 tests, which is what "the same
   selection" claims.
3. **A local time was labelled Z.** `2026-11-30 07:53Z` -> `15:53Z (07:53 PST)`.

The corrected doc also carries the earlier correction of the
`1 failed, 1388 passed, ...` line: the first draft of the fix quoted numbers
that were not this capture; `check_text` refuses that shape as retired.

## The checks

`verify_suite_record.py` recomputes the arithmetic, requires the two run
summaries and the failing id, requires the UTC-labelled stamp, and refuses the
retired values (`16.86 GB`, `1388 passed`, `898.92 s`, `2026-11-30 07:53Z`).
`run.sh`:

    bash run.sh              # verify, write output.log, derive metrics.json
    bash run.sh --measure    # re-derive metrics.json
    bash run.sh --check      # replay into scratch; byte-compare both files

`tests/test_a225_suite_record_truth.py` imports the SAME `check_text`, so the
gate's record and the test cannot drift; its negative control doctors the text
with the pre-fix misquote and requires the checker to red. The fs2y row
`a225_suite_record_truth` binds that arm, and its mutation
`a225_suite_record_misquote` (scripts/fs2y_mutations.d) restores the misquote
and changes the doc's byte length, so it kills the bound arm by assertion.

## Deletion provenance

The two lines this record replaces were added by the qlac land
`40f03aeb333a`; an empty commit carries
`DELETES-LANDED:experiments/gpu-sim-qlac/SUITE.md:40f03aeb333a:...` so
`scripts/check_deletes_landed.py --base main` verifies the deletion against
that land rather than exempting a path.
