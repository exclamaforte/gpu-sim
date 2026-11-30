# gpu-sim-m3q6 — the ledger loss check and the ledger loader must read the ledger the same way

## The measured defect (cvr5 step 3, 2026-11-29)

`gpu-sim-cvr5` step 3 retired the `als2_fixture_shape` ledger row: the row's test imported the
same checker it was validating, so it could never be a product row (`gpu-sim-sxtg` /
`gpu-sim-4lhu`). The retirement was done in the shape the PI ruled: evidence kept under
`tests/fs2y_ledger.d/retired/als2_fixture_shape/` with a README naming the class and the
promotion condition, and the name retired in `tests/fs2y_ledger_meta.json`.

The next `--fast` gate on an otherwise green tree said:

    FAIL: tests/fs2y_ledger.json lost ledger entry 'als2_fixture_shape' (not retired)

Two independent defects in that one line:

1. **The two halves of the loss check disagree about what the ledger contains.**
   * `load_ledger_entries()` (head side) enumerates `tests/fs2y_ledger.d/` with `os.listdir`,
     i.e. **flat**: `tests/fs2y_ledger.d/<name>.json`.
   * `_base_ledger_ids()` (base side) asked git for `ls-tree -r`, i.e. **recursive**, so it also
     read `tests/fs2y_ledger.d/retired/als2_fixture_shape/als2_fixture_shape.json`.

   A row archived one directory down was therefore invisible to the head side and visible to the
   base side, and the walk reported it LOST. It reported exactly the same thing for **main
   against itself**, which is what made it a land blocker for the whole repo.

2. **The message named a file that does not exist.** `tests/fs2y_ledger.json` was deleted when
   `gpu-sim-u6ih` migrated the ledger to shards, and `(not retired)` named neither the file that
   supplies retirements (`tests/fs2y_ledger_meta.json`) nor the ids involved, so the remedy was
   not derivable from the output.

## What changed

* **One rule, used by the base enumerator.** `_is_ledger_row_path(path)` says a row is
  `tests/fs2y_ledger.d/<name>.json` and nothing deeper. `retired/<name>/<name>.json` is
  retirement **evidence**; `tests/fs2y_ledger_meta.json` is what removes a row from the live set.
  This is the parity the bead asked for, stated once instead of twice.
* **`root=` on the three ledger readers** (`_base_ledger_ids`, `check_ledger`,
  `load_ledger_entries`) so the rule can be tested against a scratch repository rather than by
  copying this one.
* **`_lost_ledger_message(name, base_ref)`** names the directory that was enumerated, the base
  ref, the retirement file, and the row. The old text is gone.

## Evidence

`tests/test_m3q6_ledger_recursion.py` (4 tests, 1.5 s, scratch git repo under `.lab/tmp` —
`gpu-sim-u6j5`: not `/tmp`):

| test | what it pins |
|---|---|
| `a_row_one_directory_down_is_invisible_to_both_sides` | the defect verbatim: an archived row is in NEITHER set |
| `the_two_readers_enumerate_the_same_set` | parity as an equality, not two separate expectations |
| `a_deleted_flat_row_is_still_lost` | the fix must not make the check vacuous |
| `a_retired_row_is_not_lost_and_the_message_names_its_inputs` | retirement still works; the message names its inputs and no longer claims a file that does not exist |

`tests/test_m3q6_ledger_walk.py` (2 tests): the same property observed **from outside** — the
real walk over this repo's ledger, spawned as a subprocess, must report no loss while `als2`'s
archived row is in the base, and the precondition is asserted on its own so the test cannot go
vacuous if that archival leaves the base.

All of it bites. With the pre-fix rule restored (`return path.endswith(".json")`), 7 of the 8
unit tests fail, e.g.

    FAILED tests/test_m3q6_ledger_rows.py::...test_an_archived_row_is_in_neither_set
    E  AssertionError: the base side enumerated retired/b_archived/b_archived.json as a live row;
       the head side cannot see it, which is what turns a retirement into a loss

**And one measurement that must not be glossed over: on THIS tree the real walk does not go
red under the plant.** It says `OK: append-only check passed (no unretired losses)` either way,
because `tests/fs2y_ledger_meta.json` retires `als2_fixture_shape` and `check_ledger()` subtracts
the retired set *before* comparing, so the recursive base read never reaches the comparison. The
defect is what happens **without** that meta entry — which is exactly the state a reviewer is in
when they archive a row (cvr5 step 3 hit it before the meta entry existed; the harness copy,
which still reads retirements from the deleted `tests/fs2y_ledger.json`, hits it today). The
scratch-repo tests are the red half for that reason, and `run.sh --measure` says so in its log
rather than pretending the real tree supplies the red.

## Why the rule lives in `scripts/ledger_rows.py`

The land pre-submit refuses to close this bead without a passing ledger row, and the append-only
walk refuses any row whose target module **imports or execs** the checker
(`_module_references_checker`, `scripts/check_append_only.py:456`; the test is a text-level match
on the module source, so a docstring that *names* the checker counts too). Both rules are right —
a test that calls the thing it is meant to blind can agree with itself — and together they made
the row unwritable, because the defect **is** the checker's enumeration rule.

So the rule moved out of the checker into `scripts/ledger_rows.py`:

    is_row_path(path)          # tests/fs2y_ledger.d/<name>.json and nothing deeper
    live_row_ids(root)         # what the loader sees (flat)
    row_ids_at_ref(root, ref)  # what the base side sees, with the SAME rule

and `check_append_only.py` **imports** it, so there is one definition rather than two that can
drift. `tests/test_m3q6_ledger_rows.py` imports that module and never names the checker, which
makes it a product test by the walk's own criterion; the ledger row `m3q6_ledger_rows` binds its
first test and the plant restores the recursive rule *inside* `ledger_rows.py`.

## The harness half (not in this repo)

`pi-research-lab/lab.py::fs2y_ledger_superset()` has the same recursion
(`ls-tree -r <merge-base> tests/fs2y_ledger.d/` at `:31558-31590`) and reads retirements from
`tests/fs2y_ledger.json`, which **does not exist on main** (`git cat-file -e
main:tests/fs2y_ledger.json` fails — `u6ih` replaced it with shards), so its `_retired_names` is
always empty. That is the half that refuses every `lab review-request` right now. The patch is
one condition in the base loop:

    if "/retired/" in _fp:      # gpu-sim-m3q6: a retired row is not a base row
        continue

The retired subtree is the only nested one in `tests/fs2y_ledger.d/` (4 paths: the README plus
`als2_fixture_shape/{row,mutation}.json`), so the repo-side rule above and this condition agree
by construction. It is a package change, so it takes effect at the next daemon restart.
