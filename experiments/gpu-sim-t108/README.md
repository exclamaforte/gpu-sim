# gpu-sim-t108 — the self-reference rule must see an ASSEMBLED checker path

## The defect (measured 2026-11-20 at 199db391, `make -j2`)

```
_module_references_checker(root, "tests/test_94pp_read_only_integration.py") -> False
```

…yet that module DOES load the checker:

```python
importlib.util.spec_from_file_location(
    "cao_94pp", HERE / "scripts" / ("check_append" + "_only.py"))
```

`CHECKER_NAME` never appeared as a literal, there was no `Import` node, and `importlib` was
not in the exec-call list — so **all three** detectors were blind. Two shipped rows rested
on the evasion, i.e. the convention was load-bearing and unenforced.

## Fix

`_fold_str(node)` folds constant string expressions and both detectors read folded values:

* `ast.BinOp(Add)` on constants → concatenation;
* `ast.JoinedStr` with only constant parts → the f-string's value;
* `str.join([...])` / `os.path.join(...)` / `str.format()` over constants;
* one level of **name binding**: `SCRIPT = ROOT / "scripts" / ("check_append" + "_only.py")`
  cannot be folded (`ROOT` is not constant) but it *denotes* the checker, so a `Name` bound
  to a checker expression is tracked. Handing that name to `spec_from_file_location` marks
  it **loaded** (an in-process import — still bindable, the sxtg ruling); using it in a
  spawn/exec call is **execution**.

| module | refs | execs |
|---|---|---|
| `tests/test_94pp_read_only_integration.py` (the evasion) | **True** (was False) | False — in-process load |
| `tests/test_yy6o_integration_guard.py` (assigned name, load) | True | False |
| `tests/test_append_only.py` (control: spawns the checker) | True | **True** |
| docstring-only mention | — | False |

## Arms (`tests/test_t108_string_assembly.py`, 6)

concatenation inside `importlib` (the measured shape), concatenation inside a spawn command,
constant f-string + `str.join`, docstring prose is not an execution, plain literal still
caught (no regression), and the **honest limit**: an f-string with a substitution is not
constant, so the folder cannot resolve it and the arm records that rather than claiming
coverage.

Fixtures live in a temp tree outside every repository; nothing here imports or runs the
checker — the arms call the two detectors on source text.

## Measured

* Folder disabled (plant) → **3 arms RED**; with it **6 passed**, and
  `tests/test_sxtg_self_reference_rule.py` **4 passed** (no regression).
* Real-tree check: `94pp refs=True`, `yy6o refs=True execs=False`, `append_only execs=True`.
* `scripts/check_append_only.py --dirty-ok --no-ledger-replay` → `OK … RC=0`, so widening
  the detector does not refuse any row that is on main today.
* pyflakes: no new findings.

## Rework (reviewer verdict 2026-12-07 17:51): the fs2y ledger row

The verdict accepted the detector and asked for the missing row. Added:

* `tests/fs2y_ledger.d/t108_string_assembly.json` — `mutation_plant` row, bound node
  `tests/test_t108_string_assembly.py::AssemblyTest::test_concatenation_inside_importlib_is_a_reference`
  (the measured evasion shape), bead `gpu-sim-t108`.
* `scripts/fs2y_mutations.d/t108_string_assembly.{json,py}` — the mutation disables
  `_fold_str()` at its first executable line (`+68` bytes), so an assembled spelling is
  invisible again and the bound arm goes red **by assertion**.
* Negative control in `tests/test_append_only.py`:
  `test_t108_prose_only_mention_is_not_coverage` — a fixture row whose bound test only
  NAMES the checker in prose cannot kill the mutation, so the row is refused with
  `mutation ... did not fail (rc=0)`. A prose mention is not coverage.
* The rule still bites an unexempted row: `test_self_referential_row_refused_when_the_mutation_edits_the_checker`
  passes unchanged.

### The full walk, which `--no-ledger-replay` hid

`--dirty-ok --no-ledger-replay` returns 0, but that mode SKIPS the plant replay. The full
walk (`--dirty-ok`) refuses three shipped rows once the widened execution detector sees
their modules:

| row | bound node | why the module now reads as an execution |
|---|---|---|
| `p4dw_mutation_safety` | `test_p4dw_restore.test_signal_restore` | the bound node imports the checker in a DRIVER (in-process); the exec flag comes from SIBLING dirty-check tests that spawn `SCRIPT` |
| `zw79_self_service` | `test_zw79_self_service.test_selfservice_refused` | the bound node loads the checker in-process via `_checker_path()`/`_load()`; the exec flag is that helper's assembled path plus the clone's `git` subprocesses |
| `6vc1_integration_tree` | same node as zw79 | second mutation anchor in `check_grandfather_self_service` |

Measured at main `6c0213a7`: `execs=False` for both modules (the assembled names were
invisible); on this branch `execs=True`. The bound NODES are in-process tests of the
checker — the shape sxtg's ruling admits — so the refusal is a module-level false positive.

Resolution: `SELF_REFERENCE_EXEMPT` in `scripts/check_append_only.py` — three names, a
reason and bead per entry, printed on every run. Only the structural refusal is waived;
the plant still runs and the row still has to fail by assertion. This is the "explicit,
auditable door" the bead's fix half 2 asks for, instead of a third spelling trick.

### Measured after the rework

* `check_append_only.py --dirty-ok --rows p4dw_mutation_safety,zw79_self_service,6vc1_integration_tree,t108_string_assembly`
  → `OK: append-only check passed`, all four plants bit (`+68`, `+25`, `-3` bytes).
* Full walk `--dirty-ok` → `rc=0`, `OK … (no unretired losses)`, tally `plants 173/189`.
* `tests/test_t108_string_assembly.py` 6 passed, `tests/test_sxtg_self_reference_rule.py`
  4 passed, `tests/test_append_only.py -k "self_referential or t108_prose_only"` 4 passed.
* Suite runs need `TMPDIR=$(python3 scripts/gate_tmpdir.py)`: the repo's own guard
  (gpu-sim-89mu) refuses a temp dir inside a work tree.
