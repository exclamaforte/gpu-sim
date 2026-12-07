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
