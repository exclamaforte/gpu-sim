"""gpu-sim-sxtg: the ledger's self-reference rule keys on the MUTATION's target.

THE DEFECT THIS PINS.  check_append_only.py refused any ledger row whose bound test
mentioned or exec'd the checker, BEFORE looking at the mutation.  Every test that can
observe a change to the checker must mention or exec it, so the set of bindable tests was
EMPTY by construction for any bead about the checker, its fixtures, or its dependencies --
and `lab land` refuses to close a bead whose coverage is "pending (none)".  Measured on
gpu-sim-als2: three attempts, three refusals, and the bead could not be closed however
green the trunk.

THE RULE NOW.  A mutation may not edit the file whose behaviour the bound test is
observing -- and the question that can be answered is what the MUTATION edits, not what
the test reaches:

* the bound test RUNS the checker (a path or command for it)  -> execution.  Mutating the
  checker makes the verdict a property of the mutated program, so that combination is
  refused by name;
* the bound test LOADS the checker and calls its functions in-process -> a unit test OF
  the checker (tests/test_yy6o_integration_guard.py is that shape).  Mutating the checker
  there is the ordinary mutation-testing pattern and is allowed;
* the bound test execs the checker while the mutation edits something ELSE (the bead's
  attempt 3: mutate the checker's dependency) -> allowed: the failure arrives as the
  test's own assertion, which is exactly what a plant is for.

SPELLING MATTERS, deliberately: a path handed to
importlib.util.spec_from_file_location is an in-process load even when it is written out;
a filename literal that no such call explains is indistinguishable from a command
assembled elsewhere, and is treated as execution (fail closed).  So the loader call below
takes the path inline -- that is the shape the rule recognises, and it is also where the
path belongs.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _checker():
    spec = importlib.util.spec_from_file_location(
        "cao_sxtg", ROOT / "scripts" / "check_append_only.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_module_that_runs_the_checker_is_an_execution():
    """tests/test_append_only.py drives the checker in a subprocess: an execution."""
    assert _checker()._module_execs_checker(
        str(ROOT), "tests/test_append_only.py") is True


def test_a_module_that_loads_the_checker_in_process_is_not_an_execution():
    """yy6o loads the module by path and calls _is_integration_tree(): an import."""
    assert _checker()._module_execs_checker(
        str(ROOT), "tests/test_yy6o_integration_guard.py") is False


def test_only_the_checker_itself_is_the_self_reference_target():
    checker = _checker()
    assert checker._is_checker_file("scripts/check_append_only.py", str(ROOT)) is True
    assert checker._is_checker_file("scripts/plant_verify.py", str(ROOT)) is False
    assert checker._is_checker_file(None, str(ROOT)) is False


def test_this_module_is_classified_as_an_in_process_reader():
    """The module that documents the rule must itself be the import shape it describes."""
    assert _checker()._module_execs_checker(
        str(ROOT), "tests/test_sxtg_self_reference_rule.py") is False
