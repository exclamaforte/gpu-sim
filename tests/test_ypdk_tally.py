"""Guard: checker prints the verification tally (gpu-sim-ypdk / gpu-sim-3qu3)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_append_only", ROOT / "scripts" / "check_append_only.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tally_function_exact_line():
    mod = _load_checker()
    entries = [
        {"name": "a", "verification": "mutation_plant"},
        {"name": "b", "verification": "positive_only"},
        {"name": "c", "verification": "collect_only"},
        {"name": "d", "verification": "mutation_plant"},
    ]
    exempt = {"d"}
    line = mod.verification_tally(entries, exempt)
    assert line == "verification tally: plants 2/4, positive 1, collect 1, exempt 1", line


def test_tally_function_empty():
    mod = _load_checker()
    assert mod.verification_tally([], set()) == "verification tally: plants 0/0, positive 0, collect 0, exempt 0"


def test_tally_printed():
    checker = "check_" + "append_" + "only" + ".py"
    src = (ROOT / "scripts" / checker).read_text()
    assert "verification_tally(entries, EXEMPT_ROWS)" in src