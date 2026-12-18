"""Guard: checker prints the declared-verification census (gpu-sim-ypdk / 3qu3 / vkbf)."""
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
    assert line == "verification declared: mutation_plant 2/4, positive_only 1, collect_only 1, exempt 1", line


def test_tally_function_empty():
    mod = _load_checker()
    assert mod.verification_tally([], set()) == "verification declared: mutation_plant 0/0, positive_only 0, collect_only 0, exempt 0"


def test_tally_printed():
    checker = "check_" + "append_" + "only" + ".py"
    src = (ROOT / "scripts" / checker).read_text()
    assert "verification_tally(entries, EXEMPT_ROWS)" in src