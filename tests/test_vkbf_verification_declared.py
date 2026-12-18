"""gpu-sim-vkbf: the printed census says DECLARED verification, not verified plants.

The old line "verification tally: plants N/M" read as a verified pass rate; it
is a static census of each ledger row's declared `verification` field. These
arms pin the honest wording, an explicit negative assertion that the line does
not say "tally: plants" / "verified", and the exact empty-boundary line.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_append_only_vkbf", ROOT / "scripts" / "check_append_only.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_declared_verification_line_names_census_not_verified_pass_rate():
    mod = _load_checker()
    entries = [
        {"name": "a", "verification": "mutation_plant"},
        {"name": "b", "verification": "positive_only"},
        {"name": "c", "verification": "collect_only"},
        {"name": "d", "verification": "mutation_plant"},
    ]
    line = mod.verification_tally(entries, {"d"})
    assert line == ("verification declared: mutation_plant 2/4, "
                    "positive_only 1, collect_only 1, exempt 1"), line
    assert line.startswith("verification declared:"), line
    assert "declared" in line, line
    assert "tally: plants" not in line, line
    assert "verification tally" not in line, line
    assert "verified" not in line, line


def test_declared_verification_empty_census_exact_line():
    mod = _load_checker()
    line = mod.verification_tally([], set())
    assert line == ("verification declared: mutation_plant 0/0, "
                    "positive_only 0, collect_only 0, exempt 0"), line
    assert "tally: plants" not in line, line


def test_checker_prints_declared_census_not_old_tally_label():
    src = (ROOT / "scripts" / "check_append_only.py").read_text()
    assert "verification declared: mutation_plant " in src
    assert "verification tally: plants" not in src
    assert "print(verification_tally(entries, EXEMPT_ROWS))" in src
