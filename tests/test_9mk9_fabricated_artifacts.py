"""Guard: lab-implementer skill forbids fabricated experiment artifacts (gpu-sim-9mk9)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".pi" / "skills" / "lab-implementer" / "SKILL.md"


def test_skill_forbids_fabricated_artifacts():
    text = SKILL.read_text()
    assert "fabricated job.json" in text
    assert "no-experiment" in text
