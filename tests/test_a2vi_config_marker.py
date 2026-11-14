"""Guard: lab.config.json tests.command deselects multiproc probe tests (gpu-sim-a2vi)."""
import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_config_marker_deselects_multiproc():
    cfg = json.loads((ROOT / "lab.config.json").read_text())
    cmd = cfg["tests"]["command"]
    assert "-m" in cmd and "not multiproc" in cmd, cmd
    r = subprocess.run(cmd + ["--collect-only", "-q", "tests/test_subgroup_grank.py"],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    out = r.stdout + r.stderr
    assert "4 deselected" in out, out
