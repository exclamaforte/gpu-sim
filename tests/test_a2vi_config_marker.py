"""Guard: lab.config.json tests.command deselects multiproc probe tests (gpu-sim-a2vi).

WHY THE MARKER EXISTS (the reason, not just its effect -- reviewer REQUIRED item 1
on gpu-sim-a2vi: the config schema has no reason field, so the why lives here):

tests/test_subgroup_grank.py's four probe tests launch FOUR ranks. This box is
cgroup-limited to a two-CPU quota. Running four ranks under that quota does not
measure anything about the fabric -- it measures the quota, and it makes the
suite's wall clock depend on how many probe ranks are fighting for two CPUs. So
the gate's own suite command deselects them (`-m 'not multiproc'`) and they stay
in the tree for a box without the quota, rather than being deleted.

That is why the marker is a tests.command edit and not a skip in the test file:
the probes must still run where the quota allows, and ynaj's skipif stays as the
in-test guard for the rank-placement precondition.
"""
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
