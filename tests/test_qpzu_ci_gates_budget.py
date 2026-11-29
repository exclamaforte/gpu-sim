"""gpu-sim-qpzu: the landing gate's budget, and the honest-timeout path under it.

Context (measured 2026-11-29): on a GREEN main the --fast gate took 377 s, of
which the append-only stage alone was 304.3 s, against ci_gates.py's 290 s cap --
so every land from 2026-11-23 to 2026-11-29 refused with "GATES NOT EVALUATED"
even though the tree was fine. The cap was raised to 900 s, and it is PAIRED with
the harness's own outer timeout (lab.py _gate_check, raised 300 -> 960 in the
same repair) because a shorter outer timeout returns ok=None and the land then
PROCEEDS on a "gate unavailable" note instead of refusing.

These tests keep the two halves of that repair honest:

  test_timeout_is_still_reported_honestly   the plant: with the cap really
                                            exceeded, rc is 2 and the message
                                            names the cap -- a "we did not
                                            check" can never read as green.
  test_fast_gate_control_passes             the negative control, so the plant
                                            above is failing for the timeout and
                                            not for a broken scaffold.
  test_budget_floor                         the cap may not be quietly lowered
                                            back under the gate's measured
                                            runtime.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CI_GATES = SCRIPTS / "ci_gates.py"

# The measured --fast gate at 3687c985 (gpu-sim-qpzu). A cap below this is a
# land-blocker, not a budget: the gate cannot finish under it on a good tree.
MEASURED_FAST_GATE_S = 377
FLOOR_S = 600


def _scaffold(tmp: Path, gate_body: str, timeout_s: int) -> Path:
    """A throwaway ROOT with scripts/{gate.sh,ci_gates.py}, cap forced to timeout_s."""
    scripts = tmp / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    gate = scripts / "gate.sh"
    gate.write_text("#!/usr/bin/env bash\n" + gate_body + "\n")
    gate.chmod(0o755)
    src = CI_GATES.read_text()
    patched, n = re.subn(r"^TIMEOUT_S = \d+$", f"TIMEOUT_S = {timeout_s}",
                         src, count=1, flags=re.M)
    assert n == 1, "ci_gates.py no longer has a single TIMEOUT_S assignment"
    copy = scripts / "ci_gates.py"
    copy.write_text(patched)
    return copy


def _run(copy: Path):
    return subprocess.run([sys.executable, str(copy)], capture_output=True,
                          text=True, timeout=120)


def test_timeout_is_still_reported_honestly():
    with tempfile.TemporaryDirectory(prefix="qpzu-plant-") as td:
        copy = _scaffold(Path(td), "sleep 5", timeout_s=1)
        r = _run(copy)
    out = r.stdout + r.stderr
    assert r.returncode == 2, out
    assert "GATES NOT EVALUATED" in out, out
    assert "exceeded 1s cap" in out, out


def test_fast_gate_control_passes():
    with tempfile.TemporaryDirectory(prefix="qpzu-control-") as td:
        copy = _scaffold(Path(td), "echo hi", timeout_s=30)
        r = _run(copy)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "GATE PASS" in out, out


def test_budget_floor():
    src = CI_GATES.read_text()
    m = re.search(r"^TIMEOUT_S = (\d+)$", src, flags=re.M)
    assert m, "ci_gates.py has no TIMEOUT_S assignment"
    cap = int(m.group(1))
    assert cap >= FLOOR_S, (
        f"ci_gates TIMEOUT_S={cap}s is below the {FLOOR_S}s floor; the --fast "
        f"gate measured {MEASURED_FAST_GATE_S}s on a green tree (gpu-sim-qpzu), "
        f"so a lower cap blocks every land")
