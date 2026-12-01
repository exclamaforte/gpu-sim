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
import json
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
# The pair's components, measured 2026-12-01 (PI ruling, second revision). Each number names where it came
# from, because a budget that cannot be traced to a measurement is the reflex the ruling forbids.
SUITE_MEASURED_S = 1001.70        # .lab/runs/gpu-sim-kme7/land-20261201T120431Z/unit-suite.log
WALK_WORST_S = 900                # the e2lf stage's own 902 s subprocess bound under a busy queue (s11n)
ORCHESTRATION_S = 300             # the non-suite --fast stages, observed 180-260 s on recent gates
MARGIN = 0.25
DERIVED_NEED_S = SUITE_MEASURED_S + WALK_WORST_S + ORCHESTRATION_S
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


def _inner_cap():
    """The single TIMEOUT_S assignment in ci_gates.py (the inner cap)."""
    m = re.search(r"^TIMEOUT_S = (\d+)$", CI_GATES.read_text(), flags=re.M)
    assert m, "ci_gates.py has no single TIMEOUT_S assignment"
    return int(m.group(1))


def _outer_timeout_s():
    """The harness's outer _gate_check budget, as the repo's gate policy sets it."""
    policy = json.loads((SCRIPTS.parent / "lab.gate.json").read_text())
    return int(policy["presubmit"]["timeout"])


def test_the_caps_are_an_ordered_pair():
    """The inner cap must fire FIRST: a shorter outer timeout returns None and the land goes UNVERIFIED."""
    inner = _inner_cap()
    outer = _outer_timeout_s()
    assert inner < outer, (
        "ci_gates TIMEOUT_S=%ss is not below lab.gate.json presubmit.timeout=%ss; the outer budget would be "
        "killed before it can report, and a killed gate is not a refusal" % (inner, outer))


def test_the_outer_budget_covers_the_measured_components():
    """suite + walk + orchestration + margin, each component named in the commit that set it."""
    outer = _outer_timeout_s()
    needed = DERIVED_NEED_S * (1 + MARGIN)
    assert outer >= needed, (
        "outer budget %ss is below the derived need %.1fs (suite %.2fs + walk %ss + orchestration %ss, "
        "+%d%% margin) -- state the arithmetic again if a component grew" % (outer, needed, SUITE_MEASURED_S,
                                                                           WALK_WORST_S, ORCHESTRATION_S,
                                                                           int(MARGIN * 100)))


def test_the_inner_cap_covers_the_measured_components():
    """The inner cap is the one that names itself, so it must also fit the full gate."""
    inner = _inner_cap()
    assert inner >= DERIVED_NEED_S, (
        "ci_gates TIMEOUT_S=%ss cannot fit suite %.2fs + walk %ss + orchestration %ss = %.2fs "
        "(gpu-sim-kme7, 2026-12-01)" % (inner, SUITE_MEASURED_S, WALK_WORST_S, ORCHESTRATION_S,
                                        DERIVED_NEED_S))


def test_a_hang_above_the_old_plant_value_still_names_itself():
    """The qpzu plant ran at a 1 s cap; the raise must not be the thing that stops a hang naming itself.

    This repeats the honest-timeout proof at a cap well above the original plant's (8 s vs 1 s) with a body
    that really hangs, so the naming is shown to be a property of the code path rather than of a tiny value.
    At the shipped cap (2400 s) the same path fires -- waiting 40 minutes in a unit test would be its own
    defect, and the VALUE is bound separately by test_the_caps_are_an_ordered_pair and
    test_the_inner_cap_covers_the_measured_components.
    """
    with tempfile.TemporaryDirectory(prefix="qpzu-plant8-") as td:
        copy = _scaffold(Path(td), "sleep 60", timeout_s=8)
        r = _run(copy)
    out = r.stdout + r.stderr
    assert r.returncode == 2, out
    assert "GATES NOT EVALUATED" in out, out
    assert "exceeded 8s cap" in out, out
