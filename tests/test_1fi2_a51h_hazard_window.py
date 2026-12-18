"""gpu-sim-1fi2: a51h's fabric probe must sit in the hazard window, not above both bounds.

The fabric field `fabric_appends_owner_above_pid_max` can distinguish the fixed bound from its
pre-fix parent only when the probe value is above /proc/sys/kernel/pid_max (so the fixed fabric
must append an owner) and BELOW the old 0x7fffffff bound (so the old fabric would accept the
tail as an already-owned numeric run id and append nothing).  9999999999 sat above BOTH bounds,
so the parent appended an owner there too and the field could not evidence the fix.  This test
reads committed bytes only (R1-clean): gen_metrics.py, metrics.json, output.log and the a51h test.
"""
import ast
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "gpu-sim-a51h"
GEN = EXP / "gen_metrics.py"
METRICS = EXP / "metrics.json"
OUTPUT = EXP / "output.log"
A51H_TESTS = REPO / "tests" / "test_a51h_pid_max_bounds.py"

sys.path.insert(0, str(REPO / "scripts"))
import shm_names  # noqa: E402


def _above():
    src = GEN.read_text()
    m = re.search(r"^ABOVE\s*=\s*(\d+)(?:\s*#.*)?\s*$", src, re.M)
    assert m is not None, "gen_metrics.py has no integer ABOVE probe literal"
    return int(m.group(1))


def _hazard_constant():
    m = re.search(r"^ABOVE = (\d+)", A51H_TESTS.read_text(), re.M)
    assert m is not None, "test_a51h_pid_max_bounds.py has no integer ABOVE fixture"
    return int(m.group(1))


def _test_functions(path):
    tree = ast.parse(path.read_text())
    return [node.name for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")]


def test_fabric_probe_sits_in_the_hazard_window():
    above = _above()
    assert above > shm_names.pid_max(), (
        "a51h probe %d is not above this host's pid_max %d; the fixed fabric would reject it"
        % (above, shm_names.pid_max()))
    assert above < 0x7fffffff, (
        "a51h probe %d is not below the old 0x7fffffff bound; the pre-fix parent would also "
        "append an owner and the fabric field could not tell the fix from its parent" % above)
    assert len(str(above)) == 10 and str(above).isdigit(), (
        "a51h probe %d is not the all-digits ten-hex-char producer shape" % above)
    assert above == _hazard_constant(), (
        "gen_metrics probe %d differs from the a51h bound fixture %d"
        % (above, _hazard_constant()))


def test_metrics_and_transcript_report_the_hazard_window_probe():
    above = _above()
    metrics = json.loads(METRICS.read_text())
    assert metrics.get("fabric_appends_owner_above_pid_max") == 1, metrics
    log = OUTPUT.read_text()
    pattern = re.compile(
        r"^a51h: fabric name for a tail above pid_max: gpusim-a51h-%d-(\d+)$" % above, re.M)
    matches = pattern.findall(log)
    assert len(matches) == 1, (
        "output.log does not carry exactly one hazard-window probe line for %d: %r" % (above, log))
    pid = int(matches[0])
    assert pid > 0, matches
    assert "9999999999" not in log, "output.log still names the old above-both-bounds probe"
    real = re.search(r"^a51h: fabric name for a real pid tail:\s+gpusim-a51h-(\d+)$", log, re.M)
    assert real is not None, log
    assert int(real.group(1)) == pid, (
        "output.log's transcript pid %s differs from the fabric probe pid %d"
        % (real.group(1), pid))


def test_arms_measured_is_the_measured_arm_count_not_a_hand_type():
    metrics = json.loads(METRICS.read_text())
    arms = _test_functions(A51H_TESTS)
    assert len(arms) >= 6, arms
    assert metrics.get("arms_measured") == len(arms), (
        "arms_measured %r is not the %d passing arms in %s"
        % (metrics.get("arms_measured"), len(arms), A51H_TESTS.name))
    src = GEN.read_text()
    assert '"arms_measured": a51h_passed,' in src, (
        "gen_metrics.py does not compute arms_measured from the measured passing arms")
    assert re.search(r'"arms_measured"\s*:\s*\d+', src) is None, (
        "gen_metrics.py still carries a hand-typed arms_measured literal")
    assert re.search(r"a51h_passed\s*=\s*pytest_count\(\[A51H_TESTS\]", src) is not None
    assert "return int(counts[-1])" in src
