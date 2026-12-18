"""gpu-sim-k4k9: 64tp's guarantee must say what the row's own consumer actually does.

experiments/gpu-sim-64tp/FINDINGS.md claimed "a clean exit unlinks". The fabric's atexit handler
does unlink on a normal exit, but the row's own consumer
experiments/gpu-sim-m3d.8/allreduce_test_size.c:64 ends the rank with `_exit(0)`, which skips
atexit: the segment is left owner-named, and the sweeper reaps it after the age guard.  The
FINDINGS guarantee now states that measured rule.

R1-clean: committed bytes only; no GPU, no bd, no clock.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FINDINGS = REPO / "experiments" / "gpu-sim-64tp" / "FINDINGS.md"
CONSUMER = REPO / "experiments" / "gpu-sim-m3d.8" / "allreduce_test_size.c"
LEAK_TESTS = REPO / "tests" / "test_64tp_shm_leak.py"

OLD_GUARANTEE = (
    "young dead segment; SIGTERM unlinks; a clean exit unlinks; a full `/dev/shm` is REFUSED, not a SIGBUS."
)
NEW_GUARANTEE_PARTS = (
    "a clean exit unlinks unless the consumer skips `atexit`",
    "`_exit()`: `experiments/gpu-sim-m3d.8/allreduce_test_size.c:64` ends the rank with `_exit(0)`",
    "such segments are owner-named and the sweeper reaps them after the age guard",
)


def test_the_consumers_clean_exit_really_skips_atexit():
    src = CONSUMER.read_text()
    assert "_exit(0);" in src, "the row's consumer no longer ends via _exit(0)"
    assert "atexit" not in src, "the consumer unexpectedly registers atexit; re-measure the claim"


def test_the_fabric_clean_exit_test_exits_through_atexit():
    """The 64tp leak test's clean-exit arm is a normal sys.exit(0), so it exercises atexit."""
    src = LEAK_TESTS.read_text()
    assert '"exit":\n    sys.exit(0)' in src, "the leak test's clean-exit child changed shape"
    assert "test_a_clean_exit_unlinks_the_segment" in src


def test_findings_states_the_measured_guarantee():
    text = FINDINGS.read_text()
    assert OLD_GUARANTEE not in text, (
        "FINDINGS still claims an unconditional clean exit unlinks; _exit(0) skips atexit")
    for part in NEW_GUARANTEE_PARTS:
        assert part in text, "FINDINGS does not state the measured guarantee part %r" % part
    assert "CPython exits through `atexit`" in text, (
        "FINDINGS does not distinguish the CPython normal exit from the _exit(0) consumer")
    assert "ends the rank with `_exit(0)`, so a clean" in text, (
        "FINDINGS must cite the row's own consumer line")
