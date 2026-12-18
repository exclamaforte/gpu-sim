"""gpu-sim-yewd: the repo-leak deferral FAIL message and the leak total.

Two text defects filed from gpu-sim-p3cu review:
  1. the post-restore deferral FAIL message carried a literal '%s' where the clause naming the
     stale segments belonged (an f-string leftover);
  2. the wrong total '16.86 GB' for 170 x 75,505,664 B (the product is 12.84 GB = 11.95 GiB)
     was repeated in the p3cu rework text and the checker's B1 comment (and the live reaper
     docstring).

R1-clean: reads committed bytes plus a temp directory holding a dead-owner segment; no bd,
no network, no GPU. The message is a pure function of the measured state and is unit-pinned.
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))

import check_append_only as walk  # noqa: E402

FINDINGS = REPO / "experiments" / "gpu-sim-p3cu" / "FINDINGS.md"
REAPER = SCRIPTS / "reap_devshm.py"
CHECKER = SCRIPTS / "check_append_only.py"


def _dead_pid():
    p = subprocess.Popen(["/bin/true"])
    p.wait(timeout=10)
    return p.pid


def _state_with_dead_owner(tmp_path):
    dead = _dead_pid()
    name = "gpusim-yewd-probe-%d" % dead
    (tmp_path / name).write_bytes(b"x" * 64)
    return name, dead, walk._shm_state(str(tmp_path))


def test_the_repo_leak_deferral_message_names_the_clause_and_measurement(tmp_path):
    name, dead, st = _state_with_dead_owner(tmp_path)
    assert [e["name"] for e in st["stale"]] == [name], st
    assert st["stale_bytes"] == 64, st
    msg = walk._repo_leak_deferral_error("yewd_row", 7, st)
    assert "%s" not in msg, "the FAIL message still carries a literal %%s placeholder: %r" % msg
    assert "killed by SIGBUS twice" in msg, msg
    assert "this repo's own leaked segments are holding /dev/shm" in msg, msg
    assert "gpu-sim-64tp" in msg and "REPO'S LEAK" in msg, msg
    summary = walk._shm_summary(st)
    assert summary in msg, (summary, msg)
    assert name in msg and "64 bytes" in msg and "DEAD owner" in msg, (name, msg)
    assert str(dead) == name.rsplit("-", 1)[1]


def test_the_checker_uses_the_unit_pinned_builder_not_a_literal_placeholder():
    src = CHECKER.read_text()
    assert "_repo_leak_deferral_error(name, sig, st)" in src, (
        "the post-restore deferral FAIL message must come from the unit-pinned builder")
    assert "AND %s --" not in src, (
        "the post-restore deferral FAIL message still has the literal %s placeholder")


def test_the_leak_total_is_the_product_of_its_operands():
    assert 170 * 75_505_664 == 12_835_962_880
    assert round(12_835_962_880 / 1e9, 2) == 12.84
    assert round(12_835_962_880 / 2 ** 30, 2) == 11.95
    for path in (FINDINGS, CHECKER, REAPER):
        text = path.read_text()
        assert "16.86 GB" not in text, "%s still repeats the mis-multiplied 16.86 GB" % path
        assert ("12.84 GB" in text or "11.95 GiB" in text), (
            "%s does not state the 170 x 75,505,664 B product (12.84 GB / 11.95 GiB)" % path)
    findings = FINDINGS.read_text()
    assert "12.84 GB" in findings and "11.95 GiB" in findings, (
        "the p3cu rework text must state both units of the corrected total")
