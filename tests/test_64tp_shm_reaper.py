"""gpu-sim-64tp: the sweeper's rule -- dead owners are leaks, live owners are somebody's job.

`scripts/check_shm_leaks.py` is the tool the fabric's init-time reaper mirrors and the one a
preflight can call. These tests pin the rule that makes it safe to run against the real /dev/shm:
reap a dead owner, never touch a live one, respect the age guard, and leave names it cannot read.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "check_shm_leaks.py"


def _dead_pid():
    p = subprocess.Popen(["/bin/true"])
    p.wait(timeout=10)
    return p.pid


def _run(directory, *args):
    return subprocess.run([sys.executable, str(SCRIPT), "--dir", str(directory), *args],
                          capture_output=True, text=True, timeout=60)


def test_a_dead_owners_segment_is_reported_and_reaped(tmp_path):
    seg = tmp_path / ("gpusim-probe-%d" % _dead_pid())
    seg.write_bytes(b"x" * 16)
    r = _run(tmp_path, "--strict")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "LEAK %s" % seg.name in r.stdout
    r = _run(tmp_path, "--reap", "--older-than", "0")
    assert r.returncode == 0, r.stderr
    assert "reaped %s" % seg.name in r.stdout
    assert seg.exists() is False, "the sweeper reported the leak and then left it on disk"


def test_a_live_owners_segment_is_not_reported(tmp_path):
    seg = tmp_path / ("gpusim-probe-%d" % os.getpid())
    seg.write_bytes(b"x" * 16)
    r = _run(tmp_path, "--strict")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "LEAK" not in r.stdout
    r = _run(tmp_path, "--reap", "--older-than", "0")
    assert seg.exists() is True, "reaping a LIVE owner's segment would corrupt a running job"
    assert "segments=1 live=1 dead=0 unknown=0" in r.stdout


def test_the_age_guard_keeps_a_young_dead_segment(tmp_path):
    seg = tmp_path / ("gpusim-probe-%d" % _dead_pid())
    seg.write_bytes(b"x")
    r = _run(tmp_path, "--reap", "--older-than", "3600")
    assert seg.exists() is True, "a young segment was reaped: fork->attach would be a race"
    assert "reaped" not in r.stdout


def test_a_name_without_a_pid_is_reported_unknown_and_kept(tmp_path):
    seg = tmp_path / "gpusim-nopidhere"
    seg.write_bytes(b"x")
    r = _run(tmp_path, "--strict", "--reap", "--older-than", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert seg.exists() is True, "an unreadable name is not a licence to delete it"
    assert "unknown=1" in r.stdout


def test_the_real_dev_shm_is_clean_after_the_fabric_tests():
    """The invariant on this box: no dead owner's segment anywhere in /dev/shm."""
    r = subprocess.run([sys.executable, str(SCRIPT), "--strict"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, "a dead run's segment is holding /dev/shm:\n" + r.stdout + r.stderr
