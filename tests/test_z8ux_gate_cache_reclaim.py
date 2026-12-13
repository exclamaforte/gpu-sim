"""gpu-sim-z8ux: the gate scratch that fills btrfs metadata lives OUTSIDE the repo.

Measured 2026-12-13: the headroom stage refused every gate at 839 MiB free while five gate
scratch trees sat in ~/.cache -- 5rsn/ply6/ia9y/ki1d-gate-tmp and ypr1-gate, 79 GB, ~293k
files, last touched Dec 7-9, no live process.  The repo's own reaper only ever walked
.lab/tmp (gpu-sim-c3hd), so that pile was invisible to it, and the bead's "user space has
~59 MiB left, balance is the only lever" reading was measured on the wrong roots.  Deleting
those five trees moved free metadata 839 MiB -> 1.34 GiB.

The reclaim itself is reap_scratch_labs.py's classifier (live-owner guard, no symlinks,
age floor).  These arms pin that the GATE SHAPES are what it classifies, so the wiring in
scripts/gate.sh cannot regress into deleting a live tree or into missing the pile:
  * an old, unowned `*-gate-tmp` / `*-gate` tree is a candidate;
  * a YOUNG one is kept (a gate that is still running looks exactly like this);
  * an old one a LIVE PROCESS has open is kept;
  * a name that does not match the gate patterns is not touched at all.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import reap_scratch_labs as reaper      # noqa: E402

GATE_PATTERNS = ("*-gate-tmp", "*-gate")
OLD = 72 * 3600.0        # three days: older than the 12h floor the gate wiring uses


def _age(path, seconds):
    stamp = time.time() - seconds
    os.utime(path, (stamp, stamp))


@pytest.fixture
def cache_root(tmp_path):
    """A fake ~/.cache with the four shapes, plus one name the patterns must not match."""
    root = tmp_path / "cache"
    root.mkdir()
    for name in ("5rsn-gate-tmp", "ypr1-gate", "ia9y-gate-tmp", "ki1d-gate", "plain-dir"):
        d = root / name
        (d / "deep").mkdir(parents=True)
        (d / "deep" / "scratch.txt").write_text("x")
        _age(d, OLD)
        _age(d / "deep", OLD)
        _age(d / "deep" / "scratch.txt", OLD)
    return root


def test_the_gate_shapes_are_classified_and_the_rest_is_untouched(cache_root):
    candidates, kept = reaper.plan(cache_root, GATE_PATTERNS, older_than_hours=12)
    names = sorted(p.name for p, _ in candidates)
    assert names == ["5rsn-gate-tmp", "ia9y-gate-tmp", "ki1d-gate", "ypr1-gate"], names
    assert all("plain-dir" not in str(p) for p, _ in candidates), candidates
    assert all("plain-dir" not in str(p) for p, _ in kept), kept


def test_a_young_gate_tree_is_kept_because_a_running_gate_looks_like_it(cache_root):
    young = cache_root / "young-gate-tmp"
    young.mkdir()
    candidates, kept = reaper.plan(cache_root, GATE_PATTERNS, older_than_hours=12)
    assert young not in [p for p, _ in candidates]
    assert any(p == young for p, _ in kept), [str(p) for p, _ in kept]


def test_an_old_gate_tree_a_live_process_has_open_is_kept_whatever_its_age(cache_root):
    """The guard that makes the whole reaper safe: a LIVE process outranks the age floor."""
    live_dir = cache_root / "live-gate-tmp"
    live_dir.mkdir()
    _age(live_dir, OLD)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                             cwd=str(live_dir), stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    try:
        time.sleep(0.4)          # let the child take its cwd
        candidates, kept = reaper.plan(cache_root, GATE_PATTERNS, older_than_hours=12)
        assert live_dir.exists(), "plan() must not be the thing that deletes"
        assert live_dir not in [p for p, _ in candidates], (
            "a live process's gate scratch was classified as garbage")
        assert any(p == live_dir for p, _ in kept), [str(p) for p, _ in kept]
    finally:
        child.kill()
        child.wait(timeout=10)


def test_apply_removes_the_candidates_and_leaves_everything_else(cache_root):
    """The measured end state: the pile goes, the young and the live stay."""
    young = cache_root / "young-gate-tmp"
    young.mkdir()
    rc = reaper.main(["reap", "--root", str(cache_root), "--apply",
                      "--older-than-hours", "12", "--pattern", "*-gate-tmp",
                      "--pattern", "*-gate"])
    assert rc == 0
    assert not (cache_root / "5rsn-gate-tmp").exists()
    assert not (cache_root / "ypr1-gate").exists()
    assert young.exists(), "a young gate scratch was reaped"
    assert (cache_root / "plain-dir").exists(), "a name outside the patterns was reaped"
