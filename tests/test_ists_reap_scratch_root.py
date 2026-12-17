"""gpu-sim-ists: the scratch reaper must refuse a checked-out work-tree --root.

Measured 2026-12-17T06:12:42Z: `scripts/reap_scratch_labs.py --root <repo root>
--older-than-hours 48 --apply` walked INTO the checked-out main tree, matched its
default `tmp*` pattern against `experiments/*/tmp`, and deleted 8 TRACKED files
(experiments/gpu-sim-7o2/tmp/{main,probe}.sh and gpu-sim-f50/tmp/*.sh).

These arms use a fake repo under tmp_path, never the real checkout:
  * --root <repo> is refused and tracked experiments/*/tmp files survive;
  * --root <repo>/<subdir> (still inside the work tree, not under .lab/tmp) is refused;
  * --root <repo>/.lab/tmp is the intended scratch root and still reaps old scratch.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAPER = ROOT / "scripts" / "reap_scratch_labs.py"
OLD = 5 * 24 * 3600


def _age(path, seconds=OLD):
    stamp = time.time() - seconds
    os.utime(path, (stamp, stamp))


def _run(root, *args):
    return subprocess.run(
        [sys.executable, str(REAPER), "--root", str(root), *args],
        capture_output=True, text=True, timeout=120)


def _fake_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    return repo


def _tracked_tmp(repo):
    files = [
        repo / "experiments" / "gpu-sim-7o2" / "tmp" / "main.sh",
        repo / "experiments" / "gpu-sim-7o2" / "tmp" / "probe.sh",
        repo / "experiments" / "gpu-sim-f50" / "tmp" / "probe.sh",
    ]
    for i, path in enumerate(files):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/bin/sh\necho tracked {i}\n")
        _age(path)
        _age(path.parent)
    return files


def test_repo_root_invocation_is_refused_and_tracked_tmp_survives(tmp_path):
    repo = _fake_repo(tmp_path)
    tracked = _tracked_tmp(repo)
    r = _run(repo, "--older-than-hours", "48", "--apply")
    assert r.returncode != 0, (r.returncode, r.stdout, r.stderr)
    assert "refus" in (r.stdout + r.stderr).lower(), (r.stdout, r.stderr)
    for path in tracked:
        assert path.exists(), f"tracked file deleted by repo-root reaper: {path}"
    assert (repo / "experiments" / "gpu-sim-7o2" / "tmp").is_dir()
    assert (repo / "experiments" / "gpu-sim-f50" / "tmp").is_dir()


def test_subdir_inside_repo_outside_lab_tmp_is_refused(tmp_path):
    repo = _fake_repo(tmp_path)
    tracked = _tracked_tmp(repo)
    r = _run(repo / "experiments", "--older-than-hours", "48", "--apply")
    assert r.returncode != 0, (r.returncode, r.stdout, r.stderr)
    assert "refus" in (r.stdout + r.stderr).lower(), (r.stdout, r.stderr)
    for path in tracked:
        assert path.exists(), f"tracked file deleted below a repo subdir root: {path}"


def test_lab_tmp_root_is_allowed_and_reaps_only_scratch(tmp_path):
    repo = _fake_repo(tmp_path)
    tracked = _tracked_tmp(repo)
    scratch = repo / ".lab" / "tmp" / "tmp-old"
    scratch.mkdir(parents=True)
    (scratch / "payload.bin").write_text("scratch")
    _age(scratch)
    r = _run(repo / ".lab" / "tmp", "--older-than-hours", "48", "--apply",
             "--json")
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
    assert not scratch.exists(), "old scratch under .lab/tmp was not reaped"
    for path in tracked:
        assert path.exists(), f"tracked file deleted while reaping .lab/tmp: {path}"
