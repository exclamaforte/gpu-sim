"""gpu-sim-ists: the scratch reaper must refuse a checked-out work-tree --root.

Measured 2026-12-17T06:12:42Z: `scripts/reap_scratch_labs.py --root <repo root>
--older-than-hours 48 --apply` walked INTO the checked-out main tree, matched its
default `tmp*` pattern against `experiments/*/tmp`, and deleted 8 TRACKED files
(experiments/gpu-sim-7o2/tmp/{main,probe}.sh and gpu-sim-f50/tmp/*.sh).

These arms use a fake repo under tmp_path, never the real checkout:
  * --root <repo> is refused and tracked experiments/*/tmp files survive;
  * --root <repo>/<subdir> (still inside the work tree, not under .lab/tmp) is refused;
  * --root <repo>/.lab/tmp is the intended scratch root and still reaps old scratch.
  * symlink roots resolve to the repo/subdir and are refused (naming the resolved root);
  * --root <repo>/.git and <repo>/.git/objects are refused;
  * a nested work tree (its own .git file) root/subdir is refused while its
    .lab/tmp is allowed;
  * nonexistent roots report `no such root` with exit 2 and no traceback;
  * .lab/tmpfoo and `..` path variants resolve and are refused;
  * below an allowed standalone root, dirs containing .git are pruned before
    pattern matching while old tmp* scratch is reaped (gpu-sim-5zh0 arms).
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


def test_symlink_roots_resolve_to_the_repo_and_are_refused(tmp_path):
    """Speaking through a symlink must not bypass the resolved-root refusal."""
    repo = _fake_repo(tmp_path)
    tracked = _tracked_tmp(repo)
    for name, target in (("link-repo", repo), ("link-experiments", repo / "experiments")):
        link = tmp_path / name
        link.symlink_to(target)
        r = _run(link, "--older-than-hours", "48", "--apply")
        combined = r.stdout + r.stderr
        assert r.returncode == 2, (name, r.returncode, combined)
        assert "REFUSED" in combined, (name, combined)
        assert str(target.resolve()) in combined, (
            f"refusal must name the RESOLVED root {target.resolve()}, not the symlink: {combined}")
        assert ".lab/tmp" in combined, (name, combined)
        assert "Traceback" not in combined, (name, combined)
        for path in tracked:
            assert path.exists(), f"tracked file deleted through symlink root {name}: {path}"


def test_roots_inside_dot_git_and_objects_are_refused(tmp_path):
    """`--root <repo>/.git` and `.git/objects` are inside the work tree, not scratch."""
    repo = _fake_repo(tmp_path)
    tracked = _tracked_tmp(repo)
    objects = repo / ".git" / "objects"
    scratch_like = objects / "tmp-old"
    scratch_like.mkdir(parents=True)
    (scratch_like / "payload.bin").write_text("would be scratch if walked")
    _age(scratch_like)
    for root in (repo / ".git", objects):
        r = _run(root, "--older-than-hours", "48", "--apply")
        combined = r.stdout + r.stderr
        assert r.returncode == 2, (root, r.returncode, combined)
        assert "REFUSED" in combined, (root, combined)
        assert ".lab/tmp" in combined, (root, combined)
        assert scratch_like.exists(), f"dir under .git/objects deleted via --root {root}"
        for path in tracked:
            assert path.exists(), f"tracked file deleted via --root {root}: {path}"


def test_nested_worktree_root_and_subdir_are_refused_but_lab_tmp_is_allowed(tmp_path):
    """A nested work tree (its own `.git` file) is still refused; its .lab/tmp is not."""
    repo = _fake_repo(tmp_path)
    tracked = _tracked_tmp(repo)
    nested = repo / "nested"
    nested.mkdir()
    (nested / ".git").write_text("gitdir: /nowhere/gpu-sim-nested-worktree\n")
    nested_tracked = nested / "experiments" / "n" / "tmp" / "probe.sh"
    nested_tracked.parent.mkdir(parents=True)
    nested_tracked.write_text("#!/bin/sh\necho nested tracked\n")
    _age(nested_tracked)
    _age(nested_tracked.parent)
    for root in (nested, nested / "experiments"):
        r = _run(root, "--older-than-hours", "48", "--apply")
        combined = r.stdout + r.stderr
        assert r.returncode == 2, (root, r.returncode, combined)
        assert "REFUSED" in combined, (root, combined)
        assert str(nested.resolve()) in combined, (root, combined)
        assert ".lab/tmp" in combined, (root, combined)
        assert nested_tracked.exists(), f"nested tracked file deleted via --root {root}"
        for path in tracked:
            assert path.exists(), f"outer tracked file deleted via --root {root}: {path}"

    scratch = nested / ".lab" / "tmp" / "tmp-old"
    scratch.mkdir(parents=True)
    (scratch / "payload.bin").write_text("nested scratch")
    _age(scratch)
    r = _run(nested / ".lab" / "tmp", "--older-than-hours", "48", "--apply", "--json")
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
    assert not scratch.exists(), "old scratch under the nested worktree's .lab/tmp was not reaped"
    assert nested_tracked.exists(), "nested tracked file deleted while reaping nested .lab/tmp"
    for path in tracked:
        assert path.exists(), f"outer tracked file deleted while reaping nested .lab/tmp: {path}"


def test_nonexistent_roots_fail_cleanly_without_traceback(tmp_path):
    """Missing roots report `no such root` and exit 2, inside or outside a repo."""
    repo = _fake_repo(tmp_path)
    missing = [
        tmp_path / "does-not-exist-outside",
        repo / "experiments" / "missing-under-repo",
        repo / ".lab" / "tmp" / "missing-under-lab-tmp",
    ]
    for root in missing:
        r = _run(root, "--older-than-hours", "48", "--apply")
        combined = r.stdout + r.stderr
        assert r.returncode == 2, (root, r.returncode, combined)
        assert f"scratch reaper: no such root {root.resolve()}" in r.stderr, (root, r.stderr)
        assert "Traceback" not in combined, (root, combined)


def test_lookalike_prefix_and_dotdot_roots_are_refused(tmp_path):
    """.lab/tmpfoo and .. path variants resolve to a refused/forbidden root."""
    repo = _fake_repo(tmp_path)
    tracked = _tracked_tmp(repo)
    (repo / ".lab" / "tmpfoo").mkdir(parents=True)
    (repo / ".lab" / "tmp").mkdir(parents=True, exist_ok=True)
    roots = [
        repo / ".lab" / "tmpfoo",
        repo / "experiments" / "..",
        repo / ".lab" / "tmp" / "..",
    ]
    for root in roots:
        r = _run(root, "--older-than-hours", "48", "--apply")
        combined = r.stdout + r.stderr
        assert r.returncode == 2, (root, r.returncode, combined)
        assert "REFUSED" in combined, (root, combined)
        assert str(repo.resolve()) in combined, (root, combined)
        for path in tracked:
            assert path.exists(), f"tracked file deleted via {root}: {path}"


def test_dirs_containing_git_below_allowed_root_survive_and_old_scratch_is_reaped(tmp_path):
    """A standalone root is walked, but any dir containing .git is pruned BEFORE
    pattern matching: nested clones and pattern-named tmp-clone trees survive."""
    root = tmp_path / "gate-cache"
    root.mkdir()
    legit = root / "tmp-legit"
    legit.mkdir()
    (legit / "payload.bin").write_text("old scratch")
    _age(legit)

    nested_clone = root / "nested-clone"
    (nested_clone / ".git").mkdir(parents=True)
    inside = nested_clone / "tmp-inside"
    inside.mkdir()
    (inside / "object.pack").write_text("clone data")
    _age(inside)
    _age(nested_clone)

    pattern_clone = root / "tmp-clone"
    (pattern_clone / ".git").mkdir(parents=True)
    inner = pattern_clone / "tmp-inner"
    inner.mkdir()
    (inner / "object.pack").write_text("inner clone data")
    _age(inner)
    _age(pattern_clone)

    r = _run(root, "--older-than-hours", "48", "--apply", "--json")
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
    assert not legit.exists(), "old tmp-legit below the allowed root was not reaped"
    assert nested_clone.is_dir() and inside.is_dir(), (
        "walker descended into a non-pattern-named clone dir (nested-clone)")
    assert pattern_clone.is_dir() and inner.is_dir(), (
        "walker matched a pattern-named dir containing .git (tmp-clone) before pruning it")
