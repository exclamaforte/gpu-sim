"""gpu-sim-vqjw: the superset guard must describe its OWN base, not main's moving tip.

MEASURED 2026-11-19 while explaining the P0 red main (gpu-sim-8173).  A gate worktree was
resolved from main and its HEAD was b8f9bb39 at 00:18:34Z; main moved to e1a2aaa -- a land
that ADDED scripts/fs2y_mutations.d/2fo4_fast_skipped.json -- in the same second.  ~20
minutes later the append-only stage replayed row 3jza_superset_plant and reported
'restored target did not pass (rc=1)'.  The cause was not the branch:
tests/test_k9e4_registry_superset.py ran 'git ls-tree -r main scripts/fs2y_mutations.d/'
-- the LIVE ref -- against a worktree glob, so a land elsewhere turned a healthy branch red.
Time-of-check/time-of-use, with the walk's 20 minutes as the gap.  Any land that adds a
shard repeats it, and a red append-only stage can then be caused by the review/land
pipeline itself.

THE FIX (landed on main as 908405d5, bead mve4): PINNED_BASE_SHA = merge-base(HEAD,
trunk), resolved ONCE at import.  A land elsewhere cannot move a merge-base, so the base
is a property of the tree; a shard that leaves the WORKTREE still fails the guard, which is
what the row's plant does.

WHY THIS MODULE EXISTS: the fix had no plant.  The existing row's mutation removes a shard
from the working tree, and that bites against EITHER base (the pinned commit or the live
ref), so nothing in the suite would fail if the pin were reverted to 'main'.  Here the
TOCTOU window is reproduced for real, in a throwaway repo: main ADVANCES with a new shard
while the checkout stays behind -- which is exactly what a land during a walk does.  A
guard that reads the live ref goes red in that window; a guard that pins its base does not.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / ".lab" / "tmp"
REGISTRY = ROOT / "scripts" / "fs2y_mutations.py"
SHARDS = ROOT / "scripts" / "fs2y_mutations.d"
GUARD = ROOT / "tests" / "test_k9e4_registry_superset.py"
PROBE = "vqjw_probe"
VICTIM = "3v6d2_link_calendar"


def _git(repo, *args, check=True):
    out = subprocess.run(["git", "-C", str(repo), *args],
                         capture_output=True, text=True)
    if check and out.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed in {repo}: {out.stderr.strip()}")
    return out.stdout


def _commit(repo, message):
    _git(repo, "-c", "user.email=vqjw@example.invalid", "-c", "user.name=vqjw",
         "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD").strip()


def _copy_registry(repo):
    (repo / "scripts" / "fs2y_mutations.d").mkdir(parents=True)
    shutil.copy2(REGISTRY, repo / "scripts" / "fs2y_mutations.py")
    for path in sorted(SHARDS.iterdir()):
        if path.suffix in (".py", ".json"):
            shutil.copy2(path, repo / "scripts" / "fs2y_mutations.d" / path.name)
    (repo / "tests").mkdir()
    shutil.copy2(GUARD, repo / "tests" / GUARD.name)
    # The guard imports nothing from the tree, but python would still drop __pycache__
    # next to the copy; keep the throwaway repo clean enough for a porcelain assertion.
    (repo / ".gitignore").write_text("__pycache__/\n*.pyc\n")


def _load_guard(repo):
    """Import the guard AS IT EXISTS IN `repo`, so a mutation to it is observed."""
    spec = importlib.util.spec_from_file_location(
        "k9e4_guard_%d" % abs(hash(str(repo))), repo / "tests" / GUARD.name)
    mod = importlib.util.module_from_spec(spec)
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = saved
    return mod


@contextmanager
def forked_repo(main_advances=True):
    """A repo whose checkout is one commit behind main, with main advanced by a shard.

    commit A: the registry as it stands (the fork point)
    commit B on main: A plus a NEW shard -- the land that used to turn a walk red
    HEAD: back at A, so the checkout has never seen B
    """
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="vqjw-", dir=str(SCRATCH)))
    try:
        _git(tmp.parent, "init", "-q", "-b", "main", str(tmp))
        _copy_registry(tmp)
        _git(tmp, "add", "-A")
        fork = _commit(tmp, "A: the registry at the fork point")
        if main_advances:
            (tmp / "scripts" / "fs2y_mutations.d" / f"{PROBE}.json").write_text(
                json.dumps({"key": PROBE,
                            "description": "vqjw probe shard: added to main after the fork"}))
            (tmp / "scripts" / "fs2y_mutations.d" / f"{PROBE}.py").write_text(
                "MUTATIONS = {%r: %r}\n"
                % (PROBE, "vqjw probe shard: added to main after the fork"))
            _git(tmp, "add", "-A")
            _commit(tmp, "B: main advances with the probe shard")
            _git(tmp, "checkout", "-q", "--detach", fork)
        yield tmp, fork
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_main_advancing_during_a_walk_does_not_turn_the_guard_red():
    """The measured defect: the land lands, the walk keeps its own base, the row stays green."""
    with forked_repo() as (repo, fork):
        main_tip = _git(repo, "rev-parse", "main").strip()
        assert main_tip != fork, "setup: main must have advanced past the checkout"
        assert PROBE in _git(repo, "ls-tree", "-r", "main", "--name-only",
                             "scripts/fs2y_mutations.d/"), "setup: main must carry the new shard"

        guard = _load_guard(repo)
        assert guard.PINNED_BASE_SHA == fork, (
            "the guard pinned %r, not the commit the tree was checked out from (%r): a base "
            "must be a SHA, because a ref moves under a 20-minute walk"
            % (guard.PINNED_BASE_SHA, fork))
        assert PROBE not in guard._load_main_keys(), (
            "the base includes %r, a shard that exists only on main's advancing tip: the guard "
            "is comparing this tree against the live ref (gpu-sim-vqjw)" % PROBE)
        guard.test_branch_registry_is_superset_of_main()  # must NOT go red


def test_the_guard_still_bites_when_a_shard_leaves_the_worktree():
    """Pinning the base must not weaken the guard: the row's plant still fails, by name."""
    with forked_repo() as (repo, _fork):
        (repo / "scripts" / "fs2y_mutations.d" / f"{VICTIM}.json").unlink()
        guard = _load_guard(repo)
        with pytest.raises(AssertionError) as caught:
            guard.test_branch_registry_is_superset_of_main()
        assert VICTIM in str(caught.value), (
            "the guard failed without naming the missing shard: %s" % caught.value)


def test_the_guard_leaves_the_worktree_clean():
    """A row that dirtied the tree would be indistinguishable from a plant (arm (c))."""
    with forked_repo() as (repo, _fork):
        _load_guard(repo).test_branch_registry_is_superset_of_main()
        dirty = _git(repo, "status", "--porcelain").strip()
        assert dirty == "", f"the guard left the worktree dirty: {dirty!r}"
