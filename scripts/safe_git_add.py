#!/usr/bin/env python3
"""gpu-sim-k9w: refuse a bulk git add that would take files the trunk already owns.

THE HAZARD, OBSERVED. This repo runs ~30 worktrees under .lab/wt/ plus the main
tree. Several worktrees hold UNTRACKED files that are ALREADY TRACKED ON
THE TRUNK: stale copies left behind by a branch that forked from an old base. A
plain `git add -A` in such a worktree stages all of them, and committing adds
dozens of trunk-owned files to a branch that has no business owning them.

This happened to me on gpu-sim-u2o.6.10: 49 files and 7,966 insertions
committed where 2 were mine. It was caught only by reading the commit stat.

WHY THIS IS NOT ALREADY PREVENTED. gpu-sim-edu.2 guards the DELETE direction --
`git clean -fd` would remove the whole lab runtime. gpu-sim-u2o.6.6.2.1 TRIAGES
this one, listing the collisions in an artifact. Both document. Neither enforces,
and the ADD direction had no guard at all. A stale worktree's untracked files
look exactly like work in progress, which is what `git add -A` is for.

Usage:
    python3 scripts/safe_git_add.py            # check the current index/worktree
    python3 scripts/safe_git_add.py --explain  # list what a bulk add would take
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

try:
    from resolve_trunk import resolve_trunk as _resolve_trunk
except Exception:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from resolve_trunk import resolve_trunk as _resolve_trunk

# Where this SCRIPT lives, which is not necessarily where the caller is.
SCRIPT_REPO = Path(__file__).resolve().parents[1]


def current_repo() -> Path:
    """The worktree the CALLER is standing in, not the one holding this script.

    The reviewer's point, and it is the difference between a guard that works
    and one that appears to. Resolving the repo from __file__ means running the
    script from inside a stale worktree checks the wrong tree and reports
    "nothing untracked" -- which is exactly the false all-clear that makes this
    class of mistake invisible. `git rev-parse --show-toplevel` asks git where
    the CWD actually is.
    """
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                       capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        return Path(r.stdout.strip())
    return SCRIPT_REPO
# Files that are SUPPOSED to be shared rather than owned by a worktree.
SHARED_OK = (".lab/",)


def trunk_ref(repo: Path = None) -> str | None:
    repo = repo or current_repo()
    return _resolve_trunk(str(repo))


def git(*args: str, cwd: Path = None) -> str:
    cwd = cwd or current_repo()
    p = subprocess.run(["git", "-C", str(cwd), *args],
                       capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else ""


class UntrackedReadError(RuntimeError):
    pass


def untracked_paths(repo: Path = None) -> list[str]:
    repo = repo or current_repo()
    p = subprocess.run(["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise UntrackedReadError(
            f"git ls-files --others failed (rc={p.returncode}): "
            f"{(p.stderr or '').strip() or 'unknown error'}")
    return [x for x in p.stdout.splitlines() if x.strip()]


def trunk_tracked(repo: Path = None) -> set[str]:
    """Paths the trunk owns. Raises rather than returning an empty set on failure."""
    repo = repo or current_repo()
    tr = trunk_ref(repo)
    if not tr:
        raise RuntimeError(
            "no integration branch found (the resolved trunk is main); cannot guard -- "
            "an unreadable trunk must not read as an empty one")
    p = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "--name-only", tr],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(
            f"cannot read trunk {tr!r} (rc={p.returncode}): "
            f"{(p.stderr or '').strip() or 'unknown error'}")
    return {x for x in p.stdout.splitlines() if x.strip()}




def collisions(repo: Path = None) -> list[tuple[str, str]]:
    """(path, status) for every untracked path the trunk ALREADY tracks.

    Status is 'identical' when the worktree copy matches the trunk byte for byte --
    those are the stale duplicates, indistinguishable from a deliberate copy -- and
    'DIFFERS' when it does not, which is worse: the branch would overwrite a
    trunk file with different content.
    """
    trunk = trunk_tracked(repo)  # may raise RuntimeError; propagate (fail closed)
    tr = trunk_ref(repo)
    out = []
    for path in untracked_paths(repo):
        if path not in trunk or path.startswith(SHARED_OK):
            continue
        head = subprocess.run(["git", "-C", str(repo), "show", f"{tr}:{path}"],
                             capture_output=True)
        disk = (repo / path).read_bytes() if (repo / path).exists() else b""
        status = "identical" if head.stdout == disk else "DIFFERS"
        out.append((path, status))
    return sorted(out)


def check(repo: Path = None) -> int:
    repo = repo or current_repo()
    tr = trunk_ref(repo)
    if not tr:
        print("ERROR: no integration branch found; cannot guard", file=sys.stderr)
        return 1
    try:
        untracked = untracked_paths(repo)
    except (UntrackedReadError, RuntimeError) as e:
        print(f"ERROR: cannot read untracked paths: {e}", file=sys.stderr)
        return 1
    try:
        hits = collisions(repo)
    except (RuntimeError, OSError) as e:
        print(f"ERROR: cannot determine collisions: {e}", file=sys.stderr)
        return 1

    if not untracked:
        print("nothing untracked; a bulk add would take nothing.")
        return 0

    print(f"untracked paths here: {len(untracked)}")
    if not hits:
        print("bulk add is safe: none of them are tracked on the trunk.")
        return 0

    print(f"\nREFUSING a bulk add. {len(hits)} of these are ALREADY TRACKED ON "
          f"the trunk, so `git add -A` would add trunk-owned files to this "
          f"branch:")
    for path, status in hits[:25]:
        print(f"  [{status}] {path}")
    if len(hits) > 25:
        print(f"  ... and {len(hits) - 25} more")
    identical = sum(1 for _, s in hits if s == "identical")
    differs = len(hits) - identical
    print(f"\n  {identical} identical to the trunk (stale duplicates)")
    print(f"  {differs} DIFFER from the trunk (an add would overwrite these)")
    print("\nStage them explicitly if they are genuinely yours:")
    print("  git add <path> <path> ...     # and check the commit stat afterwards")
    print("Or, if these are stale copies of the trunk, delete them from the worktree")
    print("rather than committing them onto a branch that does not own them.")
    return 2


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="With no --repo, the tree checked is the one you are standing "
               "in (`git rev-parse --show-toplevel`), so running this inside a "
               "stale worktree checks THAT worktree.")
    ap.add_argument("--repo", default=None,
                    help="tree to check (default: the current worktree)")
    ap.add_argument("--explain", action="store_true",
                    help="print what a bulk add would take")
    a = ap.parse_args()
    repo = Path(a.repo).resolve() if a.repo else current_repo()
    return check(repo)


if __name__ == "__main__":
    sys.exit(main())