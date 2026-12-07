#!/usr/bin/env python3
"""Decide whether the gate's tree is dirty at START (gpu-sim-hkro).

Why this is not a one-liner
---------------------------
The guard used to read ``git status`` and, for every path it named, treat a NON-ZERO
``git diff --quiet HEAD -- <path>`` as dirt.  That is two questions behind one answer:

    rc 0  the bytes match HEAD                      -> clean
    rc 1  the bytes DIFFER                          -> dirty
    rc>=2 git could not answer (stale/corrupt index,
          a concurrent writer holding the index)    -> UNKNOWN, not "dirty"

The case that names this defect is the 12:26:20Z abort on 2026-12-07: it named ONE
path, ``.agents/skills/beads/SKILL.md``.  That file is tracked, its mtime was 12:08:37Z
-- BEFORE the abort -- and its bytes are HEAD's, then and now.  A tracked file whose
bytes never changed cannot make ``git diff --quiet HEAD`` answer rc=1, so the only
answer left is rc>=2 (git could not answer: a stale or corrupt index, a concurrent
writer), and ``! git diff --quiet`` reported that as "dirty".  The refusal named a
reason that was not the reason.

The two later aborts in that window (12:34Z and 12:40Z) are NOT this defect: they ran
DURING the artifact regeneration, when the content genuinely differed.  Under this
classifier they are rc=1, i.e. TRUE dirt, and they still refuse -- which is why the
guard keeps four answers instead of dropping the check.

So: refresh the stat cache FIRST (a stale cache is what makes ``status`` name clean
files), then classify every path explicitly, keeping "the bytes differ" apart from
"git could not answer".  An unanswerable path is reported as UNKNOWN and the caller
refuses naming the ERROR -- never as dirt, because a git failure is not evidence that
the tree changed.

Exit codes: 0 clean, 1 dirty, 2 UNKNOWN (could not answer), 3 the guard itself failed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

EXIT_CLEAN = 0
EXIT_DIRTY = 1
EXIT_UNKNOWN = 2
EXIT_ERROR = 3

# The gate does not grade .lab (gpu-sim-4l2s/hkro): the repo root is full of runtime state.
PATHSPEC = (".", ":(exclude).lab")


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True
    )


def refresh_stat_cache(root):
    """Refresh the index's stat cache (gpu-sim-hkro, PI 2026-12-07).

    ``update-index --refresh`` exits 1 when entries still need refreshing (i.e. there
    really is a modification) and 0 when everything matches, so its exit code is not a
    verdict and is deliberately ignored.  What it buys is that the ``status`` call
    below cannot report a file as modified on the strength of a stale stat.
    """
    git(root, "update-index", "--refresh", "-q")
    return None


def porcelain_entries(root, attempts=2):
    """``git status --porcelain=v1`` restricted to what a gate grades.

    Retried once: a concurrent writer can make the first call fail, and a failed call
    is not an empty answer (reading it as one would turn real dirt into a pass).
    """
    last = None
    for _ in range(attempts):
        r = git(root, "status", "--porcelain=v1", "--", *PATHSPEC)
        if r.returncode == 0:
            return [ln for ln in r.stdout.splitlines() if ln.strip()], None
        last = r
    return [], {
        "path": "<git status>",
        "rc": last.returncode if last else -1,
        "error": (last.stderr or last.stdout or "").strip() if last else "",
    }


def classify(root):
    """Return (dirty, unknown, stale) path lists; see the module docstring."""
    refresh_stat_cache(root)
    entries, status_error = porcelain_entries(root)
    dirty, unknown, stale = [], [], []
    if status_error:
        unknown.append(status_error)
    for line in entries:
        state, rest = line[:2], line[3:]
        path = rest.split(" -> ")[-1] if " -> " in rest else rest
        if not path:
            continue
        if state in ("??", "!!"):
            # Untracked (or ignored) and outside .lab: there is no HEAD blob to compare
            # against, so it is dirt by definition -- this is hkro's arm-tested behaviour.
            dirty.append(path)
            continue
        r = git(root, "diff", "--quiet", "HEAD", "--", path)
        if r.returncode == 0:
            stale.append(path)          # named by status, bytes identical to HEAD
        elif r.returncode == 1:
            dirty.append(path)          # the bytes differ: a real answer
        else:
            unknown.append({
                "path": path,
                "rc": r.returncode,
                "error": (r.stderr or r.stdout or "").strip(),
            })
    return dirty, unknown, stale


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="the work tree the gate grades")
    ap.add_argument("--json", action="store_true", help="print the full classification")
    args = ap.parse_args(argv)
    try:
        dirty, unknown, stale = classify(args.root)
    except OSError as exc:              # git missing, root unreadable, ...
        print(f"gate_dirty: could not run git: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if args.json:
        print(json.dumps({"dirty": dirty, "unknown": unknown, "stale": stale}))
    else:
        if dirty:
            print(" ".join(dirty))
            if unknown:
                # reviewer item: rc=2 can coexist with real dirt. The caller's UNKNOWN
                # abort must be able to name both, so say which is which here too.
                print(f"dirty: {' '.join(dirty)}", file=sys.stderr)
        for item in unknown:
            print(
                f"{item['path']}: git diff rc={item['rc']} {item['error']}".strip(),
                file=sys.stderr,
            )
    if unknown:
        return EXIT_UNKNOWN
    return EXIT_DIRTY if dirty else EXIT_CLEAN


if __name__ == "__main__":
    sys.exit(main())
