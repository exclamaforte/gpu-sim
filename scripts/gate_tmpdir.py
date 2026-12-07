#!/usr/bin/env python3
"""gpu-sim-89mu: the gate's TMPDIR, chosen OUTSIDE every work tree and PROVEN so.

WHY: a directory inside a git work tree is not an independent repository. `git -C <subdir>`
resolves to the repository that CONTAINS it, so every `tempfile`-based "clean copy" the suite
builds under an in-repo TMPDIR is a window onto the real repo -- `git show main:path` inside it
reads the LAB's main. Measured, both directions (reviewer, 2026-12-07T12:53Z):
    TMPDIR=/tmp            -> the declared-set arm FAILED 3/3 ("not a git repository")
    TMPDIR=<tree>/.lab/tmp -> the same arm PASSED 3/3      (it was BORROWING the repo)
and the daemon sets TMPDIR/TEMP/TMP to <repo>/.lab/tmp/reviewer, inside the repo.

So the gate asks this script for its scratch directory instead of inheriting one, and the
script refuses any candidate that resolves to a repository. The property is checked, not the
environment: `git -C <candidate> rev-parse --show-toplevel` must FAIL for the chosen path.

Usage:  python3 scripts/gate_tmpdir.py            # prints the chosen absolute path (and creates it)
        python3 scripts/gate_tmpdir.py --describe  # one line for the gate record
Exit 1 with the reason when no candidate is outside a repository.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

CLEAN_ENV = {k: v for k, v in os.environ.items() if k != "GIT_CEILING_DIRECTORIES"}


def enclosing_repo(path):
    """The repository containing `path`, or None. GIT_CEILING_DIRECTORIES is removed on
    purpose: a ceiling HIDES an enclosing repository, and hiding is how a fixture comes to
    believe it is in a sandbox while its refs are the lab's."""
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"],
                       capture_output=True, text=True, env=CLEAN_ENV)
    out = r.stdout.strip()
    return out if r.returncode == 0 and out else None


def candidates():
    """Paths that are plausibly outside every work tree, most-preferred first."""
    home = Path.home()
    seen, out = set(), []
    for c in (home / ".cache", Path("/tmp"), Path("/var/tmp")):
        if c.is_dir() and str(c) not in seen:
            seen.add(str(c))
            out.append(c)
    return out


def choose():
    for base in candidates():
        if enclosing_repo(base):
            continue                      # a scratch dir in a repo is the defect itself
        d = Path(tempfile.mkdtemp(prefix="gpu-sim-gate-", dir=str(base)))
        enc = enclosing_repo(d)           # re-check the CREATED dir, not just the base
        if enc:
            continue
        return d
    return None


def describe(path):
    """One line for the gate record, computed from the path the gate actually uses."""
    enc = enclosing_repo(path)
    if enc:
        return "TMPDIR=%s IS INSIDE THE REPOSITORY AT %s (gpu-sim-89mu)" % (path, enc)
    return ("TMPDIR=%s (outside every work tree: `git -C %s rev-parse --show-toplevel` fails)"
            % (path, path))


def main(argv):
    if "--describe" in argv:
        rest = [a for a in argv if not a.startswith("--")]
        if not rest:
            sys.exit("gate_tmpdir: --describe needs the path the gate is using")
        print(describe(rest[0]))
        return 0
    d = choose()
    if d is None:
        sys.exit("gate_tmpdir: REFUSED -- every candidate scratch base (%s) is inside a "
                 "repository; a temp dir there is a window onto that repo's refs "
                 "(gpu-sim-89mu)" % ", ".join(str(c) for c in candidates()))
    print(d)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
