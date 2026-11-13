#!/usr/bin/env python3
"""Pre-submit guard: refuse a branch that deletes lines recently added by other beads.

For each path the branch modifies, compute the lines main added in the last N
commits touching that path (by other beads). If the branch's diff DELETES any
of those lines, refuse with the file, the line, and the land that introduced it,
unless the commit message carries DELETES-LANDED:<path>:<reason>.

Usage:
  python3 scripts/check_deletes_landed.py            # advisory (exit 0)
  python3 scripts/check_deletes_landed.py --strict   # exit 1 on violation
  python3 scripts/check_deletes_landed.py --base <ref> --branch <ref>
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

REPO = subprocess.run(["git","rev-parse","--show-toplevel"], capture_output=True, text=True).stdout.strip() or os.getcwd()
N_COMMITS = 50
TOKEN_RE = re.compile(r"DELETES-LANDED:(\S+):(.+)")


def git(*args: str, cwd: str = None) -> str:
    r = subprocess.run(("git",) + args, capture_output=True, text=True, cwd=cwd)
    return r.stdout


def resolve_trunk() -> str:
    try:
        sys.path.insert(0, os.path.join(REPO, "scripts"))
        from resolve_trunk import resolve_trunk as rt
        return rt() or "main"
    except Exception:
        return "main"


def recent_added_lines(path: str, base: str, n: int = N_COMMITS) -> dict[str, str]:
    """Return {line_content: commit_sha} for lines added in the last n commits on base touching path."""
    result = {}
    # Get commits touching this path
    log = git("log", f"-{n}", "--format=%H", base, "--", path).splitlines()
    for sha in log:
        sha = sha.strip()
        if not sha:
            continue
        # Get the diff for this commit on this path
        diff = git("show", sha, "--", path)
        for line in diff.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                content = line[1:]
                if content.strip() and content not in result:
                    result[content] = sha
    return result


def branch_deleted_lines(branch: str, base: str, merge_base: str) -> dict[str, list[str]]:
    """Return {path: [deleted_line_contents]} for lines the branch deletes vs merge_base."""
    result = {}
    diff = git("diff", merge_base, branch, "--")
    current_file = None
    for line in diff.splitlines():
        if line.startswith("diff --git"):
            m = re.search(r"b/(.+)$", line)
            current_file = m.group(1) if m else None
        elif line.startswith("-") and not line.startswith("---") and current_file:
            content = line[1:]
            if content.strip():
                result.setdefault(current_file, []).append(content)
    return result


def commit_messages(branch: str, base: str, merge_base: str) -> str:
    return git("log", f"{merge_base}..{branch}", "--format=%B")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--base", default=None)
    ap.add_argument("--branch", default="HEAD")
    a = ap.parse_args(argv)

    base = a.base or resolve_trunk()
    branch = a.branch
    merge_base = git("merge-base", branch, base).strip()
    if not merge_base:
        print(f"could not find merge-base between {branch} and {base}")
        return 0

    msgs = commit_messages(branch, base, merge_base)
    # Collect exemptions from commit messages
    exemptions = set()
    for m in TOKEN_RE.finditer(msgs):
        exemptions.add(m.group(1))

    deleted = branch_deleted_lines(branch, base, merge_base)
    violations = []
    for path, lines in deleted.items():
        recent = recent_added_lines(path, base)
        for line in lines:
            if line in recent and path not in exemptions:
                # Also check if the token names this specific path
                if not any(ex == path or ex == os.path.basename(path) for ex in exemptions):
                    violations.append((path, line.strip()[:80], recent[line][:12]))

    if not violations:
        print(f"deletes-landed OK: no recently-added lines deleted by {branch}")
        return 0

    print(f"DELETES-LANDED: {len(violations)} violation(s) in {branch}")
    for path, line, sha in violations:
        print(f"  {path}: deleted line added by {sha}: {line}")
    print("\nTo delete these lines, add DELETES-LANDED:<path>:<reason> to the commit message.")
    return 1 if a.strict else 0


if __name__ == "__main__":
    sys.exit(main())
