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


def recent_added_lines(path: str, base: str, n: int = N_COMMITS,
                       cwd: str | None = None) -> dict[str, str]:
    """Return {line_content: commit_sha} for lines added in the last n commits on base touching path.

    `base` is a SHA, resolved once by main(): a ref moves with every land, and a guard that
    asks a moving question gives a different answer depending on when it is asked (the
    gpu-sim-vqjw time-of-check/time-of-use class).
    """
    result = {}
    # Get commits touching this path
    log = git("log", f"-{n}", "--format=%H", base, "--", path, cwd=cwd).splitlines()
    for sha in log:
        sha = sha.strip()
        if not sha:
            continue
        # Get the diff for this commit on this path
        diff = git("show", sha, "--", path, cwd=cwd)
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


def subject(sha: str) -> str:
    """The commit's own subject, so a refusal names the land and not just a hash."""
    return git("log", "-1", "--format=%s", sha).strip()


def commit_messages(branch: str, base: str, merge_base: str) -> str:
    return git("log", f"{merge_base}..{branch}", "--format=%B")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--base", default=None)
    ap.add_argument("--branch", default="HEAD")
    a = ap.parse_args(argv)

    base_ref = a.base or resolve_trunk()
    # PIN the base to a commit (gpu-sim-qf7c): a land during the gate must not change what
    # "recently added on the trunk" means between the start and the end of this run.
    base = git("rev-parse", "--verify", base_ref + "^{commit}").strip() or base_ref
    branch = a.branch
    merge_base = git("merge-base", branch, base).strip()
    if not merge_base:
        print(f"could not find merge-base between {branch} and {base}")
        return 0

    msgs = commit_messages(branch, base, merge_base)
    # Collect exemptions from commit messages
    # The token must name the PATH and carry a REASON: the point of the token is that the
    # author wrote down what they are removing, not that some file's basename appeared
    # (gpu-sim-qf7c).  A bare name is refused, and so is a token for a different path.
    exemptions = set()
    for m in TOKEN_RE.finditer(msgs):
        path, reason = m.group(1).strip(), m.group(2).strip()
        if reason and path not in ("*", "."):
            exemptions.add(path)

    deleted = branch_deleted_lines(branch, base, merge_base)
    violations = []
    for path, lines in deleted.items():
        recent = recent_added_lines(path, base)
        for line in lines:
            if line in recent and path not in exemptions:
                violations.append((path, line.strip()[:80], recent[line]))

    if not violations:
        print(f"deletes-landed OK: no recently-added lines deleted by {branch}")
        return 0

    print(f"DELETES-LANDED: {len(violations)} violation(s) in {branch} (base {base[:12]}, "
          f"merge-base {merge_base[:12]})")
    for path, line, sha in violations:
        # NAME THE LAND, not just a hash: the author has to see what they are removing.
        print(f"  {path}: deleted line added by {sha[:12]} \"{subject(sha)[:100]}\": {line}")
    print("\nTo delete these lines, add DELETES-LANDED:<path>:<reason> to the commit message,")
    print("naming the path exactly and saying why the landed line goes away.")
    return 1 if a.strict else 0


if __name__ == "__main__":
    sys.exit(main())
