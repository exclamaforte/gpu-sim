#!/usr/bin/env python3
"""Check the repository's git identity is the lab's, not residue (gpu-sim-2z4x).

MEASURED: the MAIN gpu-sim worktree's repo-local identity read `plant` / `plant@lab` --
residue from the trunk-corruption incident (gpu-sim-qnz9). The plant script ran inside the
real repository, set its identity, and left it behind; restoring main with
`git update-ref refs/heads/main ...` + `git checkout -f main` brought back the REFS but not
the CONFIG. `git commit --amend --reset-author` in that tree re-signs a commit as "plant",
i.e. as the thing that force-moved real main and deleted 6126 files of it for the duration.

Two more facts that make this worth a checker rather than a one-time fix:

* role commits do NOT currently read this config -- the harness exports
  GIT_AUTHOR_NAME/GIT_COMMITTER_NAME, and env beats `-c` and config (measured: commits in
  .lab/wt/* carry `gpu-sim-implementer` while the config said `plant`). So the config is a
  FALLBACK that takes effect exactly in the shells that forgot to pin: a human debugging,
  `--reset-author`, a bare `git commit`;
* the land refuses foreign authors by PREFIX (gpu-sim-...), so a fallback identity that is
  neither banned nor prefixed turns a slip into a gate refusal after the work is done.

Exit codes: 0 OK (or a NOTE about inheriting a global identity), 1 FAIL (banned or
non-conforming local identity), 2 UNKNOWN (git could not answer -- not evidence either way,
the same rule the dirty classifier follows).
"""
import argparse
import subprocess
import sys
from pathlib import Path

BANNED_NAMES = {"plant"}
BANNED_EMAILS = {"plant@lab"}


def git_config(root, key, scope="--local"):
    r = subprocess.run(["git", "-C", str(root), "config", scope, "--get", key],
                       capture_output=True, text=True)
    if r.returncode == 0:
        return r.stdout.strip(), r
    return None, r


def main_checkout_name(root):
    """The MAIN checkout's directory name, or None.

    2z4x rework, measured: this checker derived the identity prefix from `root.resolve().name`,
    so running it with --root .lab/wt/2z4x demanded "2z4x-" and refused the CORRECT identity
    gpu-sim-agent (rc=1), while the main tree passed with the same config. Every worktree of a
    repository is a different directory and the SAME repository, so the prefix is a property of
    the repository, not of wherever HEAD happens to be checked out -- and a name looked for in
    the path you are standing in is looked for in the wrong place.

    The main checkout is the parent of the common git dir: <main>/.git for the main tree, and
    the same directory for every linked worktree.
    """
    common = ""
    for argv in (["rev-parse", "--path-format=absolute", "--git-common-dir"],
                 ["rev-parse", "--git-common-dir"]):
        r = subprocess.run(["git", "-C", str(root), *argv], capture_output=True, text=True)
        if r.returncode == 0 and (r.stdout or "").strip():
            common = (r.stdout or "").strip()
            break
    if not common:
        return None
    p = Path(common)
    if not p.is_absolute():
        p = (Path(root) / p).resolve()
    return (p.parent.name or "").lower() or None


def classify(root, require_local=False):
    """(state, message) where state is 'ok' | 'fail' | 'unknown'."""
    root = Path(root)
    top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode != 0:
        return "unknown", "not a git work tree: %s" % (top.stderr or "").strip()[-160:]
    name, rn = git_config(root, "user.name")
    email, re_ = git_config(root, "user.email")
    if rn.returncode not in (0, 1) or re_.returncode not in (0, 1):
        return "unknown", "git config could not answer (rc %s/%s): %s" % (
            rn.returncode, re_.returncode, (rn.stderr or re_.stderr or "").strip()[-160:])
    if name is None and email is None:
        if require_local:
            return "fail", ("no repo-local identity at all: a restore must bring the "
                            "CONFIG back, not just the refs (gpu-sim-qnz9)")
        gname, _ = git_config(root, "user.name", "--global")
        return "ok", ("NOTE: no repo-local identity; commits inherit the global %r. "
                      "Set one deliberately: git -C %s config --local user.name "
                      "gpu-sim-agent" % (gname, root))
    name = name or ""
    email = email or ""
    if name in BANNED_NAMES or email in BANNED_EMAILS:
        return "fail", (
            "repo-local identity is %r <%s> -- residue of the trunk-corruption incident "
            "(gpu-sim-qnz9). This tree would sign commits as the identity that force-moved "
            "real main. Fix: git -C %s config --local user.name gpu-sim-<role> && "
            "git -C %s config --local user.email gpu-sim-<role>@lab.invalid"
            % (name, email, root, root))
    repo_name = main_checkout_name(root) or root.resolve().name.lower()
    prefix = repo_name + "-"
    if not name.startswith(prefix):
        return "fail", (
            "repo-local identity %r <%s> does not start with %r, and the land REFUSES "
            "commits whose author prefix is not the lab's (gpu-sim-89mu was refused after a "
            "green gate and a validated verdict). Use gpu-sim-<role>." % (name, email, prefix))
    return "ok", "repo-local identity %r <%s> conforms (prefix %r)" % (name, email, prefix)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--require-local", action="store_true",
                    help="a restore procedure: an ABSENT repo-local identity is a failure, "
                         "because restoring refs without the config leaves the trap")
    args = ap.parse_args(argv)
    state, message = classify(args.root, require_local=args.require_local)
    stream = sys.stdout if state == "ok" else sys.stderr
    print(("OK: " if state == "ok" else "FAIL: " if state == "fail" else "UNKNOWN: ")
          + message, file=stream)
    return {"ok": 0, "fail": 1, "unknown": 2}[state]


if __name__ == "__main__":
    sys.exit(main())
