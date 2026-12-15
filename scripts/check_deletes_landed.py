#!/usr/bin/env python3
"""Refuse a branch that deletes lines a RECENT land added, unless it names that land.

WHY (gpu-sim-qf7c): a land adds a line; a later branch deletes it to make room for something else;
nothing in the gate noticed, so the two beads' intent was reconciled by a rebase conflict and a
human reading diffs.  The guard makes that a decision the author has to state.

THE EXEMPTION IS AN ASSERTION WITH AN EVIDENCE POINTER, NOT A LICENCE.  A token is

    DELETES-LANDED:<path>:<land-sha>:<reason>

and the guard verifies ALL of it before exempting a single line:

  * <land-sha> resolves to a commit in this repository,
  * it is an ANCESTOR of the branch under test (a rebase moves the branch; a token naming a land
    the branch no longer contains is stale and is REFUSED, not honoured -- the gpu-sim-qf7c gate
    once printed OK for a deletion its own rebase had erased, which is a guard passing for a
    reason unrelated to the question it was asked),
  * that land touches <path>, and
  * that land's diff ADDS the exact line being deleted.

Only then does it exempt that line, and it says which land it verified.  A DELETES-LANDED
occurrence that is not the structured form exempts nothing and is named back to the author IF the
branch also deletes something in that path (commit messages quote the grammar in prose, so
prose is not prosecuted on its own).  Two consequences that the
first cut of this guard got wrong (it exempted on a path alone, which is unfalsifiable and licensed
every later deletion in that file forever): a token covers the lines ITS land added and no others,
so deleting two lands' lines with one token still fails on the second; and a token for another path,
or for a land that did not add the line, exempts nothing.

RELATION TO ASSERT-LOSS-OK: the pre-submit's own deletion lint (in the lab harness) honours a bare
ASSERT-LOSS-OK paragraph in the commit message -- free text, unchecked, and about a different
question ("was deleting lines in tests/ or scripts/ justified at all?").  It is invisible to this
guard and is NOT evidence about a land: an ASSERT-LOSS-OK paragraph alone does not exempt anything
here.  If both apply, write both -- this token is the half that can be checked.

Usage:
  python3 scripts/check_deletes_landed.py              # advisory (exit 0)
  python3 scripts/check_deletes_landed.py --strict     # exit 1 on a violation or a stale token
  python3 scripts/check_deletes_landed.py --base main --branch HEAD
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                      capture_output=True, text=True).stdout.strip() or os.getcwd()
N_COMMITS = 50
TOKEN_RE = re.compile(r"DELETES-LANDED:(\S+?):([0-9a-fA-F]{7,40}):(\S.*)$")
ANY_TOKEN_RE = re.compile(r"DELETES-LANDED:\S*")


def git(*args: str, cwd: str | None = None) -> str:
    return git_rc(*args, cwd=cwd)[1]


def git_rc(*args: str, cwd: str | None = None) -> tuple[int, str]:
    r = subprocess.run(("git",) + args, capture_output=True, text=True, cwd=cwd)
    return r.returncode, r.stdout


def resolve_trunk() -> str:
    try:
        sys.path.insert(0, os.path.join(REPO, "scripts"))
        from resolve_trunk import resolve_trunk as rt
        return rt() or "main"
    except Exception:                                    # noqa: BLE001 - fall back, never crash
        return "main"


def recent_added_lines(path: str, base: str, n: int = N_COMMITS,
                       cwd: str | None = None) -> dict[str, str]:
    """{line_content: commit_sha} for lines added in the last n commits on base touching path.

    `base` is a SHA, resolved once by main(): a ref moves with every land, and a guard that asks a
    moving question gives a different answer depending on when it is asked (gpu-sim-vqjw).
    """
    result: dict[str, str] = {}
    for sha in git("log", f"-{n}", "--format=%H", base, "--", path, cwd=cwd).splitlines():
        sha = sha.strip()
        if not sha:
            continue
        for content in added_lines(sha, path, cwd=cwd):
            if content.strip():
                result.setdefault(content, sha)
    return result


def added_lines(sha: str, path: str, cwd: str | None = None) -> set[str]:
    """The exact lines `sha` ADDED to `path` (unified=0, so context is not mistaken for an add)."""
    out = git("show", "--format=", "--unified=0", sha, "--", path, cwd=cwd)
    return {line[1:] for line in out.splitlines()
            if line.startswith("+") and not line.startswith("+++")}


def branch_deleted_lines(branch: str, base: str, merge_base: str) -> dict[str, list[str]]:
    """{path: [deleted_line_contents]} for lines the branch deletes vs merge_base."""
    result: dict[str, list[str]] = {}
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


class Token:
    """One DELETES-LANDED token from the branch's commit messages, and what the guard found."""

    def __init__(self, path: str, sha: str, reason: str, raw: str):
        self.path, self.sha, self.reason, self.raw = path, sha.lower(), reason, raw
        self.checked = False
        self.problem = ""            # why this token cannot exempt anything
        self.added: set[str] = set() # lines this land added to this path
        self.short = self.sha[:12]

    def verify(self, branch: str, cwd: str | None = None) -> "Token":
        """Resolve the token against the repository: exists, ancestor of branch, touches path."""
        if self.checked:
            return self
        self.checked = True
        rc, _ = git_rc("cat-file", "-e", self.sha + "^{commit}", cwd=cwd)
        if rc != 0:
            self.problem = ("names %s, which is not a commit in this repository (the token needs "
                            "the land's real sha)" % self.sha)
            return self
        if git_rc("merge-base", "--is-ancestor", self.sha, branch, cwd=cwd)[0] != 0:
            self.problem = ("names land %s, which is NOT an ancestor of %s -- a stale token (a "
                            "rebase or a rewrite dropped that land from this branch); re-point it "
                            "at the land the branch actually contains"
                            % (self.short, branch))
            return self
        if not git("log", "-1", "--format=%H", self.sha, "--", self.path, cwd=cwd).strip():
            self.problem = ("names land %s, which does not touch %s at all" % (self.short, self.path))
            return self
        self.added = added_lines(self.sha, self.path, cwd=cwd)
        return self

    def covers(self, line: str) -> bool:
        return not self.problem and line in self.added


def parse_tokens(messages: str) -> tuple[list[Token], list[str]]:
    """Structured tokens, plus any DELETES-LANDED occurrence that is NOT the structured form.

    A near-miss is not dropped silently: an author who wrote one believes it exempts something, so
    it is named back to them -- but only when the branch actually deletes something in that path,
    because commit messages also quote this grammar in PROSE (this repo's own bead descriptions do),
    and a guard that prosecuted prose would refuse its own history.
    """
    tokens, near_miss = [], []
    for raw in ANY_TOKEN_RE.findall(messages):
        m = TOKEN_RE.match(raw)
        if m is None:
            near_miss.append(raw)
            continue
        path, sha, reason = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        if path in ("*", ".") or not reason:
            near_miss.append(raw)
            continue
        tokens.append(Token(path, sha, reason, raw))
    return tokens, near_miss


def declared_generator_outputs(root: str | None = None) -> dict[str, tuple[str, list[str]]]:
    """{tree-relative path: (declaration path, declared outputs)} for GENERATOR-OWNED outputs.

    gpu-sim-yesa (PI ruling 2026-12-02): a record a generator rewrites is exempt from this guard, but
    only if the artifact DECLARES it -- `experiments/<id>/measure.json` with an `outputs` list (default
    ["metrics.json"]) of derived byte-compared files, or a `transcripts` list of produced bytes-free
    records (gpu-sim-nhsm).  Nothing is inferred from a filename, a suffix or a comment: an undeclared
    path keeps the token requirement, and a declaration that is false is caught by the staleness stage,
    which re-executes the declared command: every declared output must be recreated and byte-compared,
    and every declared transcript must exist, be tracked and survive the run (it need not be recreated).
    """
    base = Path(root or REPO) / "experiments"
    owned: dict[str, tuple[str, list[str]]] = {}
    if not base.is_dir():
        return owned
    for decl in sorted(base.glob("*/measure.json")):
        try:
            doc = json.loads(decl.read_text())
        except (ValueError, OSError):
            continue                       # an unreadable declaration exempts nothing
        outs = doc.get("outputs") or ["metrics.json"]
        trans = doc.get("transcripts") or []
        if (not isinstance(outs, list) or not all(isinstance(o, str) for o in outs)
                or not isinstance(trans, list) or not all(isinstance(t, str) for t in trans)):
            continue
        rel_decl = str(decl.relative_to(Path(root or REPO)))
        declared = list(outs) + [t for t in trans if t not in outs]
        for out in declared:
            if out.startswith("/") or ".." in Path(out).parts:
                continue                   # out-of-tree declarations are not a licence
            owned["%s/%s" % (decl.parent.relative_to(Path(root or REPO)), out)] = (rel_decl, declared)
    return owned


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
    base_commit = git("rev-parse", "--verify", base_ref + "^{commit}").strip()
    base = base_commit or base_ref
    branch = a.branch
    merge_base = git("merge-base", branch, base).strip()
    if not merge_base:
        # kv5r: a guard that cannot resolve what it is measuring must REFUSE, not
        # certify. Exit 2 is the "could not measure" contract, and the message names
        # both refs and the mode: an unresolvable --base takes this same door, because
        # the raw-ref fallback lands on the same empty merge-base answer.
        base_why = ("--base %r does not resolve to a commit (branch %r)"
                    % (base_ref, branch) if not base_commit else
                    "no merge-base between branch %r and base %r" % (branch, base_ref))
        print("REFUSED: cannot measure deletions: %s; a guard that cannot find the "
              "base has no basis for certifying a deletion" % base_why,
              file=sys.stderr)
        return 2  # kv5r: refuse to certify a tree it could not measure

    tokens, near_miss = parse_tokens(commit_messages(branch, base, merge_base))
    by_path: dict[str, list[Token]] = {}
    for t in tokens:
        by_path.setdefault(t.path, []).append(t)

    owned = declared_generator_outputs()
    deleted = branch_deleted_lines(branch, base, merge_base)
    violations: list[tuple[str, str, str, list[Token]]] = []
    verified: list[tuple[str, str, Token]] = []
    outside_window: list[tuple[str, str]] = []

    generator_owned: list[tuple[str, str, list[str]]] = []
    for path, lines in deleted.items():
        if path in owned:
            decl, outs = owned[path]
            generator_owned.append((path, decl, outs))
            continue
        cands = by_path.get(path, [])
        for line in lines:
            covered = None
            for t in cands:
                t.verify(branch)
                if t.covers(line):
                    covered = t
                    break
            if covered is not None:
                verified.append((path, line, covered))
                continue
            recent = recent_added_lines(path, base)
            land = recent.get(line, "")
            if not land:
                # THE WINDOW IS THE POINT (gpu-sim-hyhk): a line older than the last N lands touching
                # this path is not protected, and no token could cover it -- there is no land to name.
                # The first cut had this condition; the rework that made the exemption a verified
                # claim about a land dropped it, so every legitimate refactor of old code was refused.
                outside_window.append((path, line))
                continue
            violations.append((path, line, land, cands))

    for path, decl, outs in generator_owned:
        print("GENERATOR-OWNED %s: skipped -- declared by %s outputs=%s; the gate's staleness stage "
              "re-executes that command and refuses a hand-edited record, so a token here would be "
              "weaker than the check beside it (gpu-sim-yesa)" % (path, decl, outs))

    for path, line, t in verified:
        print("VERIFIED %s: %r is covered by land %s \"%s\" (this token names an ancestor of %s "
              "that added exactly this line)"
              % (path, line.strip()[:70], t.short, subject(t.sha)[:80], branch))

    for path, line in outside_window:
        print("NOT PROTECTED %s: %r was not added by any of the last %d lands touching this path, "
              "so deleting it needs no token" % (path, line.strip()[:70], N_COMMITS))

    if not violations:
        print(f"deletes-landed OK: no recently-added line is deleted by {branch} without a token "
              f"naming the land that added it")
        return 0

    if violations:
        print(f"DELETES-LANDED: {len(violations)} uncovered deletion(s) in {branch} "
              f"(base {base[:12]}, merge-base {merge_base[:12]})")
    for path, line, land, cands in violations:
        if land:
            print(f"  {path}: deleted line added by {land[:12]} \"{subject(land)[:100]}\": "
                  f"{line.strip()[:80]}")
        else:
            print(f"  {path}: deleted line not added within the last {N_COMMITS} lands: "
                  f"{line.strip()[:80]}")
        for raw in near_miss:
            head = raw.split(":")[1] if raw.count(":") >= 1 and len(raw.split(":")) > 1 else ""
            if head and (raw.startswith("DELETES-LANDED:%s:" % path) or head == path):
                print(f"      a DELETES-LANDED occurrence for this path is not the structured "
                      f"form (it exempts nothing): {raw[:100]}")
        for t in cands:
            if t.problem:
                print(f"      token DELETES-LANDED:{t.path}:{t.sha}:... {t.problem}")
            elif line not in t.added:
                print(f"      token DELETES-LANDED:{t.path}:{t.sha}:... names a land that touches "
                      f"{path} but did NOT add this line")
    print("\nTo delete a landed line, name the land: "
          "DELETES-LANDED:<path>:<land-sha>:<reason>")
    print("The guard checks that <land-sha> exists, is an ancestor of this branch, touches <path>,")
    print("and added that exact line -- a path alone, or a token whose land is not on this branch,")
    print("exempts nothing.  (An ASSERT-LOSS-OK paragraph is the pre-submit's own lint and is not")
    print("evidence about a land; it does not exempt anything here.)")
    return 1 if a.strict else 0


if __name__ == "__main__":
    sys.exit(main())
