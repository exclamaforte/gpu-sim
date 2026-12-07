#!/usr/bin/env python3
"""gpu-sim-hkro: the dirty-at-start classifier has THREE answers, not two.

The defect is the 12:26:20Z abort of 2026-12-07, which named ONE path:
``.agents/skills/beads/SKILL.md`` -- tracked, mtime 12:08:37Z (before the abort), bytes
HEAD's then and now.  A tracked file whose bytes never changed cannot make ``git diff
--quiet HEAD`` answer rc=1, so the old guard's ``!`` folded the only remaining answer
(rc>=2: git could not answer) into "the bytes differ" -- a refusal naming a reason that
was not the reason.

The 12:34Z/12:40Z aborts in the same window are NOT this defect: they ran during the
artifact regeneration, when the content genuinely differed.  Those are rc=1, TRUE dirt,
and the classifier still refuses them -- the guard keeps four answers rather than
dropping the check.

These arms are the classifier's, not the gate's: they are cheap, deterministic and they
pin the two answers apart.  The gate arms in tests/test_hkro_gate_scope.py still drive
the production gate end to end for both polarities (dirty refuses, clean proceeds).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = ROOT / "scripts" / "gate_dirty.py"
REAL_GIT = subprocess.run(["bash", "-lc", "command -v git"], capture_output=True, text=True).stdout.strip()


def _git(d, *args):
    r = subprocess.run(["git", "-C", str(d), *args], capture_output=True, text=True)
    assert r.returncode == 0, f"git {args} failed: {r.stderr}"
    return r.stdout


def _fixture(tmp_path):
    """A repository of its own, outside every other repository (gpu-sim-89mu).

    A directory inside a work tree is NOT an independent repository: `git -C` walks up
    to the containing one, and a ref operation in the fixture would then move the LAB's
    refs (that is gpu-sim-qnz9).  So the fixture asserts its own toplevel before it runs
    any git command.
    """
    d = tmp_path / "repo"
    d.mkdir()
    _git(d, "init", "-q")
    top = _git(d, "rev-parse", "--show-toplevel").strip()
    assert os.path.realpath(top) == os.path.realpath(str(d)), (top, d)
    _git(d, "config", "user.email", "fixture@lab")
    _git(d, "config", "user.name", "fixture")
    (d / "tracked.txt").write_text("one\n")
    _git(d, "add", "-A")
    _git(d, "commit", "-qm", "fixture")
    return d


def _classify(d, env=None, argv=None):
    r = subprocess.run(
        [sys.executable, str(CLASSIFIER), "--root", str(d), "--json"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    payload = json.loads(r.stdout) if r.stdout.strip() else None
    return r.returncode, payload, r.stderr


def _git_shim(tmp_path, fail_diff=False, log=None):
    """A `git` that forwards everything, optionally failing `diff` and logging argv."""
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir(exist_ok=True)
    lines = ["#!/usr/bin/env bash"]
    if log is not None:
        lines.append(f'printf "%s\\n" "$*" >> {str(log)!r}')
    if fail_diff:
        lines.append('case " $* " in *" diff "*) echo "fatal: index file corrupt" >&2; exit 128;; esac')
    lines.append(f'exec {REAL_GIT} "$@"')
    shim = shim_dir / "git"
    shim.write_text("\n".join(lines) + "\n")
    shim.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{shim_dir}:{env.get('PATH', '')}"
    return env


def test_a_clean_tree_is_clean(tmp_path):
    d = _fixture(tmp_path)
    rc, payload, err = _classify(d)
    assert rc == 0, (rc, payload, err)
    assert payload == {"dirty": [], "unknown": [], "stale": []}, payload


def test_changed_bytes_are_dirty_and_named(tmp_path):
    d = _fixture(tmp_path)
    (d / "tracked.txt").write_text("two\n")
    rc, payload, err = _classify(d)
    assert rc == 1, (rc, payload, err)
    assert payload["dirty"] == ["tracked.txt"], payload
    assert payload["unknown"] == [], payload


def test_untracked_outside_lab_is_dirty(tmp_path):
    d = _fixture(tmp_path)
    (d / "stray.txt").write_text("x\n")
    rc, payload, _ = _classify(d)
    # Split on purpose: the vacuity lint reads a BoolOp as NO assertion (each conjunct is
    # strong, the `and` is not something it can rate), and a failing half should name itself.
    assert rc == 1, (rc, payload)
    assert payload["dirty"] == ["stray.txt"], payload


def test_lab_state_is_not_what_a_gate_grades(tmp_path):
    d = _fixture(tmp_path)
    (d / ".lab" / "tmp").mkdir(parents=True)
    (d / ".lab" / "tmp" / "noise").write_text("x\n")
    rc, payload, err = _classify(d)
    assert rc == 0, (rc, payload, err)
    assert payload["dirty"] == [], payload


def _load_classifier():
    import importlib.util

    spec = importlib.util.spec_from_file_location("gate_dirty", CLASSIFIER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Run:
    def __init__(self, rc, out="", err=""):
        self.returncode, self.stdout, self.stderr = rc, out, err


def _fake_git(status_line, diff_rc, diff_err=""):
    """Answer like the git that produced the measured false positive.

    The RACE itself is not reproducible on demand (the 12:26:20Z abort is the case that
    shows it): a status that names a path whose bytes match HEAD, and a `diff` that cannot
    answer.  What we own is the DECISION made from those two answers, so the arm pins the
    decision and the gate arms in test_hkro_gate_scope.py still drive production.
    """

    def git(root, *args):
        if args[:2] == ("update-index", "--refresh"):
            return _Run(0)
        if args and args[0] == "status":
            return _Run(0, status_line + "\n" if status_line else "")
        if args and args[0] == "diff":
            return _Run(diff_rc, "", diff_err)
        raise AssertionError(f"unexpected git call: {args}")

    return git


def test_a_stale_stat_is_not_dirt(monkeypatch):
    """The measured false positive: status names the file, the BYTES match HEAD."""
    mod = _load_classifier()
    monkeypatch.setattr(mod, "git", _fake_git(" M tracked.txt", diff_rc=0))
    dirty, unknown, stale = mod.classify("/nonexistent-is-fine-here")
    assert dirty == [], dirty
    assert unknown == [], unknown
    assert stale == ["tracked.txt"], stale


def test_a_git_that_cannot_answer_is_unknown_not_dirty(monkeypatch):
    """rc>=2 is "git could not answer", which is NOT evidence that the tree changed.

    This is the arm the old one-liner could not have: `! git diff --quiet` turned a
    git failure into "dirty", which is what the 12:26:20Z abort did to a tracked file
    whose bytes were HEAD's.  (The 12:34/12:40 aborts were real dirt and still refuse.)
    """
    mod = _load_classifier()
    monkeypatch.setattr(
        mod, "git", _fake_git(" M tracked.txt", diff_rc=128, diff_err="fatal: index file corrupt")
    )
    dirty, unknown, stale = mod.classify("/nonexistent-is-fine-here")
    assert dirty == [], dirty
    assert stale == [], stale
    assert len(unknown) == 1, unknown
    assert unknown[0]["path"] == "tracked.txt", unknown
    assert unknown[0]["rc"] == 128, unknown
    assert "index file corrupt" in unknown[0]["error"], unknown


def test_dirty_and_unknown_together_are_both_named(monkeypatch, capsys):
    """Reviewer item: rc=2 can coexist with REAL dirt, and the record must say so.

    A run where one path genuinely differs (rc=1) and another cannot be answered
    (rc>=2) used to print the dirty path on stdout, the unknown on stderr, and exit 2;
    a caller that only read its UNKNOWN message lost the dirty half.
    """
    mod = _load_classifier()
    monkeypatch.setattr(
        mod, "classify",
        lambda root: (["a.py"], [{"path": "b.py", "rc": 128, "error": "fatal: index"}], []),
    )
    monkeypatch.setattr(sys, "argv", ["gate_dirty.py", "--root", "/nowhere"])
    rc = mod.main()
    out = capsys.readouterr()
    assert rc == 2, rc
    assert "a.py" in out.out, out          # the caller's stdout still carries the paths
    assert "dirty: a.py" in out.err, out   # ... and the run says WHICH half is dirt
    assert "b.py" in out.err, out          # ... next to the unanswerable one


def test_the_stat_cache_is_refreshed_before_status_is_believed(tmp_path):
    """PI 2026-12-07: refresh the index FIRST, then re-read status.

    Proven by ordering, not by reading the source: a shim logs every git invocation.
    """
    d = _fixture(tmp_path)
    log = tmp_path / "git-calls.log"
    env = _git_shim(tmp_path, log=log)
    rc, payload, err = _classify(d, env=env)
    assert rc == 0, (rc, payload, err)
    calls = [ln.strip() for ln in log.read_text().splitlines() if ln.strip()]
    refresh = [i for i, c in enumerate(calls) if c.startswith("-C ") and "update-index --refresh" in c]
    status = [i for i, c in enumerate(calls) if c.startswith("-C ") and " status " in f" {c} "]
    assert refresh, calls
    assert status, calls
    assert refresh[0] < status[0], calls


def test_the_module_is_wired_into_the_gate(tmp_path):
    """The classifier is not a library nobody calls: gate.sh must run it.

    Cheap source-shape assertion, deliberately narrow: the gate arms in
    tests/test_hkro_gate_scope.py prove the BEHAVIOUR end to end.
    """
    gate = (ROOT / "scripts" / "gate.sh").read_text()
    assert "scripts/gate_dirty.py" in gate, "gate.sh no longer calls the classifier"
    assert "cannot tell whether the worktree is dirty" in gate, gate[:200]
    assert "$(confirmed_dirty_paths)" in gate, gate[:200]
