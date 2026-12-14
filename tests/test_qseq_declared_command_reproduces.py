"""gpu-sim-nhsm / gpu-sim-qseq: the DECLARED command must reproduce the WHOLE declared set.

The gate does not run run.sh; it runs the command named in measure.json with cwd = the artifact directory.
metrics.json is a derived output (byte-compared); output.log is a transcript (produced, bytes free). Before
nhsm the staleness stage compared only metrics.json and restored every other touched path to HEAD bytes, so
generate -> staleness -> commit could re-install a stale output.log with the scan still clean. That happened:
output.log was the stdout of `--write` rather than of the declared `--record`, so it lacked the "wrote
metrics.json" line and the declared command did not reproduce the declared set.

This test runs the DECLARED command (never run.sh) in a COPY of the tree with a clean index -- `git archive`
of the artifact directory, so nothing pre-existing can mask a stale file -- using the artifact directory as
cwd, and asserts: every declared output is reproduced byte-for-byte, every one is TRACKED in this repo (git
status is blind to ignored paths), and the run left no file behind that the repo does not track.
"""
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = "experiments/gpu-sim-qseq"
ART = ROOT / REL


def _declared():
    d = json.loads((ART / "measure.json").read_text())
    return d["command"], list(d["outputs"]) + list(d.get("transcripts") or [])


def _clean_copy(td: Path) -> Path:
    """The tree exactly as a clone of HEAD has it: no run output present. The WHOLE tree, not only the
    artifact directory, because the declared command reads the checker source from the repo root -- a copy
    that omitted it would fail for a reason that has nothing to do with reproducibility."""
    tar = subprocess.run(["git", "-C", str(ROOT), "archive", "HEAD"],
                         capture_output=True, check=True).stdout
    p = td / "tree.tar"
    p.write_bytes(tar)
    with tarfile.open(p) as tf:
        tf.extractall(td / "tree", filter="fully_trusted")  # our own repo: absolute symlinks are fine
    return td / "tree" / REL


OLD_PIN_REL = REL + "/fixtures/check_gate_citations_old.py"


def _tempdir_outside_every_repository():
    """A scratch base that is not inside ANY repository.

    narz, measured: this shell's TMPDIR is the harness's .lab/tmp (inside pi-research-lab),
    so the ambient tempfile base is INSIDE a repository -- and plants.py rightly refuses
    QSEQ_OUT there, because its fixture builds a git repo and moves branches in it and a
    directory inside a repository does not scope that (gpu-sim-qnz9). The same candidates
    the plant uses, in the same order.
    """
    cands = [Path(tempfile.gettempdir()), Path(tempfile.gettempdir()).parent,
             Path.home() / ".cache"]
    for cand in cands:
        if not cand.is_dir():
            continue
        # strip GIT_CEILING_DIRECTORIES: a worker shell sets it to the lab's .lab/tmp,
        # which HIDES the enclosing harness repository from git's search and would make
        # this probe call the ambient TMPDIR "outside" (plants.enclosing_repo strips it
        # for the same reason).
        env = {k: v for k, v in os.environ.items() if k != "GIT_CEILING_DIRECTORIES"}
        r = subprocess.run(["git", "-C", str(cand), "rev-parse", "--show-toplevel"],
                           capture_output=True, env=env)
        if r.returncode != 0:          # not a work tree: safe as a fixture base
            return tempfile.TemporaryDirectory(dir=str(cand))
    raise AssertionError("no scratch base outside every repository (tried %r)" % (cands,))


def _run(copy: Path):
    cmd, outs = _declared()
    # narz: the OLD checker is the PINNED FIXTURE inside the copy, not a byte string read
    # from the live main ref. The old version of this helper did `git show main:...`, which
    # is the same defect as the plant's: after the fix lands, main IS the fixed checker, so
    # the "old" side became the new one and the declared command could no longer reproduce
    # (measured on a clean clone of c652f08d: 4 failed, 1 passed). Nothing is injected here
    # any more: the declared command reads its own tree's fixture, as a clone would.
    pinned = ROOT / OLD_PIN_REL
    assert pinned.is_file(), "the OLD checker's pinned fixture is missing: %s" % pinned
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/local/bin:/usr/bin:/bin",
           "QSEQ_OUT": str(copy.parent / "qseq-plant")}
    r = subprocess.run(cmd, cwd=str(copy), env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, "declared command failed: %s\n%s" % (cmd, r.stderr[-1000:])
    return {name: (copy / name).read_bytes() for name in outs}


def _differing(produced: dict) -> list:
    return sorted(n for n, b in produced.items()
                  if not (ART / n).exists() or (ART / n).read_bytes() != b)


def _tracked(rel: str) -> bool:
    return subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", rel],
                          capture_output=True).returncode == 0


def test_the_declared_command_reproduces_the_whole_declared_set():
    _, outs = _declared()
    with _tempdir_outside_every_repository() as td:
        copy = _clean_copy(Path(td))
        before = sorted(str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file())
        produced = _run(copy)
        assert set(produced) == set(outs), (
            "the declared command produced %r but the record declares %r" % (sorted(produced), sorted(outs)))
        differing = _differing(produced)
        assert not differing, (
            "the declared command does not reproduce: %r -- a clone would get different bytes than this tree"
            % differing)
        for name in outs:
            assert _tracked(REL + "/" + name), (
                "%s is produced but NOT TRACKED; a clone cannot check it" % name)
            assert (ART / name).exists(), name
        # nothing left behind that this repo does not track (git status is blind to ignored paths)
        after = sorted(str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file())
        assert after == before, (
            "the run changed the set of files in the artifact directory: added %r, removed %r"
            % (sorted(set(after) - set(before)), sorted(set(before) - set(after))))


def test_an_artifact_that_differs_from_the_declared_command_fails_the_check():
    """NEGATIVE CONTROL: a check that can only ever pass is indistinguishable from one that never runs."""
    with _tempdir_outside_every_repository() as td:
        copy = _clean_copy(Path(td))
        produced = _run(copy)
        stale = dict(produced)
        stale["output.log"] = b"a captured run that the declared command would not produce\n"
        assert _differing(stale) == ["output.log"], (
            "a differing artifact must be reported; nothing else should change")


def test_the_measurement_never_repairs_the_tree_it_inspects():
    """c55k: the declared command runs in the COPY -- this worktree's bytes are untouched."""
    before = {n: (ART / n).read_bytes() for n in _declared()[1] if (ART / n).exists()}
    with _tempdir_outside_every_repository() as td:
        _run(_clean_copy(Path(td)))
    after = {n: (ART / n).read_bytes() for n in before}
    assert before == after, "the check modified the tree it inspects"


# ---------------------------------------------------------------------------------------------------
# gpu-sim-qnz9: THE FIXTURE MUST PROVE IT IS IN ITS OWN REPOSITORY, and the proof is checked against
# the REAL repo -- because that is the repository a leak would move (the P0: plants.py's fixture
# force-moved refs/heads/main and switched the main worktree to lab/plant on 2026-12-07).
#
#   (a) POSITIVE: a full run leaves the real repo's refs/heads/main and its ref COUNT identical;
#   (b) NEGATIVE CONTROL: with `git init` forced to fail, the command REFUSES, names the toplevel
#       mismatch, and the real refs are STILL identical -- the guard, not luck, is what stopped it.
# ---------------------------------------------------------------------------------------------------

def _real_refs():
    """(refs/heads/main sha, number of refs) of the REAL repository, read once per call."""
    main = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "refs/heads/main"],
                          capture_output=True, text=True)
    refs = subprocess.run(["git", "-C", str(ROOT), "for-each-ref", "--format=%(refname) %(objectname)"],
                          capture_output=True, text=True)
    lines = [l for l in refs.stdout.splitlines() if l.strip()]
    return main.stdout.strip(), len(lines)


def test_a_full_run_leaves_the_real_repository_s_refs_untouched():
    """(a) The property is asserted against the REAL repo, not against the fixture's own report."""
    before = _real_refs()
    with _tempdir_outside_every_repository() as td:
        _run(_clean_copy(Path(td)))
    after = _real_refs()
    assert before[0] and before[0] == after[0], (
        "refs/heads/main moved during a fixture run: %s -> %s" % (before[0], after[0]))
    assert before[1] == after[1], (
        "the ref COUNT changed during a fixture run (%d -> %d): a ref was created or deleted"
        % (before[1], after[1]))


def test_with_git_init_failing_the_command_refuses_and_the_real_refs_are_unchanged():
    """(b) NEGATIVE CONTROL: the guard fires when the fixture is not its own repository.

    A PATH stub makes `git init` exit 1. Everything else is the real declared command, run in the
    same kind of clean copy. The expected outcome is a REFUSAL that names the toplevel mismatch --
    and, because the refusal comes BEFORE any ref operation, the real refs must be identical.
    """
    before = _real_refs()
    with _tempdir_outside_every_repository() as td:
        copy = _clean_copy(Path(td))
        stub = Path(td) / "bin"
        stub.mkdir()
        real_git = shutil.which("git")
        assert real_git, "no git on PATH"
        fake = stub / "git"
        fake.write_text("#!/bin/sh\n"
                        "for a in \"$@\"; do [ \"$a\" = init ] && { echo 'stub: init fails' >&2; exit 1; }; done\n"
                        "exec %s \"$@\"\n" % real_git)
        fake.chmod(0o755)
        env = {"CUDA_VISIBLE_DEVICES": "", "PATH": str(stub) + ":/usr/local/bin:/usr/bin:/bin",
               "QSEQ_OUT": str(Path(td) / "qseq-plant")}
        cmd, _outs = _declared()
        r = subprocess.run(cmd, cwd=str(copy), env=env, capture_output=True, text=True, timeout=600)
        both = r.stdout + r.stderr
        assert r.returncode != 0, (
            "the declared command SUCCEEDED with `git init` failing: the fixture cannot be its own "
            "repository and something still ran ref operations -- output: %s" % both[-1500:])
        assert "REFUSED" in both, "the refusal must be named as such: %s" % both[-1500:]
        assert "repository" in both and "not" in both, both[-1500:]
    after = _real_refs()
    assert before == after, ("the real repository's refs changed during the refusal path: %r -> %r"
                             % (before, after))

def test_the_old_checker_is_pinned_and_not_read_from_live_main():
    """gpu-sim-narz: the OLD side must come from the committed fixture, NOT from main.

    The record now names the sha256 of the bytes the declared command read. This arm ties
    that digest to the COMMITTED FIXTURE, so a plant that re-points the OLD side at main
    (the defect verbatim) makes it fail: main carries the FIXED checker, whose digest is
    not the fixture's."""
    import hashlib
    pin = ART / "fixtures" / "check_gate_citations_old.py"
    assert pin.is_file(), "the pinned OLD checker is missing: %s" % pin
    assert _tracked(OLD_PIN_REL), OLD_PIN_REL
    with _tempdir_outside_every_repository() as td:
        copy = _clean_copy(Path(td))
        assert (copy / "fixtures" / "check_gate_citations_old.py").read_bytes() == pin.read_bytes(), (
            "the copy's fixture differs from the committed one")
        _run(copy)                       # the declared command, run in the copy
        produced = (copy / "plants.json").read_bytes()
        rec = json.loads(produced)["old_checker"]
    assert rec["source"].endswith("check_gate_citations_old.py"), rec
    assert rec["sha256"] == hashlib.sha256(pin.read_bytes()).hexdigest(), (
        "the measured OLD checker is not the committed fixture: %r" % rec)
    live = subprocess.run(["git", "-C", str(ROOT), "show", "main:scripts/check_gate_citations.py"],
                          capture_output=True).stdout
    assert live, "cannot read main's checker"
    assert live != pin.read_bytes(), (
        "the pinned OLD checker is byte-identical to main's checker: the fixture was "
        "re-pointed at the live trunk, which is exactly the gpu-sim-narz defect -- old and "
        "new would be the same checker and the plant would demonstrate nothing")

def test_old_checker_source_ignores_the_live_trunk_in_a_real_checkout():
    """The arm that bites the mutant the repo-less copy cannot see.

    Re-pointing old_checker_source() at `git show <base>:...` passes in a `git archive`
    copy (there is no object store, git fails, the code falls back to the fixture) and
    only bites in a REAL checkout -- which is exactly where the P0 was measured. So this
    arm calls the function in THIS checkout, where main HAS the fix.
    """
    import sys as _sys
    _sys.path.insert(0, str(ART))
    import plants as plants_mod
    pin = (ART / "fixtures" / "check_gate_citations_old.py").read_bytes()
    got = plants_mod.old_checker_source("main").encode()
    assert got == pin, (
        "old_checker_source() did not return the committed fixture's bytes in a real "
        "checkout: it read %d bytes from somewhere else" % len(got))
    live = subprocess.run(["git", "-C", str(ROOT), "show", "main:scripts/check_gate_citations.py"],
                          capture_output=True).stdout
    assert live and got != live, (
        "the OLD side came back byte-identical to main's checker: the baseline is the "
        "trunk this branch lands into, which is the gpu-sim-narz defect")

def _tracked_dirt():
    """The set of tracked paths this checkout reports as modified, or None outside one.

    gpu-sim-zsd3's guard is right and stays: a test that leaves tracked files modified
    poisons every measurement after it. This file's arms run the declared command in a
    COPY, so nothing here should write into the real tree -- but "should" is what the
    guard exists to check, so the arms assert it themselves: snapshot before, compare
    after, and a GROWN set fails naming the added paths. A pre-existing dirty file is
    tolerated (this lab almost never has a clean tree); the arm is about what the TEST
    added.
    """
    top = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode != 0:
        return None          # a gate copy has no repository: nothing to assert there
    out = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                         capture_output=True, text=True).stdout
    return {ln[3:].strip() for ln in out.splitlines() if ln.strip()}


# The two arms below can only judge a tree that IS a git checkout (`_tracked_dirt`
# returns None outside one, and "nothing was modified" is unfalsifiable there). The
# condition is decided ONCE, at import, through the sanctioned decorator: an in-test
# `self.skipTest` is a skip SITE that tests/skip_allowlist.json must register, and a
# registration for a condition this generic would be a licence, not a derivation.
_IN_GIT_CHECKOUT = _tracked_dirt() is not None


@unittest.skipUnless(_IN_GIT_CHECKOUT, "not a git checkout: nothing to assert")
class TreeCleanlinessTest(unittest.TestCase):
    """The declared-command arms may not write into the tree under test."""

    def test_the_declared_command_arms_leave_the_real_tree_clean(self):
        before = _tracked_dirt()
        with _tempdir_outside_every_repository() as td:
            copy = _clean_copy(Path(td))
            _run(copy)
            after_same_copy = _tracked_dirt()
        self.assertEqual(before, after_same_copy,
                         "tracked file(s) became modified during the arm: %r"
                         % sorted(after_same_copy - before))

    def test_the_pinned_checker_arm_does_not_write_into_the_tree(self):
        before = _tracked_dirt()
        test_old_checker_source_ignores_the_live_trunk_in_a_real_checkout()
        after = _tracked_dirt()
        self.assertEqual(before, after,
                         "tracked file(s) became modified during the pinned-checker arm: %r"
                         % sorted(after - before))
