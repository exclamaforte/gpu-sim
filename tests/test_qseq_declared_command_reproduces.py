"""gpu-sim-nhsm / gpu-sim-qseq: the DECLARED command must reproduce the WHOLE declared set.

The gate does not run run.sh; it runs the command named in measure.json with cwd = the artifact directory,
and check_metrics_staleness compares only metrics.json while restoring every other touched path to its HEAD
bytes -- so generate -> staleness -> commit can re-install a stale output.log with the scan still clean. That
happened: output.log was the stdout of `--write` rather than of the declared `--record`, so it lacked the
"wrote metrics.json" line and the declared command did not reproduce the declared set.

This test runs the DECLARED command (never run.sh) in a COPY of the tree with a clean index -- `git archive`
of the artifact directory, so nothing pre-existing can mask a stale file -- using the artifact directory as
cwd, and asserts: every declared output is reproduced byte-for-byte, every one is TRACKED in this repo (git
status is blind to ignored paths), and the run left no file behind that the repo does not track.
"""
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = "experiments/gpu-sim-qseq"
ART = ROOT / REL


def _declared():
    d = json.loads((ART / "measure.json").read_text())
    return d["command"], list(d["outputs"])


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


def _run(copy: Path):
    cmd, outs = _declared()
    # The declared command reads the BASE ref's checker. A `git archive` copy has no
    # object store, so the bytes TRAVEL WITH the copy instead of being re-fetched
    # inside it (reviewer fix direction at 4502404a: fetching was the bug, not the
    # premise). Same bytes, same base name in the record -- only the checker differs.
    base = "main"  # plants.py's default base; the declared command declares no --base
    old = subprocess.run(["git", "-C", str(ROOT), "show", base + ":scripts/check_gate_citations.py"],
                         capture_output=True, check=True).stdout
    old_path = copy.parent / "old_checker_from_base.py"
    old_path.write_bytes(old)
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/local/bin:/usr/bin:/bin",
           "QSEQ_OUT": str(copy.parent / "qseq-plant"),
           "QSEQ_OLD_CHECKER": str(old_path)}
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
    with tempfile.TemporaryDirectory() as td:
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
    with tempfile.TemporaryDirectory() as td:
        copy = _clean_copy(Path(td))
        produced = _run(copy)
        stale = dict(produced)
        stale["output.log"] = b"a captured run that the declared command would not produce\n"
        assert _differing(stale) == ["output.log"], (
            "a differing artifact must be reported; nothing else should change")


def test_the_measurement_never_repairs_the_tree_it_inspects():
    """c55k: the declared command runs in the COPY -- this worktree's bytes are untouched."""
    before = {n: (ART / n).read_bytes() for n in _declared()[1] if (ART / n).exists()}
    with tempfile.TemporaryDirectory() as td:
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
    with tempfile.TemporaryDirectory() as td:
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
    with tempfile.TemporaryDirectory() as td:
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
