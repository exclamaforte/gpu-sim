"""gpu-sim-nhsm: the staleness stage checks the WHOLE declared set, not just metrics.json.

Before nhsm, check_metrics_staleness.py compared only metrics.json and `_restore_touched` restored every
other rewritten path -- including output.log, job.json, plants.json, case_c_evidence.txt -- to its HEAD
bytes.  A branch could regenerate -> run the staleness check -> commit, and the stage would re-install a
stale artifact and print OK (measured on gpu-sim-qseq: measure.json declared output.log, but the committed
output.log was the stdout of `--write`, not of the declared `--record`).

The declaration now has two lists:
  * outputs      -- derived, byte-compared against the committed bytes ("metrics.json" required);
  * transcripts  -- records whose bytes are free (they name the run): they must exist, be tracked in git,
                    and survive the run in the artifact-directory file set, but the declared command need
                    not rewrite them (many commands read the committed transcript to re-derive metrics).
Every declared OUTPUT is moved aside before the command runs; a command writing an extra or ignored path
fails; and the artifact directory is restored byte-for-byte whether the check passes or fails.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_metrics_staleness.py"

RECORD = '{\n  "rows": 3\n}\n'
GEN_METRICS = (
    'import pathlib\n'
    'pathlib.Path("metrics.json").write_text(\'{\\n  "rows": 3\\n}\\n\')\n'
)
GEN_AND_TRANSCRIPT = (
    GEN_METRICS
    + 'pathlib.Path("output.log").write_text("fresh run transcript\\n")\n'
)
GEN_AND_IGNORED = (
    GEN_METRICS
    + 'pathlib.Path("scratch.tmp").write_text("ignored side effect\\n")\n'
)


def _git(root, *args):
    out = subprocess.run(["git"] + list(args), cwd=str(root), capture_output=True, text=True)
    assert out.returncode == 0, (args, out.stdout, out.stderr)
    return out.stdout.strip()


def _artifact_repo(td, *, gen=GEN_METRICS, outputs=("metrics.json",), transcripts=(),
                   write_transcripts=True, committed_extra=None, gitignore=None):
    root = Path(td) / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@e.com")
    _git(root, "config", "user.name", "t")
    art = root / "experiments" / "gpu-sim-x"
    art.mkdir(parents=True)
    (art / "gen.py").write_text(gen)
    (art / "metrics.json").write_text(RECORD)
    if write_transcripts:
        for name in transcripts:
            path = art / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("committed transcript bytes\n")
    for name, text in (committed_extra or {}).items():
        path = art / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    if gitignore is not None:
        (root / ".gitignore").write_text(gitignore)
    decl = {
        "command": ["python3", "gen.py"],
        "gpu": False,
        "wall_bound_s": 60,
        "outputs": list(outputs),
    }
    if transcripts:
        decl["transcripts"] = list(transcripts)
    (art / "measure.json").write_text(json.dumps(decl) + "\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "artifact")
    return root, art


def _check(root, art):
    # The gate suite inherits PYTHONPYCACHEPREFIX=.lab/tmp/pycache (relative); inside a
    # fixture repo that writes byte-code into the graded tree and turns the whole-root
    # restore check red.  Isolate interpreter byte-code caching for the checker's child.
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPYCACHEPREFIX", "PYTHONDONTWRITEBYTECODE")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, str(CHECKER), "--root", str(root), str(art)],
                          cwd=str(root), capture_output=True, text=True, env=env)


def _snapshot(directory):
    """Every file under the fixture root except git metadata (the graded tree's bytes)."""
    return {p.relative_to(directory).as_posix(): p.read_bytes()
            for p in directory.rglob("*")
            if p.is_file() and ".git" not in p.relative_to(directory).parts}


def test_declared_transcript_is_reproduced_and_its_bytes_are_free():
    """A transcript's bytes are free: fresh bytes from the command pass, and the whole fixture
    tree (not just the artifact directory) is restored to its pre-check bytes."""
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(td, gen=GEN_AND_TRANSCRIPT, transcripts=("output.log",))
        before = _snapshot(root)
        r = _check(root, art)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "PASS: gpu-sim-x" in r.stdout, r.stdout
        assert _snapshot(root) == before, "the check did not restore the artifact directory"


def test_a_missing_declared_transcript_fails_naming_it():
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(td, transcripts=("output.log",), write_transcripts=False)
        before = _snapshot(root)
        r = _check(root, art)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "transcript output.log" in r.stdout and "missing" in r.stdout, r.stdout
        assert _snapshot(root) == before


def test_a_declared_transcript_need_not_be_reproduced_by_the_command():
    """Transcripts are records the command may READ (7q3w.4, narz): the command is not
    required to rewrite one, and leaving it untouched passes."""
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(td, gen=GEN_METRICS, transcripts=("output.log",))
        before = _snapshot(root)
        r = _check(root, art)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "PASS: gpu-sim-x" in r.stdout, r.stdout
        assert _snapshot(root) == before, "the check modified the artifact directory"


def test_a_declared_extra_output_is_byte_compared_not_just_required():
    with tempfile.TemporaryDirectory() as td:
        gen = GEN_METRICS + 'pathlib.Path("notes.md").write_text("fresh notes written by gen\\n")\n'
        root, art = _artifact_repo(
            td, gen=gen, outputs=("metrics.json", "notes.md"),
            committed_extra={"notes.md": "STALE committed notes\n"},
        )
        before = _snapshot(root)
        r = _check(root, art)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "COMMITTED output notes.md is not what this tree measures" in r.stdout, r.stdout
        assert _snapshot(root) == before


def test_an_untracked_or_ignored_path_written_by_the_command_fails():
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(
            td, gen=GEN_AND_IGNORED, gitignore="experiments/gpu-sim-x/scratch.tmp\n")
        before = _snapshot(root)
        r = _check(root, art)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "changed the artifact directory's file set" in r.stdout, r.stdout
        assert "scratch.tmp" in r.stdout and "ignored" in r.stdout, r.stdout
        assert _snapshot(root) == before, "an ignored side-effect file was left behind"
        assert not (art / "scratch.tmp").exists()


def test_editing_a_transcript_puts_the_artifact_in_the_staleness_scope():
    """A declared transcript is a record: a branch touching only it must be checked, not skipped."""
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(td, gen=GEN_AND_TRANSCRIPT, transcripts=("output.log",))
        _git(root, "checkout", "-q", "-b", "lab/edit-transcript")
        (art / "output.log").write_text("edited by hand\n")
        _git(root, "add", "experiments/gpu-sim-x/output.log")
        _git(root, "commit", "-qm", "edit transcript")
        r = subprocess.run([sys.executable, str(CHECKER), "--root", str(root), "--base", "main"],
                           cwd=str(root), capture_output=True, text=True)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "no artifact is changed by this branch" not in r.stdout, r.stdout
        assert "PASS: gpu-sim-x" in r.stdout, r.stdout


def test_deletes_landed_guard_honors_a_declared_transcript():
    """The guard skips a declared transcript too -- the staleness stage is what re-derives it."""
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(td, gen=GEN_AND_TRANSCRIPT, transcripts=("output.log",))
        (art / "output.log").write_text("line one\nline two\n")
        _git(root, "add", "experiments/gpu-sim-x/output.log")
        _git(root, "commit", "-qm", "record a transcript line")
        _git(root, "checkout", "-q", "-b", "lab/regen")
        (art / "output.log").write_text("line one\n")
        _git(root, "add", "experiments/gpu-sim-x/output.log")
        _git(root, "commit", "-qm", "regenerate transcript")
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_deletes_landed.py"),
                            "--strict", "--base", "main", "--branch", "lab/regen"],
                           cwd=str(root), capture_output=True, text=True)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "GENERATOR-OWNED experiments/gpu-sim-x/output.log" in r.stdout, r.stdout


def test_a_side_effect_outside_the_artifact_is_restored_and_named():
    """A command writing a tracked file outside the artifact dir is reverted, named, and the
    whole fixture root matches its pre-check bytes (gpu-sim-nhsm rework 3)."""
    with tempfile.TemporaryDirectory() as td:
        gen = GEN_METRICS + 'pathlib.Path("../../outside.txt").write_text("tampered\\n")\n'
        root, art = _artifact_repo(td, gen=gen)
        (root / "outside.txt").write_text("original\n")
        _git(root, "add", "outside.txt")
        _git(root, "commit", "-qm", "tracked file outside the artifact")
        before = _snapshot(root)
        r = _check(root, art)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "outside.txt" in r.stdout and "restored from HEAD" in r.stdout, r.stdout
        assert _snapshot(root) == before, "a side effect outside the artifact was left behind"


def test_an_unreadable_artifact_file_fails_loudly_before_running():
    """A snapshot that cannot be built refuses to run the measuring mode instead of silently
    checking with a partial snapshot (gpu-sim-nhsm rework 3)."""
    with tempfile.TemporaryDirectory() as td:
        gen = GEN_METRICS + 'pathlib.Path("ran.txt").write_text("x")\n'
        root, art = _artifact_repo(td, gen=gen)
        victim = art / "gen.py"
        victim.chmod(0)
        try:
            r = _check(root, art)
        finally:
            victim.chmod(0o644)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "cannot snapshot gen.py" in r.stdout, r.stdout
        assert "PASS: gpu-sim-x" not in r.stdout, r.stdout
        assert not (art / "ran.txt").exists(), "the command ran despite an unreadable snapshot"


def test_a_failed_restore_fails_loudly_instead_of_reporting_a_verdict():
    """If the restore cannot finish (here: the command made its own script read-only), the check
    returns RESTORE FAILED -- never PASS or an ordinary FAIL (gpu-sim-nhsm rework 3)."""
    with tempfile.TemporaryDirectory() as td:
        gen = (GEN_METRICS
               + 'p = pathlib.Path(__file__)\n'
               + 'p.write_text(p.read_text() + "# mutated\\n")\n'
               + 'p.chmod(0o444)\n')
        root, art = _artifact_repo(td, gen=gen)
        r = _check(root, art)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "RESTORE FAILED" in r.stdout, r.stdout
        assert "PASS: gpu-sim-x" not in r.stdout, r.stdout
        assert "FAIL: gpu-sim-x: metrics.json" not in r.stdout, r.stdout
