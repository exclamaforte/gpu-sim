"""gpu_run.sh's /dev/shm preflight must be resolved from the SCRIPT's directory (gpu-sim-o4ke).

Measured 2026-12-11 (gpu-sim-ntf6): the declared measuring mode runs
`bash ../../scripts/gpu_run.sh ...` from the bead's artifact directory.  The old
preflight ran `python3 scripts/shm_preflight.py` relative to the CALLER's cwd, so
on a tmpfs at 0% (656K/15G) python exited 2 for a missing file, the single
`rc != 0` branch fired, and the wrapper said "/dev/shm exhausted" -- a refusal
that named the wrong case, twice, before the real cause was visible.

These arms are behavioural and hermetic: the wrapper is safe to run with no `--`
command (both preflights run, then `usage` exits 2), so no job is ever submitted.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "gpu_run.sh"


def _run(cwd, script, *args):
    return subprocess.run(
        ["bash", str(script), *args],
        cwd=str(cwd), capture_output=True, text=True, timeout=120,
        env={k: v for k, v in os.environ.items() if k != "SHM_THRESHOLD_PCT"})


def test_a_present_preflight_is_found_from_an_experiment_directory():
    """The registered failure: an experiment-dir caller must not be refused."""
    exp = REPO / "experiments"
    assert exp.is_dir(), "fixture: the repo has an experiments/ directory"
    r = _run(exp, SCRIPT, "1m")
    combined = r.stdout + r.stderr
    assert "refusing to start" not in combined, (
        "a healthy /dev/shm must not refuse the run from an experiment "
        "directory; got: " + combined)
    # it must have got as far as the usage line, i.e. past BOTH preflights
    assert "usage:" in combined, combined
    assert r.returncode == 2, (r.returncode, combined)


def test_a_missing_preflight_names_its_own_case_and_the_caller_cwd():
    """A preflight that cannot be RUN is not an exhausted tmpfs.

    Hermetic: the wrapper is copied ALONE into a scratch bin/ (so its sibling
    shm_preflight.py does not exist), and invoked from a scratch
    experiments/<bead>/ directory.  The message must name the missing
    preflight's path and the caller's cwd, and must not claim exhaustion.
    """
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        copied = bin_dir / "gpu_run.sh"
        shutil.copy2(SCRIPT, copied)
        caller = root / "experiments" / "gpu-sim-example"
        caller.mkdir(parents=True)
        r = _run(caller, copied, "1m")
        combined = r.stdout + r.stderr
        assert r.returncode == 2, (r.returncode, combined)
        assert "refusing to start" in combined, combined
        assert "could not run" in combined, (
            "a missing preflight must be reported as 'could not run', not as "
            "an exhausted tmpfs; got: " + combined)
        assert "exhausted" not in combined, (
            "a missing preflight must not be reported as /dev/shm exhaustion; "
            "got: " + combined)
        assert str(bin_dir / "shm_preflight.py") in combined, (
            "the message must name the path it tried to run; got: " + combined)
        assert str(caller) in combined, (
            "the message must name the caller's cwd; got: " + combined)


def test_the_repo_root_caller_still_works():
    """The old, working call site must keep working (no regression)."""
    r = _run(REPO, SCRIPT, "1m")
    combined = r.stdout + r.stderr
    assert "refusing to start" not in combined, combined
    assert "usage:" in combined, combined
