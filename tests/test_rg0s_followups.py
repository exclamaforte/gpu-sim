"""gpu-sim-rg0s: ebmg non-blocking follow-ups.

  * scripts/gpu_run.sh's unreadable-metadata refusal points at the metadata
    detail lines printed BELOW it, not above.
  * experiments/gpu-sim-lx7h/README.md states the landed remedy rule: steps 1-4
    are user-space reclamation and only step 5 (`sudo btrfs balance`) requires
    root; it no longer says the fix needs root or cites a missing z8ux README.
  * check_fs_headroom.py under --require-readable-metadata fails closed (exit 3)
    for a non-positive metadata total and for an unclassifiable filesystem
    (`stat -f` failure), while the default gate semantics stayed unchanged.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPU_RUN = ROOT / "scripts" / "gpu_run.sh"
HEADROOM = ROOT / "scripts" / "check_fs_headroom.py"
README = ROOT / "experiments" / "gpu-sim-lx7h" / "README.md"


def test_metadata_detail_wording_says_below():
    text = GPU_RUN.read_text()
    assert "see the metadata detail below." in text
    assert "see the metadata detail above." not in text


def test_lx7h_readme_remedy_is_user_space_first():
    text = README.read_text()
    flat = " ".join(text.split())
    assert "experiments/gpu-sim-z8ux/README.md" not in text
    assert "experiments/gpu-sim-z8ux/metrics.json" in text
    assert "fix needs root" not in text
    assert "user-space reclaim is measurably insufficient" not in text
    assert "rc not 0/1)" not in flat
    assert "unreadable METADATA case" in flat
    assert "steps 1-4 are user-space reclamation" in flat
    assert "only step 5 (`sudo btrfs balance start -musage=50 /home`) requires root" in flat
    assert "839 MiB -> 1.34 GiB" in flat
    assert "fixture setup, not a metadata remedy" in flat
    assert "that mount privilege is fixture setup, separate from the user-space metadata remedies above" in flat


def _run_checker(*args, env=None):
    return subprocess.run([sys.executable, str(HEADROOM), *args],
                          capture_output=True, text=True, env=env, timeout=120)


def test_checker_optin_refuses_nonpositive_total_and_stat_failure(tmp_path):
    # Default semantics stay as pinned by cywp: total<=0 is a note, rc 0.
    default_total = _run_checker("--simulate", "0,0,-")
    assert default_total.returncode == 0, default_total.stdout + default_total.stderr

    # Under the GPU preflight opt-in, a non-positive total cannot be measured.
    strict_total = _run_checker("--simulate", "0,0,-",
                                "--require-readable-metadata")
    assert strict_total.returncode == 3, strict_total.stdout + strict_total.stderr
    assert "FS METADATA HEADROOM: FAIL -- btrfs reported non-positive metadata total" in strict_total.stdout
    assert "cannot be measured" in strict_total.stdout

    # Fake stat failure: stat -f exits 1, so fstype() returns "".
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    stat = fakebin / "stat"
    stat.write_text("#!/usr/bin/env bash\nexit 1\n")
    stat.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    env = dict(os.environ)
    env["PATH"] = f"{fakebin}:/usr/bin:/bin"

    default_path = _run_checker("--path", str(work), env=env)
    assert default_path.returncode == 0, default_path.stdout + default_path.stderr
    assert "not btrfs" in default_path.stdout

    strict_path = _run_checker("--path", str(work),
                               "--require-readable-metadata", env=env)
    assert strict_path.returncode == 3, strict_path.stdout + strict_path.stderr
    assert "FS METADATA HEADROOM: FAIL -- could not determine filesystem type" in strict_path.stdout
    assert "stat -f failed" in strict_path.stdout
