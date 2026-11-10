"""Behavioural guard: pre-submit refuses a branch that deletes recently-added lines."""
import subprocess, tempfile
from pathlib import Path

SCRIPT = Path("/home/gabe/Documents/gpu-sim/.lab/wt/gpu-sim-qf7c/scripts/check_deletes_landed.py")


def _setup_repo(td):
    root = Path(td) / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=str(root), check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=str(root), check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=str(root), check=True)
    (root / "f.txt").write_text("line1\nline3\n")
    subprocess.run(["git", "add", "f.txt"], cwd=str(root), check=True)
    subprocess.run(["git", "commit", "-qm", "initial"], cwd=str(root), check=True)
    (root / "f.txt").write_text("line1\nguard_line\nline3\n")
    subprocess.run(["git", "add", "f.txt"], cwd=str(root), check=True)
    subprocess.run(["git", "commit", "-qm", "add guard"], cwd=str(root), check=True)
    return root


def test_deletes_recent_line_refused():
    with tempfile.TemporaryDirectory() as td:
        root = _setup_repo(td)
        subprocess.run(["git", "checkout", "-q", "-b", "lab/test"], cwd=str(root), check=True)
        (root / "f.txt").write_text("line1\nline3\n")
        subprocess.run(["git", "add", "f.txt"], cwd=str(root), check=True)
        subprocess.run(["git", "commit", "-qm", "delete guard"], cwd=str(root), check=True)
        r = subprocess.run(
            ["python3", str(SCRIPT), "--strict", "--base", "main", "--branch", "lab/test"],
            cwd=str(root), capture_output=True, text=True,
        )
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "guard_line" in r.stdout


def test_token_exempts():
    with tempfile.TemporaryDirectory() as td:
        root = _setup_repo(td)
        subprocess.run(["git", "checkout", "-q", "-b", "lab/test2"], cwd=str(root), check=True)
        (root / "f.txt").write_text("line1\nline3\n")
        subprocess.run(["git", "add", "f.txt"], cwd=str(root), check=True)
        subprocess.run(["git", "commit", "-qm", "delete guard DELETES-LANDED:f.txt:reason"], cwd=str(root), check=True)
        r = subprocess.run(
            ["python3", str(SCRIPT), "--strict", "--base", "main", "--branch", "lab/test2"],
            cwd=str(root), capture_output=True, text=True,
        )
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
