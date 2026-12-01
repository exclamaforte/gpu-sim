"""Behavioural guard: pre-submit refuses a branch that deletes recently-added lines."""
import subprocess, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_deletes_landed.py"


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


def test_the_refusal_names_the_land_and_the_base_it_measured_against():
    """The load-bearing property (gpu-sim-qf7c): name the LAND, not just a hash.

    A line count tells the author nothing; "added by <sha> 'add guard'" plus the base the
    guard measured against tells them exactly which landed change they are undoing.
    """
    with tempfile.TemporaryDirectory() as td:
        root = _setup_repo(td)
        subprocess.run(["git", "checkout", "-q", "-b", "lab/test3"], cwd=str(root), check=True)
        (root / "f.txt").write_text("line1\nline3\n")
        subprocess.run(["git", "add", "f.txt"], cwd=str(root), check=True)
        subprocess.run(["git", "commit", "-qm", "delete guard"], cwd=str(root), check=True)
        r = subprocess.run(
            ["python3", str(SCRIPT), "--strict", "--base", "main", "--branch", "lab/test3"],
            cwd=str(root), capture_output=True, text=True,
        )
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "added by" in r.stdout and "add guard" in r.stdout, r.stdout
        assert "merge-base" in r.stdout, r.stdout


def test_a_token_for_another_path_does_not_exempt():
    """A token naming a DIFFERENT file must not license deleting this one (gpu-sim-qf7c).

    The first cut exempted on the file's BASENAME, so 'DELETES-LANDED:other.txt:reason'
    would have exempted f.txt as well if the basenames had collided -- and any token naming a
    path exempted every deletion in it without saying why.
    """
    with tempfile.TemporaryDirectory() as td:
        root = _setup_repo(td)
        subprocess.run(["git", "checkout", "-q", "-b", "lab/test4"], cwd=str(root), check=True)
        (root / "f.txt").write_text("line1\nline3\n")
        subprocess.run(["git", "add", "f.txt"], cwd=str(root), check=True)
        subprocess.run(["git", "commit", "-qm",
                        "delete guard DELETES-LANDED:other.txt:not this file"],
                       cwd=str(root), check=True)
        r = subprocess.run(
            ["python3", str(SCRIPT), "--strict", "--base", "main", "--branch", "lab/test4"],
            cwd=str(root), capture_output=True, text=True,
        )
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "guard_line" in r.stdout, r.stdout


def test_a_token_without_a_reason_does_not_exempt():
    """'DELETES-LANDED:<path>:' with no reason is not an explanation, so it is not a token."""
    with tempfile.TemporaryDirectory() as td:
        root = _setup_repo(td)
        subprocess.run(["git", "checkout", "-q", "-b", "lab/test5"], cwd=str(root), check=True)
        (root / "f.txt").write_text("line1\nline3\n")
        subprocess.run(["git", "add", "f.txt"], cwd=str(root), check=True)
        subprocess.run(["git", "commit", "-qm", "delete guard DELETES-LANDED:f.txt:   "],
                       cwd=str(root), check=True)
        r = subprocess.run(
            ["python3", str(SCRIPT), "--strict", "--base", "main", "--branch", "lab/test5"],
            cwd=str(root), capture_output=True, text=True,
        )
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)


def test_a_line_added_before_the_window_is_not_protected():
    """The guard protects RECENT additions: an old line may be deleted without a token.

    N_COMMITS commits touch the path here, the protected line is added in the first of
    them and then a later commit rewrites the file, so the line's addition falls out of the
    last-N window -- that is the boundary the bead asks for ('the last N commits touching
    that path'), and a guard that flagged every historical line would refuse every
    legitimate rewrite.
    """
    from scripts.check_deletes_landed import recent_added_lines, N_COMMITS
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "repo"
        root.mkdir()
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=str(root), check=True)
        subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=str(root), check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=str(root), check=True)
        (root / "f.txt").write_text("line1\nold_line\n")
        subprocess.run(["git", "add", "f.txt"], cwd=str(root), check=True)
        subprocess.run(["git", "commit", "-qm", "add old_line"], cwd=str(root), check=True)
        for i in range(N_COMMITS + 2):
            (root / "f.txt").write_text("line1\no%d\n" % i)
            subprocess.run(["git", "add", "f.txt"], cwd=str(root), check=True)
            subprocess.run(["git", "commit", "-qm", "churn %d" % i], cwd=str(root), check=True)
        added = recent_added_lines("f.txt", "main", cwd=str(root))
        assert "old_line" not in added, "a line outside the window must not be protected"
        assert "o%d" % (N_COMMITS + 1) in added, added
