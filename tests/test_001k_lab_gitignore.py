"""gpu-sim-001k: .lab/ runtime state is ignored wholesale; a fresh clone stays clean.

Acceptance item 3: a fresh clone plus one lab run leaves `git status --porcelain`
empty. Build a throwaway repo from the repo's committed .gitignore bytes (the
tracked working-tree file is the source, so a mutation that drops the rule is
read by this test), clone it, write the realistic lab runtime state, and assert
the clone is clean. The negative control proves the fixture is not vacuous: a
stray non-.lab untracked file and a modified tracked file still appear.
"""
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Runtime state one lab run leaves behind (plus arbitrary deep state to pin that
# the rule is wholesale .lab/, not another per-path list).
LAB_RUNTIME_STATE = (
    ".lab/inbox/pi.md",
    ".lab/gates/x.json",
    ".lab/runs/x/run.log",
    ".lab/tmp/x",
    ".lab/wt/x",
    ".lab/review-submits/x.json",
    ".lab/labd.log",
    ".lab/labd-state.json",
    ".lab/comment-digest-cursor.json",
    ".lab/x.sock",
    ".lab/gate-logs/x/log",
    ".lab/prompts/implementer.md",
    ".lab/unknown/deep/state.bin",
)


def _git(cwd, *args, check=True):
    r = subprocess.run(["git", "-C", str(cwd), *args],
                       capture_output=True, text=True)
    if check and r.returncode != 0:
        raise AssertionError("git %s failed in %s: %s"
                             % (" ".join(args), cwd, r.stderr.strip()))
    return r


def _fresh_clone(td):
    seed = Path(td) / "seed"
    seed.mkdir()
    # The repo's committed .gitignore bytes (working tree source; clean in git).
    (seed / ".gitignore").write_text((ROOT / ".gitignore").read_text())
    (seed / "source.py").write_text("VALUE = 1\n")
    _git(seed, "init", "-q", "-b", "main")
    _git(seed, "config", "user.email", "001k@example.invalid")
    _git(seed, "config", "user.name", "001k fixture")
    _git(seed, "add", ".gitignore", "source.py")
    _git(seed, "commit", "-qm", "fixture base")
    clone = Path(td) / "clone"
    r = subprocess.run(["git", "clone", "-q", str(seed), str(clone)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return clone


def _write_runtime_state(clone):
    for rel in LAB_RUNTIME_STATE:
        path = clone / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("runtime state\n")


def test_lab_runtime_state_is_gitignored_in_a_fresh_clone():
    with tempfile.TemporaryDirectory(prefix="001k-") as td:
        clone = _fresh_clone(td)
        rules = [ln.strip() for ln in (clone / ".gitignore").read_text().splitlines()]
        assert ".lab/" in rules, "wholesale .lab/ rule missing from .gitignore"

        # .pi/ is untouched: the existing prompts subrule still matches, and
        # there is no wholesale .pi/ ignore.
        r_pi = _git(clone, "check-ignore", "-q", ".pi/prompts/lab-direct.md",
                    check=False)
        assert r_pi.returncode == 0, r_pi.stderr
        r_other = _git(clone, "check-ignore", "-q", ".pi/not-ignored.txt",
                       check=False)
        assert r_other.returncode == 1, r_other.stdout

        _write_runtime_state(clone)
        r_any = _git(clone, "check-ignore", "-q", ".lab/anything/else.bin",
                     check=False)
        assert r_any.returncode == 0, r_any.stderr
        porcelain = _git(clone, "status", "--porcelain").stdout
        assert porcelain == "", porcelain


def test_non_lab_dirt_still_appears_negative_control():
    with tempfile.TemporaryDirectory(prefix="001k-") as td:
        clone = _fresh_clone(td)
        _write_runtime_state(clone)
        assert _git(clone, "status", "--porcelain").stdout == ""

        (clone / "stray.txt").write_text("not lab state\n")
        (clone / "source.py").write_text("VALUE = 2\n")
        lines = _git(clone, "status", "--porcelain").stdout.splitlines()
        assert len(lines) == 2, lines
        assert set(lines) == {" M source.py", "?? stray.txt"}, lines
