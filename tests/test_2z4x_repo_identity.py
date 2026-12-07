"""gpu-sim-2z4x: the repository's git identity must be the lab's, not residue.

The main tree's repo-local identity read `plant` / `plant@lab` -- residue of the
trunk-corruption incident (gpu-sim-qnz9): restoring main's refs did not restore the config.
`git commit --amend --reset-author` there re-signs a commit as the identity that force-moved
real main and deleted 6126 files of it for the duration.

Fixtures are real repositories built OUTSIDE every enclosing repository, with HOME pointed at
the fixture so a global gitconfig cannot leak in and make an arm pass for the wrong reason.
Each asserts that it is its own repository before any ref operation.
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_repo_identity.py"
sys.path.insert(0, str(ROOT / "scripts"))

import check_repo_identity as cri  # noqa: E402


def _git(cwd, *args, env=None):
    r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True,
                       env=env)
    return r


def make_repo(directory_name="gpu-sim"):
    base = pathlib.Path(os.path.expanduser("~/.cache"))
    base.mkdir(parents=True, exist_ok=True)
    holder = pathlib.Path(tempfile.mkdtemp(prefix="2z4x-", dir=str(base)))
    d = holder / directory_name          # the PREFIX comes from the directory name
    d.mkdir()
    # isolated HOME: no global identity, no global includes
    env = dict(os.environ, HOME=str(holder / "home"), GIT_CONFIG_GLOBAL="/dev/null")
    (d / ".gitignore").write_text("")
    _git(d, "init", "-q", env=env)
    top = _git(d, "rev-parse", "--show-toplevel", env=env).stdout.strip()
    assert os.path.realpath(top) == os.path.realpath(str(d)), (
        "fixture is not its own repository: %r vs %r" % (top, d))
    return holder, d, env


def run_check(d, env, *argv):
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(d), *argv],
                          capture_output=True, text=True, env=env)


class ClassifyTest(unittest.TestCase):
    def setUp(self):
        self.holder, self.repo, self.env = make_repo()
        self.addCleanup(shutil.rmtree, str(self.holder), True)

    def test_plant_is_refused_by_name(self):
        _git(self.repo, "config", "--local", "user.name", "plant", env=self.env)
        _git(self.repo, "config", "--local", "user.email", "plant@lab", env=self.env)
        state, msg = cri.classify(self.repo)
        self.assertEqual(state, "fail")
        self.assertIn("trunk-corruption", msg)
        r = run_check(self.repo, self.env)
        self.assertEqual(r.returncode, 1)
        self.assertIn("plant", r.stderr)

    def test_plant_email_alone_is_refused(self):
        # the name matters less than the identity as a whole: plant@lab is the tell
        _git(self.repo, "config", "--local", "user.name", "gpu-sim-agent", env=self.env)
        _git(self.repo, "config", "--local", "user.email", "plant@lab", env=self.env)
        state, msg = cri.classify(self.repo)
        self.assertEqual(state, "fail", msg)

    def test_a_lab_identity_passes(self):
        _git(self.repo, "config", "--local", "user.name", "gpu-sim-agent", env=self.env)
        _git(self.repo, "config", "--local", "user.email",
             "gpu-sim-agent@lab.invalid", env=self.env)
        state, msg = cri.classify(self.repo)
        self.assertEqual(state, "ok", msg)
        self.assertEqual(run_check(self.repo, self.env).returncode, 0)

    def test_a_non_lab_identity_is_refused_because_the_land_refuses_it(self):
        _git(self.repo, "config", "--local", "user.name", "Gabriel Ferns", env=self.env)
        _git(self.repo, "config", "--local", "user.email", "g@example.com", env=self.env)
        state, msg = cri.classify(self.repo)
        self.assertEqual(state, "fail")
        self.assertIn("land REFUSES", msg)

    def test_absent_local_identity_passes_but_a_restore_requires_it(self):
        state, msg = cri.classify(self.repo)
        self.assertEqual(state, "ok")
        self.assertIn("NOTE", msg)
        state, msg = cri.classify(self.repo, require_local=True)
        self.assertEqual(state, "fail")
        self.assertIn("restore must bring the CONFIG back", msg)
        self.assertEqual(run_check(self.repo, self.env, "--require-local").returncode, 1)

    def test_a_non_repository_is_unknown_not_ok(self):
        plain = self.holder / "plain"
        plain.mkdir()
        state, msg = cri.classify(plain)
        self.assertEqual(state, "unknown", msg)
        self.assertEqual(run_check(plain, self.env).returncode, 2)


class UnpinnedCommitTest(unittest.TestCase):
    def test_a_commit_with_no_explicit_identity_is_not_plant(self):
        """The behavioural arm: the fallback identity is what an unpinned commit gets."""
        holder, repo, env = make_repo()
        self.addCleanup(shutil.rmtree, str(holder), True)
        _git(repo, "config", "--local", "user.name", "gpu-sim-agent", env=env)
        _git(repo, "config", "--local", "user.email", "gpu-sim-agent@lab.invalid", env=env)
        (repo / "f.txt").write_text("x\n")
        _git(repo, "add", "-A", env=env)
        _git(repo, "commit", "-q", "-m", "unpinned", env=env)
        author = _git(repo, "log", "-1", "--format=%an <%ae>", env=env).stdout.strip()
        self.assertNotIn("plant", author, author)
        self.assertTrue(author.startswith("gpu-sim-"), author)


if __name__ == "__main__":
    unittest.main()
