"""gpu-sim-har3: the worktree classifier must SEE detached scratch trees.

MEASURED at main 17ae0bcd: five leaked scratch trees, 2594 MB, every one filed KEEP by
scripts/check_worktree_hygiene.py, while the report offered "removable (branch in master +
clean): 6" and none of the five was among them. The cause is one line: every disposable
maker creates its tree with `git worktree add --detach`, `fields.get("branch")` is EMPTY
for a detached tree, so `contained = bool(branch) and ...` was always False and the
classifier was closed to exactly the class it exists to reap.

The script under test is the PRODUCTION script, unmodified except that its two files are
copied into a fixture repository's scripts/ directory, so REPO and resolve_trunk() resolve
to the fixture and no test-only API is added to the checker. Each arm is a real worktree of
a real repository, and every arm asserts the direction that must not change as well: a
scratch tree at a commit the trunk HAS is removable; one at a commit only that checkout
keeps alive is KEEP.
"""
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _git(cwd, *args, env=None):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, env=env)


def _fixture():
    """A real repository OUTSIDE every enclosing one, with an isolated identity."""
    base = pathlib.Path(os.path.expanduser("~/.cache"))
    base.mkdir(parents=True, exist_ok=True)
    holder = pathlib.Path(tempfile.mkdtemp(prefix="har3-", dir=str(base)))
    repo = holder / "trunk"
    repo.mkdir()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GIT_AUTHOR_", "GIT_COMMITTER_", "GIT_CONFIG_"))
           and k != "GIT_CEILING_DIRECTORIES"}
    env.update(GIT_CONFIG_GLOBAL="/dev/null", HOME=str(holder / "home"))
    _git(repo, "init", "-q", "-b", "main", env=env)
    _git(repo, "config", "--local", "user.name", "har3-fixture", env=env)
    _git(repo, "config", "--local", "user.email", "har3-fixture@lab.invalid", env=env)
    (repo / "f.txt").write_text("one\n")
    _git(repo, "add", "-A", env=env)
    _git(repo, "commit", "-q", "-m", "c1", env=env)
    return holder, repo, env


class DetachedClassificationTest(unittest.TestCase):
    def setUp(self):
        self.holder, self.repo, self.env = _fixture()
        self.addCleanup(shutil.rmtree, str(self.holder), True)
        # the script computes REPO from __file__, so running a copy inside the fixture is
        # what makes it classify the fixture: production code, no test-only parameter.
        scripts = self.repo / "scripts"
        scripts.mkdir()
        for name in ("check_worktree_hygiene.py", "resolve_trunk.py"):
            shutil.copy(ROOT / "scripts" / name, scripts / name)

    def _add(self, *args):
        r = _git(self.repo, "worktree", "add", *args, env=self.env)
        self.assertEqual(r.returncode, 0, r.stderr)

    def _report(self):
        r = subprocess.run(
            [sys.executable, str(self.repo / "scripts" / "check_worktree_hygiene.py")],
            cwd=str(self.repo), capture_output=True, text=True, env=self.env, timeout=120,
        )
        self.assertEqual(r.returncode, 0, (r.stdout, r.stderr))
        m = re.search(r"worktrees: (\d+) \(main tree excluded\) \| (.*)", r.stdout)
        self.assertIsNotNone(m, r.stdout)
        cats = {}
        for part in m.group(2).split(","):
            key, _, value = part.strip().partition("=")
            cats[key] = int(value)
        removable = re.search(r"removable \([^)]*\): (\d+)", r.stdout)
        return int(m.group(1)), cats, (int(removable.group(1)) if removable else 0)

    def test_a_clean_detached_tree_at_the_trunk_is_removable(self):
        # THE ARM THAT WAS BLIND: before har3 this tree was diverged_clean -> KEEP.
        self._add("--detach", str(self.holder / "detached-clean"), "main")
        total, cats, removable = self._report()
        self.assertGreaterEqual(total, 1)
        self.assertEqual(cats.get("contained_clean"), 1, cats)
        self.assertEqual(removable, 1, "a clean detached tree at the trunk must be removable")
        self.assertIsNone(cats.get("diverged_clean"), cats)

    def test_a_detached_head_kept_by_no_ref_stays_keep(self):
        """The direction that must not change: this commit exists ONLY here."""
        (self.repo / "f.txt").write_text("two\n")
        # path-limited: `add -A` here would also commit the copied scripts/ and the
        # test's own reset would then delete the script it is about to run.
        _git(self.repo, "add", "f.txt", env=self.env)
        _git(self.repo, "commit", "-q", "-m", "c2", env=self.env)
        _git(self.repo, "branch", "-f", "doomed", "HEAD", env=self.env)
        _git(self.repo, "reset", "-q", "--hard", "HEAD~1", env=self.env)
        doomed = _git(self.repo, "rev-parse", "doomed").stdout.strip()
        self._add("--detach", str(self.holder / "detached-orphan"), doomed)
        _git(self.repo, "branch", "-D", "doomed", env=self.env)
        # the commit is now contained in NO ref: only this checkout keeps it alive
        _total, cats, removable = self._report()
        self.assertEqual(cats.get("diverged_clean"), 1, cats)
        self.assertEqual(removable, 0, "a commit in no ref must never be called removable")

    def test_a_dirty_detached_tree_is_keep(self):
        wt = self.holder / "detached-dirty"
        self._add("--detach", str(wt), "main")
        (wt / "f.txt").write_text("local edit\n")
        _total, cats, removable = self._report()
        self.assertEqual(cats.get("contained_dirty"), 1, cats)
        self.assertEqual(removable, 0, "uncommitted work is never removable")

    def test_a_clean_branch_tree_is_still_removable(self):
        # no regression: the branch path keeps working exactly as before
        self._add("-b", "side", str(self.holder / "branch-clean"), "main")
        _total, cats, removable = self._report()
        self.assertEqual(cats.get("contained_clean"), 1, cats)
        self.assertEqual(removable, 1, cats)


if __name__ == "__main__":
    unittest.main()
