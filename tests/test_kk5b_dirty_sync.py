"""gpu-sim-kk5b: a disposable worktree must carry ROOT's UNCOMMITTED changes.

A mutation_plant row whose bound test isolates itself in a disposable worktree was
unplantable: the applier mutates ROOT (uncommitted), `git worktree add --detach ... HEAD`
checks out HEAD, and the mutated file is not in the tree the test inspects. The plant ran,
the test stayed green, and the only alternatives ('n/a', self-exemption) are refused.

The fix is `sync_dirty_into(root, wt)` in tests/test_append_only.py, called by
`_disposable_worktree()` before it yields. It is READ-ONLY with respect to ROOT.

Every fixture here is a repository built OUTSIDE every enclosing repository, and asserts
that before any ref operation (gpu-sim-qnz9/89mu: a subdirectory of a repo is not an
independent repo, and the daemon exports a TMPDIR that lives inside one).
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from tests.test_append_only import sync_dirty_into  # noqa: E402


def _mk_external_dir(prefix):
    base = pathlib.Path(os.path.expanduser("~/.cache"))
    base.mkdir(parents=True, exist_ok=True)
    return pathlib.Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))


def _git(cwd, *args, check=True):
    r = subprocess.run(["git", "-C", str(cwd), *args],
                       capture_output=True, text=True)
    if check and r.returncode != 0:
        raise AssertionError("git %s failed in %s: %s"
                             % (" ".join(args), cwd, (r.stderr or "").strip()))
    return r


def make_repo():
    """A real repo with one commit, guaranteed to be its OWN repository."""
    d = _mk_external_dir("kk5b-repo-")
    _git(d, "init", "-q")
    top = _git(d, "rev-parse", "--show-toplevel").stdout.strip()
    assert os.path.realpath(top) == os.path.realpath(str(d)), (
        "fixture is not its own repository: toplevel=%r dir=%r -- refusing to "
        "touch refs in a repository owned by someone else" % (top, d))
    _git(d, "config", "user.email", "fixture@example.invalid")
    _git(d, "config", "user.name", "kk5b fixture")
    (d / "product.py").write_text("def f():\n    return 1\n")
    (d / "gone.py").write_text("KEEP_ME_IN_HEAD = True\n")
    # .lab is TRACKED here on purpose: an ignored path never reaches `git status`,
    # so an ignored .lab could not tell us whether the exclusion or the ignore file
    # is what kept it out of the disposable tree.
    (d / ".lab").mkdir()
    (d / ".lab" / "state.json").write_text('{"scratch": true}\n')
    (d / ".gitignore").write_text("__pycache__/\n")
    _git(d, "add", "-A")
    _git(d, "commit", "-q", "-m", "base")
    return d


def _detached_worktree(repo):
    holder = _mk_external_dir("kk5b-wt-")
    wt = holder / "wt"
    _git(repo, "worktree", "add", "-q", "--detach", str(wt), "HEAD")
    return holder, wt


class SyncDirtyIntoTest(unittest.TestCase):
    def setUp(self):
        self.repo = make_repo()
        self.addCleanup(shutil.rmtree, str(self.repo), True)
        self.holder, self.wt = _detached_worktree(self.repo)
        self.addCleanup(shutil.rmtree, str(self.holder), True)
        self.addCleanup(lambda: subprocess.run(
            ["git", "-C", str(self.repo), "worktree", "prune"],
            capture_output=True))

    def test_the_defect_a_worktree_is_HEAD_so_the_mutation_is_invisible(self):
        # The kk5b shape, reproduced: mutate ROOT uncommitted, then look in the
        # tree a test would inspect. HEAD's copy is what is there.
        (self.repo / "product.py").write_text("def f():\n    return 0  # mutant\n")
        self.assertIn("return 1", (self.wt / "product.py").read_text(),
                      "the disposable worktree is supposed to be HEAD")
        sync_dirty_into(self.repo, self.wt)
        self.assertIn("return 0", (self.wt / "product.py").read_text(),
                      "after the sync the mutated bytes must be the ones the test reads")

    def test_modified_untracked_and_deleted_all_travel(self):
        (self.repo / "product.py").write_text("def f():\n    return 0\n")
        (self.repo / "added.py").write_text("NEW = True\n")
        (self.repo / "gone.py").unlink()
        applied = sync_dirty_into(self.repo, self.wt)
        self.assertIn("return 0", (self.wt / "product.py").read_text())
        self.assertEqual((self.wt / "added.py").read_text(), "NEW = True\n")
        # a deletion must travel AS a deletion: leaving HEAD's copy in place is
        # how a removal plant silently tests nothing
        self.assertFalse((self.wt / "gone.py").exists(),
                         "HEAD's copy of a path deleted in ROOT must be removed")
        names = " ".join(rel for _, rel in applied)
        self.assertIn("product.py", names)
        self.assertIn("added.py", names)

    def test_root_is_untouched(self):
        (self.repo / "product.py").write_text("def f():\n    return 0\n")
        (self.repo / "added.py").write_text("NEW = True\n")
        before = _git(self.repo, "status", "--porcelain").stdout
        before_bytes = (self.repo / "product.py").read_bytes()
        sync_dirty_into(self.repo, self.wt)
        self.assertEqual(_git(self.repo, "status", "--porcelain").stdout, before,
                         "the sync must not change ROOT's status (read-only)")
        self.assertEqual((self.repo / "product.py").read_bytes(), before_bytes,
                         "the sync must not rewrite ROOT's bytes")

    def test_lab_state_is_not_copied(self):
        # .lab/ is scratch space (state files, worktrees); copying it into every
        # disposable tree would be both slow and a leak of daemon state. The path
        # IS tracked in this fixture and IS dirty, so this arm fails if the
        # exclusion is dropped -- it is not passing because git never mentioned it.
        (self.repo / ".lab" / "state.json").write_text('{"scratch": false}\n')
        (self.repo / ".lab" / "engine.log").write_text("noise\n")
        self.assertIn(".lab/", _git(self.repo, "status", "--porcelain").stdout,
                      "premise: the .lab change must be visible to git status")
        sync_dirty_into(self.repo, self.wt)
        self.assertFalse((self.wt / ".lab" / "engine.log").exists())
        self.assertEqual((self.wt / ".lab" / "state.json").read_text(),
                         '{"scratch": true}\n',
                         "HEAD's .lab state must stay as it was")

    def test_a_clean_root_syncs_nothing(self):
        applied = sync_dirty_into(self.repo, self.wt)
        self.assertEqual(applied, [], "a clean tree has nothing to carry over")


if __name__ == "__main__":
    unittest.main()
