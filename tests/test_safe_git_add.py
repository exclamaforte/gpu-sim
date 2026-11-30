#!/usr/bin/env python3
"""gpu-sim-k9w: the bulk-add guard must REFUSE, and must be able to pass.

Reproduces the mistake on gpu-sim-u2o.6.10 -- `git add -A` sweeping 47 files
that master already owns -- in a throwaway repository, and asserts the guard
refuses it. The real repo is never touched: a test that dirties the repository it
is guarding is the defect it tests for.

Four properties, and the second is the one that keeps this honest:
  1. a bulk add over master-owned copies is REFUSED, naming them;
  2. it says WHICH KIND of collision, because "identical" (stale duplicate) and
     "DIFFERS" (an add would overwrite master) call for different responses;
  3. a repo whose untracked files are genuinely its own PASSES -- a guard that
     refuses everything is a guard nobody runs.
  4. the CLI entry point checks the CALLER's tree (subprocess, cwd set),
     because every other test passes repo in explicitly and never touches
     the path that once resolved the wrong tree with a green suite.
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "safe_git_add", REPO / "scripts" / "safe_git_add.py")
sga = importlib.util.module_from_spec(_spec)
sys.modules["safe_git_add"] = sga
_spec.loader.exec_module(sga)


def git(repo, *args, check=True):
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, text=True, check=check)


class Fixture(unittest.TestCase):
    """A repo with a master, a worktree-like stale copy, and a genuine new file."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp())
        self.repo = self.td / "repo"
        self.repo.mkdir()
        # -b master, not the ambient init.defaultBranch: this fixture is about a
        # master/side worktree hazard, and the suite must pass on a machine whose
        # global config says defaultBranch = main (gpu-sim-rb66).
        git(self.repo, "init", "-q", "-b", "master")
        git(self.repo, "config", "user.email", "t@example.com")
        git(self.repo, "config", "user.name", "t")
        (self.repo / "base.txt").write_text("base\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "base")

        # The branch forks BEFORE master gains these files. That ordering is the
        # whole hazard: from the branch's point of view they do not exist and are
        # therefore UNTRACKED, while master owns them. My first fixture committed
        # them first, which left them TRACKED after checkout -- so it reproduced
        # nothing, and a fixture that reproduces nothing is worse than none.
        git(self.repo, "checkout", "-q", "-b", "side")

        # master gains two of them; the branch worktree keeps local copies.
        git(self.repo, "checkout", "-q", "master")
        (self.repo / "owned_by_master.py").write_text("# master's version\n")
        (self.repo / "stable.md").write_text("same\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "master gains two files")
        git(self.repo, "checkout", "-q", "side")

        # In the branch: one byte-identical stale copy, one edited, one of our own.
        (self.repo / "owned_by_master.py").write_text("# master's version\n")
        (self.repo / "stable.md").write_text("SIDE EDITED\n")
        (self.repo / "genuinely_mine.py").write_text("# mine\n")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)


class TestBulkAddIsRefused(Fixture):
    def test_collisions_are_found(self):
        hits = dict(sga.collisions(self.repo))
        self.assertIn("owned_by_master.py", hits)
        self.assertIn("stable.md", hits)
        self.assertNotIn("genuinely_mine.py", hits,
                         "a file the branch owns is not a collision")

    def test_it_distinguishes_stale_duplicates_from_overwrites(self):
        """The two need different responses, so they must not read alike."""
        hits = dict(sga.collisions(self.repo))
        self.assertEqual(hits["owned_by_master.py"], "identical",
                         "byte-identical to master: a stale duplicate")
        self.assertEqual(hits["stable.md"], "DIFFERS",
                         "differs from master: adding this would OVERWRITE it")

    def test_it_refuses(self):
        rc = sga.check(self.repo)
        self.assertEqual(rc, 2, "a bulk add over master-owned files must refuse")


class TestItCanPass(Fixture):
    def test_a_repo_of_its_own_files_passes(self):
        for p in ("owned_by_master.py", "stable.md"):
            (self.repo / p).unlink()
        rc = sga.check(self.repo)
        self.assertEqual(rc, 0,
                         "with nothing of master's here, the guard must pass; "
                         "a guard that refuses everything is one nobody runs")


class TestEntryPointChecksTheCallersTree(Fixture):
    """The regression this suite could not see.

    main() used to resolve the repo from __file__ and never called
    parse_args(), so run from anywhere it reported on the SCRIPT's tree
    (usually clean) instead of the caller's -- a false all-clear with a
    green suite, because every other test passes repo in explicitly and
    never touches the entry point. These run the real argv path as a
    SUBPROCESS with cwd inside the hazardous tree, so current_repo() and
    argument parsing are exercised, not bypassed.
    """
    SCRIPT = REPO / "scripts" / "safe_git_add.py"

    def run_cli(self, *argv, cwd):
        return subprocess.run([sys.executable, str(self.SCRIPT), *argv],
                              capture_output=True, text=True, cwd=str(cwd))

    def test_cli_refuses_from_inside_the_hazardous_tree(self):
        r = self.run_cli(cwd=self.repo)
        self.assertEqual(r.returncode, 2,
                         "the CLI must refuse from inside the hazardous tree, "
                         "not report on the script's own directory.\n" + r.stdout)
        self.assertIn("owned_by_master.py", r.stdout)
        self.assertIn("stable.md", r.stdout)
        self.assertIn("identical", r.stdout,
                      "the stale-duplicate kind must be named")
        self.assertIn("DIFFERS", r.stdout,
                      "the would-overwrite kind must be named")

    def test_cli_passes_where_the_files_are_our_own(self):
        for p in ("owned_by_master.py", "stable.md"):
            (self.repo / p).unlink()
        r = self.run_cli(cwd=self.repo)
        self.assertEqual(r.returncode, 0,
                         "with nothing of master's here the CLI must pass.\n"
                         + r.stdout)

    def test_cli_honours_repo_from_elsewhere(self):
        """--repo must point the check; the old code swallowed every flag."""
        r = self.run_cli("--repo", str(self.repo), cwd=self.td)
        self.assertEqual(r.returncode, 2,
                         "--repo naming the hazardous tree must refuse.\n"
                         + r.stdout)

    def test_cli_rejects_bogus_flags(self):
        r = self.run_cli("--totally-bogus", cwd=self.repo)
        self.assertNotEqual(r.returncode, 0,
                            "argparse must reject unknown flags, not run silently")


class TestMainTrunk(Fixture):
    """Regression for gpu-sim-mzs5: trunk resolution must use 'main' when
    'master' is absent, not silently treat the tree as empty/safe."""

    def setUp(self):
        # Reuse Fixture setup but rename the trunk branch to 'main'.
        super().setUp()
        # Rename master -> main in the fixture repo.
        subprocess.run(["git", "-C", str(self.repo), "branch", "-m", "master", "main"],
                       check=True, capture_output=True)

    def test_it_refuses_on_main_trunk(self):
        hits = dict(sga.collisions(self.repo))
        self.assertIn("owned_by_master.py", hits)
        self.assertEqual(sga.check(self.repo), 2)

    def test_cli_refuses_on_main_trunk(self):
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "safe_git_add.py")],
                           capture_output=True, text=True, cwd=str(self.repo))
        self.assertEqual(r.returncode, 2)


class TestNoTrunkFailsClosed(unittest.TestCase):
    """Fail-closed on unreadable index / unavailable trunk (gpu-sim-mzs5 rework)."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp())
        self.repo = self.td / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q", "-b", "main")
        git(self.repo, "config", "user.email", "t@example.com")
        git(self.repo, "config", "user.name", "t")
        (self.repo / "base.txt").write_text("base\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "base")
        # an untracked file
        (self.repo / "stale.py").write_text("x\n")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_no_trunk_refuses_with_message(self):
        # delete both trunk refs
        subprocess.run(["git", "-C", str(self.repo), "update-ref", "-d", "refs/heads/main"],
                       capture_output=True)
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "safe_git_add.py")],
                           capture_output=True, text=True, cwd=str(self.repo))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no integration branch", (r.stdout + r.stderr).lower())

    def test_collisions_unavailable_raises(self):
        """A failed trunk read RAISES; it must not read as 'the trunk owns nothing' (the fail-open).

        The assertion is on the MESSAGE: an empty set and an unreadable set are indistinguishable
        to every caller, so the refusal has to say which one happened.
        """
        subprocess.run(["git", "-C", str(self.repo), "update-ref", "-d", "refs/heads/main"],
                       capture_output=True)
        with self.assertRaises(Exception) as ctx:
            sga.collisions(self.repo)
        msg = str(ctx.exception).lower()
        self.assertIn("main", msg,
                      f"the refusal must name the trunk it could not read: {ctx.exception!r}")

    def test_unreadable_index_refuses_with_message(self):
        idx = self.repo / ".git" / "index"
        # make index unreadable
        idx.chmod(0o000)
        try:
            r = subprocess.run([sys.executable, str(REPO / "scripts" / "safe_git_add.py")],
                               capture_output=True, text=True, cwd=str(self.repo))
            self.assertNotEqual(r.returncode, 0)
            out = (r.stdout + r.stderr).lower()
            self.assertTrue("ls-files" in out or "read" in out or "failed" in out,
                            f"message does not name the read failure: {r.stdout}{r.stderr}")
        finally:
            idx.chmod(0o644)

    def test_no_literal_master_in_script(self):
        src = (REPO / "scripts" / "safe_git_add.py").read_text()
        self.assertNotIn("master", src)


class TestMessageAsserted(unittest.TestCase):
    def test_neg_message(self):
        # reuse TestMainTrunk-style no-trunk via a minimal repo
        td = Path(tempfile.mkdtemp())
        repo = td / "r"
        repo.mkdir()
        git(repo, "init", "-q", "-b", "main")
        git(repo, "config", "user.email", "t@example.com")
        git(repo, "config", "user.name", "t")
        (repo / "f.txt").write_text("x\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "base")
        subprocess.run(["git", "-C", str(repo), "update-ref", "-d", "refs/heads/main"],
                       capture_output=True)
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "safe_git_add.py")],
                           capture_output=True, text=True, cwd=str(repo))
        self.assertEqual(r.returncode, 1)
        self.assertIn("no integration branch", (r.stdout + r.stderr))
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

class TestTheFixtureNamesItsBranch(unittest.TestCase):
    """gpu-sim-d2jc: the row that pins this fixture must fail by ASSERTION.

    rb66's real subject is the FIXTURE, not the guard: a hazard repo whose branch is
    whatever `init.defaultBranch` happens to be is a fixture that reproduces nothing on
    this machine (gpu-sim-rb66). The old plant pointed init at 'main' instead of 'master',
    so the next `git checkout master` raised CalledProcessError and every test ERRORED --
    an exception out of the fixture, which certifies nothing (vuoq rule).

    This test asks the fixture the question directly, under a HOSTILE ambient config, and
    answers with an assertion: build the same repo the fixture builds, and assert it has a
    master/side pair. A fixture that leans on the ambient default branch fails here, by
    assertion, naming what happened instead of leaking a traceback.
    """

    def test_it_names_master_whatever_the_ambient_default_branch_says(self):
        saved = os.environ.get("GIT_CONFIG_GLOBAL")
        probe = Fixture("run")
        try:
            with tempfile.TemporaryDirectory() as cfg_dir:
                cfg = Path(cfg_dir) / "gitconfig"
                cfg.write_text("[init]\n\tdefaultBranch = main\n")
                os.environ["GIT_CONFIG_GLOBAL"] = str(cfg)
                try:
                    probe.setUp()
                except subprocess.CalledProcessError as exc:
                    built = False
                    # no machine paths in a message that ends up in a committed artifact: the
                    # fixture's repo lives under a temp dir, so name it, not its path.
                    why = ("the fixture's own git command failed: %s"
                           % str(exc).replace(str(probe.repo), "<repo>"))
                else:
                    names = git(probe.repo, "branch", "--list",
                                "--format=%(refname:short)").stdout.split()
                    built = "master" in names and "side" in names
                    why = "branches were %r" % (sorted(names),)
        finally:
            probe.tearDown()
            if saved is None:
                os.environ.pop("GIT_CONFIG_GLOBAL", None)
            else:
                os.environ["GIT_CONFIG_GLOBAL"] = saved
        assert built is True, (
            "the hazard fixture did not build a master/side pair when the ambient "
            "init.defaultBranch was 'main': " + why)
