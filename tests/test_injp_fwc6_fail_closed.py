"""gpu-sim-injp: fwc6 run.sh fails CLOSED when its committed backup read fails.

Rework item (attempt 4 review): experiments/gpu-sim-fwc6/run.sh used to do
`git ... show HEAD:...metrics.json > backup 2>/dev/null || : > backup`, so a
git read failure (or an empty committed blob) became an EMPTY backup, and the
mismatch path then copied that empty file over metrics.json -- truncating the
record. The fixed script refuses BEFORE running gen_metrics/touching metrics.json
when the HEAD read fails or yields empty bytes. These tests run the committed
run.sh in disposable copies outside any repository (and with an empty committed
HEAD record) and assert non-zero exit, an explicit error, and byte-identical
metrics.json.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "experiments" / "gpu-sim-fwc6"
SENTINEL = b'{"sentinel": "must not be truncated or replaced by an empty backup"}\n'
REL = Path("experiments") / "gpu-sim-fwc6" / "metrics.json"


def outside_repo_tempdir():
    """A writable temp dir whose ancestors contain no .git (so git -C fails)."""
    tdir = Path(tempfile.gettempdir())
    for cand in (tdir, tdir.parent, Path.home() / ".cache"):
        try:
            rp = cand.resolve()
        except OSError:
            continue
        if not cand.is_dir():
            continue
        if rp == ROOT or ROOT in rp.parents:
            continue
        if any((p / ".git").exists() for p in (rp, *rp.parents)):
            continue
        return tempfile.TemporaryDirectory(dir=str(cand), prefix="injp-fwc6-")
    raise AssertionError("no writable temp dir outside a git repository was found")


def copy_artifact(tree_root):
    dst = tree_root / "experiments" / "gpu-sim-fwc6"
    shutil.copytree(ART, dst, symlinks=True)
    return dst


class Fwc6FailClosedTest(unittest.TestCase):
    def _run_refuses(self, copy):
        done = subprocess.run(["bash", "run.sh"], cwd=str(copy),
                              capture_output=True, text=True, timeout=180)
        self.assertNotEqual(
            done.returncode, 0,
            "fwc6 run.sh exited 0 despite an unreadable/empty committed backup\n%s\n%s"
            % (done.stdout, done.stderr))
        self.assertEqual(
            (copy / "metrics.json").read_bytes(), SENTINEL,
            "fwc6 run.sh changed metrics.json even though it could not verify the "
            "committed HEAD record (it must refuse before comparing/restoring)")
        out = (done.stdout or "") + (done.stderr or "")
        self.assertIn("FAIL:", out)
        self.assertIn("refusing", out.lower())
        return out

    def test_git_read_failure_leaves_metrics_byte_identical(self):
        with outside_repo_tempdir() as td:
            td = Path(td)
            # Scenario 1: no git repository at the fake root -> git show fails.
            copy = copy_artifact(td / "no-git")
            (copy / "metrics.json").write_bytes(SENTINEL)
            out = self._run_refuses(copy)
            self.assertIn("git", out.lower())

            # Scenario 2: a real repository whose HEAD record is EMPTY -> empty backup.
            tree = td / "empty-head"
            copy2 = copy_artifact(tree)
            (tree / REL).write_bytes(b"")
            env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@e",
                       GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@e",
                       GIT_CONFIG_NOSYSTEM="1")
            for cmd in (
                ["git", "-C", str(tree), "init", "-q"],
                ["git", "-C", str(tree), "add", "-A"],
                ["git", "-C", str(tree), "-c", "commit.gpgsign=false",
                 "commit", "-q", "-m", "empty HEAD record"],
            ):
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
            (copy2 / "metrics.json").write_bytes(SENTINEL)
            out2 = self._run_refuses(copy2)
            self.assertIn("empty", out2.lower())


if __name__ == "__main__":
    unittest.main()
