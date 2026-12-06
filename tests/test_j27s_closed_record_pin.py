"""gpu-sim-j27s: a CLOSED record is pinned to its own land, not to HEAD.

Behavioural, in a scratch repository: the three arms the ruling names are executed, not read.

  arm A  a branch edits a SIBLING file of a closed record (the shared shim) -> PASS, not re-measured
  arm B  a branch edits the RECORD itself                                   -> FAIL, it must declare
  arm C  the plant that reverts to HEAD-comparison                          -> arm A goes red
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKER = os.path.join(ROOT, "scripts", "check_metrics_staleness.py")


def git(cwd, *args):
    return subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, check=True).stdout.strip()


class Scratch:
    """A throwaway repository holding one closed artifact: metrics.json plus a sibling 'shim'."""

    def __init__(self, pin=True):
        self.dir = tempfile.mkdtemp(prefix="j27s-")
        os.makedirs(os.path.join(self.dir, "scripts"))
        os.makedirs(os.path.join(self.dir, "experiments", "gpu-sim-x"))
        shutil.copy(CHECKER, os.path.join(self.dir, "scripts"))
        if not pin:                      # arm C: the pre-fix shape, HEAD-comparison only
            path = os.path.join(self.dir, "scripts", "check_metrics_staleness.py")
            src = open(path).read()
            src = src.replace('    rel = str(Path(exp).relative_to(root) / "metrics.json")',
                              '    return None\n    rel = str(Path(exp).relative_to(root) / "metrics.json")', 1)
            # and the record scope: judge every TOUCHED artifact again, as before gpu-sim-qfgy
            src = src.replace("        scoped, err = _changed_records(root, base)",
                              "        scoped, err = _changed_artifacts(root, base)", 1)
            open(path, "w").write(src)
        self.write("experiments/gpu-sim-x/metrics.json", json.dumps({"bw_gbps": 1.0}) + "\n")
        self.write("experiments/gpu-sim-x/shim.c", "/* v1 */\n")
        git(self.dir, "init", "-q", "-b", "main")
        git(self.dir, "config", "user.email", "t@t")
        git(self.dir, "config", "user.name", "t")
        git(self.dir, "add", "-A")
        git(self.dir, "commit", "-q", "-m", "land the artifact")
        self.land = git(self.dir, "rev-parse", "HEAD")
        git(self.dir, "checkout", "-q", "-b", "side")

    def write(self, rel, text):
        path = os.path.join(self.dir, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)

    def commit(self, msg):
        git(self.dir, "add", "-A")
        git(self.dir, "commit", "-q", "-m", msg)

    def run(self):
        return subprocess.run([sys.executable, "scripts/check_metrics_staleness.py", "--root", ".", "--base", self.land],
                              cwd=self.dir, capture_output=True, text=True, timeout=600)

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


class TestClosedRecordIsPinnedToItsOwnLand(unittest.TestCase):
    def test_a_sibling_edit_does_not_make_a_closed_record_stale(self):
        """arm A: this is the 7q3w.3 case -- a later shim bead must not invalidate a closed record."""
        s = Scratch()
        self.addCleanup(s.close)
        s.write("experiments/gpu-sim-x/shim.c", "/* v2: a later bead's feature */\n")
        s.commit("a later bead edits the shim")
        r = s.run()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # TWO guards can produce this PASS, and either is enough: gpu-sim-qfgy scopes the stage to
        # artifacts whose RECORD changed (the sibling edit is then "code-only"), and gpu-sim-j27s pins a
        # closed record to its own land.  Asserting the OUTCOME keeps the arm meaningful when both exist.
        self.assertTrue("UNCHANGED since its own land" in r.stdout or "code-only" in r.stdout, r.stdout)
        self.assertFalse("not what this tree measures" in r.stdout, r.stdout)

    def test_b_editing_the_record_itself_still_fails(self):
        """arm B: the pin is not a general amnesty -- the record moved, so it must declare a mode."""
        s = Scratch()
        self.addCleanup(s.close)
        s.write("experiments/gpu-sim-x/metrics.json", json.dumps({"bw_gbps": 9.9}) + "\n")
        s.commit("rewrite the record without declaring how to reproduce it")
        r = s.run()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("declares no measuring mode", r.stdout)


class TestThePlantGoesRed(unittest.TestCase):
    def test_c_head_comparison_makes_arm_a_fail(self):
        """arm C: the plant -- revert BOTH guards (the record scope and the pin) and arm A must go red."""
        s = Scratch(pin=False)
        self.addCleanup(s.close)
        s.write("experiments/gpu-sim-x/shim.c", "/* v2: a later bead's feature */\n")
        s.commit("a later bead edits the shim")
        r = s.run()
        self.assertEqual(r.returncode, 1, "the pre-fix checker must refuse this tree:\n" + r.stdout)


if __name__ == "__main__":
    unittest.main()
