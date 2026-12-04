"""pdvc (BEHAVIOURAL): the gate's final status line must appear on EVERY exit path (gpu-sim-pdvc).

The defect: on a manifest mismatch the gate exited BEFORE scripts/gate_coverage.py ran, so the line a
human quotes -- "hard: N passed, M failed, K skipped (suite) | advisory findings: A" -- was absent
exactly when the news was bad, and it named no failing stage.  The reviewer rejected a source-text scan
for this (it passes when the summary prints nothing at all and never runs the gate), so this test RUNS
scripts/gate.sh twice:

  (a) a green --fast run: rc=0, the summary line is present, and it says the suite was skipped;
  (b) a manifest-failure run (one declared stage forced red): rc!=0, the summary is STILL present, and
      the failing stage is NAMED after it on the manifest path itself.

Both arms run in a scratch git tree with the checkers stubbed, so nothing here touches the real gate's
subjects: the two helpers whose OUTPUT is asserted (gate_coverage.py, gate_manifest.py) run for real.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL_PY = sys.executable
RED_STAGE = "check_guard_uniqueness.py"          # a declared --fast stage, forced red in arm (b)

# The GREEN stub: every checker passes; only the two helpers whose output is asserted run for real.
STUB_PY = """#!/bin/sh
case "$*" in
  *scripts/gate_coverage.py*|*scripts/gate_manifest.py*)
    exec %(py)s "$@" ;;
esac
exit 0
""" % {"py": REAL_PY}

# The RED stub: the same, except one DECLARED stage exits 1 -- arm (b), the manifest-failure path.
STUB_PY_RED = """#!/bin/sh
case "$*" in
  *scripts/gate_coverage.py*|*scripts/gate_manifest.py*)
    exec %(py)s "$@" ;;
esac
case "$*" in
  *%(red)s*) exit 1 ;;
esac
exit 0
""" % {"py": REAL_PY, "red": RED_STAGE}

STUB_TRIVIAL = "#!/bin/sh\nexit 0\n"

SUMMARY_RE = re.compile(r"hard: (\d+) passed, (\d+) failed, 1 skipped \(suite\)")


def _scratch_tree(tmp: Path) -> Path:
    """A git tree holding only the real gate.sh plus the two real helpers its output depends on."""
    tree = tmp / "tree"
    (tree / "scripts").mkdir(parents=True)
    for name in ("gate.sh", "gate_coverage.py", "gate_manifest.py"):
        shutil.copy2(ROOT / "scripts" / name, tree / "scripts" / name)
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    subprocess.run(["git", "init", "-q", "-b", "main", str(tree)], check=True)
    subprocess.run(["git", "-C", str(tree), "add", "scripts"], check=True)
    subprocess.run(["git", "-C", str(tree), "commit", "-qm", "scratch"], check=True, env=env)
    stubs = tmp / "bin"
    stubs.mkdir()
    for name, body in (("python3", STUB_PY), ("bash", STUB_TRIVIAL), ("make", STUB_TRIVIAL)):
        p = stubs / name
        p.write_text(body)
        p.chmod(0o755)
    return tree


def _run_gate(tree: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PATH"] = "%s:%s" % (tree.parent / "bin", env.get("PATH", ""))
    return subprocess.run(["/bin/bash", str(tree / "scripts" / "gate.sh"), "--fast"],
                          cwd=str(tree), env=env, capture_output=True, text=True, timeout=300)


class TestSummaryOnEveryExitPath(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="pdvc-")
        self.tmp = Path(self._tmp.name)
        self.tree = _scratch_tree(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_green_fast_run_prints_the_summary_and_says_the_suite_was_skipped(self):
        r = _run_gate(self.tree)
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, out[-3000:])
        self.assertIn("GATE OK", out)
        lines = [ln for ln in out.splitlines() if ln.startswith("hard: ")]
        self.assertTrue(lines, "no summary line in a GREEN run:\n" + out[-3000:])
        m = SUMMARY_RE.search(lines[-1])
        self.assertIsNotNone(m, "the green summary must count the skipped suite: %r" % lines[-1])
        self.assertEqual(int(m.group(2)), 0, "a green run must report 0 failed")
        self.assertNotIn("FAILED:", out)

    def test_a_manifest_failure_still_prints_the_summary_and_names_the_stage(self):
        # arm (b): make the declared stage RED; the gate then cannot reach its normal tail.
        stubs = self.tree.parent / "bin"
        (stubs / "python3").write_text(STUB_PY_RED)
        r = _run_gate(self.tree)
        out = r.stdout + r.stderr
        self.assertNotEqual(r.returncode, 0, "a red stage must not exit 0:\n" + out[-3000:])
        self.assertIn("MANIFEST FAILED", out, "this arm must exercise the manifest-failure path")
        lines = [ln for ln in out.splitlines() if ln.startswith("hard: ")]
        self.assertTrue(lines, "the manifest-failure path printed NO summary line:\n" + out[-3000:])
        m = SUMMARY_RE.search(lines[-1])
        self.assertIsNotNone(m, "the failing summary must name the skipped suite: %r" % lines[-1])
        self.assertEqual(int(m.group(2)), 1, "the failing run must count its one red stage: %r" % lines[-1])
        # the acceptance says the final status must NAME the failing stage, on THIS path.
        tail = "\n".join(out.splitlines()[-40:])
        self.assertRegex(tail, r"FAILED: .*interposer guard uniqueness",
                         "the manifest path must name the failing stage:\n" + out[-3000:])


if __name__ == "__main__":
    unittest.main()
