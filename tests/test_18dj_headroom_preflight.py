"""gpu-sim-18dj (BEHAVIOURAL): the metadata-headroom guard must refuse BEFORE the suite.

Measured at aae46030: scripts/gate.sh ran `run_hard "pytest tests/"` at :258 and the
"fs metadata headroom" stage at :293, so a gate launched with metadata at 94.1% (free
974.52 MiB) spent the whole suite -- whose peak is ~0.542 GiB of metadata, the amount
that killed two gates mid-run -- and only then refused. The protection actually in
force that evening was a human convention, not the gate.

One thing this bead's prose could not know, and it is why the fix is a PREFLIGHT
rather than a moved line: `run_hard` does not abort. It counts a failure and returns
0 (scripts/gate.sh, run_hard), so moving the stage above the suite would leave the
gate running the suite anyway and failing at the end exactly as before. Measured on
main 2c6dfe89, not assumed.

So gate.sh now runs the detector in its preflight section and REFUSES (abort_early)
before the stage loop, and the declared stage stays where it is -- that one is the
post-gate reading, and the declared-vs-executed manifest (gpu-sim-nfxi) counts it.

The arms RUN gate.sh in a scratch git tree with the checkers stubbed (the pattern
tests/test_pdvc_summary_on_every_exit_path.py established). The subject under test is
gate.sh's ordering and refusal, not the detector: the stub decides the probe's exit
status, and the detector's own arithmetic is covered behaviourally by
tests/test_cywp_headroom.py. Both arms run FULL mode, so "the suite did not run" is
observed on the suite stage itself, not inferred from --fast skipping it.

  (a) probe FAILS  -> rc!=0, "GATE ABORTED" names the headroom, the stage-loop header
      never printed, and the suite stage never appears;
  (b) probe PASSES -> the SAME command rc=0, "GATE OK", the stage-loop header printed,
      the suite stage runs and passes, and the declared headroom stage still runs
      (its name appears twice: once in the preflight, once as a stage).
Arm (b) is arm (a)'s negative control: a gate that refused unconditionally would pass
(a) and fail (b).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL_PY = sys.executable
SUITE_STAGE = "pytest tests/"

# The stub decides the headroom probe's exit status through STUB_HEADROOM_RC and
# passes every other checker; the two helpers whose OUTPUT is asserted run for real.
STUB_PY = """#!/bin/sh
case "$*" in
  *check_fs_headroom.py*)
    if [ "${STUB_HEADROOM_RC:-0}" = "0" ]; then
      echo "fs metadata headroom OK: simulated (128 MiB/16 GiB, stub)"
      exit 0
    fi
    echo "FS METADATA HEADROOM: FAIL -- simulated full metadata block group (stub)"
    exit 1
    ;;
  *scripts/gate_coverage.py*|*scripts/gate_manifest.py*)
    exec %(py)s "$@" ;;
esac
exit 0
""" % {"py": REAL_PY}

STUB_TRIVIAL = "#!/bin/sh\nexit 0\n"


def _scratch_tree(tmp):
    """A git tree holding the real gate.sh plus the two real helpers its output needs."""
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


def _run_gate(tree, headroom_rc):
    """Run the REAL scripts/gate.sh in FULL mode (no --fast), probe forced to headroom_rc."""
    env = dict(os.environ)
    env["PATH"] = "%s:%s" % (tree.parent / "bin", env.get("PATH", ""))
    env["STUB_HEADROOM_RC"] = str(headroom_rc)
    return subprocess.run(["/bin/bash", str(tree / "scripts" / "gate.sh")],
                          cwd=str(tree), env=env, capture_output=True, text=True, timeout=300)


class TestHeadroomRefusesBeforeTheSuite(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="18dj-")
        self.tmp = Path(self._tmp.name)
        self.tree = _scratch_tree(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_failing_headroom_refuses_before_the_stage_loop(self):
        """Arm (a): the doomed gate must not spend the suite it cannot finish."""
        r = _run_gate(self.tree, 1)
        out = r.stdout + r.stderr
        self.assertNotEqual(r.returncode, 0, "a refused gate must not exit 0:\n" + out[-3000:])
        self.assertIn("FS METADATA HEADROOM: FAIL", out,
                      "this arm must exercise the failing probe:\n" + out[-3000:])
        self.assertIn("GATE ABORTED", out, "the gate did not refuse:\n" + out[-3000:])
        self.assertIn("fs metadata headroom", out,
                      "the refusal must NAME the guard that refused:\n" + out[-3000:])
        self.assertNotIn("=== gpu-sim gates", out,
                         "the stage loop STARTED: a refusal must happen before it:\n" + out[-3000:])
        self.assertNotIn(SUITE_STAGE, out,
                         "the suite stage ran under a failing headroom guard:\n" + out[-3000:])
        self.assertIn("hard: 0 passed, 0 failed, 0 skipped (no stage ran", out,
                      "a refusal before the stage loop still owes the reader a status line:\n"
                      + out[-3000:])

    def test_a_passing_headroom_runs_the_suite_and_the_declared_stage(self):
        """Arm (b): negative control -- the refusal is keyed to the probe, not to being a gate."""
        r = _run_gate(self.tree, 0)
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, "a healthy box must NOT be refused:\n" + out[-3000:])
        self.assertIn("GATE OK", out, out[-3000:])
        self.assertNotIn("GATE ABORTED", out,
                         "the gate refused although the probe passed:\n" + out[-3000:])
        self.assertIn("=== gpu-sim gates", out, "the stage loop never started:\n" + out[-3000:])
        self.assertRegex(out, r"(?m)^pytest tests/\s+PASS$",
                         "the suite stage must run and pass when the preflight passes:\n"
                         + out[-3000:])
        # the declared stage keeps running (nfxi's declared/executed manifest counts it):
        # two mentions = the preflight line and the stage line.
        self.assertGreaterEqual(
            out.count("fs metadata headroom"), 2,
            "the declared 'fs metadata headroom' stage must still run:\n" + out[-3000:])

    def test_the_preflight_is_wired_before_the_suite_in_the_gate_source(self):
        """The source order the behaviour above rests on, independent of the stubs."""
        src = (ROOT / "scripts" / "gate.sh").read_text()
        pre = src.index("if ! python3 scripts/check_fs_headroom.py; then")
        suite = src.index('run_hard "%s"' % SUITE_STAGE)
        self.assertLess(pre, suite,
                        "the headroom preflight must come before the suite stage")
        self.assertIn('run_hard "fs metadata headroom" python3 scripts/check_fs_headroom.py', src,
                      "the DECLARED stage must stay: the manifest counts it (gpu-sim-nfxi)")


if __name__ == "__main__":
    unittest.main()
