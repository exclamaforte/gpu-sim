"""gpu-sim-so38: the arm asserts each rank's RECORDED exit status, not a file's absence.

MEASURED DEFECT (experiments/gpu-sim-7q3w.3/gpu_arm.sh): rank1 is launched as a
backgrounded subshell that inherits `set -euo pipefail`, so a FAILING run_rank
exits the subshell BEFORE the echo that writes rank1.rc.  The assertion was
`[[ ! -e "$RUN/rank1.rc" ]]`, so that absence read as "rank1 exited 0": a clean
run (file present) was RED and a rank1 CRASH (file never written) was GREEN.
rank0's file was written only on failure, so absence was sound only for rank0 --
the pair was inverted, which is worse than the write race the bead described.

This test does not grep a mirror of the lines: it EXTRACTS the arm's own
launcher and assertion lines (a drift guard fails the test if they move) and
runs them under the same shell options with a stubbed run_rank.  It fails
against the old form in two ways -- the form check names the absence predicate,
and the extraction cannot find `grep -qx`, so no case can pass by luck.

CPU-only, no GPU, no queue: it exercises shell control flow, which is the whole
of what so38 changed.
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ARM = (Path(__file__).resolve().parents[1]
       / "experiments" / "gpu-sim-7q3w.3" / "gpu_arm.sh")

LAUNCH_NEEDLE = 'echo "rank1 rc=$rc" > "$RUN/rank1.rc"'
LAUNCH0_NEEDLE = 'echo "rank0 rc=$rc" > "$RUN/rank0.rc"'
PRED_NEEDLE = "grep -qx 'rank1 rc=0'"


def _one_line(text, needle):
    hits = [ln.strip() for ln in text.splitlines() if needle in ln]
    if not hits:
        raise AssertionError(
            "the arm no longer contains the fixed line for %r; the so38 fix moved and this "
            "test would otherwise measure a shape the arm does not have (gpu-sim-so38)" % needle)
    if len(hits) > 1:
        raise AssertionError("ambiguous extraction: %d lines contain %r" % (len(hits), needle))
    return hits[0]


def _chk_block(text, needle):
    """The arm's two-physical-line chk call starting at the line with `needle`."""
    lines = text.splitlines()
    hits = [i for i, ln in enumerate(lines) if needle in ln and ln.lstrip().startswith("chk ")]
    if len(hits) != 1:
        raise AssertionError(
            "the arm does not contain exactly one chk starting with %r (found %d); the so38 "
            "fix moved and this test would otherwise measure a shape the arm lacks"
            % (needle, len(hits)))
    i = hits[0]
    if not lines[i].rstrip().endswith("\\") or i + 1 >= len(lines):
        raise AssertionError("the chk call for %r is no longer a two-line continuation" % needle)
    return lines[i] + "\n" + lines[i + 1]


def _driver(launch1, launch0, chk0, chk1):
    return "\n".join([
        "set -euo pipefail",
        'RUN="$(mktemp -d "$1/so38-XXXXXX")"',
        "failures=0",
        'chk() { if eval "$1"; then echo "ASSERT ok: $2"; '
        'else echo "ASSERT FAIL: $2"; failures=$((failures+1)); fi; }',
        # The stub: rank1's status is independently settable (acceptance 2).
        'run_rank() { if [ "${1:-}" = "1" ]; then return "${R1_RC:-0}"; fi; return "${R0_RC:-0}"; }',
        launch1,
        "R1=$!",
        launch0,
        'wait "$R1" || true',
        chk0,
        chk1,
        'echo "failures=$failures"',
        'rm -rf "$RUN"',
    ]) + "\n"


class TestRankRcAssertion(unittest.TestCase):
    def test_the_arm_lines_read_the_recorded_code_and_not_absence(self):
        """The form: recorded code asserted, absence predicate gone."""
        arm = ARM.read_text()
        for needle in (LAUNCH_NEEDLE, LAUNCH0_NEEDLE):
            line = _one_line(arm, needle)
            self.assertIn("|| rc=$?", line,
                          "the launcher must record a FAILING rank's status without "
                          "letting `set -e` skip the write: %r" % line)
        for pred in ("grep -qx 'rank0 rc=0'", PRED_NEEDLE):
            _chk_block(arm, pred)
        self.assertNotIn("[[ ! -e", arm,
                         "an absence predicate is back in the arm: absence cannot mean success "
                         "(gpu-sim-so38)")

    def test_the_arms_own_lines_assert_recorded_rc(self):
        """The behaviour: clean green, both-crash red with codes, rank1-alone named alone."""
        text = ARM.read_text()
        driver = _driver(
            _one_line(text, LAUNCH_NEEDLE),
            _one_line(text, LAUNCH0_NEEDLE),
            _chk_block(text, "grep -qx 'rank0 rc=0'"),
            _chk_block(text, PRED_NEEDLE),
        )

        def run(r0, r1):
            with tempfile.TemporaryDirectory(dir=self._tmp) as td:
                return subprocess.run(
                    ["bash", "-c", driver, "so38", td], capture_output=True, text=True,
                    timeout=60, env={"PATH": "/usr/bin:/bin", "R0_RC": str(r0),
                                     "R1_RC": str(r1)})
        clean = run(0, 0)
        self.assertEqual(clean.returncode, 0, clean.stdout + clean.stderr)
        self.assertIn("failures=0", clean.stdout)
        self.assertEqual(clean.stdout.count("ASSERT ok:"), 2, clean.stdout)

        crash = run(1, 1)
        self.assertIn("failures=2", crash.stdout,
                      "a both-ranks crash must report two failures:\n" + crash.stdout)
        self.assertIn("ASSERT FAIL: rank0 exited 0 (recorded: rank0 rc=1)", crash.stdout)
        self.assertIn("ASSERT FAIL: rank1 exited 0 (recorded: rank1 rc=1)", crash.stdout)

        only = run(0, 3)
        self.assertIn("failures=1", only.stdout,
                      "rank1 alone crashing must report EXACTLY one failure:\n" + only.stdout)
        fails = [ln for ln in only.stdout.splitlines() if ln.startswith("ASSERT FAIL:")]
        self.assertEqual(fails, ["ASSERT FAIL: rank1 exited 0 (recorded: rank1 rc=3)"],
                         "the failure must name rank1 and its recorded code, and must not "
                         "implicate rank0: %s" % fails)

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="so38-test-")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
