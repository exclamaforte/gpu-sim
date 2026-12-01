"""gpu-sim-o9et: a build that fails through a SHELL HELPER is a build error, not a bite.

plant_verify.non_assertion_failure() is a NEGATIVE classifier: anything it does not name, the append-only
walk counts as "the plant bit". The s2vc fix named a build failure only when the failing command's argv
carried a compiler-ish token, or the output carried a source diagnostic, or make said BUILD FAILED. This
repo builds through helpers (`bash experiments/gpu-sim-m3d.8/build.sh`), so a mutation that breaks the
COMPILER reaches the bound test as `CalledProcessError: Command '['bash', '.../build.sh']'` -- not named,
and with the script's stderr out of pytest's captured output there is no diagnostic either. The row was
then recorded as covered with no assertion anywhere.

These tests call the classifier directly on the shapes it has to separate, including the MIRROR-IMAGE
hazard the s2vc round measured: a fixture's `git` failure must stay unnamed, and a shell-mediated TEST
RUNNER is not a build.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("plant_verify", ROOT / "scripts" / "plant_verify.py")
pv = importlib.util.module_from_spec(_spec)
sys.modules["plant_verify"] = pv
_spec.loader.exec_module(pv)


class _Run:
    """The two fields non_assertion_failure() reads."""

    def __init__(self, stdout="", stderr="", returncode=1):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


def _cpe(argv, tail=" returned non-zero exit status 1."):
    """The line pytest prints when a subprocess call raises."""
    return ("E       subprocess.CalledProcessError: Command '"
            + repr([str(a) for a in argv]) + "'" + tail + "\n")


def _classify(argv):
    return pv.non_assertion_failure(_Run(stdout=_cpe(argv))) or ""


def test_a_build_helper_script_is_named_as_a_build_error():
    """The shape the bead measured: bash <...>/build.sh, no compiler token, no diagnostic in the output."""
    assert "BUILD error" in _classify(["bash", "experiments/gpu-sim-m3d.8/build.sh"]), \
        "a shell-mediated build failure was counted as a bite"


def test_a_shell_that_runs_a_build_script_by_flag_is_named_too():
    assert "BUILD error" in _classify(["bash", "-lc", "./build.sh"]), \
        "the same failure behind a shell flag was counted as a bite"


def test_a_compiler_command_is_still_named():
    assert "BUILD error" in _classify(["gcc", "-shared", "vdev.c"])


def test_a_git_failure_is_still_NOT_named():
    """The mirror-image hazard: condemning every shell-mediated failure would condemn fixture rows."""
    assert _classify(["git", "checkout", "master"]) == "", \
        "a fixture's git failure was condemned as a build error"


def test_a_shell_mediated_TEST_RUNNER_is_not_a_build():
    """`bash run_tests.sh` failing is a different question; naming it a build error would be the mirror."""
    assert _classify(["bash", "run_tests.sh"]) == "", \
        "a shell-mediated test runner was condemned as a build error"


def test_a_source_diagnostic_is_still_named_without_a_compiler_token():
    """The s2vc case that already worked must keep working (no argv evidence, diagnostic present)."""
    run = _Run(stdout="", stderr="vdev.c:12:1: error: 'x' undeclared\n")
    assert "BUILD error" in (pv.non_assertion_failure(run) or "")
