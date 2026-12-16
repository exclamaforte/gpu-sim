"""gpu-sim-89mu: a temp dir inside the repo is NOT isolated, and the suite must not pretend it is.

MEASURED BOTH DIRECTIONS (reviewer, 2026-12-07T12:53Z, gpu-sim-qseq at 4502404a):
    TMPDIR=/tmp            -> the declared-set arm FAILED 3/3 ("not a git repository")
    TMPDIR=<tree>/.lab/tmp -> the same arm PASSED 3/3
The passing direction passed because the copy was inside the repository and `git -C <copy> show
main:` walked up to the LAB's main. The daemon sets TMPDIR to <repo>/.lab/tmp/<role>, so that
was the default environment: a gate there would have been GREEN on an arm that is RED on a clean
box. The green was BORROWED.

These arms pin the fix from both ends:
 1. the gate's scratch directory is outside every work tree, and it says so;
 2. the borrow is DEMONSTRATED when isolation is removed (the negative control -- without it
    nobody can tell the guard is doing anything);
 3. the suite REFUSES TO RUN when TMPDIR resolves to a repository, while --collect-only
    (which executes nothing) is allowed to collect -- the pre-submit collects a branch's new
    test file with the daemon's inherited TMPDIR, so a refusal there is reported as a fact
    about the BRANCH ("collected 0 tests: not evidence").
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
MODULE = "tests/test_89mu_tmpdir_isolation.py"
# The three arms, by function name: the collection half asserts every one is listed, so a
# module that silently stopped collecting an arm cannot pass this file.
ARM_TESTS = (
    "test_the_gate_scratch_dir_is_outside_every_work_tree_and_says_so",
    "test_a_copy_inside_the_repo_borrows_the_real_refs_and_outside_it_cannot",
    "test_a_callers_git_ceiling_cannot_turn_the_borrow_control_into_a_product_failure",
    "test_the_suite_refuses_to_run_when_tmpdir_is_inside_the_repo",
)


def _clean_env(**overrides):
    """Mirror scripts/gate_tmpdir.py's CLEAN_ENV: a caller's GIT_CEILING_DIRECTORIES
    hides an enclosing repository from git discovery, so a git probe meant to test
    the product must not inherit it (gpu-sim-f9fa)."""
    env = {k: v for k, v in os.environ.items() if k != "GIT_CEILING_DIRECTORIES"}
    env.update(overrides)
    return env


def _git(cwd, *args, env=None):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True,
                          env=_clean_env() if env is None else env)


def test_the_gate_scratch_dir_is_outside_every_work_tree_and_says_so():
    out = subprocess.run([sys.executable, "scripts/gate_tmpdir.py"], cwd=str(REPO),
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-800:]
    d = Path(out.stdout.strip())
    try:
        assert d.is_dir()
        r = _git(d, "rev-parse", "--show-toplevel")
        assert r.returncode != 0 and not r.stdout.strip(), (
            "the gate's scratch dir resolves to a repository (%r): every tempfile copy made "
            "there can read the real refs" % (r.stdout.strip() or r.stderr.strip()))
        desc = subprocess.run([sys.executable, "scripts/gate_tmpdir.py", "--describe", str(d)],
                              cwd=str(REPO), capture_output=True, text=True, timeout=120)
        assert "outside every work tree" in desc.stdout, desc.stdout
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_a_copy_inside_the_repo_borrows_the_real_refs_and_outside_it_cannot(tmp_path):
    """THE NEGATIVE CONTROL: the borrow is real, and removing the isolation demonstrates it.

    With a temp dir inside the repo, `git -C <dir> show main:...` reads the LAB's main -- the
    exact operation qseq's arm used and the one that moved the trunk. Outside the repo the same
    command must fail. If this arm ever stops borrowing, the guard is not doing anything.

    Probes run under _clean_env(), the same GIT_CEILING_DIRECTORIES-stripping environment
    scripts/gate_tmpdir.py uses (gpu-sim-f9fa): a caller's ceiling can make git refuse to walk
    up to the real repo, which is an environment fact, not a product failure.
    """
    inside = REPO / ".lab" / "tmp" / "89mu-borrow"
    inside.mkdir(parents=True, exist_ok=True)
    try:
        borrowed = _git(inside, "show", "main:scripts/gate.sh")
        assert borrowed.returncode == 0 and borrowed.stdout.strip(), (
            "the in-repo copy did NOT borrow main -- then where is this test's control?")
        outside = tmp_path / "copy"
        outside.mkdir()
        isolated = _git(outside, "show", "main:scripts/gate.sh")
        assert isolated.returncode != 0, (
            "the same command SUCCEEDED outside the repo, so this tmp dir is not isolated "
            "either (TMPDIR inside the repo?) -- check tempfile.gettempdir()")
    finally:
        shutil.rmtree(inside, ignore_errors=True)


def test_a_callers_git_ceiling_cannot_turn_the_borrow_control_into_a_product_failure():
    """gpu-sim-f9fa negative control, both ceiling directions.

    * A ceiling above the repo still lets git find the repo: the in-repo copy borrows main (rc 0).
    * A ceiling at the copy's ancestor (.lab/tmp, like the worker's GIT_CEILING_DIRECTORIES)
      makes a RAW git probe fail with 'not a git repository'. That is the caller's config, not
      a product failure: the test's own probe strips the ceiling just as the product does, and
      running this file's borrow arm under that ceiling must PASS rather than report red.
    """
    inside = REPO / ".lab" / "tmp" / "89mu-borrow"
    inside.mkdir(parents=True, exist_ok=True)
    try:
        containing = _clean_env(GIT_CEILING_DIRECTORIES=str(REPO.parent))
        raw_containing = _git(inside, "show", "main:scripts/gate.sh", env=containing)
        assert raw_containing.returncode == 0 and raw_containing.stdout.strip(), (
            "a ceiling containing the real repo must still let the copy borrow main: %r"
            % (raw_containing.stderr or raw_containing.stdout)[-800:])

        excluding_path = str(REPO / ".lab" / "tmp")
        excluding = _clean_env(GIT_CEILING_DIRECTORIES=excluding_path)
        raw_excluding = _git(inside, "show", "main:scripts/gate.sh", env=excluding)
        assert raw_excluding.returncode != 0, (
            "the excluding ceiling did not block raw git discovery; the negative control "
            "would be vacuous: stdout=%r" % raw_excluding.stdout[:200])

        with mock.patch.dict(os.environ, {"GIT_CEILING_DIRECTORIES": excluding_path}):
            neutralized = _git(inside, "show", "main:scripts/gate.sh")
        assert neutralized.returncode == 0 and neutralized.stdout.strip(), (
            "the test's own probe inherited the caller's ceiling and failed like a product "
            "failure: %r" % (neutralized.stderr or neutralized.stdout)[-800:])

        env = dict(os.environ, GIT_CEILING_DIRECTORIES=excluding_path)
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "%s::%s" % (
                MODULE, "test_a_copy_inside_the_repo_borrows_the_real_refs_and_outside_it_cannot"),
             "-q", "-p", "no:cacheprovider"],
            cwd=str(REPO), env=env, capture_output=True, text=True, timeout=300)
        both = run.stdout + run.stderr
        assert run.returncode == 0, (
            "the borrow arm reported a product failure under an excluding caller ceiling "
            "(gpu-sim-f9fa): %s" % both[-1500:])
    finally:
        shutil.rmtree(inside, ignore_errors=True)


def test_the_suite_refuses_to_run_when_tmpdir_is_inside_the_repo():
    """TWO HALVES OF ONE CONTRACT (gpu-sim-89mu):

      * --collect-only EXECUTES NOTHING -- no test body, no fixture -- so it must be ALLOWED
        under an in-repo TMPDIR. The pre-submit collects a branch's new test file with the
        daemon's inherited TMPDIR to decide whether it has tests at all; refusing there was
        reported as "collected 0 tests in ...: not evidence", a claim about the BRANCH made
        by the checker's environment.
      * RUNNING a test must still refuse before setup: that is where a fixture could build its
        "clean copy" under a borrowed TMPDIR, and the refusal names the reason and the remedy.
    """
    inside = REPO / ".lab" / "tmp" / "89mu-inside"
    inside.mkdir(parents=True, exist_ok=True)
    try:
        env = dict(os.environ, TMPDIR=str(inside), TEMP=str(inside), TMP=str(inside))
        collect = subprocess.run([sys.executable, "-m", "pytest", MODULE,
                                  "--collect-only", "-q"],
                                 cwd=str(REPO), env=env, capture_output=True, text=True,
                                 timeout=300)
        cboth = collect.stdout + collect.stderr
        assert collect.returncode == 0, (
            "collection was REFUSED -- but --collect-only executes nothing, so there is no "
            "scratch to protect: " + cboth[-1500:])
        assert "INSIDE the repository" not in cboth, cboth[-1500:]
        for name in ARM_TESTS:
            assert name in cboth, (
                "the collection did not list %s (so the pre-submit would read this file as "
                "empty): %r" % (name, cboth[-1500:]))
        r = subprocess.run([sys.executable, "-m", "pytest", "%s::%s" % (MODULE, ARM_TESTS[0]),
                            "-q", "-p", "no:cacheprovider"],
                           cwd=str(REPO), env=env, capture_output=True, text=True, timeout=300)
        both = r.stdout + r.stderr
        assert r.returncode != 0, (
            "pytest RAN with TMPDIR inside the repository; the session guard did not fire")
        assert "gpu-sim-89mu" in both and "INSIDE the repository" in both, both[-1500:]
    finally:
        shutil.rmtree(inside, ignore_errors=True)
