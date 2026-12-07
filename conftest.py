"""Repo-wide pytest configuration (gpu-sim-6gu).

Registers a 'slow' marker and enforces a per-test wall-clock guard so no
test can hang the suite the way test_overfit_111 used to.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest


# gpu-sim-x1v: refuse to run tests against a stale libfakegpu.so
REPO = Path(__file__).resolve().parent

# gpu-sim-6f9q: experiments/* contains scripts whose names match test_*.py but
# which are standalone programs (they call sys.exit at import). Keep pytest from
# collecting them; they are run directly, not via the suite.
collect_ignore_glob = ["experiments/*"]
sys.path.insert(0, str(REPO))

# gpu-sim-1upd: redirect bytecode cache to a gitignored project-local tree so
# nothing lands under experiments/ (the lab's untracked-path guard would
# otherwise flag gitignored __pycache__ dirs as untracked). Subprocesses inherit
# via os.environ.setdefault. Set before conftest's own imports for tidiness.
_PYCACHE_DIR = REPO / ".lab" / "tmp" / "pycache"
_PYCACHE_DIR.mkdir(parents=True, exist_ok=True)
sys.pycache_prefix = str(_PYCACHE_DIR)
os.environ.setdefault("PYTHONPYCACHEPREFIX", str(_PYCACHE_DIR))

from scripts import suite_lanes as lanes
from scripts.check_libfakegpu_fresh import assert_fresh


def _git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args],
                          capture_output=True, text=True)


def _enclosing_repo(path):
    """The repository containing `path`, or None (GIT_CEILING_DIRECTORIES removed: a ceiling
    HIDES an enclosing repository, and hiding is how a fixture comes to think it is alone)."""
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"],
                       capture_output=True, text=True,
                       env={k: v for k, v in os.environ.items()
                            if k != "GIT_CEILING_DIRECTORIES"})
    top = r.stdout.strip()
    return top if r.returncode == 0 and top else None


def _refnames():
    """The repository's ref names as a set: what a leaked fixture changes (it CREATES a branch
    such as lab/plant) without any legitimate land touching it."""
    out = _git("for-each-ref", "--format=%(refname)").stdout
    return {ln.strip() for ln in out.splitlines() if ln.strip()}


def _refuse_tempdir_inside_a_repo():
    """gpu-sim-89mu: a temp dir inside a work tree is NOT isolated.

    `git -C <subdir>` resolves to the repository that CONTAINS it, so every tempfile-based
    "clean copy" the suite builds under an in-repo TMPDIR is a window onto the real repo:
    `git show main:path` there reads the LAB's main. Measured both directions (2026-12-07):
    the same arm FAILED with TMPDIR=/tmp and PASSED with TMPDIR=<tree>/.lab/tmp -- the green
    was BORROWED. The daemon sets TMPDIR to <repo>/.lab/tmp/<role>, so this is the default
    environment, not an exotic one.

    Refusing here makes the class unrepresentable for EVERY fixture that uses tmp_path, in one
    place, and it checks the PROPERTY rather than trusting the environment. The remedy is in
    the message: scripts/gate_tmpdir.py picks and proves a directory outside every work tree.

    CALLED FOR AN EXECUTING SESSION ONLY (gpu-sim-89mu): --collect-only runs no test and no
    fixture, so there is no scratch to protect and nothing to borrow. See pytest_configure.
    """
    import tempfile
    td = Path(tempfile.gettempdir()).resolve()
    enc = _enclosing_repo(td)
    if enc:
        raise pytest.UsageError(
            "gpu-sim-89mu: TMPDIR=%s is INSIDE the repository at %s. A temp dir there is not "
            "isolated -- `git -C <subdir>` resolves to the repo that contains it, so a fixture "
            "that builds a 'clean copy' under it can read and MOVE the real refs (that is how "
            "qseq moved main on 2026-12-07, and how an arm passed by borrowing). Re-run with a "
            "temp dir outside every work tree: `export TMPDIR=$(python3 scripts/gate_tmpdir.py)`."
            % (td, enc))


def pytest_configure(config):
    assert_fresh()
    # gpu-sim-89mu: --collect-only EXECUTES NOTHING (no test body, no fixture), so it cannot
    # build a scratch tree under the ambient TMPDIR and cannot borrow the repository. The
    # pre-submit asks pytest to COLLECT a branch's new test file with the daemon's inherited
    # TMPDIR (which is inside the repo), and a refusal here was read as a fact about the
    # BRANCH: "collected 0 tests in tests/test_89mu_tmpdir_isolation.py: not evidence".
    # Exemption limited to collection; pytest_runtest_setup keeps enforcing the property for
    # every test that actually runs.
    if not getattr(config.option, "collectonly", False):
        _refuse_tempdir_inside_a_repo()
    # gpu-sim-ztree: a test once ran `git checkout -b` + `git commit` in the MAIN tree and
    # left the whole repository checked out on a test branch (taking master's HEAD with
    # it). Record which branch/commit the suite started on so the session can be checked
    # afterwards -- and warn loudly if the suite is launched from a detached HEAD, which is
    # how the hijack went unnoticed.
    top = _git("rev-parse", "--show-toplevel").stdout.strip()
    if top and os.path.realpath(top) == os.path.realpath(str(REPO)):
        # record the starting tree state so residue can be REPORTED at the end;
        # never restore it (gpu-sim-zsd3).
        config._dirty_at_start = _dirty_paths()
        config._start_branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        config._start_commit = _git("rev-parse", "HEAD").stdout.strip()
        # gpu-sim-89mu: the refs are SHARED by every worktree, so a fixture that resolves to
        # this repository can move the trunk for all of them (it did: qseq's plant force-moved
        # main on 2026-12-07). Snapshot the ref NAME SET and main's tip; session end enforces
        # that no ref appeared or disappeared and that main only moved FORWARD (a land).
        config._start_refnames = _refnames()
        config._start_main = _git("rev-parse", "refs/heads/main").stdout.strip()
        if config._start_branch == "HEAD":
            print("\n[conftest] WARNING: pytest is running on a DETACHED HEAD. If the suite "
                  "finishes on a different branch than it started, a test mutated the shared "
                  "repository (see gpu-sim-ztree).", file=sys.stderr)
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with -m 'not slow')")
    config.addinivalue_line("markers", "multiproc: marks tests that spawn multiple processes (skip under contention)")


_CHECKED_TMPDIRS = set()


def pytest_runtest_setup(item):
    """Re-check the property for EVERY test, not only at session start (gpu-sim-89mu).

    A test may override TMPDIR in-process before creating its tmp trees, and pytest's own
    basetemp is realpath'd once. Re-checking here (once per distinct value: the call is a
    ~2 ms `git rev-parse`) means no fixture can be built under a borrowed TMPDIR even if the
    environment changed after configure.
    """
    import tempfile
    td = str(Path(tempfile.gettempdir()).resolve())
    if td in _CHECKED_TMPDIRS:
        return
    enc = _enclosing_repo(td)
    if enc:
        raise pytest.UsageError(
            "gpu-sim-89mu: TMPDIR=%s is INSIDE the repository at %s -- a fixture built there "
            "can read and move the real refs (qseq moved main this way on 2026-12-07). "
            "Remedy: export TMPDIR=$(python3 scripts/gate_tmpdir.py)" % (td, enc))
    _CHECKED_TMPDIRS.add(td)


def pytest_collection_modifyitems(config, items):
    """gpu-sim-fwc6: the FAST lane deselects slow-marked tests; the full lane keeps them.

    The rule, the threshold and the measured list are in scripts/suite_lanes.py and
    experiments/gpu-sim-fwc6/: a test is marked slow when its MEASURED wall time is at
    or above the threshold, so the gate stops paying for it on every submission while
    GPUSIM_FULL_SUITE=1 still runs every test. The count is reported at session end.
    """
    config._slow_lane_deselected = lanes.deselect_slow(config, items)



# Default wall budget for one test. gpu-sim-kme7: a test whose LEGITIMATE workload is bigger than this
# gets a measured override below instead of a blanket raise -- the default keeps catching hangs.
PER_TEST_BUDGET_S = 300

# Overrides keyed by test FUNCTION name (not nodeid, which carries parameters and is unstable when a test
# gains or loses one). Every entry states WHY and the measurement behind it; tests/test_kme7_per_test_
# budget.py refuses a budget below the measurement it records, and refuses an entry whose test does not
# exist, so this table cannot rot into a silent blanket exemption (gpu-sim-kme7).
PER_TEST_BUDGET_OVERRIDES = {
    # The e2lf test runs the FULL append-only walk (~113 ledger rows, one of them a real 2-rank
    # collective through gpqueue). Cold-tree measurements (disposable worktree, no GPU, 2026-12-01):
    # main 6f5c414a stage alone 358 s; ueel's tip 1ed0f336 347 s; the TEST is that stage plus its
    # induced-violation worktree setup. The hqxw row also spends ~60 s on a systematically failing first
    # attempt and a retry under load (10 of 10 observed batches: the reviewer's five plus five from this
    # branch's own artifact runs), which is queue latency, not import cost.
    # 1200 s is 3.3x the cold measurement and deliberately ABOVE the test's own 900 s subprocess timeout,
    # so a genuinely stuck walk is reported by the walk's timeout (which names itself) and not by this
    # alarm (which could only say "budget exceeded").
    "test_stage_fails_on_induced_violation_and_leaves_no_worktree": 1200,
    # The NEGATIVE-CONTROL arm for the dirty-worktree refusal (hkro, reviewer ruling 2026-12-06) runs
    # the FULL production fast gate: that is the only way to prove the guard stays silent on a
    # non-ignored .lab file AND the record keeps its real stage count. Measured in this worktree at
    # tip 7f33d914 (2026-12-06): gate.sh --fast took 679 s wall (19:27:25 -> 19:38:44, under the lab's
    # usual load). 1200 s is 1.8x that and stays ABOVE the arm's own 900 s subprocess timeout, so a
    # genuinely stuck gate is named by that timeout and not by this alarm.
    "test_a_non_ignored_lab_file_does_not_abort_the_gate": 1200,
}


def _budget_for(item):
    """The wall budget (seconds) for one collected test item."""
    forced = os.environ.get("LAB_PER_TEST_BUDGET_S")
    if forced:
        return int(forced)
    return PER_TEST_BUDGET_OVERRIDES.get(getattr(item, "name", ""), PER_TEST_BUDGET_S)


def _handler(signum, frame):
    # gpu-sim-mi5v: a budget hit must not read as a product defect. Without this
    # marker the traceback of a slow test was indistinguishable from a real
    # failure ("unretired deletion ... TimeoutError"), and main went red on a
    # test that passes on an idle box.
    budget = _CURRENT_BUDGET[0]
    print(f"\nTEST TIMEOUT (infrastructure, not a product defect): "
          f"per-test wall budget {budget}s exceeded", file=sys.stderr)
    raise TimeoutError("per-test wall budget exceeded (%ds)" % budget)


_CURRENT_BUDGET = [PER_TEST_BUDGET_S]

# gpu-sim-fwc6: wall time this session spent inside each test, for the lane REPORT at
# session end. Report-only by design: on a shared box a wall-time trip cannot tell a
# slower test from a busy neighbour, so it never decides pass/fail (gpu-sim-kme7).
_SESSION_WALLS = {}


@pytest.fixture(autouse=True)
def _per_test_timeout(request):
    budget = _budget_for(request.node)
    _CURRENT_BUDGET[0] = budget
    signal.signal(signal.SIGALRM, _handler)
    signal.alarm(budget)
    started = time.monotonic()
    yield
    signal.alarm(0)
    _SESSION_WALLS[request.node.nodeid] = time.monotonic() - started


def _dirty_paths():
    """Paths `git status --porcelain` reports, relative to the repo root."""
    out = _git("status", "--porcelain")
    paths = set()
    for line in out.stdout.splitlines():
        if len(line) < 4:
            continue
        p = line[3:].strip()
        if " -> " in p:
            p = p.split(" -> ", 1)[1]
        paths.add(p.strip('"'))
    return paths


def _report_pollution(nodeid, leaked, tracked_modified, phase):
    """Name the polluter loudly. Never repairs anything (gpu-sim-zsd3)."""
    parts = list(tracked_modified) + [p for p in leaked if p not in tracked_modified]
    print(f"\n[conftest] TREE POLLUTION ({phase}): {nodeid} left {sorted(parts)}; "
          f"NOT restored -- restoring from HEAD reverts uncommitted work, which is "
          f"how this fixture reverted a real fix mid-run (gpu-sim-zsd3). The tree is "
          f"dirty now; later failures may be consequences rather than causes.",
          file=sys.stderr)


@pytest.fixture(autouse=True)
def _tree_janitor(request):
    """DETECT -- never repair -- tracked files a test left modified (gpu-sim-zsd3).

    History matters here, because the obvious implementation is the wrong one.
    This fixture used to put the tree back: it restored tracked files from HEAD
    and unlinked plant/temp debris, to stop an interrupted plant test's payload
    (gbt_mae=999 in a metrics file, a missing fact block in model_facts.json)
    from being inherited by later tests and committed by the gate.

    That repair was itself destructive. It cannot tell a payload left by a
    crashed test from UNCOMMITTED WORK, and on 2026-11-08 it reverted a real fix
    in progress: a test then failed on the very field being corrected, and
    passed afterwards testing reverted content. The branch under review had made
    it worse -- restoring a fixed target list from pytest_configure,
    pytest_sessionfinish, SIGTERM/SIGINT handlers and atexit, so ANY exit
    (including a kill) rewrote files that a human was editing.

    Upstream plant cleanup now happens OUTSIDE the tree (the plants are created
    and removed by the harness, not by a test that can be interrupted), so the
    repair is obsolete as well as unsafe.

    Ruling: report the node id and the paths, loudly; never write, never unlink,
    never git-restore. Residue that nobody names is the failure mode this exists
    to prevent -- residue that the fixture deletes is a worse one.
    """
    if os.environ.get("LAB_NO_TREE_JANITOR"):
        yield
        return
    before = _dirty_paths()
    yield
    leaked = _dirty_paths() - before
    if not leaked:
        return
    tracked_modified = []
    for rel in sorted(leaked):
        # a modified TRACKED file can be swept into a commit: that is the
        # dangerous residue, and it fails the polluting test so it cannot be
        # inherited silently.
        if _git("ls-files", "--error-unmatch", rel).returncode == 0:
            tracked_modified.append(rel)
    _report_pollution(request.node.nodeid, leaked, tracked_modified, "test-end")
    if tracked_modified:
        pytest.fail(
            f"test left tracked file(s) modified: {sorted(tracked_modified)} "
            f"(gpu-sim-zsd3). Restore them in a finally block or use a scratch "
            f"worktree; the fixture will NOT restore them for you, because that "
            f"would also revert uncommitted work.",
            pytrace=False,
        )


def _report_lanes(session):
    """gpu-sim-fwc6: print which lane ran, and what this run measured over the threshold.

    Report-only: the lane DECISION comes from the committed measurement
    (experiments/gpu-sim-fwc6/), never from this run's wall times, and this run never
    fails on a timing number (gpu-sim-kme7: a busy neighbour is not a product defect).
    """
    if lanes.full_suite_requested():
        print("\n[conftest] suite lane: FULL (slow-marked tests included)")
    else:
        dropped = getattr(session.config, "_slow_lane_deselected", 0)
        print(f"\n[conftest] suite lane: fast -- {dropped} slow-marked item(s) deselected; "
              f"GPUSIM_FULL_SUITE=1 runs every test")
    over = lanes.report_over_threshold(_SESSION_WALLS)
    if over:
        print("[conftest] at/over the %.0fs slow-lane threshold in THIS run (report only):"
              % lanes.SLOW_LANE_THRESHOLD_S)
        for wall, nodeid in over[:20]:
            print("    %7.1fs  %s" % (wall, nodeid))
    print("[conftest] per-test wall total %.1fs over %d tests; fast-lane budget %.0fs"
          % (sum(_SESSION_WALLS.values()), len(_SESSION_WALLS),
             lanes.FAST_LANE_BUDGET_S))


def pytest_sessionfinish(session, exitstatus):
    """Fail loudly if the suite left the repository somewhere else than it found it."""
    _report_lanes(session)
    start_branch = getattr(session.config, "_start_branch", None)
    if not start_branch:
        return                      # not the main tree (a scratch worktree): nothing to guard
    now_branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    now_commit = _git("rev-parse", "HEAD").stdout.strip()
    if now_branch != start_branch:
        session.exitstatus = 1       # make the suite FAIL, not just complain
        print(f"\n[conftest] ERROR: the suite moved HEAD from {start_branch!r} to "
              f"{now_branch!r}. Tests must not mutate the shared repository; use a scratch "
              f"git worktree (see tests/test_verify_committed_run.py).", file=sys.stderr)
    if start_branch and hasattr(session.config, "_start_refnames"):
        started_names = session.config._start_refnames
        now_names = _refnames()
        added, removed = sorted(now_names - started_names), sorted(started_names - now_names)
        if added or removed:
            session.exitstatus = 1
            print(f"\n[conftest] ERROR: the suite changed the repository's REF SET "
                  f"(added {added}, removed {removed}). Refs are shared with every worktree; a "
                  f"fixture that resolves to this repository must build its own (gpu-sim-89mu, "
                  f"gpu-sim-qnz9).", file=sys.stderr)
        start_main = session.config._start_main
        now_main = _git("rev-parse", "refs/heads/main").stdout.strip()
        if start_main and now_main and now_main != start_main:
            fwd = _git("merge-base", "--is-ancestor", start_main, now_main)
            if fwd.returncode != 0:
                session.exitstatus = 1
                print(f"\n[conftest] ERROR: refs/heads/main moved from {start_main[:8]} to "
                      f"{now_main[:8]} but the old tip is NOT an ancestor of the new one: that is "
                      f"a forced ref move, not a land (gpu-sim-89mu, gpu-sim-qnz9).",
                      file=sys.stderr)
    _report_session_pollution(session)


def _report_session_pollution(session):
    """REPORT residue at session end; never repair it (gpu-sim-zsd3).

    The old session-end hook restored HEAD content into the working tree, so a
    killed run or a SIGTERM rewrote files an author was editing. Reporting
    cannot lose work; restoring can.
    """
    before = getattr(session.config, "_dirty_at_start", None)
    if before is None:
        return
    leaked = _dirty_paths() - before
    if leaked:
        _report_pollution("<session>", leaked, [], "session-end")
