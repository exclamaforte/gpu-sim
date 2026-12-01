"""gpu-sim-oui0 review: the shard verdict is a function of EXIT STATUS, and the partition has one owner.

B1 (blocking): the stage used to decide with a regex over the shards' combined stdout. If any shard printed a
TIMEOUT line, it re-ran those rows and, when the re-run passed, exited 0 -- so a shard that died with a
traceback (rc=1, nothing matchable) was discharged by another shard's OK and the stage printed "OK" with a
whole shard's share of the ledger never walked. The reviewer demonstrated it with a stand-in walker: shard A
one TIMEOUT (rc=1) + shard B traceback (rc=1) + re-run OK => STAGE RC=0.

The verdict now lives in scripts/append_only_shard_verdict.py, which the stage calls with each shard's EXIT
STATUS and output file. These tests are the reviewer's shape plus its controls, so the hole cannot reopen by
editing the script's bash: the decision is a program with a table of cases.

N1 (non-blocking): the partition expression was written out twice (DRY plan and walk) and only the DRY copy
was bound. Both now call scripts/append_only_shard_rows.py, which is tested here for a true partition.
"""
import importlib.util
import itertools
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

TIMEOUT_LINE = "FAIL: ledger row 'row_a': TIMEOUT (infrastructure, not a product defect)\n"
TIMEOUT_LINE_2 = "FAIL: ledger row 'row_b': TIMEOUT (infrastructure, not a product defect)\n"
CRASH = "Traceback (most recent call last):\nRuntimeError: shard died silently\n"
OK = "OK: append-only check passed (no unretired losses)\n"
REAL_FAIL = "FAIL: ledger row 'row_z': mutation did not fail (rc=0)\n"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


verdict_mod = _load("shard_verdict", SCRIPTS / "append_only_shard_verdict.py")
rows_mod = _load("shard_rows", SCRIPTS / "append_only_shard_rows.py")


def test_the_reviewers_shape_fails_the_stage():
    """A shard that crashed must not be discharged by another shard's timeout retry."""
    retry, problems = verdict_mod.verdict([(1, 1, TIMEOUT_LINE), (2, 1, CRASH)])
    assert retry == ["row_a"], retry
    assert problems, "the crashed shard was accepted as discharged"
    assert "never walked" in problems[0], problems


def test_a_timeout_on_its_own_is_still_retried():
    """The retry is for contention, and it must still work when NOTHING else failed."""
    retry, problems = verdict_mod.verdict([(1, 1, TIMEOUT_LINE + TIMEOUT_LINE_2), (2, 0, OK)])
    assert retry == ["row_a", "row_b"], retry
    assert problems == [], problems


def test_a_real_failure_in_the_same_shard_is_not_explained_away():
    """A shard whose output holds a TIMEOUT *and* a real FAIL is not retryable."""
    retry, problems = verdict_mod.verdict([(1, 1, TIMEOUT_LINE + REAL_FAIL), (2, 0, OK)])
    assert retry == [], retry
    assert problems, "a TIMEOUT beside a real FAIL was accepted"
    assert "cannot explain" in problems[0], problems


def test_a_crash_with_no_ok_line_is_never_a_pass():
    """rc==0 with no OK line means the walker never said it walked: that is not a discharge."""
    retry, problems = verdict_mod.verdict([(1, 0, "shadow: nothing to do\n")])
    assert retry == [], retry
    assert problems, "rc==0 with no OK line was treated as a discharge"
    assert "without printing" in problems[0], problems


def test_two_clean_shards_are_clean():
    retry, problems = verdict_mod.verdict([(1, 0, OK), (2, 0, OK)])
    assert retry == [], retry
    assert problems == [], problems


def test_the_helper_exit_status_carries_the_verdict(tmp_path):
    """The stage reads this program's exit status, so a problem must be a non-zero exit (not just text)."""
    a = tmp_path / "a.txt"; a.write_text(TIMEOUT_LINE)
    b = tmp_path / "b.txt"; b.write_text(CRASH)
    r = subprocess.run([sys.executable, str(SCRIPTS / "append_only_shard_verdict.py"),
                        "--shard", "1:%s" % a, "--shard", "1:%s" % b],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
    assert "never walked" in r.stderr, r.stderr
    c = tmp_path / "c.txt"; c.write_text(OK)
    r2 = subprocess.run([sys.executable, str(SCRIPTS / "append_only_shard_verdict.py"),
                         "--shard", "1:%s" % a, "--shard", "0:%s" % c],
                        capture_output=True, text=True, timeout=120)
    assert r2.returncode == 0, (r2.returncode, r2.stdout, r2.stderr)
    assert r2.stdout.strip() == "row_a", r2.stdout


def test_the_partition_is_a_true_partition_for_every_shard_count():
    """N1: one expression, and it covers each row exactly once."""
    names = ["row%d" % i for i in range(17)]
    for n in range(1, 8):
        subsets = [rows_mod.shard_rows(i, n, names) for i in range(1, n + 1)]
        flat = list(itertools.chain.from_iterable(subsets))
        assert sorted(flat) == sorted(names), (n, subsets)
        assert len(flat) == len(set(flat)), (n, "a row is walked twice")


def test_the_stage_has_exactly_one_partition_copy():
    """The DRY plan and the walk used to hold separate copies; the test bound only one of them."""
    src = (SCRIPTS / "run_append_only_stage.sh").read_text()
    assert src.count("append_only_shard_rows.py") == 2, (
        "expected the DRY plan and the walk to BOTH call the shared helper, found %d call(s)"
        % src.count("append_only_shard_rows.py"))
    assert "names[i - 1::n]" not in src, "a hand-written partition expression came back into the stage"
