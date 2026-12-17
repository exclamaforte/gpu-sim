"""gpu-sim-e6bf: restore integrity is hash-verified and separated from bound-test failure.

MEASURED 2026-12-10 (gpu-sim-har3 fast probe): the append-only stage reddened
6f9q_collect_ignore with

    FAIL: ledger row '6f9q_collect_ignore': restored target did not pass (rc=1)

while the row passed standalone; the last plant line before the failure was
yq4z_bare_exec_registry editing another file.  The walk compared exit codes of
the post-restore run but kept no before/after SHA-256 of the planted file and no
record of which row's plant was active.  These tests pin the replacement:

  * each plant records the pre-plant SHA-256 (the applier's backup) and the
    mutated SHA-256, and the restore records byte-identity with both hashes;
  * a corrupted/leaked restore is reported as a RESTORE INTEGRITY FAILURE, never
    as "restored target did not pass", and the post-restore test is not run on
    the mutated tree;
  * a genuine bound-test failure after a byte-identical restore stays red and
    its message names the verified restore;
  * a leftover active plant is refused before an unrelated row runs;
  * a whole-tree `pytest --collect-only` row's test run waits for the per-tree
    plant lock, and a lock timeout names the active row/file/hashes.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import append_only_restore as restore_guard  # noqa: E402
import check_append_only as cao  # noqa: E402


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _reset_checker_state():
    cao._RESTORE_STATE["abort"] = None
    cao._LAST_RESTORE = None
    cao._APPLIED_MUTATIONS.clear()
    restore_guard._HELD_LOCKS.clear()


def _git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args],
                       capture_output=True, text=True)
    assert r.returncode == 0, (args, r.stdout, r.stderr)
    return r.stdout.strip()


def _mini_repo(tmp_path, test_source):
    """A smallest git tree check_ledger_test_ids can replay one mutation row in."""
    root = tmp_path / "repo"
    (root / "tests" / "fs2y_ledger.d").mkdir(parents=True)
    (root / "tests" / "test_probe.py").write_text(test_source)
    (root / "target.txt").write_text("ORIGINAL\n")
    (root / "libfakegpu.so").write_bytes(b"")
    (root / ".gitignore").write_text(".lab/\n__pycache__/\n*.pyc\n.pytest_cache/\n")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "e6bf@example.invalid")
    _git(root, "config", "user.name", "e6bf")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "fixture")
    return root


def _probe_row(test="tests/test_probe.py::test_probe"):
    return [{
        "name": "probe",
        "beads": ["gpu-sim-e6bf"],
        "state": "passing",
        "test": test,
        "bound_calls": 1,
        "mutation": "probe_mut",
        "verification": "mutation_plant",
    }]


def _probe_mutation(root):
    path = os.path.join(str(root), "target.txt")
    backup = open(path).read()
    with open(path, "w") as f:
        f.write("MUTATED\n")
    return backup, path


def _run_check(root, row=None):
    rows = row or _probe_row()
    mutations = (({"probe_mut": "e6bf probe"}, {"probe_mut": _probe_mutation}), None)
    _reset_checker_state()
    with mock.patch.object(cao, "_load_mutations", lambda _root: mutations), \
            mock.patch.object(cao, "load_ledger_entries", lambda _root: rows):
        return cao.check_ledger_test_ids(str(root), only_rows={"probe"})


def test_plant_and_restore_record_sha256_hashes_end_to_end(tmp_path, capsys, monkeypatch):
    root = _mini_repo(tmp_path,
                      "from pathlib import Path\n"
                      "ROOT = Path(__file__).resolve().parents[1]\n"
                      "def test_probe():\n"
                      "    assert (ROOT / 'target.txt').read_text() == 'ORIGINAL\\n'\n")
    monkeypatch.setenv("APPENDONLY_SHARD", "2/4")
    errors = _run_check(root)
    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert errors == [], errors
    assert (root / "target.txt").read_text() == "ORIGINAL\n"
    before = _sha("ORIGINAL\n")
    mutated = _sha("MUTATED\n")
    assert (f"row probe [shard 2/4]: plant active on target.txt sha256 "
            f"before={before} mutated={mutated}") in out, out
    assert (f"row probe [shard 2/4]: restore byte-identical file=target.txt "
            f"sha256 before={before} == after={before} byte_identical=True") in out, out


def test_a_corrupted_restore_is_detected_and_reported_as_restore_failure(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    target = root / "target.txt"
    target.write_text("ORIGINAL\n")
    before = _sha("ORIGINAL\n")
    target.write_text("MUTATED\n")  # what a leaked plant leaves behind on disk
    result = restore_guard.verify_restore(str(target), before, True)
    assert result["ok"] is False, result
    assert result["byte_identical"] is False, result
    assert result["before_sha256"] == before
    assert result["after_sha256"] == _sha("MUTATED\n")
    token = restore_guard.acquire_tree_lock(root, row="row_a", shard="2/4")
    try:
        record = restore_guard.record_plant(
            root, "row_a", "2/4", "probe_mut", "ORIGINAL\n", str(target))
        finish = restore_guard.finish_restore(
            root, "row_a", "2/4", "probe_mut", str(target), result, record)
    finally:
        restore_guard.release_tree_lock(token)
    assert finish is not None and finish["ok"] is False
    msg = finish["message"]
    assert "restore integrity failure" in msg, msg
    assert "byte_identical=False" in msg, msg
    assert f"before={before}" in msg, msg
    assert f"after={_sha('MUTATED' + chr(10))}" in msg, msg
    assert "not a bound-test verdict" in msg, msg
    assert "restored target did not pass" not in msg, msg


def test_checker_does_not_blame_the_bound_test_when_restore_corrupts(tmp_path, monkeypatch):
    root = _mini_repo(tmp_path,
                      "from pathlib import Path\n"
                      "ROOT = Path(__file__).resolve().parents[1]\n"
                      "def test_probe():\n"
                      "    assert (ROOT / 'target.txt').read_text() == 'ORIGINAL\\n'\n")
    real_restore = cao._restore_one

    def corrupt_restore(backup, path):
        res = real_restore(backup, path)
        if path is not None:
            with open(path, "a") as f:
                f.write("# corrupted restore\n")
            res = restore_guard.verify_restore(
                path, restore_guard.backup_sha256(backup), backup is not None)
            cao._LAST_RESTORE = res
        return res

    monkeypatch.setattr(cao, "_restore_one", corrupt_restore)
    errors = _run_check(root)
    joined = "\n".join(errors)
    assert len(errors) == 1, errors
    assert "restore integrity failure" in joined, joined
    assert "byte_identical=False" in joined, joined
    assert "restored target did not pass" not in joined, joined
    assert (root / "target.txt").read_text() == "ORIGINAL\n"


def test_genuine_bound_test_failure_stays_red_and_names_byte_identical_restore(tmp_path):
    root = _mini_repo(tmp_path,
                      "def test_probe():\n"
                      "    assert False, 'genuine bound failure'\n")
    errors = _run_check(root)
    joined = "\n".join(errors)
    assert len(errors) == 1, errors
    assert "restored target did not pass (rc=1)" in joined, joined
    assert "restore was byte-identical" in joined, joined
    before = _sha("ORIGINAL\n")
    assert f"before={before} == after={before}" in joined, joined
    assert "restore integrity failure" not in joined, joined


def test_leftover_plant_blocks_an_unrelated_row_without_blaming_its_test(tmp_path):
    root = _mini_repo(tmp_path,
                      "from pathlib import Path\n"
                      "ROOT = Path(__file__).resolve().parents[1]\n"
                      "def test_probe():\n"
                      "    assert (ROOT / 'target.txt').read_text() == 'ORIGINAL\\n'\n")
    target = root / "target.txt"
    target.write_text("MUTATED\n")
    token = restore_guard.acquire_tree_lock(root, row="row_a", shard="2/4")
    try:
        record = restore_guard.record_plant(
            root, "row_a", "2/4", "prior_mut", "ORIGINAL\n", str(target))
    finally:
        restore_guard.release_tree_lock(token)
    before = record["before_sha256"]
    mutated = record["mutated_sha256"]
    called = []
    _reset_checker_state()
    with mock.patch.object(cao, "_load_mutations",
                           lambda _root: (({"probe_mut": "e6bf probe"},
                                          {"probe_mut": _probe_mutation}), None)), \
            mock.patch.object(cao, "load_ledger_entries", lambda _root: _probe_row()), \
            mock.patch.object(cao, "_run_pytest", lambda *a, **k: called.append(a) or None):
        errors = cao.check_ledger_test_ids(str(root), only_rows={"probe"})
    joined = "\n".join(errors)
    assert len(errors) == 1, errors
    assert "leftover plant from row 'row_a'" in joined, joined
    assert "refusing to run an unrelated row" in joined, joined
    assert f"before_sha256='{before}'" in joined, joined
    assert f"mutated_sha256='{mutated}'" in joined, joined
    assert "restored target did not pass" not in joined, joined
    assert called == [], "the unrelated row's test was run on the poisoned tree"


def test_whole_tree_subprocess_run_serializes_against_an_outstanding_plant(tmp_path):
    root = tmp_path / "tree"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_dummy.py").write_text("def test_ok():\n    assert True\n")
    (root / "target.txt").write_text("ORIGINAL\n")
    ready = root / "ready"
    child_code = (
        "import os, sys, time\n"
        "sys.path.insert(0, os.environ['E6BF_SCRIPTS'])\n"
        "import append_only_restore as r\n"
        "root = sys.argv[1]\n"
        "tok = r.acquire_tree_lock(root, row='row_a', shard='2/4')\n"
        "r.record_plant(root, 'row_a', '2/4', 'm', 'ORIGINAL\\n',\n"
        "               os.path.join(root, 'target.txt'))\n"
        "open(os.path.join(root, 'ready'), 'w').write('1')\n"
        "time.sleep(0.6)\n"
        "r.release_tree_lock(tok)\n")
    env = dict(os.environ, E6BF_SCRIPTS=str(SCRIPTS))
    child = subprocess.Popen([sys.executable, "-c", child_code, str(root)],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True)
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists(), "child did not acquire the plant lock"
        t0 = time.monotonic()
        r = cao._run_pytest(
            [sys.executable, "-m", "pytest", "--collect-only", "-q",
             "-p", "no:cacheprovider", "tests"],
            str(root), 30, cao._child_env())
        elapsed = time.monotonic() - t0
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=10)
    assert r.returncode == 0, r.stdout + r.stderr
    assert elapsed >= 0.30, (
        "the whole-tree pytest --collect-only run did not wait for the outstanding "
        "plant: elapsed %.2fs" % elapsed)


def test_lock_timeout_names_the_active_row_file_and_hashes(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    target = root / "target.txt"
    target.write_text("MUTATED\n")
    ready = root / "ready"
    child_code = (
        "import os, sys, time\n"
        "sys.path.insert(0, os.environ['E6BF_SCRIPTS'])\n"
        "import append_only_restore as r\n"
        "root = sys.argv[1]\n"
        "tok = r.acquire_tree_lock(root, row='row_a', shard='2/4')\n"
        "r.record_plant(root, 'row_a', '2/4', 'm', 'ORIGINAL\\n',\n"
        "               os.path.join(root, 'target.txt'))\n"
        "open(os.path.join(root, 'ready'), 'w').write('1')\n"
        "time.sleep(2.0)\n"
        "r.release_tree_lock(tok)\n")
    env = dict(os.environ, E6BF_SCRIPTS=str(SCRIPTS))
    child = subprocess.Popen([sys.executable, "-c", child_code, str(root)],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True)
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists(), "child did not acquire the plant lock"
        with pytest.raises(RuntimeError) as caught:
            restore_guard.acquire_tree_lock(root, row="row_b", shard="1/4", timeout=0.15)
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=10)
        # Ensure this process never accidentally kept a reentrant depth on the tree.
        restore_guard._HELD_LOCKS.pop(os.path.realpath(str(root)), None)
    msg = str(caught.value)
    assert "append-only plant lock timed out" in msg, msg
    assert "row='row_a'" in msg, msg
    assert "file='target.txt'" in msg, msg
    assert f"before_sha256='{_sha('ORIGINAL' + chr(10))}'" in msg, msg
    assert f"mutated_sha256='{_sha('MUTATED' + chr(10))}'" in msg, msg


def test_restore_of_a_created_file_expects_absence(tmp_path):
    path = tmp_path / "created.txt"
    assert restore_guard.verify_restore(str(path), None, False)["ok"] is True
    path.write_text("leaked\n")
    assert restore_guard.verify_restore(str(path), None, False)["ok"] is False
    path.unlink()
    assert restore_guard.verify_restore(str(path), None, False)["byte_identical"] is True


def test_stage_passes_appendonly_shard_to_each_walker():
    src = (ROOT / "scripts" / "run_append_only_stage.sh").read_text()
    shard_line = 'APPENDONLY_SHARD="$i/$shards"'
    assert shard_line in src, "the stage must label each shard walker with its shard id"
    idx = src.index(shard_line)
    window = src[idx:idx + 240]
    assert 'python3 scripts/check_append_only.py --force --rows "$subset"' in window, window
    assert 'APPENDONLY_SHARD="retry/$shards"' in src, "the timed-out retry must keep a shard label too"


def test_audit_lock_and_state_paths_are_not_plant_residue():
    assert restore_guard.is_audit_path(ROOT, ".lab/tmp/appendonly-plant.lock") is True
    assert restore_guard.is_audit_path(ROOT, ".lab/tmp/appendonly-plant-state.json") is True
    assert restore_guard.is_audit_path(ROOT, ".lab/tmp/appendonly-plant-state.json.tmp.123") is True
    assert restore_guard.is_audit_path(ROOT, "scripts/append_only_restore.py") is False


def test_outstanding_plant_clears_stale_record_when_file_matches_preplant(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    target = root / "target.txt"
    target.write_text("ORIGINAL\n")
    target.write_text("MUTATED\n")
    token = restore_guard.acquire_tree_lock(root, row="row_a", shard="2/4")
    try:
        restore_guard.record_plant(root, "row_a", "2/4", "m", "ORIGINAL\n", str(target))
    finally:
        restore_guard.release_tree_lock(token)
    target.write_text("ORIGINAL\n")
    assert restore_guard.outstanding_plant(root) is None, (
        "a stale active record whose file already matches pre-plant bytes must clear")
    state_path = root / ".lab" / "tmp" / "appendonly-plant-state.json"
    state = json.loads(state_path.read_text())
    assert state["active"] is False, state


def test_a_fresh_walk_does_not_inherit_a_prior_walks_abort(tmp_path):
    """Regression for the e6bf gate failure: an aborted walk's global flag made
    a later temp-tree walk return [] and hide a malformed row (observed when
    test_xggi_ledger_metadata_shard ran after this file in the full suite)."""
    cao._RESTORE_STATE["abort"] = "previous_row"
    td = tmp_path / "fresh"
    d = td / "tests" / "fs2y_ledger.d"
    d.mkdir(parents=True)
    (d / "broken.json").write_text(json.dumps(
        {"name": "broken", "state": "passing"}))
    os.symlink(ROOT / "scripts", td / "scripts")
    try:
        errors = cao.check_ledger_test_ids(str(td), only_rows=["no_such_row"])
    finally:
        _reset_checker_state()
    assert len(errors) == 1, errors
    assert "ledger row 'broken': missing 'test' field" in errors[0], errors
