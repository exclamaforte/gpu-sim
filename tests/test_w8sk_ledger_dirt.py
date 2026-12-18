"""gpu-sim-w8sk: ledger test enumerations ignore untracked files in tests/fs2y_ledger.d.

The defect: tests/test_append_only.py::TestLedgerNodeIds::test_ledger_node_ids_resolve
failed on a stray untracked row-shaped json in the main tree (sync_dirty_into carried
it into the disposable worktree, and --resolve-node-ids failed on its unresolvable
node at the schema assertion), and tests/test_ledger_node_ids.py globbed the ledger
directory directly. A clean disposable worktree at the same commit passed.

The fix keeps the production loader unchanged and makes the ledger TEST enumerations
git-tracked only:
  * scripts/ledger_rows.tracked_row_paths() asks `git ls-files` and keeps the flat
    tests/fs2y_ledger.d/<name>.json rule (is_row_path);
  * the disposable-worktree dirty sync (tests/test_append_only.py) no longer copies
    ROOT's untracked tests/fs2y_ledger.d/*.json, while plant shards written INSIDE
    the disposable tree after the sync still resolve.

All arms build throwaway git repos and worktrees under .lab/tmp; they never read or
touch the real ROOT's ledger directory or live bd.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import ledger_rows  # noqa: E402
from tests import test_append_only  # noqa: E402
from tests import test_ledger_node_ids  # noqa: E402

TRACKED_REL = "tests/fs2y_ledger.d/mmm_tracked_row.json"
STRAY_REL = "tests/fs2y_ledger.d/aaa_untracked_probe.json"
STRAY_NODE = "tests/test_does_not_exist_w8sk.py::test_stray"


def _git(cwd, *args):
    r = subprocess.run(["git", "-C", str(cwd), *args],
                       capture_output=True, text=True)
    assert r.returncode == 0, (cwd, args, r.stdout, r.stderr)
    return r.stdout.strip()


def _tmp_base():
    base = ROOT / ".lab" / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.mkdtemp(prefix="w8sk-", dir=str(base))


def _write_row(root, rel, name, test_node="tests/test_w8sk_ledger_dirt.py::test_clean_tree_positive_control_passes"):
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "name": name,
        "beads": ["gpu-sim-w8sk"],
        "state": "passing",
        "test": test_node,
        "bound_calls": 1,
        "mutation": "n/a",
        "verification": "positive_only",
        "exempt_reason": "w8sk temp-fixture row",
    }, indent=2) + "\n")


def _make_repo(base):
    repo = Path(base) / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "w8sk@example.invalid")
    _git(repo, "config", "user.name", "w8sk fixture")
    _write_row(repo, TRACKED_REL, "mmm_tracked_row")
    # evidence nested one level down: tracked, but NOT a live row (is_row_path)
    _write_row(repo, "tests/fs2y_ledger.d/retired/old/old_row.json", "old_row")
    (repo / "product.py").write_text("VALUE = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fixture base")
    return repo


def _detach(repo, base):
    wt = Path(base) / "wt"
    _git(repo, "worktree", "add", "-q", "--detach", str(wt), "HEAD")
    return wt


def _drop_worktree(repo, wt):
    subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(wt)],
                   capture_output=True)
    subprocess.run(["git", "-C", str(repo), "worktree", "prune"], capture_output=True)


def test_untracked_ledger_json_not_enumerated_or_resolved():
    base = _tmp_base()
    try:
        repo = _make_repo(base)
        # clean-tree positive control: the tracked flat row is enumerated + loaded
        assert ledger_rows.tracked_row_paths(repo) == [TRACKED_REL]
        clean_entries = test_ledger_node_ids._load_entries(repo)
        assert [e.get("name") for e in clean_entries] == ["mmm_tracked_row"]

        # stray untracked row-shaped json with an unresolvable node: the old
        # glob loaded it and the failure surfaced as the schema assert
        _write_row(repo, STRAY_REL, "aaa_untracked_probe", test_node=STRAY_NODE)
        assert ledger_rows.tracked_row_paths(repo) == [TRACKED_REL]
        entries = test_ledger_node_ids._load_entries(repo)
        names = [e.get("name") for e in entries]
        assert names == ["mmm_tracked_row"]
        assert "aaa_untracked_probe" not in names
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_sync_dirty_into_does_not_carry_root_untracked_ledger_json():
    base = _tmp_base()
    try:
        repo = _make_repo(base)
        wt = _detach(repo, base)
        try:
            _write_row(repo, STRAY_REL, "aaa_untracked_probe", test_node=STRAY_NODE)
            (repo / "notes.txt").write_text("scratch\n")
            (repo / "product.py").write_text("VALUE = 2\n")

            applied = test_append_only.sync_dirty_into(repo, wt)
            rels = [rel for _status, rel in applied]
            assert STRAY_REL not in rels
            stray = wt / STRAY_REL
            assert stray.exists() is False
            # kk5b contract kept: other untracked + tracked modification travel
            assert (wt / "notes.txt").read_text() == "scratch\n"
            assert (wt / "product.py").read_text() == "VALUE = 2\n"
            # the tracked row is still in the disposable tree and enumerated
            assert ledger_rows.tracked_row_paths(wt) == [TRACKED_REL]
        finally:
            _drop_worktree(repo, wt)
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_clean_tree_positive_control_passes():
    base = _tmp_base()
    try:
        repo = _make_repo(base)
        assert ledger_rows.tracked_row_paths(repo) == [TRACKED_REL]
        entries = test_ledger_node_ids._load_entries(repo)
        assert [e.get("name") for e in entries] == ["mmm_tracked_row"]
        wt = _detach(repo, base)
        try:
            applied = test_append_only.sync_dirty_into(repo, wt)
            assert applied == []
            assert (wt / TRACKED_REL).is_file() is True
        finally:
            _drop_worktree(repo, wt)
    finally:
        shutil.rmtree(base, ignore_errors=True)
