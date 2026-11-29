"""gpu-sim-m3q6: the two halves of the ledger loss check must agree on recursion.

MEASURED DEFECT (cvr5 step 3, 2026-11-29): the head side listed tests/fs2y_ledger.d with
os.listdir (FLAT) while the base side asked git for `ls-tree -r` (RECURSIVE).  A row archived
one directory down -- als2_fixture_shape under retired/, the self-referential class that cannot
be an active row -- was invisible to the head side and visible to the base side, so the walk
reported it LOST in an otherwise green gate, for every branch and for main against itself.
The retirement entry in tests/fs2y_ledger_meta.json was doing the work the parity should have.

These tests build a throwaway git repository with the sharded layout and exercise BOTH readers
directly, so they are fast and they fail on the exact disagreement rather than on the size of
the real ledger.  The scratch repo lives under .lab/tmp (gpu-sim-u6j5: not /tmp).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import check_append_only as cao  # noqa: E402


def _git(root, *args):
    return subprocess.run(["git", "-C", root] + list(args), capture_output=True, text=True,
                          check=True).stdout.strip()


def _write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


@pytest.fixture
def ledger_repo():
    """A git repo with the sharded ledger layout, plus helpers to change and commit it."""
    base = os.path.join(REPO, ".lab", "tmp", "m3q6")
    os.makedirs(base, exist_ok=True)
    root = tempfile.mkdtemp(prefix="m3q6-", dir=base)
    try:
        _git(root, "init", "-q", "-b", "main")
        _git(root, "config", "user.email", "t@example.invalid")
        _git(root, "config", "user.name", "m3q6")
        _write(root, "tests/fs2y_ledger.d/a_flat.json",
               json.dumps({"name": "a_flat", "mutation": "n/a"}) + "\n")
        # the archived row: evidence under retired/, never a live row -- the shape
        # gpu-sim-cvr5 step 3 committed for als2_fixture_shape
        _write(root, "tests/fs2y_ledger.d/retired/b_archived/b_archived.json",
               json.dumps({"name": "b_archived", "mutation": "n/a"}) + "\n")
        _write(root, "tests/fs2y_ledger.d/retired/b_archived/mutation.json",
               json.dumps({"mutation": "b_archived"}) + "\n")
        _write(root, "tests/fs2y_ledger.d/retired/README.md",
               "archived rows are evidence, not rows\n")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "base ledger")
        base_ref = _git(root, "rev-parse", "HEAD")
        yield root, base_ref
    finally:
        shutil.rmtree(root, ignore_errors=True)


class TestM3q6LedgerRecursion:
    def test_the_real_ledger_reports_no_loss_with_the_archived_als2_row_at_base(self):
        """End to end, on THIS repo's real ledger, without importing the checker.

        The unit tests above drive both readers directly; this one is the product observation a
        ledger row may bind to: cvr5 step 3 archived als2_fixture_shape under retired/ on main,
        and the cheap walk over the real tree must report no loss.  The precondition is checked,
        so the test cannot go vacuous if that archival ever leaves the base.
        """
        base = _git(REPO, "merge-base", "HEAD", "main")
        archived = "tests/fs2y_ledger.d/retired/als2_fixture_shape/als2_fixture_shape.json"
        have = subprocess.run(["git", "-C", REPO, "cat-file", "-e", f"{base}:{archived}"],
                              capture_output=True)
        assert have.returncode == 0, (
            f"{archived} is not in the base {base[:8]}: this test would prove nothing")
        out = subprocess.run([sys.executable, "scripts/check_append_only.py",
                              "--no-ledger-replay", "--dirty-ok"],
                             cwd=REPO, capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stdout[-4000:] + out.stderr[-2000:]
        assert "OK: append-only check passed" in out.stdout, out.stdout[-4000:]
        assert "als2_fixture_shape" not in out.stdout, (
            "the walk reported the ARCHIVED row as lost; the base side is enumerating the "
            "retired/ subtree again:\n" + out.stdout[-4000:])

    def test_a_row_one_directory_down_is_invisible_to_both_sides(self, ledger_repo):
        """The defect verbatim: one row archived one level down must be a row on NEITHER side.

        On the old code the base side saw b_archived (ls-tree -r) and the head side did not
        (os.listdir), so check_ledger() reported it lost in a tree where nothing was lost.
        """
        root, base_ref = ledger_repo
        base_ids = cao._base_ledger_ids(base_ref, root=root)
        head_ids = {e.get("name") for e in cao.load_ledger_entries(root=root)}
        assert "b_archived" not in base_ids, (
            "the base side enumerated retired/b_archived/b_archived.json as a live row; "
            "the head side cannot see it, which is what turns a retirement into a loss")
        assert "b_archived" not in head_ids
        assert "a_flat" in base_ids and "a_flat" in head_ids
        assert cao.check_ledger(base_ref, root=root) == []

    def test_the_two_readers_enumerate_the_same_set(self, ledger_repo):
        """Parity stated as an equality, not as two separate expectations."""
        root, base_ref = ledger_repo
        assert cao._base_ledger_ids(base_ref, root=root) == {
            e.get("name") for e in cao.load_ledger_entries(root=root) if e.get("name")}

    def test_a_deleted_flat_row_is_still_lost(self, ledger_repo):
        """The fix must not make the check vacuous: a real deletion still names its row."""
        root, base_ref = ledger_repo
        os.unlink(os.path.join(root, "tests/fs2y_ledger.d/a_flat.json"))
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "head drops a_flat")
        assert cao.check_ledger(base_ref, root=root) == ["a_flat"]

    def test_a_retired_row_is_not_lost_and_the_message_names_its_inputs(self, ledger_repo):
        """A retirement in fs2y_ledger_meta.json removes the row; the message names its inputs."""
        root, base_ref = ledger_repo
        os.unlink(os.path.join(root, "tests/fs2y_ledger.d/a_flat.json"))
        _write(root, "tests/fs2y_ledger_meta.json", json.dumps({
            "retired": [{"name": "a_flat", "reason": "test retirement",
                         "commit": base_ref}]}) + "\n")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "head retires a_flat")
        assert cao.check_ledger(base_ref, root=root) == []

        msg = cao._lost_ledger_message("a_flat", base_ref)
        assert "tests/fs2y_ledger.d" in msg, msg
        assert "tests/fs2y_ledger_meta.json" in msg, msg
        assert "a_flat" in msg, msg
        assert base_ref[:8] in msg, msg
        # the message must send the reader to a file that exists, and stop claiming a
        # retirement mechanism it does not name (gpu-sim-m3q6's secondary defect)
        assert "tests/fs2y_ledger.json lost" not in msg, msg
