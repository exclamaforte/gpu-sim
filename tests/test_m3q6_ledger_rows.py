"""gpu-sim-m3q6: the ledger's contents are defined once, so every reader agrees.

This file imports `scripts/ledger_rows.py`, NOT the checker script that enforces the rule. That
is deliberate and load-bearing: the append-only walk refuses a ledger row whose target module
imports or execs the checker ("a ledger row must name a PRODUCT test"), because a test that calls
the thing it is meant to blind can agree with itself. The rule the bead is about therefore lives
in its own module, the checker imports THAT, and this test blinds the rule without ever naming
the checker (the walk's test for self-reference is a text-level match, so even a docstring
mention counts).

MEASURED DEFECT (cvr5 step 3, 2026-11-29): the head side listed tests/fs2y_ledger.d/ with
os.listdir (FLAT) and the base side asked git for `ls-tree -r` (RECURSIVE), so the als2 row that
was archived under retired/als2_fixture_shape/ -- evidence, not a row -- was invisible to the
head side and visible to the base side, and the walk reported it LOST for every branch and for
main against itself.

The scratch repository lives under .lab/tmp (gpu-sim-u6j5: not /tmp, which is a quota-limited
tmpfs and dies mid-flight).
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

import ledger_rows  # noqa: E402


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
    """A git repo with the sharded ledger layout, including an archived (retired) row."""
    base = os.path.join(REPO, ".lab", "tmp", "m3q6")
    os.makedirs(base, exist_ok=True)
    root = tempfile.mkdtemp(prefix="m3q6-", dir=base)
    try:
        _git(root, "init", "-q", "-b", "main")
        _git(root, "config", "user.email", "t@example.invalid")
        _git(root, "config", "user.name", "m3q6")
        _write(root, "tests/fs2y_ledger.d/a_flat.json",
               json.dumps({"name": "a_flat", "mutation": "n/a"}) + "\n")
        # the archived row: evidence under retired/, exactly the shape cvr5 step 3 committed
        _write(root, "tests/fs2y_ledger.d/retired/b_archived/b_archived.json",
               json.dumps({"name": "b_archived", "mutation": "n/a"}) + "\n")
        _write(root, "tests/fs2y_ledger.d/retired/b_archived/mutation.json",
               json.dumps({"mutation": "b_archived"}) + "\n")
        _write(root, "tests/fs2y_ledger.d/retired/README.md",
               "archived rows are evidence, not rows\n")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "base ledger")
        yield root, _git(root, "rev-parse", "HEAD")
    finally:
        shutil.rmtree(root, ignore_errors=True)


class TestM3q6LedgerRows:
    def test_an_archived_row_is_in_neither_set(self, ledger_repo):
        """The defect verbatim: a row one directory down must be a row on NEITHER side.

        On the old code `row_ids_at_ref` used ls-tree -r and returned b_archived while
        `live_row_ids` (os.listdir) never could, which is what turned a retirement into a
        reported loss.
        """
        root, base_ref = ledger_repo
        at_base = ledger_rows.row_ids_at_ref(root, base_ref)
        live = ledger_rows.live_row_ids(root)
        assert "b_archived" not in at_base, (
            "the base-side enumeration counted retired/b_archived/b_archived.json as a live "
            "row; the live side cannot see it, which is what turns a retirement into a loss")
        assert "b_archived" not in live
        assert "a_flat" in at_base and "a_flat" in live

    def test_the_two_enumerations_are_equal_on_an_unchanged_tree(self, ledger_repo):
        """Parity as an equality: nothing differs between the two readers but the medium."""
        root, base_ref = ledger_repo
        assert ledger_rows.row_ids_at_ref(root, base_ref) == ledger_rows.live_row_ids(root)

    def test_the_row_rule_is_exactly_one_level(self):
        """The rule itself, stated so a reader can see what it does and does not accept."""
        assert ledger_rows.is_row_path("tests/fs2y_ledger.d/a_flat.json")
        assert not ledger_rows.is_row_path("tests/fs2y_ledger.d/retired/a/a.json")
        assert not ledger_rows.is_row_path("tests/fs2y_ledger.d/README.md")
        assert not ledger_rows.is_row_path("tests/fs2y_ledger.d")

    def test_a_deleted_flat_row_disappears_from_the_head_side(self, ledger_repo):
        """The fix must not make the base side vacuous: a real deletion still shows up."""
        root, base_ref = ledger_repo
        os.unlink(os.path.join(root, "tests/fs2y_ledger.d/a_flat.json"))
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "head drops a_flat")
        assert "a_flat" in ledger_rows.row_ids_at_ref(root, base_ref)
        assert "a_flat" not in ledger_rows.live_row_ids(root)
