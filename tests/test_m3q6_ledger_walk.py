"""gpu-sim-m3q6: the REAL ledger walk, observed from outside.

This file deliberately does not import scripts/check_append_only.py: the append-only walk refuses
a ledger row whose target imports or execs the checker it validates ("a ledger row must name a
PRODUCT test"), and it is right to -- a test that calls the function it is meant to blind can
agree with itself.  The unit-level parity tests live in test_m3q6_ledger_recursion.py; this one
runs the checker as a subprocess over this repo's real ledger and reads its verdict.

MEASURED DEFECT it pins: cvr5 step 3 archived als2_fixture_shape under
tests/fs2y_ledger.d/retired/, and the base side of the loss check enumerated that subtree with
`git ls-tree -r` while the head side listed the directory flat, so the walk reported the archived
row as LOST -- in every branch, and in main against itself.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(root, *args):
    return subprocess.run(["git", "-C", root] + list(args), capture_output=True, text=True,
                          check=True).stdout.strip()


class TestM3q6LedgerWalk:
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


    def test_the_archived_row_is_still_in_the_base(self):
        """The precondition the test above depends on, stated on its own.

        If the archival ever leaves the base (a rebase onto a pre-cvr5 trunk, say), the walk
        would pass trivially and say nothing about the recursion, so this fails instead.
        """
        base = _git(REPO, "merge-base", "HEAD", "main")
        archived = "tests/fs2y_ledger.d/retired/als2_fixture_shape/als2_fixture_shape.json"
        have = subprocess.run(["git", "-C", REPO, "cat-file", "-e", f"{base}:{archived}"],
                              capture_output=True)
        assert have.returncode == 0, f"{archived} is not in the base {base[:8]}"
