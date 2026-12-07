"""gpu-sim-qseq: a DECLARED gate citation's delta prose is compared with git.

The measured offence (experiments/gpu-sim-7q3w.4): the record said

    PASS at tip 3bbae3d0 ... delta metrics.json only (gate citation and A1 map
    are the only changes after the gate)

while `git diff --stat 3bbae3d0..HEAD` was SEVEN files / 1146 insertions. The
sentence was true when written and became false with the next commit, and the
checker verified the TOKEN (a delta listing exists) and never the CLAIM.

These arms drive `main()` against a throwaway repo whose trunk is a real `main`
ref, so a committed branch change is IN SCOPE (`merge-base(HEAD, main)` is the
branch point, exactly as in the lab). Each arm asserts the verdict AND the
message, because a pass for the wrong reason is what this bead is about.
"""
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import check_gate_citations as cgc


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def _commit(repo, msg, files):
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _make_branch_repo(pre_seed=None):
    """A repo with a `main` trunk and a branch `lab/x` at the branch point.

    pre_seed: {relpath: bytes copied from the real tree} -- committed in the
    BASE, so the branch under test does not look like it changed them."""
    d = Path(tempfile.mkdtemp())
    _git(d, "init", "-q")
    _git(d, "config", "user.email", "t@t.com")
    _git(d, "config", "user.name", "t")
    (d / "experiments" / "x").mkdir(parents=True)
    (d / "specs").mkdir()
    (d / "docs").mkdir()
    (d / "scripts").mkdir()
    (d / "specs" / "a.json").write_text("{}\n")
    (d / "docs" / "landed.md").write_text("landed\n")
    (d / "scripts" / "gate.sh").write_text("#!/bin/sh\nexit 0\n")
    (d / "code.py").write_text("v1\n")
    (d / "experiments" / "x" / "metrics.json").write_text(
        json.dumps({"gate": "none -- base record in this fixture: no gate run is cited"}) + "\n")
    for rel, src in (pre_seed or {}).items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, p)
    _git(d, "add", "-A")
    _git(d, "commit", "-q", "-m", "base")
    base = _git(d, "rev-parse", "HEAD").stdout.strip()
    _git(d, "branch", "-f", "main", base)
    _git(d, "checkout", "-q", "-b", "lab/x")
    return d, base


class TestDeltaClaimIsMachineChecked(unittest.TestCase):
    def setUp(self):
        self.repo, self.base = _make_branch_repo()
        self.old_repo = cgc.REPO
        cgc.REPO = self.repo

    def tearDown(self):
        cgc.REPO = self.old_repo
        shutil.rmtree(self.repo, ignore_errors=True)

    def _citation(self, delta, tip=None):
        """The declared form the lab actually uses: a tip + UNVERIFIABLE + delta."""
        return ("scripts/gate.sh --fast PASS (tip %s); UNVERIFIABLE FOR THIS TIP: "
                "handle none, %s" % (tip or self.base[:8], delta))

    def _commit_record(self, delta, extra_files=None, tip=None):
        files = {"experiments/x/metrics.json": json.dumps(
            {"gate": self._citation(delta, tip)}) + "\n"}
        files.update(extra_files or {})
        return _commit(self.repo, "record + delta", files)

    def _run(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cgc.main()
        return rc, buf.getvalue()

    # -- arms ------------------------------------------------------------
    def test_the_7q3w4_sentence_now_fails(self):
        """'delta metrics.json only' while four files changed: the offence."""
        self._commit_record(
            "delta metrics.json only (gate citation and A1 map are the only changes after the gate)",
            extra_files={"specs/a.json": "{\"widened\": true}\n",
                         "docs/landed.md": "rewritten\n"})
        rc, out = self._run()
        self.assertEqual(rc, 1, out)
        self.assertIn("delta claims only experiments/x/metrics.json", out)
        self.assertIn("specs/a.json", out)
        self.assertIn("docs/landed.md", out)

    def test_a_truthful_metrics_only_claim_passes(self):
        self._commit_record("delta metrics.json only (the record is the change)")
        rc, out = self._run()
        self.assertEqual(rc, 0, out)
        self.assertIn("1 delta claim(s) in this branch machine-checked and true", out)

    def test_the_count_must_match_the_paths_it_lists(self):
        """i5ze's shape: 'delta 2 files (a, b, c)' -- a stated count contradicted by its own list."""
        self._commit_record(
            "delta 2 files (experiments/x/metrics.json, specs/a.json, code.py)",
            extra_files={"specs/a.json": "{\"a\": 1}\n", "code.py": "v2\n"})
        rc, out = self._run()
        self.assertEqual(rc, 1, out)
        self.assertIn("says 2 file(s) and lists 3", out)

    def test_a_named_path_that_did_not_change_fails(self):
        self._commit_record("delta 1 file (scripts/gate.sh)",
                            extra_files={"code.py": "v2\n"})
        rc, out = self._run()
        self.assertEqual(rc, 1, out)
        self.assertIn("did not change after cited tip", out)
        self.assertIn("scripts/gate.sh", out)

    def test_delta_none_fails_when_code_changed_outside_the_record(self):
        self._commit_record("delta none: only the record moved",
                            extra_files={"code.py": "v3\n"})
        rc, out = self._run()
        self.assertEqual(rc, 1, out)
        self.assertIn("claims only nothing", out)
        self.assertIn("code.py", out)

    def test_a_landed_record_is_not_re_judged(self):
        """Main stays green: a record this branch did not touch is out of scope,
        even though its tip is far behind HEAD by construction."""
        _commit(self.repo, "land a rotten claim", {
            "experiments/x/metrics.json": json.dumps(
                {"gate": self._citation("delta none: nothing changed")}) + "\n"})
        _git(self.repo, "branch", "-f", "main",
             _git(self.repo, "rev-parse", "HEAD").stdout.strip())
        _commit(self.repo, "after landing", {"code.py": "v9\n"})
        rc, out = self._run()
        self.assertEqual(rc, 0, out)
        self.assertIn("1 in landed records not re-judged", out)

    def test_a_rebased_tip_is_reported_not_checkable_rather_than_failed(self):
        _git(self.repo, "checkout", "-q", "-b", "side", self.base)
        side = _commit(self.repo, "side line", {"side.txt": "s\n"})
        _git(self.repo, "checkout", "-q", "lab/x")
        self._commit_record("delta 1 file (code.py)", tip=side[:8],
                            extra_files={"code.py": "v4\n"})
        rc, out = self._run()
        self.assertEqual(rc, 0, out)
        self.assertIn("delta claim not machine-checkable", out)


class TestProductionEntry(unittest.TestCase):
    """The same claim through the REAL entry point: the script executed as a
    subprocess from inside the fixture repo, so REPO resolves from __file__ and
    nothing is monkeypatched. The checker's own files are committed in the BASE,
    so they are not part of the branch delta the arms are about."""

    def setUp(self):
        here = HERE.parents[1] / "scripts"
        self.repo, self.base = _make_branch_repo(pre_seed={
            "scripts/check_gate_citations.py": here / "check_gate_citations.py",
            "scripts/resolve_trunk.py": here / "resolve_trunk.py",
        })
        self.script = self.repo / "scripts" / "check_gate_citations.py"

    def tearDown(self):
        shutil.rmtree(self.repo, ignore_errors=True)

    def _run(self):
        return subprocess.run([sys.executable, str(self.script)],
                              cwd=str(self.repo), capture_output=True, text=True)

    def _gate(self, delta):
        return ("scripts/gate.sh --fast PASS (tip %s); UNVERIFIABLE FOR THIS TIP: handle none, %s"
                % (self.base[:8], delta))

    def test_offender_fails_through_the_real_entry(self):
        _commit(self.repo, "offence", {
            "experiments/x/metrics.json": json.dumps({"gate": self._gate(
                "delta metrics.json only (gate citation and A1 map are the only changes after the gate)")}) + "\n",
            "specs/a.json": "{\"b\": 2}\n"})
        r = self._run()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("INVALID", r.stdout)
        self.assertIn("delta claims only", r.stdout)
        self.assertIn("specs/a.json", r.stdout)

    def test_truth_through_the_real_entry(self):
        _commit(self.repo, "truth", {
            "experiments/x/metrics.json": json.dumps({"gate": self._gate(
                "delta metrics.json only (the record is the change)")}) + "\n"})
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("1 delta claim(s) in this branch machine-checked and true", r.stdout)

    def test_the_ok_line_names_how_many_claims_it_checked(self):
        """A pass over zero claims must not read like a pass over every claim:
        this branch claims nothing, and the OK line has to say so in numbers."""
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 delta claim(s) in this branch machine-checked and true", r.stdout)
        self.assertIn("0 in landed records not re-judged", r.stdout)


if __name__ == "__main__":
    unittest.main()
