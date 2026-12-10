"""Guard: no check path rewrites the tracked docs/model_facts.json (gpu-sim-8kjd).

The failure this bead exists for: a check/test left the tracked artifact
MODIFIED in a landing worktree, the land refused "worktree dirty", and the fix
was always "restore the file" -- which is indistinguishable from discarding a
real regeneration.

MEASURED WRITER (grep, not guessed): scripts/check_docs_model_numbers.py is the
only code path that writes the tracked artifact, and only under --write
(single write site, ``os.replace(FACTS_JSON + ".tmp", FACTS_JSON)``; no gate
stage, experiment run.sh or test passes --write). Everything else reads it.
So the invariant to pin is: the CHECK path leaves the bytes alone, and a drift
is a FAILURE that names the path, never a silent regeneration.
"""
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FACTS = ROOT / "docs" / "model_facts.json"
sys.path.insert(0, str(ROOT / "scripts"))

import check_docs_model_numbers as c  # noqa: E402


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _porcelain(path):
    r = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", str(path)],
                       capture_output=True, text=True)
    return r.stdout.strip()


class TestCheckPathLeavesArtifactClean(unittest.TestCase):
    """The gate's own stages must not modify the tracked artifact (p4dw lesson)."""

    def test_gate_docs_stages_leave_facts_byte_identical(self):
        before = _sha(FACTS)
        stages = [
            [sys.executable, "scripts/check_docs_model_numbers.py"],
            [sys.executable, "scripts/gen_claims_register.py", "--check"],
            [sys.executable, "scripts/render_radius_prose.py", "--check"],
            [sys.executable, "scripts/check_no_vacuous_asserts.py"],
        ]
        for cmd in stages:
            r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
            self.assertIn(r.returncode, (0, 1),
                          f"{cmd[1]} crashed: {r.stdout[-800:]}{r.stderr[-800:]}")
        self.assertEqual(_sha(FACTS), before,
                         "a check stage rewrote docs/model_facts.json")
        self.assertEqual(_porcelain(FACTS), "",
                         "docs/model_facts.json is left dirty by the check path")

    def test_no_temp_artifact_left_behind(self):
        self.assertFalse((ROOT / "docs" / "model_facts.json.tmp").exists(),
                         "regeneration left the .tmp file behind")


class TestRegenerationIsExplicit(unittest.TestCase):
    """Drift must FAIL naming the path; only --write may replace it."""

    def _run_main(self, facts, argv):
        td = tempfile.mkdtemp(prefix="8kjd-", dir=str(ROOT / ".lab" / "tmp"))
        try:
            tracked = Path(td) / "model_facts.json"
            tracked.write_text(json.dumps({"stale": True}, indent=2) + "\n")
            buf = io.StringIO()
            with mock.patch.object(c, "FACTS_JSON", str(tracked)):
                with mock.patch.object(c, "compute_facts", lambda: dict(facts)):
                    with mock.patch.object(sys, "argv", ["check_docs_model_numbers.py"] + argv):
                        with mock.patch.dict(os.environ, {"CI_GATES_FULL": "1"}):
                            with redirect_stdout(buf):
                                rc = c.main()
            return rc, buf.getvalue(), tracked.read_text()
        finally:
            import shutil
            shutil.rmtree(td, ignore_errors=True)

    def test_drift_fails_and_does_not_rewrite(self):
        rc, out, text = self._run_main({"fresh": 1}, [])
        self.assertEqual(rc, 1, out)
        self.assertIn("differs from the facts this run produces", out)
        self.assertEqual(json.loads(text), {"stale": True},
                         "a drift check REWROTE the artifact instead of failing")

    def test_write_replaces_atomically(self):
        # rc is not asserted here: after the write, main() continues into the
        # 8zqr cross-check, which reads the REAL metrics.json against these
        # mocked facts. The property under test is the write itself.
        rc, out, text = self._run_main({"fresh": 1}, ["--write"])
        self.assertEqual(json.loads(text), {"fresh": 1}, out)
        self.assertNotIn("Traceback", out)


class TestRetirementListSurvivesTheCheckPath(unittest.TestCase):
    """gpu-sim-etof: a committed _retired_fact_blocks list must be in the EXPECTED
    bytes, not only in the written ones -- otherwise the check path can never verify
    a retirement (tracked has the list, the freshly built dict never would)."""

    def test_expected_bytes_carry_the_list(self):
        tracked = json.dumps({"fresh": 1, "_retired_fact_blocks": [
            {"key": "old_block", "reason": "r", "commit": "c"}]}) + "\n"
        text = c._jsontext_with_retirement({"fresh": 1}, tracked)
        # vuoq: if the list is dropped the test must FAIL as an assertion, not
        # die with a KeyError that certifies nothing about the rule it blinds.
        self.assertIn("_retired_fact_blocks", json.loads(text))
        self.assertEqual(json.loads(text)["_retired_fact_blocks"][0]["key"], "old_block")

    def test_absent_artifact_is_still_the_generator_bytes(self):
        self.assertEqual(c._jsontext_with_retirement({"fresh": 1}, None),
                         json.dumps({"fresh": 1}, indent=2) + "\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
