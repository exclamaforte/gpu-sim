"""The ruling in the record must agree with the derivation it cites.

gpu-sim-3v6d.4's (a) is re-scoped (PI, 2026-11-29) to "the target's rank does not reproduce,
quantified and attributed".  That makes two derived artifacts into a CLAIM: `metrics.json`
carries the scope and the decomposition, and `model_history.json` carries the rows the
decomposition came from.  Two artifacts that can drift apart are two claims, so this test
binds them:

  * the decomposition in the record equals the ratios derived from model_history.json,
  * the commits the record names are real commits in this repository,
  * the withdrawn "2-way tie" stays withdrawn (the rows say five),
  * and the record says the rankings are not comparable across the model change, because that
    sentence is what stops the 15.46x from being read as a fabric finding.

No GPU, no measurement: three small JSON files and one `git cat-file`.
"""
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "gpu-sim-3v6d.4"


def load(name):
    return json.loads((EXP / name).read_text())


class TestModelHistoryMatchesTheRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hist = load("model_history.json")
        cls.rec = load("metrics.json")
        cls.scope = cls.rec["acceptance_scope"]
        cls.rows = {(r["label"], r["engine"], r["mode"]): r
                    for r in cls.hist["rows"] if "target_comm_ms" in r}

    def test_decomposition_matches_the_rows(self):
        old = self.rows[("5o4.5 tip", "record", "legacy")]
        base_top = self.rows[("base", "record", "topology")]
        base_leg = self.rows[("base, forced legacy", "record", "legacy")]
        dec = self.scope["decomposition"]
        self.assertEqual(dec["engine"].split()[0], "the")
        self.assertAlmostEqual(dec["total_x"],
                               base_top["target_comm_ms"] / old["target_comm_ms"], places=2)
        self.assertAlmostEqual(dec["model_code_x"],
                               base_leg["target_comm_ms"] / old["target_comm_ms"], places=2)
        self.assertAlmostEqual(dec["rate_convention_x"],
                               base_top["target_comm_ms"] / base_leg["target_comm_ms"], places=2)
        self.assertAlmostEqual(dec["compute_change_pct"],
                               100 * (base_top["target_compute_ms"]
                                      / old["target_compute_ms"] - 1), places=1)

    def test_the_named_commits_exist(self):
        for c in self.scope["decomposition"]["commits"]:
            rc = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{c['sha']}^{{commit}}"],
                                capture_output=True)
            self.assertEqual(rc.returncode, 0,
                             f"the record names {c['sha']} ({c['bead']}) and it is not a commit")

    def test_the_ranking_is_declared_not_comparable(self):
        text = json.dumps(self.scope).lower()
        self.assertIn("not comparable", text,
                      "the record must say the two rankings are not comparable across the "
                      "model change, or the 15.46x reads as a fabric finding")
        self.assertIn("no claim", text, "the record must not adjudicate which convention wins")

    def test_the_5o45_tie_count_is_reproduced_by_its_own_engine(self):
        """The artifact's 2 is CORRECT; the draft's 5 belongs to a different engine.

        5o4.5's own entry point prices the target's comm at 8.0824 ms and finds 2 ties at
        f=0.25; the record engine prices it at 4.0417 ms and finds 5.  Both are in
        model_history.json, labelled, and this test binds the first to the artifact.
        """
        import json as _json
        src = _json.loads((ROOT / "experiments" / "gpu-sim-5o4.5" / "metrics.json").read_text())
        f025 = next(r for r in src["f_curve"] if abs(r["f"] - 0.25) < 1e-12)
        sens = self.rows[("5o4.5 tip", "sensitivity", "legacy")]
        rec = self.rows[("5o4.5 tip", "record", "legacy")]
        self.assertEqual(sens["ties"], f025["tied"],
                         "the tree's own engine must reproduce the artifact's tie count")
        self.assertEqual(sens["ties"], 2)
        self.assertEqual(rec["ties"], 5, "the record engine's count is 5 -- a different price")
        self.assertAlmostEqual(sens["target_comm_ms"] / rec["target_comm_ms"], 2.0, places=2)
        self.assertAlmostEqual(sens["step_f_ms"], f025["step_ms"], places=3)
        self.assertIn("engines", _json.dumps(self.scope).lower())

    def test_the_6r5_payload_number_has_a_row(self):
        """FINDINGS quotes 32.32 from the 6r5 commit message; it must be a measured row."""
        import json as _json
        six = self.rows[("6r5 payload convention", "record", "legacy")]
        self.assertAlmostEqual(six["target_comm_ms"], 32.3196, places=3)
        self.assertIn("32.3196", _json.dumps(self.scope),
                      "the record must cite the measured value, not only the commit message")

    def test_a_is_declared_unmet(self):
        self.assertIs(self.scope["a_met"], False,
                      "the record must keep saying (a) as written is not met; the re-scope is a "
                      "statement about its scope, not a claim that the test passed")


if __name__ == "__main__":
    unittest.main()
