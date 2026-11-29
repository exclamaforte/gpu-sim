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
        cls.rows = {(r["label"], r["mode"]): r for r in cls.hist["rows"] if "target_comm_ms" in r}

    def test_decomposition_matches_the_rows(self):
        old = self.rows[("5o4.5 tip (no spec in tree)", "legacy")]
        base_top = self.rows[("base", "topology")]
        base_leg = self.rows[("base", "legacy")]
        dec = self.scope["decomposition"]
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

    def test_the_two_way_tie_claim_stays_withdrawn(self):
        old = self.rows[("5o4.5 tip (no spec in tree)", "legacy")]
        self.assertEqual(old["ties_exact"], 5,
                         "at fa2d4113 the f=0.25 minimum is shared by five configs exactly")
        withdrawn = " ".join(self.scope["withdrawn"]).lower()
        self.assertIn("2-way", withdrawn)
        self.assertIn("five", withdrawn)

    def test_a_is_declared_unmet(self):
        self.assertIs(self.scope["a_met"], False,
                      "the record must keep saying (a) as written is not met; the re-scope is a "
                      "statement about its scope, not a claim that the test passed")


if __name__ == "__main__":
    unittest.main()
