"""gpu-sim-pm9b: restate u5r4's divergent_branch arm at the configuration unit.

Acceptance (PI ruling 16:27Z):
  * u5r4 divergent_branch / size_scaling_arm label INSUFFICIENT, reason
    "unit of independence is the configuration, not the row".
  * effective configs 5 total / 1 under qaiu's pooled supermajority rule;
    CI factor sqrt(43/5) ~= 2.93x; superseding note; landed numbers preserved;
    qaiu reproduction values kept as cross-check.
  * mechanical guard predicate on per-arm/family rows: N=n_usable,
    D_u=distinct config signatures among usable rows; FAIL if D_u<2 or
    N > 2*D_u unless the record is restated (effective config count +
    INSUFFICIENT).  Accepts gemm_naive v2 per-family (D_u=21, N=23) and a
    2-config/2-usable control; rejects u5r4-pre-restatement, 5 configs x ~11
    repeats with 43 usable, and 1 config with 10 usable.
  * gemm_naive is untouched.
"""
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "experiments" / "gpu-sim-u5r4" / "metrics.json"
QAIU = ROOT / "experiments" / "gpu-sim-qaiu" / "metrics.json"
CHECKER = ROOT / "scripts" / "check_metrics_config_units.py"
REASON = "unit of independence is the configuration, not the row"
sys.path.insert(0, str(ROOT / "scripts"))
import check_metrics_config_units as cm  # noqa: E402


def _run_checker(metrics_path):
    return subprocess.run(
        [sys.executable, str(CHECKER), str(metrics_path)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120,
    )


def _row(family, size, grid, block, usable):
    return {
        "family": family, "size": size, "grid": grid, "block": block,
        "target_usable": usable,
    }


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class TestPm9bConfigUnits(unittest.TestCase):
    def test_pm9b_restatement_and_config_unit_guard(self):
        data = json.loads(METRICS.read_text())
        qaiu = json.loads(QAIU.read_text())
        div = data["per_family"]["divergent_branch"]
        ss = data["size_scaling_arm"]

        for rec in (div, ss):
            assert rec["label"] == "INSUFFICIENT"
            assert rec["label_reason"] == REASON
            assert rec["n_configurations"] == 5
            assert rec["n_effective_configurations"] == 1
            assert rec["n_units"] == 1
            assert rec["source_corpus"] == "measured_rows_sizescale.jsonl"
            assert rec["unit_of_independence"] == "configuration"
            assert rec["row_level_arithmetic_preserved"] is True
            assert rec["superseding_note"]
            assert math.isclose(
                rec["ci_factor_sqrt_rows_over_configs"], math.sqrt(43 / 5),
                rel_tol=0, abs_tol=1e-12,
            )
        assert data["four_way_verdicts"]["divergent_branch"] == "INSUFFICIENT"
        assert data["aggregate_verdict"] == "INCONCLUSIVE"
        assert div["n_usable"] == 43 and div["n_total"] == 56

        # Landed row-level numbers preserved and cross-checked against qaiu.
        qrow = qaiu["as_landed_over_rows"]
        assert math.isclose(div["gbt_mae"], qrow["gbt_mae"], rel_tol=0, abs_tol=1e-12)
        assert math.isclose(div["floor_mae"], qrow["floor_mae"], rel_tol=0, abs_tol=1e-12)
        assert math.isclose(div["paired_delta_mean"], qrow["paired_delta_mean"],
                            rel_tol=0, abs_tol=1e-12)
        assert all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
                   for a, b in zip(div["paired_delta_ci"], qrow["paired_delta_ci"]))
        assert math.isclose(
            div["achieved_n_mde_log"], round(qrow["mde_log"], 6),
            rel_tol=0, abs_tol=1e-12,
        )
        assert qaiu["row_vs_config_census"]["v1_prior_arm"]["distinct_configs"] == 5
        assert qaiu["corrected_over_configs"] == {"n_units": 1, "label": "INSUFFICIENT"}

        rest = data["restatement"]
        assert rest["bead"] == "gpu-sim-pm9b"
        assert rest["reason"] == REASON
        assert rest["numbers_preserved"] is True
        assert rest["effective_configurations"]["total_distinct"] == 5
        assert rest["effective_configurations"]["supermajority_usable"] == 1
        assert rest["superseding_note"]
        assert math.isclose(
            rest["ci_factor_sqrt_rows_over_configs"], math.sqrt(43 / 5),
            rel_tol=0, abs_tol=1e-12,
        )
        assert rest["qaiu_cross_check"]["as_landed_over_rows"]["gbt_mae"] == qrow["gbt_mae"]
        assert rest["qaiu_cross_check"]["corrected_over_configs"] == qaiu["corrected_over_configs"]

        # gemm_naive is explicitly out of scope and untouched.
        gemm = data["per_family"]["gemm_naive"]
        assert gemm["label"] == "BETTER" and gemm["n_usable"] == 23
        assert "n_effective_configurations" not in gemm
        assert "n_configurations" not in gemm

        # Unqualified old conclusion phrases are not present for this arm.
        text = METRICS.read_text()
        assert "GBT loss survives" not in text
        assert "in-range loss" not in text

        # Committed metrics pass the mechanical guard.
        violations, checked, _ = cm.check_metrics_file(METRICS)
        assert violations == []
        assert checked >= 2

        # Census facts from the actual ARM/FAMILY rows only.
        all_rows = [json.loads(l) for l in (ROOT / "experiments" / "gpu-sim-u5r4" /
                                            "measured_rows_sizescale.jsonl").read_text().splitlines()
                    if l.strip()]
        census = cm.corpus_census(all_rows)
        assert census["distinct_usable_configs"] == 5
        assert census["usable_rows"] == 43
        assert census["distinct_usable_configs"] == 5
        assert census["usable_rows"] > 2 * census["distinct_usable_configs"]
        gemm_rows = [r for r in (json.loads(l) for l in (ROOT / "experiments" / "gpu-sim-u5r4" /
                                                         "measured_rows_v2.jsonl").read_text().splitlines() if l.strip())
                     if r["family"] == "gemm_naive"]
        gc = cm.corpus_census(gemm_rows)
        assert gc["distinct_usable_configs"] == 21 and gc["usable_rows"] == 23
        assert not (gc["distinct_usable_configs"] < 2 or gc["usable_rows"] > 2 * gc["distinct_usable_configs"])

        with tempfile.TemporaryDirectory(prefix="pm9b-") as td:
            tmp = Path(td)

            # Positive plant 1: 5 configs x ~11 repeats, 43 usable -> FAIL.
            plant5 = tmp / "plant5"
            plant5.mkdir()
            rows, usable_quota = [], [11, 9, 9, 7, 7]
            for ci, n_use in enumerate(usable_quota):
                for ri in range(11):
                    rows.append(_row("divergent_branch", 1 << (20 + ci),
                                     [4096 * (1 + ci), 1, 1], [256, 1, 1], ri < n_use))
            assert len(rows) == 55 and sum(r["target_usable"] for r in rows) == 43
            _write_jsonl(plant5 / "corpus.jsonl", rows)
            (plant5 / "metrics.json").write_text(json.dumps({
                "per_family": {"divergent_branch": {
                    "n_usable": 43, "label": "UNRESOLVED", "source_corpus": "corpus.jsonl",
                }}
            }, indent=2))
            r = _run_checker(plant5 / "metrics.json")
            assert r.returncode == 1, r.stdout + r.stderr
            assert "D_u=5" in r.stdout and "N=n_usable=43" in r.stdout, r.stdout
            assert "FAIL:" in r.stdout

            # Positive plant 2: 1 config, 10 usable -> FAIL (D_u < 2).
            plant1 = tmp / "plant1"
            plant1.mkdir()
            _write_jsonl(plant1 / "corpus.jsonl",
                         [_row("divergent_branch", 1048576, [4096, 1, 1], [256, 1, 1], True)
                          for _ in range(10)])
            (plant1 / "metrics.json").write_text(json.dumps({
                "per_family": {"divergent_branch": {
                    "n_usable": 10, "label": "BETTER", "source_corpus": "corpus.jsonl",
                }}
            }, indent=2))
            r = _run_checker(plant1 / "metrics.json")
            assert r.returncode == 1, r.stdout + r.stderr
            assert "D_u=1" in r.stdout, r.stdout

            # Negative control 1: 2 configs / 2 usable -> PASS.
            neg2 = tmp / "neg2"
            neg2.mkdir()
            _write_jsonl(neg2 / "corpus.jsonl", [
                _row("divergent_branch", 1048576, [4096, 1, 1], [256, 1, 1], True),
                _row("divergent_branch", 1048576, [1, 1, 1], [512, 1, 1], True),
            ])
            (neg2 / "metrics.json").write_text(json.dumps({
                "per_family": {"divergent_branch": {
                    "n_usable": 2, "label": "BETTER", "source_corpus": "corpus.jsonl",
                }}
            }, indent=2))
            r = _run_checker(neg2 / "metrics.json")
            assert r.returncode == 0, r.stdout + r.stderr

            # Negative control 2: actual gemm_naive v2 per-family -> PASS.
            gemm_dir = tmp / "gemm"
            gemm_dir.mkdir()
            shutil.copyfile(ROOT / "experiments" / "gpu-sim-u5r4" / "measured_rows_v2.jsonl",
                            gemm_dir / "measured_rows_v2.jsonl")
            (gemm_dir / "metrics.json").write_text(json.dumps({
                "per_family": {"gemm_naive": {"n_usable": 23, "label": "BETTER"}}
            }, indent=2))
            r = _run_checker(gemm_dir / "metrics.json")
            assert r.returncode == 0, r.stdout + r.stderr

            # Pre-restatement copy (label UNRESOLVED, no annotation) -> FAIL.
            legacy = tmp / "legacy"
            legacy.mkdir()
            shutil.copyfile(ROOT / "experiments" / "gpu-sim-u5r4" / "measured_rows_sizescale.jsonl",
                            legacy / "measured_rows_sizescale.jsonl")
            old = json.loads(METRICS.read_text())
            old.pop("restatement", None)
            for key in ("divergent_branch",):
                rec = old["per_family"][key]
                for k in list(rec):
                    if k not in ("n_total", "n_usable", "gate_pass_rate", "gbt_mae",
                                 "floor_mae", "gbt_mae_seed0", "floor_mae_seed0",
                                 "paired_delta_mean", "paired_delta_ci",
                                 "degradation_factor_gbt", "achieved_n_mde_log",
                                 "mde_exceeds_effect"):
                        rec.pop(k)
                rec["label"] = "UNRESOLVED"
            old["size_scaling_arm"]["label"] = "UNRESOLVED"
            for k in list(old["size_scaling_arm"]):
                if k not in ("arm", "n_total", "n_usable", "gate_pass_rate", "gbt_mae",
                             "floor_mae", "paired_delta_ci", "paired_delta_mean",
                             "degradation_factor_gbt", "achieved_n_mde_log", "size_distribution"):
                    old["size_scaling_arm"].pop(k)
            old["four_way_verdicts"]["divergent_branch"] = "UNRESOLVED"
            (legacy / "metrics.json").write_text(json.dumps(old, indent=2))
            r = _run_checker(legacy / "metrics.json")
            assert r.returncode == 1, r.stdout + r.stderr
            assert "N=n_usable=43" in r.stdout and "D_u=5" in r.stdout, r.stdout


if __name__ == "__main__":
    unittest.main()
