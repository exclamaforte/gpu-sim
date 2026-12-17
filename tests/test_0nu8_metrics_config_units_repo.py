"""gpu-sim-0nu8: repo-wide pm9b guard and restatement effective-n cross-check.

Gap 1: the pm9b guard is no longer standalone -- every
experiments/*/metrics.json file is scanned by check_metrics_file() in the
default pytest run, and a synthetic un-restated D_u<2 or N>2*D_u record makes
that scan red.  Chosen over a separate gate stage because the default unit
suite already runs in the gate and carries the fs2y ledger/mutation liveness
machinery; no live bd or GPU is touched (vyeg R1).

Gap 2: any record carrying n_effective_configurations or n_units is
cross-validated against its source corpus rows using qaiu's configuration
signature (family, size, grid, block) and per-configuration supermajority rule
(usable-positive repeats >= max(3, ceil(2 * repeats / 3))).  The two landed
u5r4 restatement records are the only explicit, byte-grounded exception
(declared 1 comes from qaiu's pooled 3-replicate corpus; their row-level v1
source_corpus alone yields 3); the exception pins declared fields, source
corpus sha256, computed count, and qaiu evidence sha256.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_metrics_config_units as cm  # noqa: E402


def _scan_experiments(experiments_dir):
    files = sorted(Path(experiments_dir).glob("*/metrics.json"))
    violations, notes, checked = [], [], 0
    for path in files:
        v, c, n = cm.check_metrics_file(path)
        violations.extend(v)
        notes.extend(n)
        checked += c
    return files, violations, checked, notes


def _row(family, size, grid, block, usable, kernel_us=10.0):
    return {
        "family": family, "size": size, "grid": grid, "block": block,
        "target_usable": usable, "kernel_us": kernel_us,
    }


def _write_case(tmp_path, key, record, corpus_rows):
    exp = tmp_path / "experiments" / key
    exp.mkdir(parents=True)
    (exp / "corpus.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in corpus_rows))
    (exp / "metrics.json").write_text(json.dumps(record, indent=2))
    return tmp_path / "experiments"


def test_repo_wide_metrics_config_units_clean():
    files, violations, checked, notes = _scan_experiments(ROOT / "experiments")
    assert len(files) >= 266, f"expected >=266 metrics files, saw {len(files)}"
    assert checked >= 8, f"expected >=8 arm records checked, saw {checked}"
    assert notes == [], "unverifiable skipped records: " + "; ".join(notes)
    assert violations == [], "metrics config-unit violations:\n" + "\n".join(violations)


def test_unrestated_record_fails_repo_wide_check(tmp_path):
    # Plant (a): D_u < 2 (one configuration, 10 usable rows, no restatement).
    rows_a = [_row("divergent_branch", 1048576, [4096, 1, 1], [256, 1, 1], True)
              for _ in range(10)]
    exp_a = _write_case(tmp_path / "du_lt_2", "probe", {
        "per_family": {"divergent_branch": {
            "n_usable": 10, "label": "BETTER", "source_corpus": "corpus.jsonl"}}
    }, rows_a)
    files, violations, checked, notes = _scan_experiments(exp_a)
    assert len(files) == 1 and checked == 1
    assert violations and any(
        "D_u=1" in v and "N=n_usable=10" in v and "FAIL: D_u<2 or N>2*D_u" in v
        for v in violations), violations

    # Plant (b): N > 2*D_u (2 configurations, 10 usable rows, no restatement).
    rows_b = []
    for size in (1048576, 2097152):
        for _ in range(5):
            rows_b.append(_row("divergent_branch", size, [size // 256, 1, 1],
                               [256, 1, 1], True))
    exp_b = _write_case(tmp_path / "n_gt_2du", "probe", {
        "per_family": {"divergent_branch": {
            "n_usable": 10, "label": "BETTER", "source_corpus": "corpus.jsonl"}}
    }, rows_b)
    files, violations, checked, notes = _scan_experiments(exp_b)
    assert len(files) == 1 and checked == 1
    assert violations and any(
        "D_u=2" in v and "N=n_usable=10" in v and "FAIL: D_u<2 or N>2*D_u" in v
        for v in violations), violations


def test_tampered_restatement_effective_count_fails(tmp_path):
    # Config A: 4/4 usable -> usable.  Config B: 3/4 usable -> usable under
    # qaiu's max(3, ceil(2*4/3)=3) threshold.  Config C: 2/4 -> NOT usable.
    rows = []
    specs = [(1048576, [True] * 4),
             (2097152, [True, True, True, False]),
             (4194304, [True, True, False, False])]
    for size, flags in specs:
        for flag in flags:
            rows.append(_row("divergent_branch", size, [size // 256, 1, 1],
                             [256, 1, 1], flag))
    assert cm.supermajority_usable_configs(rows) == 2
    census = cm.corpus_census(rows)
    assert census["distinct_usable_configs"] == 3
    assert census["usable_rows"] == 9
    assert census["supermajority_usable_configs"] == 2

    # Tampered restatement: claims effective count 1 while corpus says 2.
    root_bad = tmp_path / "tampered"
    exp_bad = _write_case(root_bad, "probe", {
        "per_family": {"divergent_branch": {
            "n_usable": 9, "label": "INSUFFICIENT",
            "n_effective_configurations": 1, "n_units": 1,
            "source_corpus": "corpus.jsonl"}}
    }, rows)
    files, violations, checked, notes = _scan_experiments(exp_bad)
    assert len(files) == 1 and checked == 1
    assert any("restated n_effective_configurations=1" in v and
               "supermajority usable configurations=2" in v
               for v in violations), violations
    assert any("restated n_units=1" in v and
               "supermajority usable configurations=2" in v
               for v in violations), violations

    # Tampered n_units alone (n_effective_configurations correct) is refused.
    exp_one = _write_case(tmp_path / "one_field", "probe", {
        "per_family": {"divergent_branch": {
            "n_usable": 9, "label": "INSUFFICIENT",
            "n_effective_configurations": 2, "n_units": 1,
            "source_corpus": "corpus.jsonl"}}
    }, rows)
    files, violations, checked, notes = _scan_experiments(exp_one)
    assert any("restated n_units=1" in v for v in violations), violations
    assert not any("restated n_effective_configurations=" in v
                   for v in violations), violations

    # Control: a restatement agreeing with the corpus (2) passes.
    exp_ok = _write_case(tmp_path / "matching", "probe", {
        "per_family": {"divergent_branch": {
            "n_usable": 9, "label": "INSUFFICIENT",
            "n_effective_configurations": 2, "n_units": 2,
            "source_corpus": "corpus.jsonl"}}
    }, rows)
    files, violations, checked, notes = _scan_experiments(exp_ok)
    assert len(files) == 1 and checked == 1
    assert violations == [], violations

    # Fail closed: a restated effective count with no verifiable corpus fails.
    probe = tmp_path / "no_corpus" / "experiments" / "probe"
    probe.mkdir(parents=True)
    (probe / "metrics.json").write_text(json.dumps({
        "per_family": {"divergent_branch": {
            "n_usable": 9, "label": "INSUFFICIENT",
            "n_effective_configurations": 2, "n_units": 2}}
    }))
    files, violations, checked, notes = _scan_experiments(probe.parent)
    assert violations and any("no source corpus" in v for v in violations), violations


def test_gemm_naive_v2_per_family_control_passes(tmp_path):
    gemm_dir = tmp_path / "experiments" / "probe"
    gemm_dir.mkdir(parents=True)
    shutil.copyfile(ROOT / "experiments" / "gpu-sim-u5r4" /
                    "measured_rows_v2.jsonl",
                    gemm_dir / "measured_rows_v2.jsonl")
    (gemm_dir / "metrics.json").write_text(json.dumps({
        "per_family": {"gemm_naive": {"n_usable": 23, "label": "BETTER"}}}))
    rows = [json.loads(l) for l in
            (gemm_dir / "measured_rows_v2.jsonl").read_text().splitlines()
            if l.strip()]
    gemm_rows = [r for r in rows if r["family"] == "gemm_naive"]
    census = cm.corpus_census(gemm_rows)
    assert census["distinct_usable_configs"] == 21
    assert census["usable_rows"] == 23
    assert not (census["distinct_usable_configs"] < 2 or
                census["usable_rows"] > 2 * census["distinct_usable_configs"])
    files, violations, checked, notes = _scan_experiments(tmp_path / "experiments")
    assert len(files) == 1 and checked == 1
    assert violations == [], violations


def test_supermajority_exceptions_are_byte_grounded_and_narrow():
    assert len(cm.SUPERMAJORITY_EXCEPTIONS) == 2
    for entry in cm.SUPERMAJORITY_EXCEPTIONS:
        mp = ROOT / entry["metrics"]
        data = json.loads(mp.read_text())
        rec = data
        for part in entry["record"].split("."):
            rec = rec[part]
        for field, expected in entry["fields"].items():
            assert rec.get(field) == expected, (entry["record"], field)
        corpus_path = mp.parent / entry["source_corpus"]
        assert hashlib.sha256(corpus_path.read_bytes()).hexdigest() == \
            entry["source_corpus_sha256"]
        rows = [json.loads(l) for l in
                corpus_path.read_text().splitlines() if l.strip()]
        census = cm.corpus_census(rows)
        assert census["supermajority_usable_configs"] == \
            entry["source_supermajority"] == 3
        assert census["distinct_usable_configs"] == 5
        assert census["usable_rows"] == 43
        ev = entry["qaiu_evidence"]
        qp = ROOT / ev["path"]
        assert hashlib.sha256(qp.read_bytes()).hexdigest() == ev["sha256"]
        qdata = json.loads(qp.read_text())
        assert qdata["corrected_over_configs"]["n_units"] == \
            ev["corrected_n_units"] == 1
        pooled = []
        for rel in qdata.get("replicates", []):
            rp = ROOT / rel
            pooled.extend(json.loads(l) for l in rp.read_text().splitlines()
                          if l.strip())
        assert cm.supermajority_usable_configs(pooled) == 1

    entry = cm.SUPERMAJORITY_EXCEPTIONS[0]
    mp = ROOT / entry["metrics"]
    sha = entry["source_corpus_sha256"]
    assert cm._supermajority_exception(
        mp, entry["record"], "n_effective_configurations", 1,
        entry["source_corpus"], sha, 3) is True
    assert cm._supermajority_exception(
        mp, entry["record"], "n_effective_configurations", 2,
        entry["source_corpus"], sha, 3) is False
    assert cm._supermajority_exception(
        mp, entry["record"], "n_effective_configurations", 1,
        entry["source_corpus"], sha, 2) is False
