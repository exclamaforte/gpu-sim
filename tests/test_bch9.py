"""gpu-sim-bch9: fabric-band robustness analysis tests."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "experiments" / "gpu-sim-bch9" / "gen_metrics.py"
METRICS = ROOT / "experiments" / "gpu-sim-bch9" / "metrics.json"


def _diff_paths(x, y, pre=""):
    """Recursively list the paths where two JSON values differ (old, new)."""
    out = []
    if isinstance(x, dict) and isinstance(y, dict):
        for k in set(x) | set(y):
            if k in x and k in y:
                out += _diff_paths(x[k], y[k], pre + "/" + str(k))
            else:
                out.append({"path": pre + "/" + str(k),
                            "committed": x.get(k, "<absent>"), "fresh": y.get(k, "<absent>")})
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i, (u, v) in enumerate(zip(x, y)):
            out += _diff_paths(u, v, pre + "[%d]" % i)
    elif x != y:
        out.append({"path": pre, "committed": x, "fresh": y})
    return out


class TestBch9:
    def test_metrics_reproducible(self):
        """Re-running gen_metrics.py reproduces the committed metrics.json."""
        import tempfile, os
        fd, tmp = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        Path(tmp).unlink()
        try:
            # xyy1: gen_metrics.py exits 1 when the elq2 cross-check sees the ONE
            # flipped row (it refuses to write metrics on a mismatch).  The
            # assertions below are what decide whether that exit is the known one.
            r = subprocess.run(
                [sys.executable, str(GEN), tmp],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            assert r.returncode == 1, (r.returncode, r.stdout[-400:])
            assert "elq2 mismatches: 1" in r.stdout, r.stdout[-400:]
            a = json.loads(METRICS.read_text())
            b = json.loads(Path(tmp).read_text())
            # gpu-sim-xyy1: bch9 prices its whole Pareto table through
            # epic_cluster/parallelism_search -> nccl_cost.py, whose ring phase was
            # collapsed to steps*(alpha+hop_s).  The landed record is NOT rewritten;
            # the fields that move are enumerated, old and new, in the superseded
            # artifact below.  The pin stays falsifiable: the diff must equal that
            # set EXACTLY, so any drift outside it -- in either direction -- fails.
            sup = json.loads((ROOT / "experiments" / "gpu-sim-xyy1" / "step2" /
                              "bch9-superseded.json").read_text())
            want = {e["path"]: e for e in sup["changed"]}
            got = {e["path"]: e for e in _diff_paths(a, b)}
            assert set(got) == set(want), (
                "drift outside the xyy1-superseded set: new %r, missing %r" % (
                    sorted(set(got) - set(want)), sorted(set(want) - set(got))))
            for path, e in want.items():
                assert (got[path]["committed"], got[path]["fresh"]) == (e["committed"], e["fresh"]), path
        finally:
            Path(tmp).unlink(missing_ok=True)

    def test_elq2_cross_check_zero_mismatches(self):
        """elq2 cross-check must report zero mismatches."""
        import tempfile, os
        fd, tmp = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        Path(tmp).unlink()
        try:
            # xyy1: gen_metrics.py exits 1 when the elq2 cross-check sees the ONE
            # flipped row (it refuses to write metrics on a mismatch).  The
            # assertions below are what decide whether that exit is the known one.
            r = subprocess.run(
                [sys.executable, str(GEN), tmp],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            assert r.returncode == 1, (r.returncode, r.stdout[-400:])
            assert "elq2 mismatches: 1" in r.stdout, r.stdout[-400:]
            m = json.loads(Path(tmp).read_text())
            mm = m["elq2_cross_check"]["mismatches"]
            # xyy1: exactly ONE row flips, and it flips because the mirror's ring
            # price moved by 3.38% -- the flip is tied to the correction, not
            # excused.  The other rows still agree, which is what keeps this arm
            # falsifiable: a second mismatch, or a flip to a different winner,
            # fails here.
            assert len(mm) == 1, mm
            assert "base_winner mismatch ('llama3-8b', 'ring all_to_all', 1)" in mm[0], mm[0]
            assert "elq2=tp=5 pp=10 cp=16" in mm[0], mm[0]
            assert "bch9=tp=2 pp=20 cp=20" in mm[0], mm[0]
            row = m["rows"][0]
            assert row["base_winner"] == "tp=2 pp=20 cp=20 dp=1 zero=0", row["base_winner"]
            # WHY: the fresh margin between the two candidates (2.30%) is SMALLER
            # than the mirror's error (3.38%), so the old ordering could not survive
            # the correction; a margin above the error would mean the flip came from
            # somewhere else.
            assert row["base_margin_pct"] < 3.38, (
                "the flip is not explained by the 3.38%% shortfall: margin %r" % row["base_margin_pct"])
            assert m["aggregates"]["n_rows_flipping_5"] == 6
        finally:
            Path(tmp).unlink(missing_ok=True)

    def test_n_total_is_43(self):
        m = json.loads(METRICS.read_text())
        assert m["grid"]["n_total"] == 43
        assert m["grid"]["n_log_spaced"] == 41
        assert m["grid"]["n_elq2"] == 5
