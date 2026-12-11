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
    def _fresh(self):
        """Run gen_metrics.py into a temp file; return (rc, stdout, parsed)."""
        import tempfile, os
        fd, tmp = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        path = Path(tmp)
        path.unlink()
        try:
            r = subprocess.run([sys.executable, str(GEN), str(path)],
                               cwd=str(ROOT), capture_output=True, text=True)
            return r.returncode, r.stdout, (json.loads(path.read_text()) if path.exists() else None)
        finally:
            path.unlink(missing_ok=True)

    def _superseded(self):
        return json.loads((ROOT / "experiments" / "gpu-sim-xyy1" / "step2" /
                           "bch9-superseded.json").read_text())

    def test_metrics_reproducible(self):
        """SUPERSEDED by gpu-sim-xyy1: this record no longer reproduces, and the
        arm now pins the supersession instead of a reproduction.

        bch9 prices its whole Pareto table through epic_cluster/parallelism_search
        -> nccl_cost.py, and xyy1 collapsed that mirror's ring phase to
        steps*(alpha+hop_s).  The landed record is NOT rewritten.  REPRODUCIBILITY
        IS UNPINNED HERE until gpu-sim-bbx5 lands a new record on the fixed
        mirror.  What this arm still enforces: gen_metrics fails with the known
        reason, the landed bytes are unchanged (hash), and the diff is EXACTLY the
        enumerated set of moved fields -- any drift outside it fails.
        """
        rc, out, fresh = self._fresh()
        assert rc == 1 and "elq2 mismatches: 1" in out, (rc, out[-400:])
        assert fresh is not None
        sup = self._superseded()
        for name, rel in (("bch9", "experiments/gpu-sim-bch9/metrics.json"),
                          ("elq2", "experiments/gpu-sim-elq2/metrics.json")):
            import hashlib
            got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            assert got == sup["landed_sha256"][name], (
                "the landed %s record CHANGED (%s): the supersession record is stale" % (name, got))
        landed = json.loads((ROOT / "experiments/gpu-sim-bch9/metrics.json").read_text())
        want = {e["path"]: e for e in sup["changed"]}
        got = {e["path"]: e for e in _diff_paths(landed, fresh)}
        assert set(got) == set(want), (
            "drift outside the xyy1-superseded set: new %r, missing %r" % (
                sorted(set(got) - set(want)), sorted(set(want) - set(got))))
        for path, e in want.items():
            assert (got[path]["committed"], got[path]["fresh"]) == (e["committed"], e["fresh"]), path
        assert len(sup["changed"]) == 31, "the delta table must account for ALL moved fields"

    def test_elq2_cross_check_is_superseded_not_enshrined(self):
        """The cross-check's zero-mismatch claim is SUPERSEDED (gpu-sim-bbx5).

        Decision-level result, kept deliberately: a 3.38% ring-phase error in the
        Python mirror changed the CHOSEN parallel configuration for
        ('llama3-8b', 'ring all_to_all', 1) from tp=5 pp=10 cp=16 to
        tp=2 pp=20 cp=20, with no C involved.  The arm asserts the superseded
        mismatch set matches the enumerated one exactly (a second, unexplained
        row fails), and the mechanism: the row's fresh margin (2.30%) is smaller
        than the mirror's 3.38% error, so the old ordering could not survive.
        """
        rc, out, fresh = self._fresh()
        assert rc == 1 and "elq2 mismatches: 1" in out, (rc, out[-400:])
        sup = self._superseded()
        want = [e for e in sup["changed"] if e["path"].endswith("/elq2_cross_check/mismatches")]
        assert len(want) == 1 and want[0]["committed"] == [], want
        mm = fresh["elq2_cross_check"]["mismatches"]
        assert mm == want[0]["fresh"], (mm, want[0]["fresh"])
        assert "base_winner mismatch ('llama3-8b', 'ring all_to_all', 1)" in mm[0], mm[0]
        assert "elq2=tp=5 pp=10 cp=16" in mm[0] and "bch9=tp=2 pp=20 cp=20" in mm[0], mm[0]
        row = fresh["rows"][0]
        assert row["base_winner"] == "tp=2 pp=20 cp=20 dp=1 zero=0", row["base_winner"]
        assert row["base_margin_pct"] < 3.38, (
            "the flip is not explained by the 3.38%% shortfall: margin %r" % row["base_margin_pct"])
        assert fresh["aggregates"]["n_rows_flipping_5"] == 6

    def test_n_total_is_43(self):
        m = json.loads(METRICS.read_text())
        assert m["grid"]["n_total"] == 43
        assert m["grid"]["n_log_spaced"] == 41
        assert m["grid"]["n_elq2"] == 5
