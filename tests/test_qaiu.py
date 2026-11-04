"""Liveness guard for gpu-sim-qaiu analysis reproducibility."""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments" / "gpu-sim-qaiu"
ANALYZE = HERE / "analyze_power.py"
METRICS = HERE / "metrics.json"


def _normalize(obj):
    out = json.loads(json.dumps(obj))
    out.pop("environment", None)
    return out


class TestQaiu(unittest.TestCase):
    def test_analysis_reproducible(self):
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
        committed = json.loads(METRICS.read_text())
        scratch = ROOT / ".lab" / "tmp" / "qaiu-test-out"
        scratch.mkdir(parents=True, exist_ok=True)
        out_path = scratch / "metrics.json"
        r = subprocess.run([sys.executable, str(ANALYZE), "--out", str(out_path)],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        regenerated = json.loads(out_path.read_text())
        self.assertEqual(_normalize(committed), _normalize(regenerated),
                         "analyze_power.py output differs from committed metrics.json")


if __name__ == "__main__":
    unittest.main()
