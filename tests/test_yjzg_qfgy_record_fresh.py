"""gpu-sim-yjzg: qfgy's committed record must match the current contract's fresh derivation.

R1-clean: reads committed bytes and the local tree only (no bd, GPU or network). It executes the
artifact's declared measuring-mode check, `bash experiments/gpu-sim-qfgy/run.sh --verify` (~0.6 s,
CPU-only), which re-derives metrics.json + output.log from committed rows through the live
experiments/gpu-sim-8zqr/measure.py and fails if the committed record is stale.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "experiments" / "gpu-sim-qfgy"
MEASURE = ROOT / "experiments" / "gpu-sim-8zqr" / "measure.py"


def test_qfgy_record_matches_the_current_contract_derivation():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.setdefault("OMP_NUM_THREADS", "1")
    r = subprocess.run(["bash", str(ART / "run.sh"), "--verify"],
                       cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (
        "qfgy run.sh --verify failed (committed record is stale against the tree's derivation):\n"
        + r.stdout + r.stderr)
    assert "OK: metrics.json matches a fresh derivation" in r.stdout
    assert "OK: output.log matches a fresh derivation" in r.stdout

    metrics = json.loads((ART / "metrics.json").read_text())
    sha = hashlib.sha256(MEASURE.read_bytes()).hexdigest()[:12]
    assert metrics["contract"]["measure_py_sha256_12"] == sha, (
        "contract.measure_py_sha256_12 does not match the current measure.py")
    assert "(sha %s)" % sha in (ART / "output.log").read_text()
