"""gpu-sim-yc8k: ae2v's checker must REPORT a post-fix tree, not fail it.

ae2v's record is a HISTORICAL NEGATIVE (measured at 3169b308). The retired
check.py asserted the record reproduced on whatever tree it ran on -- so on the
current tree it reported 168.98% and looked like a failure everywhere. yc8k
makes the checker verify the RECORD (internally consistent, byte-pinned) and
report POST-FIX, exit 0, without rewriting the record when the tree has moved.

These tests drive the checker with run sets built from the landed record:
  * post-fix runs (the enforced numbers moved, exactly what a post-fix tree
    produces) must be reported as POST-FIX with rc=0;
  * the recorded runs must NOT be called post-fix (the control: the checker can
    still tell the difference);
  * naming the landed record as --out must never rewrite it.

The record's bytes are compared before/after in every test: the whole point is
that the historical numbers stay fixed.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECK = REPO / "experiments" / "gpu-sim-ae2v" / "check.py"
RECORD = REPO / "experiments" / "gpu-sim-ae2v" / "metrics.json"

POST_FIX_PREFIX = "POST-FIX: the current tree no longer produces this record"
NOT_REWRITING = "not rewriting the landed record"


def _record():
    doc = json.loads(RECORD.read_text())
    return doc, hashlib.sha256(RECORD.read_bytes()).hexdigest()


def _write_inputs(tmp_path, post_fix):
    """runs.jsonl + spec.json derived from the landed record.

    post_fix=True moves every enforced_s by 2% -- the direction and magnitude of
    the real post-fix runs -- so the run set no longer matches RECORDED.
    """
    doc, _ = _record()
    runs = []
    for r in doc["runs"]:
        cell = dict(r)
        if post_fix:
            cell["enforced_s"] = r["enforced_s"] * 1.02
        runs.append(cell)
    runs_path = tmp_path / "runs.jsonl"
    runs_path.write_text("\n".join(json.dumps(r) for r in runs) + "\n")
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(doc["d1"]))
    return runs_path, spec_path


def _run(tmp_path, runs_path, spec_path, out_path):
    return subprocess.run(
        [sys.executable, str(CHECK), "--runs", str(runs_path),
         "--spec", str(spec_path), "--out", str(out_path)],
        capture_output=True, text=True, timeout=120, cwd=str(REPO))


def test_the_checker_reports_postfix_without_failing(tmp_path):
    _, sha_before = _record()
    runs_path, spec_path = _write_inputs(tmp_path, post_fix=True)
    out_path = tmp_path / "fresh.json"
    proc = _run(tmp_path, runs_path, spec_path, out_path)

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.startswith(POST_FIX_PREFIX), proc.stdout[-2000:]
    fresh = json.loads(out_path.read_text())
    assert fresh["post_fix"] is True
    assert fresh["ok"] is False
    # A post-fix tree is reported, not a defect: the checker must not invent
    # problems out of the frozen record's disagreement with today's code.
    assert fresh["problems"] == []
    assert fresh["superseded_by"] == ["gpu-sim-hkkh", "gpu-sim-xyy1"]
    assert hashlib.sha256(RECORD.read_bytes()).hexdigest() == sha_before


def test_the_recorded_runs_are_not_called_postfix(tmp_path):
    """Control: the recorded numbers still take the ordinary path.

    Without this, 'always print POST-FIX' would pass the test above.
    """
    _, sha_before = _record()
    runs_path, spec_path = _write_inputs(tmp_path, post_fix=False)
    out_path = tmp_path / "recorded.json"
    proc = _run(tmp_path, runs_path, spec_path, out_path)

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert POST_FIX_PREFIX not in proc.stdout
    fresh = json.loads(out_path.read_text())
    assert fresh["post_fix"] is False
    assert fresh["ok"] is True
    assert fresh["problems"] == []
    assert hashlib.sha256(RECORD.read_bytes()).hexdigest() == sha_before


def test_naming_the_record_as_out_never_rewrites_it(tmp_path):
    _, sha_before = _record()
    runs_path, spec_path = _write_inputs(tmp_path, post_fix=True)
    proc = _run(tmp_path, runs_path, spec_path, RECORD)

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.startswith(POST_FIX_PREFIX), proc.stdout[-2000:]
    assert NOT_REWRITING in proc.stdout
    assert hashlib.sha256(RECORD.read_bytes()).hexdigest() == sha_before
