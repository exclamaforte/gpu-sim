"""gpu-sim-umk4: committed record-output stale-wording liveness.

Covers the two records whose outputs/generators still said the dmabuf predicate
was NOT EXERCISED (7q3w.6, 7q3w.5).  R1-clean: reads committed bytes and pure
module functions; writes nothing.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP5 = ROOT / "experiments" / "gpu-sim-7q3w.5"
EXP6 = ROOT / "experiments" / "gpu-sim-7q3w.6"

FORBIDDEN = (
    r"NOT[_ ]EXERCISED",
    r"driver\s+that\s+exports",
    r"driver\s+cannot\s+export",
    r"needs\s+a\s+driver\s+that\s+exports",
    r"returned\s+fd\s*<\s*0",
    r"cudaGetDriverEntryPoint",
    r"fake\s+runtime\s+does\s+not\s+implement",
    r"loads\s+every\s+driver\s+symbol",
    r"model's\s+fake\s+runtime",
)


def _load(path, name):
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = old


def _assert_no_stale(label, text):
    for pat in FORBIDDEN:
        hit = re.search(pat, text, re.I)
        assert hit is None, "%s repeats stale claim %r: %r" % (
            label, pat, hit.group(0) if hit else "")


def test_7q3w6_not_demonstrated_record_regenerates_with_corrected_wording():
    gm = _load(EXP6 / "gen_metrics.py", "umk4_gen_metrics_7q3w6")
    committed_bytes = (EXP6 / "metrics.json").read_text()
    committed = json.loads(committed_bytes)
    assert committed["not_demonstrated"] == gm.NOT_DEMONSTRATED
    assert committed["narrative"] == gm.NARRATIVE
    record = {
        "bead": "gpu-sim-7q3w.6",
        "metrics": committed["metrics"],
        "narrative": gm.NARRATIVE,
        "gate": gm.GATE,
        "demonstrated": gm.DEMONSTRATED,
        "not_demonstrated": gm.NOT_DEMONSTRATED,
    }
    rebuilt = json.dumps(record, indent=2, sort_keys=True) + "\n"
    assert rebuilt == committed_bytes, "gen_metrics constants no longer render committed metrics.json"
    text = gm.NOT_DEMONSTRATED
    assert "PROBE ONLY" in text
    assert "deliberately invalid fd (-1)" in text
    assert "driver was not asked to export" in text
    _assert_no_stale("7q3w.6 gen_metrics.py NOT_DEMONSTRATED", text)
    _assert_no_stale("7q3w.6 metrics.json", committed_bytes)
    _assert_no_stale("7q3w.6 gen_metrics.py", (EXP6 / "gen_metrics.py").read_text())

    narrative = gm.NARRATIVE
    _assert_no_stale("7q3w.6 NARRATIVE", narrative)
    narrative_flat = " ".join(narrative.split())
    for needle in (
            "NCCL embeds static cudart",
            "resolved inside libnccl, not on our runtime",
            "pinned wheel's embedded cudart refuses the fake driver module",
            "after the export tables are served",
            "integrity checks failed",
            "cudaErrorSoftwareValidityNotEstablished 103",
            "NCCL-level arm UNMET-WITH-CAUSE on the pinned wheel"):
        assert needle in narrative_flat, (
            "7q3w.6 NARRATIVE lost the corrected static-cudart/103 mechanism: %r" % needle)

    job_raw = (EXP6 / "job.json").read_text()
    job = json.loads(job_raw)
    arm = job["blocked_arm"]
    for key in ("at_branch_tip_441279ff", "at_unmodified_main_36ea9846"):
        _assert_no_stale("7q3w.6 job.json " + key, arm[key]["notable"])
    tip_note = arm["at_branch_tip_441279ff"]["notable"]
    assert "PROBE ONLY" in tip_note
    assert "deliberately invalid fd (-1)" in tip_note
    assert "driver was not asked to export" in tip_note
    superseded = arm["superseded_diagnosis"]
    assert "PROBE ONLY" in superseded
    assert "deliberately invalid fd=-1" in superseded
    assert "driver was not asked to export" in superseded
    _assert_no_stale("7q3w.6 job.json", job_raw)


def test_7q3w5_not_modelled_record_regenerates_deterministically():
    gm = _load(EXP5 / "gen_metrics.py", "umk4_gen_metrics_7q3w5")
    measure = json.loads((EXP5 / "measure.json").read_text())
    assert measure["command"] == ["python3", "gen_metrics.py", "--write"]
    assert measure["gpu"] is False
    assert "metrics.json" in measure["outputs"]

    committed_bytes = (EXP5 / "metrics.json").read_text()
    committed = json.loads(committed_bytes)
    fresh = json.dumps(gm.build(), indent=2) + "\n"
    assert fresh == committed_bytes, "fresh deterministic derivation differs from committed metrics.json"
    gate = committed["gate"]
    assert "UNVERIFIABLE FOR THIS TIP" in gate
    assert "delta:" in gate
    assert "delta: this citation only" not in gate
    stale_claim = ("experiments/gpu-sim-7q3w.5/ is otherwise byte-identical to "
                   "6180b8cb, and this metrics file is the only change after the gate")
    assert stale_claim not in gate
    assert "This tip adds the ledger row and mutation binding the wedge predicate" not in gate
    assert "At 84302e3b only this metrics file had changed after the 9959349c gate" in gate
    m = re.search(r"\bdelta\b\s*[:=]?\s*([^;]*)", gate, re.I)
    assert m is not None, "the gate citation has no machine-checkable delta clause"
    expected_paths = [
        "experiments/gpu-sim-7q3w.5/capture.py",
        "experiments/gpu-sim-7q3w.5/control_record.json",
        "experiments/gpu-sim-7q3w.5/gen_metrics.py",
        "experiments/gpu-sim-7q3w.5/measure.json",
        "experiments/gpu-sim-7q3w.5/metrics.json",
    ]
    clause = m.group(1).strip()
    assert clause == ", ".join(expected_paths), clause
    assert not re.search(r"\b(only|exactly|none|zero)\b|\b\d+\s+files?\b", clause, re.I)
    for relpath in expected_paths:
        assert (ROOT / relpath).is_file(), relpath
    text = committed["error_budget"]["not_modelled"]
    assert text == gm.CAPTURE.NOT_MODELLED
    assert "PROBE ONLY" in text
    assert "deliberately invalid fd=-1" in text
    assert "driver was not asked to export" in text
    _assert_no_stale("7q3w.5 metrics.json", committed_bytes)
    _assert_no_stale("7q3w.5 capture.py", (EXP5 / "capture.py").read_text())
    _assert_no_stale("7q3w.5 gen_metrics.py", (EXP5 / "gen_metrics.py").read_text())
