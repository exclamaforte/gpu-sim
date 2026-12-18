"""gpu-sim-h19k: vpyz non-blocking nits (gen_metrics tautology,
shim duplicate branch, and the doc-only 7q3w.6 NOTES dmabuf correction).

R1-clean: reads committed artifact bytes and pure module functions; writes nothing.
"""
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP3 = ROOT / "experiments" / "gpu-sim-7q3w.3"
EXP6 = ROOT / "experiments" / "gpu-sim-7q3w.6"

FORBIDDEN = (
    r"driver\s+cannot\s+export",
    r"driver\s+that\s+exports",
    r"needs\s+a\s+driver\s+that\s+exports",
    r"returned\s+fd\s*<\s*0",
    r"NOT[_ ]EXERCISED",
    r"owner:\s*gpu-sim-7q3w\.6",
)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gen_metrics_detects_duplicate_failing_assertion_lines():
    gm = _load(EXP3 / "gen_metrics.py", "h19k_gen_metrics_7q3w3")
    text = (EXP3 / "output.log").read_text()
    parsed = gm.parse_transcript(text)
    assert parsed["fail_per_run"] == 8
    dup = re.sub(r"(?m)^(run (\d+): ASSERT FAIL: rank0 exit line)$", r"\1\n\1", text)
    assert dup != text
    try:
        gm.parse_transcript(dup)
    except SystemExit as exc:
        assert "duplicate failing assertion lines" in str(exc), str(exc)
    else:
        raise AssertionError("duplicate failing assertion lines were accepted")


def test_shim_has_single_mmap_failed_branch():
    src = (EXP3 / "ibverbs_shim.c").read_text()
    start = src.index("struct ibv_mr *ibv_reg_dmabuf_mr(")
    end = src.index("int ibv_dereg_mr(", start)
    body = src[start:end]
    assert body.count("map == MAP_FAILED") == 1, body
    m = re.search(r"if \(map == MAP_FAILED\) \{(.*?)\n\s*\}", body, re.S)
    assert m is not None, "MAP_FAILED branch is not a single block"
    block = m.group(1)
    assert "__atomic_store_n(&fakeib_dmabuf_last_errno, EINVAL, __ATOMIC_RELAXED);" in block
    assert "errno = EINVAL;" in block
    assert "return NULL;" in block


def test_7q3w6_notes_reports_probe_only():
    notes = (EXP6 / "NOTES.md").read_text()
    for pat in FORBIDDEN:
        hit = re.search(pat, notes, re.I)
        assert hit is None, "NOTES.md repeats stale claim %r: %r" % (
            pat, hit.group(0) if hit else "")
    flat = " ".join(notes.split())
    assert "PROBE ONLY" in flat
    assert "deliberately invalid fd (-1)" in flat
    assert "driver was not asked to export" in flat
    assert "driver can export a dma-buf" in flat
