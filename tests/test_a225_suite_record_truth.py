"""gpu-sim-a225: qlac's SUITE.md must quote its own operands and its own runs.

The bead corrects three lines of a LANDED record:

  1. "170 segments, 16.86 GB" -- 16.86 GB is not 170 x 75,505,664 B; the
     product is 12.84 GB = 11.95 GiB, which is the record's own measured line
     ("170 segments, 170 x 75,505,664 B = 12.84 GB = 11.95 GiB, zero live
     owners, /dev/shm at 80%").
  2. The record cited only its author's clean run (1391 passed) and omitted
     the pre-submit capture that GATED the submission (1 failed, 1390 passed,
     982.51 s), whose one failure is the harness's recorded host-resource
     candidate tests/test_vuoq_collect_guard.py::
     test_checker_refuses_syntax_breaking_plant.
  3. "2026-11-30 07:53Z" was local time labelled Z; 07:53 PST = 15:53Z.

`experiments/gpu-sim-a225/verify_suite_record.py` is the one implementation of
the proof (the gate's record run and this test share it, so they cannot drift),
and every claim is a function of the COMMITTED document, never of .lab/runs.

The negative control is deliberate: the checker must REJECT the pre-a225
misquote, so "the checker passed" cannot mean "the checker cannot fail".
"""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "experiments" / "gpu-sim-qlac" / "SUITE.md"
VERIFY = REPO / "experiments" / "gpu-sim-a225" / "verify_suite_record.py"
METRICS = REPO / "experiments" / "gpu-sim-a225" / "metrics.json"

_spec = importlib.util.spec_from_file_location("a225_verify", VERIFY)
assert _spec is not None and _spec.loader is not None
_verify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_verify)


def _text():
    return DOC.read_text()


def test_the_segment_arithmetic_is_the_product_of_its_operands():
    facts, problems = _verify.check_text(_text())
    want = ("%d x %s B = %.2f GB = %.2f GiB"
            % (facts["segments"], f'{facts["segment_bytes"]:,}',
               facts["gb_2dp"], facts["gib_2dp"]))
    assert want in _text(), (
        "the record does not state its own product %r; the audited defect was "
        "'170 segments, 16.86 GB', which is what you get when the total is "
        "copied instead of computed" % want)
    # recompute here, not only in the module under test
    assert 170 * 75_505_664 == facts["total_bytes"] == 12_835_962_880
    assert (facts["gb_2dp"], facts["gib_2dp"]) == (12.84, 11.95)
    assert problems == [], problems


def test_the_doc_quotes_what_the_capture_said():
    text = _text()
    assert _verify.CAPTURE_SUMMARY in text, (
        "the pre-submit's own capture summary is not quoted; the record still "
        "shows only the cleaner serialized run")
    assert _verify.FAILED_ID in text, (
        "the capture's one failing id is not named, so a reader comparing the "
        "two runs has to reconcile '0 failed' against '1 failed' unassisted")


def test_the_retired_values_are_gone():
    text = _text()
    present = [old for old in _verify.RETIRED if old in text]
    assert present == [], (
        "the record still carries pre-a225 claim(s) %r: 16.86 GB is not the "
        "product of its operands; 1388 passed / 898.92 s is not the capture; "
        "07:53Z was local time labelled Z" % present)


def test_the_stamp_is_utc_labelled():
    text = _text()
    assert _verify.STAMP in text, (
        "the measurement stamp must say 15:53Z (07:53 PST): the old line "
        "labelled local time as Z")
    assert "2026-11-30 07:53Z" not in text


def test_the_artifacts_own_readme_follows_its_operands():
    """The rework block: the README repeated the mis-multiplied total it corrects."""
    text = (REPO / "experiments" / "gpu-sim-a225" / "README.md").read_text()
    facts, problems = _verify.check_readme(text)
    assert problems == [], problems
    assert facts["readme_arithmetic_ok"] is True
    assert facts["readme_retired_total_present"] is False
    want = "170 x 75,505,664 B = 12,835,962,880 B"
    assert want in text, "the README must state the product of its operands: %r" % want
    # negative control: the exact text the verdict caught must be refused
    doctored = text.replace(want, "170 x 75,505,664 B = 15,835,962,880 B", 1)
    assert doctored != text
    facts2, problems2 = _verify.check_readme(doctored)
    assert facts2["readme_arithmetic_ok"] is False
    assert facts2["readme_retired_total_present"] is True
    assert problems2, "the checker must red on the mis-multiplied total"


def test_the_checker_rejects_the_previous_misquote():
    """Negative control: the checker must red on the pre-fix text."""
    text = _text()
    assert _verify.check_text(text)[1] == [], "the fixed document must pass"
    doctored = text.replace(
        _verify.CAPTURE_SUMMARY,
        "1 failed, 1388 passed, 17 skipped, 4 deselected in 898.92 s", 1)
    assert doctored != text, "the doctoring did not apply"
    facts, problems = _verify.check_text(doctored)
    assert facts["retired_present"] == ["1388 passed", "898.92 s"], facts
    assert any("retired claim" in p for p in problems), problems
    # ... and the committed metrics are the document's, byte for byte
    readme = (REPO / "experiments" / "gpu-sim-a225" / "README.md").read_text()
    assert json.loads(METRICS.read_text()) == _verify.record(
        _verify.check_all(text, readme)[0]), (
        "experiments/gpu-sim-a225/metrics.json is not what the committed "
        "document derives (run: bash experiments/gpu-sim-a225/run.sh --measure)")


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
    print("a225: all arms passed")
