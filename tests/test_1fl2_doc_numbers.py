"""gpu-sim-1fl2: the fabric-band paragraph quotes the LANDED (bbx5) record.

The paragraph at the end of docs/training-parallelism-sim.md quoted the
pre-rework analysis: "5 of 12 ... flip", "8.79% worst-case regret", a 2.58%
flipped-row margin, and minimax search counts (1110/901/388 configs, 8.7891%).
bbx5 landed the re-derivation at main 7c6528cf (the landed Pareto table and
elq2's winner had been priced by the retired nccl_cost.py price), and the
committed record experiments/gpu-sim-bbx5/metrics.json says something else:
6 of 12 flip (6 invariant), worst-case regret 3.3176% carried by
405b/default/batch=1 (base margin 8.59%), and one base winner moves
(llama3-8b/ring all_to_all/batch=1: tp=5 pp=10 cp=16, margin 1.57 -> tp=2
pp=20 cp=20, margin 2.30).

These tests pin the paragraph to that record's BYTES, not to a memory of them:
every decimal it quotes must appear in the record at the quoted precision, the
retired claims must be gone, and the paragraph must name the record it cites.
The negative control is deliberate: a decimal the record does not carry must be
reported unprovenanced, so "the checker passed" cannot mean "the checker cannot
fail".
"""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "training-parallelism-sim.md"
RECORD = REPO / "experiments" / "gpu-sim-bbx5" / "metrics.json"
RECORD_REL = "experiments/gpu-sim-bbx5/metrics.json"
MARKER = "**Fabric-band robustness (gpu-sim-bbx5"

# The claims the pre-bbx5 paragraph made; none may survive as current.
RETIRED = ("5 of 12", "8.79", "2.58", "8.7891", "1110", "901/901", "388",
           "gpu-sim-bch9).**")

DECIMAL_RE = re.compile(r"\d+\.\d+")


def _paragraph(text):
    i = text.find(MARKER)
    assert i >= 0, (
        "docs/training-parallelism-sim.md no longer has the bbx5 fabric-band paragraph "
        "(marker %r); re-point this test rather than deleting it" % MARKER)
    end = text.find("\n\n", i)
    return text[i:end if end > 0 else len(text)]


def _record_values(path=RECORD):
    import json
    values = set()

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            values.add(float(node))

    walk(json.loads(path.read_text()))
    return values


def _unprovenanced(paragraph, values):
    """Decimals quoted at a precision the record's values cannot supply."""
    bad = []
    for quoted in sorted(set(DECIMAL_RE.findall(paragraph))):
        places = len(quoted.split(".")[1])
        if not any(round(v, places) == float(quoted) for v in values):
            bad.append(quoted)
    return bad


def test_every_decimal_in_the_paragraph_is_in_the_landed_record():
    paragraph = _paragraph(DOC.read_text())
    assert RECORD.is_file(), (
        "%s is missing: the paragraph cites it as the source of every number, so its "
        "numbers have no provenance without it" % RECORD_REL)
    bad = _unprovenanced(paragraph, _record_values())
    assert bad == [], (
        "these decimals are quoted in the fabric-band paragraph but do not occur in %s at "
        "the quoted precision: %r" % (RECORD_REL, bad))


def test_the_retired_claims_are_gone():
    """The pre-rework table must not survive as current anywhere in the paragraph."""
    paragraph = _paragraph(DOC.read_text())
    present = [claim for claim in RETIRED if claim in paragraph]
    assert present == [], (
        "the paragraph still carries pre-bbx5 claim(s) %r; bbx5 re-derived them from the "
        "collapsed-mirror pricing (gpu-sim-1fl2)" % present)


def test_the_paragraph_cites_the_record_it_quotes():
    paragraph = _paragraph(DOC.read_text())
    assert RECORD_REL in paragraph, (
        "the paragraph does not name %s, so a reader cannot trace its numbers" % RECORD_REL)
    # ... and the citation is not bare: the fields it draws from are named too.
    assert "pareto.rows" in paragraph and "pareto.aggregates" in paragraph, paragraph[-300:]


def test_the_checker_rejects_a_number_the_record_does_not_carry():
    """Negative control: 'every decimal is provenanced' must be able to FAIL."""
    values = _record_values()
    assert _unprovenanced("worst-case regret is 7.77% here", values) == ["7.77"]
    # ... and the live paragraph must pass the SAME check (no vacuous arm).
    assert _unprovenanced(_paragraph(DOC.read_text()), values) == []
