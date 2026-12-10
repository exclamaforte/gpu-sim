"""Pin the implementer skill's review-request sizing rule (gpu-sim-7mv0).

The skill used to tell the worker to call `lab review-request` "with an explicit
bash tool timeout >= 900" because the full suite took "~465s on this box".  A
PAIRED request runs two suite sides, and one side measured 1298.54s (gpu-sim-eedx
attempt 10) and 1379.81s (attempt 9) at load ~20 on this 2-core box, so the number
was below the FIRST side: two gpu-sim-nr0w gates were killed mid-run, and the
failure shape (attempt row state=requested, gateout.json {state: running} with a
DEAD gate_pid, no gate-logs dir) reads like a hang, so the worker retried blindly.

The skill now states the rule instead of a number.  This test is the plant for
the ledger row: mutation 7mv0_skill_text restores the fixed-timeout sentence and
must fail here.

gpu-sim-ox8f corrected three measurable details in that paragraph and moved this
pin with them, because a pin that guards a false statement is worse than none:
the floor must equal the formula (1379.81*2 + 300 = 3059.62s, so >= 3060s, not
3000s), the 1379.81s figure's suite log was overwritten by attempt 10 so the
paragraph says it cannot be re-read, and the run tool DEFAULTS TO 1h -- the old
"no tool timeout at all" claim was exactly the silent-death failure mode 7mv0
documents (3059.62s inside a 3600s default is 540s of unmeasured headroom).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".pi" / "skills" / "lab-implementer" / "SKILL.md"


def test_no_fixed_timeout_instruction():
    text = SKILL.read_text()
    assert "explicit bash tool timeout >= 900" not in text, (
        "the fixed 900s instruction is back: a paired request runs two suite "
        "sides, and one measured side was 1298.54s/1379.81s, so 900s is below "
        "the first side and the gate dies mid-run"
    )
    assert "takes ~465s on this box" not in text, (
        "the ~465s figure is back as a sizing instruction; it is the idle-host "
        "case, not a forecast of a paired suite side"
    )
    assert "no tool timeout at all" not in text, (
        "the claim that the run tool has no tool timeout is back: it defaults "
        "to 1h, and a 3059.62s paired gate fits that default by only 540s"
    )


def test_rule_names_timeout_floor_surviving_cite_and_default():
    """The rule's parts must survive: honest floor, re-read evidence, 1h default."""
    text = SKILL.read_text()
    for needle in (
        "defaults to a 1h timeout",
        "MEASURED suite side x2 + 300s",
        "3059.62s",
        "OVERWROTE attempt 9's suite log",
        "verify the request is ALIVE",
        ".lab/gate-logs/<tip>-*/",
        "`gate_pid` is DEAD",
    ):
        assert needle in text, (
            "the review-request rule lost its {0!r} clause; a worker without it "
            "sizes the gate from a guess, cites evidence nobody can open, or "
            "mistakes a killed gate for a wedge".format(needle)
        )
