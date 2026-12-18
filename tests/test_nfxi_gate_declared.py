"""gpu-sim-nfxi (cause 1): the gate's EFFECTIVE declared-stage list must be DERIVED.

The gate declares hard stages once (_DECLARED_ALL) and derives per-mode DECLARED by
dropping the suite for --fast. A test that parsed only the literal list could not
see a per-mode override appended after the derivation (gpu-sim-y4xs): it passed
while full-mode DECLARED was wrong.

These arms evaluate the derivation itself in bash (extracted source, never running
gate.sh) for FAST=0 and FAST=1 and compare the effective DECLARED array against
the stages the gate actually runs. Deliberately does not mention any checker
module by name: the ledger refuses rows whose bound module names the checker
(gpu-sim-t108), and this test must be bindable as a ledger liveness row.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts" / "gate.sh"
SUITE = "pytest tests/"


def _extract_declared_block(text):
    m = re.search(r"(?ms)^_DECLARED_ALL=\(.*?\)\n", text)
    assert m is not None, (
        "gate.sh must keep hard stage names in a single _DECLARED_ALL list; a per-mode copy is "
        "how gpu-sim-0fr1 made --fast green while the full gate went red")
    return m.group(0)


def _extract_derivation_region(text):
    m = re.search(r"(?ms)^DECLARED=\(\)\n.*?^unset _stage\n", text)
    assert m is not None, "gate.sh must derive DECLARED from _DECLARED_ALL and unset _stage"
    prefix = []
    for line in text[m.end():].splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith('run_hard "') or stripped.startswith('run_advisory "'):
            break
        prefix.append(line)
    # The opening guard of the first stage call belongs to the stage loop, not
    # to the derivation; any earlier lines (e.g. a per-mode override) must still
    # be evaluated or the plant would be invisible here.
    while prefix and not prefix[-1].strip():
        prefix.pop()
    if prefix and prefix[-1].rstrip().endswith(" then"):
        prefix.pop()
    return m.group(0) + "".join(prefix)


def _effective_declared(text, fast):
    block = _extract_declared_block(text)
    region = _extract_derivation_region(text)
    snippet = (
        "set -uo pipefail\n"
        f"FAST={fast}\n"
        f"{block}\n"
        f"{region}\n"
        "printf '%s\\n' \"${DECLARED[@]}\"\n"
    )
    r = subprocess.run(["bash", "-c", snippet], capture_output=True, text=True)
    assert r.returncode == 0, (
        f"gate.sh derivation evaluation failed for FAST={fast}: {r.stderr.strip()}")
    return r.stdout.splitlines()


def _ran_hard_names(text):
    ran = re.findall(r'^\s*run_hard "([^"]+)"', text, re.M)
    assert len(ran) >= 12, f"parsed only {len(ran)} run_hard stages: {ran}"
    assert len(set(ran)) == len(ran), f"duplicate run_hard stages: {ran}"
    return ran


def _assert_suite_is_only_fast_filtered(text):
    lines = text.splitlines()
    suite_idx = [
        i for i, ln in enumerate(lines)
        if re.match(r'^\s*run_hard "pytest tests/"', ln)
    ]
    assert len(suite_idx) == 1, (
        f"expected exactly one pytest suite run_hard site, found {len(suite_idx)}")
    i = suite_idx[0]
    assert i > 0 and i + 1 < len(lines), suite_idx
    assert lines[i - 1].strip() == "if [ $FAST -eq 0 ]; then", lines[i - 1]
    assert lines[i + 1].strip() == "fi", lines[i + 1]
    for idx, ln in enumerate(lines):
        if idx == i or not re.match(r'^\s*run_hard "', ln):
            continue
        assert not ln[:1].isspace(), (
            "only the pytest suite may be fast-filtered; indented/guarded run_hard: "
            f"{ln!r}")


def _check_declared_list(text):
    ran = _ran_hard_names(text)
    _assert_suite_is_only_fast_filtered(text)
    assert SUITE in ran, "the suite stage must be declared and run in full mode"

    full = _effective_declared(text, 0)
    fast = _effective_declared(text, 1)
    # parse floors: a truncated or empty evaluation must never pass as "no mismatch"
    assert len(full) >= 12, f"evaluated only {len(full)} full-mode declared stages: {full}"
    assert len(fast) >= 12, f"evaluated only {len(fast)} fast-mode declared stages: {fast}"
    assert SUITE in full, f"full-mode DECLARED lost the suite: {full}"
    assert SUITE not in fast, f"fast-mode DECLARED ran the suite: {fast}"
    assert len(set(full)) == len(full), f"duplicate full-mode stages: {full}"
    assert len(set(fast)) == len(fast), f"duplicate fast-mode stages: {fast}"

    assert set(full) == set(ran), (
        "full DECLARED and run_hard stages disagree -- "
        f"run but not declared: {sorted(set(ran) - set(full))}; "
        f"declared but not run: {sorted(set(full) - set(ran))}")
    assert set(fast) == set(ran) - {SUITE}, (
        "--fast DECLARED must drop exactly the suite and nothing else -- "
        f"fast declared but not run: {sorted(set(fast) - (set(ran) - {SUITE}))}; "
        f"run but not fast declared: {sorted((set(ran) - {SUITE}) - set(fast))}")

    # the manifest comparator is live: a stage that ran but is no longer declared is reported
    sys.path.insert(0, str(ROOT / "scripts"))
    import gate_manifest
    assert gate_manifest.compare(full, ran) == ([], [], []), "clean list must compare clean"
    missing, undeclared, _dupes = gate_manifest.compare(full[1:], ran)
    assert undeclared and not missing, (
        "gate_manifest did not report a stage that ran but is no longer declared "
        f"(missing={missing}, undeclared={undeclared})")
    return full, fast


def test_declared_list_covers_every_run_hard_stage():
    _check_declared_list(GATE.read_text())


def test_per_mode_override_after_derivation_fails_full_mode():
    original = GATE.read_text()
    marker = "\nunset _stage\n"
    assert original.count(marker) == 1, "unset _stage anchor moved"
    override = (
        "\nunset _stage\n"
        'if [ $FAST -eq 0 ]; then DECLARED=("pytest tests/" "docs section 0 vs model"); fi\n'
    )
    mutated = original.replace(marker, override, 1)
    assert mutated != original
    with tempfile.TemporaryDirectory(prefix="y4xs-gate-") as td:
        tmp = Path(td) / "gate.sh"
        tmp.write_text(mutated)
        try:
            with pytest.raises(AssertionError) as excinfo:
                _check_declared_list(tmp.read_text())
            msg = str(excinfo.value)
            assert "full" in msg, msg
            assert "declared" in msg, msg
        finally:
            tmp.write_text(original)
        assert tmp.read_bytes() == GATE.read_bytes()
    # positive control: the unmutated bytes pass the same property
    _check_declared_list(original)
