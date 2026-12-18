"""gpu-sim-gdpd: the allowlist derivation for test_find_session_file_cwd_scoped must describe
the skip condition the test actually computes, not a stale harness disagreement.

R1-clean: reads committed bytes only (tests/skip_allowlist.json and tests/test_session_scope.py);
no live harness, bd, GPU or network.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST_REL = "tests/skip_allowlist.json"
KEY = ("test_session_scope.py::test_find_session_file_cwd_scoped:"
       "COND:not _FIND_SESSION_CWD_SCOPED")


def test_allowlist_value_describes_the_real_skip_condition():
    allowlist = json.loads((ROOT / ALLOWLIST_REL).read_text())
    assert KEY in allowlist, "the find_session_file_cwd_scoped skip site lost its allowlist key"
    value = allowlist[KEY]
    assert isinstance(value, str) and value.strip(), value

    # The measured rule is in the test source: it probes lab.py for find_session_file and
    # session_root_key and defines _FIND_SESSION_CWD_SCOPED; the skip is `not _FIND_SESSION_CWD_SCOPED`.
    source = (ROOT / "tests" / "test_session_scope.py").read_text()
    assert "find_session_file" in source and "session_root_key" in source
    assert "_FIND_SESSION_CWD_SCOPED" in source
    assert "not _FIND_SESSION_CWD_SCOPED" in source

    # The derivation names the real condition and does NOT repeat the stale claim that a
    # working harness disagrees with the fixture and the test is skipped until fixed.
    low = value.lower()
    assert "disagrees" not in low, value
    assert "skip until harness fixed" not in low, value
    assert "find_session_file" in value and "session_root_key" in value, value
    assert "_FIND_SESSION_CWD_SCOPED is true" in value, value
    assert "test runs" in value, value
    assert "lacks" in low, value
