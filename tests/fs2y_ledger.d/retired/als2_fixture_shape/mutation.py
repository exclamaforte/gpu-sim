MUTATIONS = {"als2_fixture_shape": "gpu-sim-als2: revert the nfxi fixture fix so the collect-only preflight eats the plant's fail code again"}

"""Mutation for als2_fixture_shape (gpu-sim-als2).

Restores the pre-repair shape of the nfxi fixture: its fake ``_run_pytest``
consumes a positional [fail, pass] sequence for EVERY call, so the
``--collect-only`` preflight gpu-sim-vuoq added takes the fail code and the
mutation run then reads 0.  The bound test asserts that a normally-biting plant
is not falsely refused, so it must fail once this mutation is applied.
"""

from pathlib import Path

PATH = "tests/test_nfxi_row_timeout.py"
ANCHOR = """        if isinstance(cmd, list) and "--collect-only" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "1 test collected\\n", "")
        return subprocess.CompletedProcess(cmd, seq.pop(0) if seq else 0, "", "")"""
REPLACEMENT = """        return subprocess.CompletedProcess(cmd, seq.pop(0) if seq else 0, "", "")"""


def apply(root):
    p = Path(root) / PATH
    backup = p.read_text()
    if ANCHOR not in backup:
        raise SystemExit("als2_fixture_shape: fixture anchor not found")
    p.write_text(backup.replace(ANCHOR, REPLACEMENT, 1))
    return backup, str(p)
