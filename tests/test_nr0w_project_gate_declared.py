"""gpu-sim-nr0w: the presubmit must RUN this repo's own deletion checker.

The defect the bead measured (2026-12-09, gpu-sim-eedx at 52f24ef0): the repo gate's hard stage
was RED (scripts/check_deletes_landed.py --strict -> rc=1, 13 uncovered deletions; the repo
receipt .lab/gate-logs/52f24ef0-.../RUN.json records stages_failed 1, "deletes landed" fail)
while the lab credential said ok=true (.lab/gates/gpu-sim-eedx.gateout.json), because the harness
presubmit never invoked scripts/gate.sh and honoured a free-text ASSERT-LOSS-OK paragraph that
check_deletes_landed.py explicitly refuses.

The fix is one key in lab.gate.json: presubmit.project_gate names the checker, which the harness
reads from the OWNING checkout (lab.py gate_config) and runs AT THE SUBMITTED TIP, deriving ok
from its exit code. This test pins the declaration, because a config file is exactly the kind of
thing that silently loses a key in a later edit -- and the failure mode is not a red test, it is
a green gate that never ran.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "lab.gate.json"
CHECKER = "python3 scripts/check_deletes_landed.py --strict"


class ProjectGateTest(unittest.TestCase):
    def test_the_presubmit_declares_the_repo_deletion_checker(self):
        policy = json.loads(GATE.read_text())
        pre = policy.get("presubmit") or {}
        self.assertEqual(
            pre.get("project_gate"), CHECKER,
            "lab.gate.json must name the repo's own deletion checker as "
            "presubmit.project_gate; without it the harness grades ok from its own lint "
            "while this repo's 'deletes landed' stage can be red (measured on "
            "gpu-sim-eedx at 52f24ef0)")
        # The timeout travels with it: the harness's hard cap is 600s, and this gate must
        # stay far inside it (the checker costs ~2s; the full fast gate measured 363s).
        self.assertEqual(int(pre.get("timeout") or 0), 3000,
                         "lab.gate.json presubmit.timeout must stay 3000 (the project gate "
                         "is the cheap checker, not the 363s full gate -- gpu-sim-edv5)")
