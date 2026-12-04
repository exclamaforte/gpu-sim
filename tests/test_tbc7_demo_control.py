#!/usr/bin/env python3
"""gpu-sim-tbc7: the demo-control gate stage fails when the shim layer changes under the record."""
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
import importlib.util
spec = importlib.util.spec_from_file_location("ctl", REPO / "scripts" / "check_nccl_demo_control.py")
ctl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ctl)


class DemoControlTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        for rel in ctl.INPUTS:
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, p)
        self.record = self.root / "control_record.json"

    def tearDown(self):
        self._tmp.cleanup()

    def _write_record(self):
        per = {rel: hashlib.sha256((self.root / rel).read_bytes()).hexdigest() for rel in ctl.INPUTS}
        self.record.write_text(json.dumps({"job_id": "J", "commit": "C", "date": "D",
                                           "inputs_digest": ctl.digest(self.root), "per_input": per}))

    def test_the_committed_record_passes(self):
        ok, msg = ctl.verdict(REPO, REPO / "experiments" / "gpu-sim-7q3w.5" / "control_record.json")
        self.assertTrue(ok, msg)
        self.assertIn("NUMERICS RUN OK", json.loads((REPO / "experiments" / "gpu-sim-7q3w.5" /
                                                     "control_record.json").read_text()).get("verdict", ""))

    def test_a_changed_shim_fails_the_stage(self):
        self._write_record()
        self.assertTrue(ctl.verdict(self.root, self.record)[0])
        target = self.root / "experiments/gpu-sim-7q3w.4/shim/cudart.c"
        target.write_text(target.read_text() + "\n/* a change nobody re-ran the demo for */\n")
        ok, msg = ctl.verdict(self.root, self.record)
        self.assertFalse(ok)
        self.assertIn("cudart.c", msg)
        self.assertIn("gpqueue.py submit", msg)

    def test_a_missing_record_fails_the_stage(self):
        ok, msg = ctl.verdict(self.root, self.record)
        self.assertFalse(ok)
        self.assertIn("no demo control record", msg)


if __name__ == "__main__":
    unittest.main()
