"""gpu-sim-y1e0: the reproducer must keep reproducing the gate-root deletion.

The measured defect is a cleanup in the harness's own suite
(tests/test_w4odr_tmpdir_preflight.py:204) that removes the CONFIGURED gate
scratch ROOT rather than the mkdtemp child it created; when that root is
/var/tmp/lab-gate, every live gate's sandbox in a sibling directory disappears
mid-run. experiments/gpu-sim-y1e0/reproduce_foreign_land.py reproduces the
shape on a throwaway root and exits 0 only on an exact reproduction.

This test runs it. The plant (scripts/fs2y_mutations.d/y1e0_safe_cleanup.py)
changes the reproducer to the SAFE shape (remove its own mkdtemp child, not the
parent) -- the shape the harness fix adopted -- and this test must then FAIL,
because a reproducer that no longer reproduces is not evidence.

CPU-only, seconds, and it never touches the real shared root: the watcher and
the deleter both work under pytest's tmp_path.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "experiments" / "gpu-sim-y1e0" / "reproduce_foreign_land.py"
README = ROOT / "experiments" / "gpu-sim-y1e0" / "README.md"


def test_the_reproducer_deletes_a_live_gate_sandbox(tmp_path):
    assert REPRO.is_file(), "the reproducer is gone; the evidence branch is empty"
    proc = subprocess.run([sys.executable, str(REPRO), "--root", str(tmp_path)],
                          capture_output=True, text=True, timeout=120)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-3000:]
    assert "REPRODUCED" in out, out[-3000:]
    # the exact facts, read from the reproducer's own report
    start = out.index("{")
    facts = json.loads(out[start:out.index("}", start) + 1])
    assert facts["root_saw_identity_change"] is True, facts
    assert facts["live_gate_sentinel_is_gone"] is True, facts
    assert facts["root_is_gone"] is True, facts
    assert facts["root_and_live_were_real_dirs_before"] is True, facts


def test_the_readme_names_the_measured_deleter():
    text = README.read_text()
    assert "test_w4odr_tmpdir_preflight.py:204" in text
    assert "rmtree" in text
