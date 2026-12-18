"""gpu-sim-0n92: gpu-sim-injp README names 66 files and the 6ofy CONSUMERS entry.

R1-clean: reads committed bytes only; no live harness, bd, GPU or network.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "experiments" / "gpu-sim-injp" / "README.md"
SIX = ROOT / "experiments" / "gpu-sim-6ofy"
INJP_AUDIT = "experiments/gpu-sim-injp/audit_copy_safe.py"


def test_injp_readme_states_66_files_and_6ofy_consumers_inventory():
    text = README.read_text()
    assert "48 copy-safety-fix artifacts changed, 66 files" in text
    assert "48 copy-safety-fix artifacts changed, 65 files" not in text
    assert "`gpu-sim-6ofy` CONSUMERS inventory" in text
    assert "`experiments/gpu-sim-injp/audit_copy_safe.py`" in text and "`not_a_consumer`" in text
    assert "17f156d4" in text
    assert "`scan_consumers.py`, `consumers.json`" in text
    assert "`metrics.json`, `output.log`" in text

    consumers_bytes = (SIX / "consumers.json").read_bytes()
    consumers = json.loads(consumers_bytes)
    entries = [c for c in consumers["consumers"] if c["path"] == INJP_AUDIT]
    assert len(entries) == 1, entries
    entry = entries[0]
    assert entry["kind"] == "not_a_consumer" and entry["moves_now"] is False
    assert "never imports measure.py" in entry["why"]

    record = json.loads((SIX / "metrics.json").read_text())
    assert record["consumers"]["sha256"] == hashlib.sha256(consumers_bytes).hexdigest()
    rec_entries = [c for c in record["consumers"]["consumers"] if c["path"] == INJP_AUDIT]
    assert len(rec_entries) == 1 and rec_entries[0] == entry
