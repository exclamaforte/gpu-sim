"""gpu-sim-hw7a: the two non-blocking wording leftovers from rg0s.

  * scripts/check_fs_headroom.py's module docstring said user-space reclaim
    cannot fix metadata pressure and that the only remedy needs root -- stale
    against the REMEDY block (steps 1-4 are user-space, only step 5 needs root)
    and against the measured z8ux reclaim (839 MiB -> 1.34 GiB free metadata).
  * experiments/gpu-sim-lx7h's `unrunnable_preflight` record said a checker
    that cannot run is "rc not 0/1", omitting the opt-in unreadable-METADATA
    edge (exit 3).  gpu_run.sh refuses any rc other than 0/1/3 separately and
    reports rc 3 as the unreadable METADATA case.
"""
import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADROOM = ROOT / "scripts" / "check_fs_headroom.py"
LX7H = ROOT / "experiments" / "gpu-sim-lx7h"
GEN_METRICS = LX7H / "gen_metrics.py"
METRICS = LX7H / "metrics.json"
TRANSCRIPT = LX7H / "output.log"


def test_check_fs_headroom_docstring_remedy_is_user_space_first():
    text = HEADROOM.read_text()
    doc = ast.get_docstring(ast.parse(text), clean=False)
    assert doc is not None, "check_fs_headroom.py lost its module docstring"
    flat = " ".join(doc.split())
    assert "reclaim cannot fix it from user space" not in flat
    assert "the only remedy needs root" not in flat
    assert "The fix remains" not in flat
    assert "User-space reclamation helps" in flat
    assert "839 MiB -> 1.34 GiB" in flat
    assert "REMEDY steps 1-4" in flat
    assert "Only REMEDY step 5" in flat
    assert "sudo btrfs balance start -musage=50 /home" in flat
    assert "chunk allocations, not file counts" in flat


def _load_gen_metrics():
    spec = importlib.util.spec_from_file_location("hw7a_lx7h_gen_metrics", GEN_METRICS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lx7h_unrunnable_preflight_wording_matches_checker_exit_edges():
    gen_text = GEN_METRICS.read_text()
    metrics_text = METRICS.read_text()
    transcript = TRANSCRIPT.read_text()
    # The transcript does not pin the old phrase; it must stay byte-identical.
    assert "rc not 0/1" not in transcript
    assert "rc not 0/1" not in gen_text
    assert "rc not 0/1" not in metrics_text

    module = _load_gen_metrics()
    got, problems = module.parse(module.OUT)
    assert module.acceptance(got, problems) == []
    record = module.record(got)
    unrunnable = " ".join(record["fix"]["unrunnable_preflight"].split())
    assert "rc other than 0/1/3" in unrunnable
    assert "rc 3" in unrunnable
    assert "unreadable-METADATA refusal" in unrunnable
    assert "neither quantity tripped" in unrunnable
    derived = json.dumps(record, indent=1, sort_keys=True) + "\n"
    assert derived == metrics_text
