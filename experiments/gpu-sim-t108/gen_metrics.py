#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-t108 -- every number is COMPUTED, never hand-typed.

The bead's claim is a POLICY claim about the ledger's self-reference rule: an ASSEMBLED
checker path is now a reference (the measured evasion), an in-process load is still an
import, an execution is still an execution, and the three rows whose bound NODE is an
in-process test of the checker are admitted by name (SELF_REFERENCE_EXEMPT) instead of
by a spelling trick.

`--write` rewrites experiments/gpu-sim-t108/metrics.json; the gate re-executes run.sh and
byte-compares that file, so the serialisation here is the single source of its bytes.
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# injp: ART is THIS file's dir -- in the staleness stage's copy that is the COPY,
# so --write re-derives the copy's record; ROOT (../..) stays the tree for reads.
ART = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))


def load_checker():
    spec = importlib.util.spec_from_file_location(
        "cao_t108_metrics", ROOT / "scripts" / "check_append_only.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pytest(*targets):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", *targets],
                          cwd=str(ROOT), env=env, capture_output=True, text=True)


def passed_count(out):
    counts = re.findall(r"(\d+) passed", out or "")
    if not counts:
        raise SystemExit("t108 metrics: pytest printed no 'N passed':\n" + (out or "")[-2000:])
    n = int(counts[-1])
    if n == 0:
        raise SystemExit("t108 metrics: pytest reported 0 passed:\n" + (out or "")[-2000:])
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)

    checker = load_checker()
    root = str(ROOT)

    # The measured evasion: `("check_append" + "_only.py")` inside spec_from_file_location.
    # On main this was False; the fold makes it a reference without making it an execution.
    evasion = "tests/test_94pp_read_only_integration.py"
    in_process = "tests/test_yy6o_integration_guard.py"
    execution = "tests/test_append_only.py"

    metrics = {
        # gpu-sim-dliz: every experiments/*/metrics.json must cite a gate or declare none.
        "gate": ("none -- CPU-only test fix; the evidence is the fs2y ledger row "
                 "replay (ledger-replay.log), no gate command in this bead"),
        "folded_evasion_is_a_reference": int(
            checker._module_references_checker(root, evasion) is True),
        "in_process_load_is_not_an_execution": int(
            checker._module_execs_checker(root, in_process) is False),
        "execution_shape_is_still_an_execution": int(
            checker._module_execs_checker(root, execution) is True),
        "self_reference_exempt_rows": len(checker.SELF_REFERENCE_EXEMPT),
        "t108_string_assembly_arms_passed":
            passed_count(pytest("tests/test_t108_string_assembly.py").stdout),
        "sxtg_rule_tests_passed":
            passed_count(pytest("tests/test_sxtg_self_reference_rule.py").stdout),
        "prose_only_negative_control_passed":
            passed_count(pytest("tests/test_append_only.py", "-k", "t108_prose_only").stdout),
        "ledger_row_present": int((ROOT / "tests" / "fs2y_ledger.d" /
                                   "t108_string_assembly.json").is_file()),
        "mutation_shard_present": int((ROOT / "scripts" / "fs2y_mutations.d" /
                                       "t108_string_assembly.py").is_file()),
    }
    text = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    if args.write:
        (ART / "metrics.json").write_text(text)
        # gfs7m: cite the tree by a STABLE token, never the (prunable) worktree path.
        print(f"t108: wrote {os.environ.get('LAB_TREE', '<tree>')}/experiments/gpu-sim-t108/metrics.json")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
