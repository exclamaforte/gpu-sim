"""Mutation for fl42_live_gate_rederivation (gpu-sim-fl42).

Restores the pre-fix gate_decision input: it reads the row's stored residual_us
column (the deleted size table's value) instead of the live contract
nearest_residual(row['size']) = RESIDUAL_US = 1.184 us.

Bound test:
tests/test_ac3_plant.py::test_decision_table_thresholds_are_rederived_from_inputs_with_tolerance
re-derives every threshold from kernel_us / within_std_us / size and requires
gate_decision to agree within 1e-9 us, so this mutation fails that assertion.
"""
import os

MUTATIONS = {
    "fl42_live_gate_rederivation":
        "fl42: gate_decision reads the stored residual_us (0.078 us deleted-table value) again"
}


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-8zqr", "measure.py")
    text = open(path).read()
    anchor = "    residual = nearest_residual(row.get(\"size\"))\n"
    if anchor not in text:
        raise RuntimeError(
            "fl42_live_gate_rederivation: live residual line not found in measure.py")
    replacement = (
        "    residual = row.get(\"residual_us\", "
        "row.get(\"stored_residual_us_provenance_only\", 0.078))  "
        "# MUTATED: stored residual\n")
    open(path, "w").write(text.replace(anchor, replacement, 1))
    return text, path
