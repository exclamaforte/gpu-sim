"""Mutation for gpet_etof_causal_base (gpu-sim-gpet).

Restores the pre-fix branch-only merge-base equality on main: forces
record_landed=False so main compares its moving HEAD with the recorded pre-land
base_commit by string prefix and fails the landed record check.

Bound test:
tests/test_gpet_etof_causal_base.py::test_etof_causal_base_is_checked_against_merge_base_and_main_history
expects --check rc=0 on main after the fast-forward land and on later lands, so
this mutation fails that assertion.
"""
import os

MUTATIONS = {
    "gpet_etof_causal_base":
        "gpet: etof record check uses branch-only merge-base equality on main"
}


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-etof", "gen_metrics.py")
    text = open(path).read()
    old = ('    record_landed = _git_ok(\n'
           '        "cat-file", "-e", f"{ref}:experiments/gpu-sim-etof/metrics.json")\n')
    new = ('    record_landed = False  '
           '# MUTATED: branch-only merge-base equality (gpu-sim-gpet)\n')
    if old not in text:
        raise RuntimeError(
            "gpet_etof_causal_base: record_landed anchor not found")
    mutated = text.replace(old, new, 1)
    if mutated == text:
        raise RuntimeError("gpet_etof_causal_base: mutation changed nothing")
    open(path, "w").write(mutated)
    return text, path
