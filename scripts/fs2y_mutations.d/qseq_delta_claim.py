"""Mutation for qseq_delta_claim (gpu-sim-qseq).

Makes the delta-claim comparison a no-op, so a citation whose delta prose was true
when written and false after the next commit passes the stage again -- the exact state
gpu-sim-7q3w.4 shipped. The bound arm drives the production entry with that offender
and requires a failure; with the check gone the record passes, so the arm fails by
assertion.
"""
import os

MUTATIONS = {"qseq_delta_claim":
             "qseq: stop comparing a citation's delta prose with git"}


def apply(root):
    path = os.path.join(root, "scripts", "check_gate_citations.py")
    backup = open(path).read()
    anchor = "    m = DELTA_CLAUSE_RE.search(gate)\n"
    mutated = backup.replace(
        anchor, "    return False, [], None  # MUTATION\n" + anchor, 1)
    if mutated == backup:
        raise RuntimeError("qseq_delta_claim: delta_claim anchor not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
