"""gpu-sim-umk4: revert the 7q3w.5 gate citation to the unqualified old sentence.

tests/test_umk4_stale_record_wording.py::test_7q3w5_not_modelled_record_regenerates_deterministically
must fail by ASSERTION when this plant is applied.

The replacement changes the target's byte length (gpu-sim-96uk).
"""
import os

MUTATIONS = {
    "umk4_7q3w5_gate_citation_revert":
        "umk4: restore the unqualified 7q3w.5 gate claim and old delta prose in gen_metrics.py",
}

NEW = '''    "scripts/gate.sh --fast PASS at tip 9959349c (15 hard stages passed, 0 failed, "
    "1 skipped = the suite, which --fast skips); gate logs "
    ".lab/gate-logs/9959349c-20261123T022834Z. At 84302e3b only this metrics file "
    "had changed after the 9959349c gate, and the directory was then otherwise "
    "byte-identical to 6180b8cb. Later landed commits (a248114b, 26cd176d, 2e18203f) "
    "and this umk4 branch changed the directory further; the current changed paths "
    "after the 9959349c gate are listed below. UNVERIFIABLE FOR THIS TIP: handle none, "
    "because the rows are a gpqueue GPU job (20261123t014332-bef05369) and gpqueue "
    "keeps no .lab/runs record; the gate directory is the record. delta: "
    "experiments/gpu-sim-7q3w.5/capture.py, "
    "experiments/gpu-sim-7q3w.5/control_record.json, "
    "experiments/gpu-sim-7q3w.5/gen_metrics.py, "
    "experiments/gpu-sim-7q3w.5/measure.json, "
    "experiments/gpu-sim-7q3w.5/metrics.json; earlier, umk4 regenerated this record "
    "through its deterministic measuring mode after rewriting the stale dmabuf "
    "wording; earlier, the gate at 6180b8cb was RED on this very file (append-only "
    "row dliz_gate_citations: 'no run handle cited'), and the gate at 03202cc4 was "
    "13/15 on v5l3_pin_coverage (numeric-thread pins missing from run.sh, fixed "
    "before 6180b8cb)."
'''

OLD = '''    "scripts/gate.sh --fast PASS at tip 9959349c (15 hard stages passed, 0 failed, "
    "1 skipped = the suite, which --fast skips); gate logs "
    ".lab/gate-logs/9959349c-20261123T022834Z. This tip adds the ledger row and "
    "mutation binding the wedge predicate; experiments/gpu-sim-7q3w.5/ is otherwise "
    "byte-identical to 6180b8cb, and this metrics file is the only change after the "
    "gate. UNVERIFIABLE FOR THIS TIP: handle none, because the rows are a gpqueue "
    "GPU job (20261123t014332-bef05369) and gpqueue keeps no .lab/runs record; the "
    "gate directory is the record. delta: umk4 regenerated this record through its "
    "deterministic measuring mode after rewriting the stale dmabuf wording; earlier, "
    "the gate at 6180b8cb was RED on this very file (append-only row "
    "dliz_gate_citations: 'no "
    "run handle cited'), and the gate at 03202cc4 was 13/15 on v5l3_pin_coverage "
    "(numeric-thread pins missing from run.sh, fixed before 6180b8cb)."
'''


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.5", "gen_metrics.py")
    backup = open(path).read()
    if backup.count(NEW) != 1:
        raise RuntimeError("umk4_7q3w5_gate_citation_revert: corrected GATE block not found")
    mutated = backup.replace(NEW, OLD, 1)
    if mutated == backup or len(mutated.encode()) == len(backup.encode()):
        raise RuntimeError(
            "umk4_7q3w5_gate_citation_revert: mutation changed nothing or kept byte length")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
