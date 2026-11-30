"""Revert the gate's third outcome: a deferred stage goes back to being a plain failure.

gpu-sim-p3cu: before this, a stage the machine prevented (its subprocesses killed by SIGBUS under
memory pressure) failed the gate and the run ended 'MANIFEST FAILED: 14 passed, expected 15', which
reads as a branch red.  Removing the rc=3 branch restores exactly that shape, so the bound test must
fail by ASSERTION on the missing 'DEFERRED_STAGES' handling -- not by an exception and not by a
build error.
"""
MUTATIONS = {"p3cu_deferred_stage": "a hard stage the machine prevented is DEFERRED, its own outcome, never a pass (gpu-sim-p3cu)"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "gate.sh")
    backup = open(path).read()
    needle = '  if [ "$stage_rc" -eq 3 ]; then'
    if needle not in backup:
        raise RuntimeError("p3cu_deferred_stage mutation did not apply: the rc=3 branch moved")
    mutated = backup.replace(needle, '  if false; then  # MUTANT: no third outcome', 1)
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
