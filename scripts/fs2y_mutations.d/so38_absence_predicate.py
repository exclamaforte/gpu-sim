"""so38: restore the pre-fix launcher + absence predicate in the 7q3w.3 arm.

This is the defect the bead measured: the backgrounded rank-1 subshell inherits
`set -e`, so a failing run_rank exits it BEFORE the echo writes rank1.rc, and
`[[ ! -e "$RUN/rank1.rc" ]]` reads that absence as "rank1 exited 0".  A clean
run is red (file present) and a rank1 crash is green (file never written);
rank0's file was written only on failure, so absence was sound only for rank0.

tests/test_so38_rank_rc.py must FAIL by ASSERTION -- it extracts the arm's own
lines, and the old form has no `grep -qx` predicate to extract -- not by a
shell parse error.
"""
MUTATIONS = {
    "so38_absence_predicate":
        "so38: the arm reads the rank rc files' ABSENCE again, so a rank1 crash reads as success",
}

# (fixed line, pre-fix line) -- the four-line shape the bead reversed.
REVERTS = (
    ('( sleep 0.3; rc=0; run_rank 1 || rc=$?; echo "rank1 rc=$rc" > "$RUN/rank1.rc" ) &',
     '( sleep 0.3; run_rank 1; echo "rank1 rc=$?" > "$RUN/rank1.rc" ) &'),
    ('rc=0; run_rank 0 || rc=$?; echo "rank0 rc=$rc" > "$RUN/rank0.rc"',
     'run_rank 0 || echo "rank0 rc=$?" > "$RUN/rank0.rc"'),
    ('chk "grep -qx \'rank0 rc=0\' \'$RUN/rank0.rc\'"',
     'chk "[[ ! -e \'$RUN/rank0.rc\' ]]"'),
    ('chk "grep -qx \'rank1 rc=0\' \'$RUN/rank1.rc\'"',
     'chk "[[ ! -e \'$RUN/rank1.rc\' ]]"'),
)


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.3", "gpu_arm.sh")
    backup = open(path).read()
    mutated = backup
    missing = [old for old, _new in REVERTS if old not in mutated]
    if missing:
        raise RuntimeError("so38 mutation did not apply: the arm no longer has the fixed "
                           "line(s) %r (the fix moved; re-point the mutation)" % missing)
    for old, new in REVERTS:
        mutated = mutated.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("so38 mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
