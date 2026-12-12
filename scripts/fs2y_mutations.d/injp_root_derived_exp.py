"""injp: put the ROOT-DERIVED artifact dir back into one audited run script.

The defect injp removes is a measuring mode that finds its own directory through
the git root: from the copy the staleness stage runs in, that resolves to the REAL
tree, the recording is written there, and the copy's declared output never
appears (measured on gpu-sim-so38 at the c55k tip e5c66bcc, 2026-12-12).

This mutation restores the pre-fix header of experiments/gpu-sim-so38/run.sh --
the measured example -- and nothing else. The dynamic guard arm (which copies the
artifact at the stage's depth, deletes the declared outputs and runs the declared
command in the copy) must then FAIL by assertion, and so must the static corpus
scan; a record that cannot see the defect it exists to catch is not evidence.
"""
MUTATIONS = {
    "injp_root_derived_exp":
        "injp: the measured example derives its artifact dir from the git root again "
        "(the pre-fix header of experiments/gpu-sim-so38/run.sh)",
}

NEEDLE = 'EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"'
OLD = (
    'cd "$(git rev-parse --show-toplevel)"\n'
    'EXP="$PWD/experiments/gpu-sim-so38"\n'
    'ARM="$PWD/experiments/gpu-sim-7q3w.3/gpu_arm.sh"\n'
    'B="$PWD/.lab/tmp/so38"\n'
)


def apply(root):
    import os
    path = os.path.join(root, "experiments", "gpu-sim-so38", "run.sh")
    body = open(path).read()
    start = body.index(NEEDLE)
    end = body.index('MODE="${1:-run}"')
    if start > end:
        raise RuntimeError("injp mutation did not apply: the header moved "
                           "(re-point the mutation)")
    backup = body
    with open(path, "w") as f:
        f.write(body[:start] + OLD + body[end:])
    return backup, path
