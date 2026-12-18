"""y4xs: plant a per-mode DECLARED override after the derivation loop."""
import os

MUTATIONS = {
    "y4xs_declared_override":
        "y4xs plant a per-mode DECLARED override after unset _stage (gpu-sim-y4xs)",
}

TARGET = "unset _stage\n"

REPLACEMENT = (
    "unset _stage\n"
    'if [ $FAST -eq 0 ]; then DECLARED=("pytest tests/" "docs section 0 vs model"); fi\n'
)


def apply(root):
    path = os.path.join(root, "scripts", "gate.sh")
    backup = open(path).read()
    if backup.count(TARGET) != 1:
        raise RuntimeError("y4xs_declared_override: unset _stage anchor moved")
    mutated = backup.replace(TARGET, REPLACEMENT, 1)
    if mutated == backup:
        raise RuntimeError("y4xs_declared_override: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
