"""001k: remove the wholesale .lab/ ignore rule so lab runtime state dirties a fresh clone."""
import os

MUTATIONS = {
    "001k_lab_gitignore":
        "001k remove wholesale .lab/ ignore rule so lab runtime state dirties a fresh clone (gpu-sim-001k)",
}

TARGET = '''# gpu-sim-001k: the WHOLE .lab/ tree is runtime state -- gates, runs, inbox,
# review-submits, gate-logs, tmp, sockets, daemon files. Nothing under .lab/ is
# tracked (`git ls-files .lab/` is empty), so ignore it wholesale: a fresh clone
# plus one lab run must leave `git status --porcelain` clean. The per-path rules
# below are kept as documentation of what used to be listed.
.lab/
'''

REPLACEMENT = '''# MUTATION: wholesale .lab/ ignore rule removed
'''


def apply(root):
    path = os.path.join(root, ".gitignore")
    backup = open(path).read()
    if backup.count(TARGET) != 1:
        raise RuntimeError("001k_lab_gitignore: .lab/ rule anchor moved")
    mutated = backup.replace(TARGET, REPLACEMENT, 1)
    if mutated == backup:
        raise RuntimeError("001k_lab_gitignore: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
