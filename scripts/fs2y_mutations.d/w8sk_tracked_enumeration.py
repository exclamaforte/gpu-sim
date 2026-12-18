"""w8sk: restore the directory listing that let an untracked ledger json into the tests."""
import os

MUTATIONS = {
    "w8sk_tracked_enumeration":
        "w8sk ledger node-id guard lists the directory from disk again and sees untracked json (gpu-sim-w8sk)",
}

TARGET = '''    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--", LEDGER_DIR_REL],
        capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(
            "git ls-files failed for %s in %s: %s"
            % (LEDGER_DIR_REL, root, (out.stderr or "").strip()))
    return sorted(p for p in out.stdout.split("\\0") if p and is_row_path(p))
'''

REPLACEMENT = '''    ddir = os.path.join(str(root), LEDGER_DIR_REL)  # MUTATION: list the directory
    if not os.path.isdir(ddir):
        return []
    return sorted(os.path.join(LEDGER_DIR_REL, fn)
                  for fn in os.listdir(ddir) if fn.endswith(".json"))
'''


def apply(root):
    path = os.path.join(root, "scripts", "ledger_rows.py")
    backup = open(path).read()
    if backup.count(TARGET) != 1:
        raise RuntimeError("w8sk_tracked_enumeration: tracked_row_paths anchor moved")
    mutated = backup.replace(TARGET, REPLACEMENT, 1)
    if mutated == backup:
        raise RuntimeError("w8sk_tracked_enumeration: mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
