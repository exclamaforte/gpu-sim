"""hw7a: revert check_fs_headroom.py's docstring to the stale root-only claim.

Bound test: tests/test_hw7a_followups.py::test_check_fs_headroom_docstring_remedy_is_user_space_first
fails by assertion when the docstring says user-space reclaim cannot fix
metadata pressure or that only root can remedy it.

The replacement changes the target's byte length (gpu-sim-96uk).
"""
import os

MUTATIONS = {
    "hw7a_headroom_docstring_root_only":
        "hw7a: check_fs_headroom.py docstring reverts to 'reclaim cannot fix' / 'only remedy needs root'",
}

NEW_BLOCK = """User-space reclamation helps when it targets the right scratch: clearing stale
gate scratch outside the tree moved free metadata 839 MiB -> 1.34 GiB
(gpu-sim-z8ux; REMEDY steps 1-4). Freeing ordinary files moves the ratio far
less: freeing 2.6 GB of data (23k .pyc) moved it 92.7% -> 92.5%, and freeing
33.5 GB earlier moved it 96.8% -> 96.6%. Those are chunk allocations, not file
counts. Only REMEDY step 5 (`sudo btrfs balance start -musage=50 /home`)
needs root; a guard that blocks all work when user-space remedies remain, or
that is keyed to the ratio instead of the thing that actually fails, becomes a
permanent outage with a number attached."""

OLD_BLOCK = """And reclaim cannot fix it from user space, which is why this matters: freeing
2.6 GB of data (23k .pyc) moved the ratio 92.7% -> 92.5%, and freeing 33.5 GB
earlier moved it 96.8% -> 96.6%. Those are chunk allocations, not file counts.
A guard that blocks all work while the only remedy needs root has to be keyed to
the thing that actually fails, or it becomes a permanent outage with a number
attached."""

NEW_LAST = """The last resort (REMEDY step 5) is `sudo btrfs balance start -musage=50 /home`;
this rule only stops the guard from refusing work the box can still do."""

OLD_LAST = """The fix remains `sudo btrfs balance start -musage=50 /home`; this rule
only stops the guard from refusing work the box can still do."""


def apply(root):
    path = os.path.join(root, "scripts", "check_fs_headroom.py")
    backup = open(path).read()
    mutated = backup
    for good, bad in ((NEW_BLOCK, OLD_BLOCK), (NEW_LAST, OLD_LAST)):
        if mutated.count(good) != 1:
            raise RuntimeError(
                "hw7a_headroom_docstring_root_only: corrected docstring block not found: %r"
                % good[:60])
        mutated = mutated.replace(good, bad, 1)
    if mutated == backup or len(mutated.encode()) == len(backup.encode()):
        raise RuntimeError("hw7a_headroom_docstring_root_only: mutation changed nothing or kept byte length")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
