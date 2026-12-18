"""rg0s: restore the fail-open edges under --require-readable-metadata.

Neuters the two opt-in fail-closed checks added by gpu-sim-rg0s in
scripts/check_fs_headroom.py: a non-positive metadata total returns to the
"nothing to measure" note (rc 0) and a failed `stat -f` (fstype unknown) returns
to the non-btrfs skip (rc 0).

Bound test:
tests/test_rg0s_followups.py::test_checker_optin_refuses_nonpositive_total_and_stat_failure
must fail by ASSERTION on the two exit-3 checks.

The replacement changes the target's byte length (gpu-sim-96uk).
"""
import os

MUTATIONS = {
    "rg0s_optin_edges_fail_open":
        "rg0s: check_fs_headroom opt-in total<=0 and stat-failure edges pass/skip again",
}


def apply(root):
    path = os.path.join(root, "scripts", "check_fs_headroom.py")
    backup = open(path).read()
    new_stat = (
        "        if args.require_readable_metadata and not fs:\n"
        '            print(f"FS METADATA HEADROOM: FAIL -- could not determine filesystem "\n'
        '                  f"type at {args.path}: stat -f failed (metadata cannot be "\n'
        '                  f"measured; gpu-sim-rg0s)")\n'
        '            print(f"Refusing to treat an unclassifiable filesystem as non-btrfs "\n'
        '                  f"under --require-readable-metadata (gpu-sim-rg0s); check that "\n'
        '                  f"`stat -f -c %T {args.path}` works and retry.")\n'
        "            return 3\n")
    old_stat = (
        "        if False:  # MUTATION: opt-in stat-failure fail-closed removed (gpu-sim-rg0s)\n"
        "            pass\n")
    new_total = (
        "    if args.require_readable_metadata and total <= 0:\n"
        '        print(f"FS METADATA HEADROOM: FAIL -- btrfs reported non-positive metadata "\n'
        '              f"total ({total}) at {args.path}: metadata usage cannot be measured "\n'
        '              f"(gpu-sim-rg0s)")\n'
        '        print("Refusing to treat a non-positive metadata total as headroom under "\n'
        '              "--require-readable-metadata (gpu-sim-rg0s).")\n'
        "        return 3\n")
    old_total = (
        "    if False:  # MUTATION: opt-in total<=0 fail-closed removed (gpu-sim-rg0s)\n"
        "        pass\n")
    if backup.count(new_stat) != 1:
        raise RuntimeError("rg0s_optin_edges_fail_open: stat-failure block not found")
    if backup.count(new_total) != 1:
        raise RuntimeError("rg0s_optin_edges_fail_open: total<=0 block not found")
    mutated = backup.replace(new_stat, old_stat, 1).replace(new_total, old_total, 1)
    if mutated == backup or len(mutated.encode()) == len(backup.encode()):
        raise RuntimeError("rg0s_optin_edges_fail_open: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
