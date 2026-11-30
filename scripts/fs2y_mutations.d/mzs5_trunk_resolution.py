"""Mutation for mzs5_trunk_resolution: re-introduce BOTH halves of the original fail-open.

The defect this bead fixed had two halves that only bite together: the trunk was hardcoded to
'master' (retired by gpu-sim-e7yw) AND a failed trunk read was turned into an empty owned-set, so
the guard certified "bulk add is safe" on a tree it could not read.

An earlier version of this plant restored only the hardcoded 'master'. On a main-only repo that
makes trunk_tracked raise, and the checker refuses a plant that fails as an EXCEPTION rather than
as a test outcome (gpu-sim-vuoq): an exception says nothing about the rule the test asserts. So the
plant restores the empty-set half as well, and the bound test then fails on its own assertion --
the guard prints 'safe' and returns 0 where the test requires REFUSING rc=2.
"""
MUTATIONS = {"mzs5_trunk_resolution": "mzs5: trunk hardcoded to 'master' and a failed read into an empty owned set"}


def apply(root):
    import os
    path = os.path.join(root, "scripts", "safe_git_add.py")
    backup = open(path).read()
    old_tr = "    return _resolve_trunk(str(repo))\n"
    new_tr = "    return \"master\"\n"
    old_guard = ("    if p.returncode != 0:\n"
                 "        raise RuntimeError(\n"
                 "            f\"cannot read trunk {tr!r} (rc={p.returncode}): \"\n"
                 "            f\"{(p.stderr or '').strip() or 'unknown error'}\")\n"
                 "    return {x for x in p.stdout.splitlines() if x.strip()}\n")
    new_guard = ("    if p.returncode != 0:\n"
                 "        return set()   # mutation: a failed read is an empty owned set\n"
                 "    return {x for x in p.stdout.splitlines() if x.strip()}\n")
    mutated = backup.replace(old_tr, new_tr, 1)
    if mutated == backup:
        raise RuntimeError("mzs5 mutation anchor (trunk_ref) not found")
    before_guard = mutated
    mutated = mutated.replace(old_guard, new_guard, 1)
    if mutated == before_guard:
        raise RuntimeError("mzs5 mutation anchor (trunk_tracked guard) not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
