MUTATIONS = {"vg7i_spine_capacity_unchecked": "vg7i: a spine that cannot host its uplinks is accepted (the capacity guard is skipped)"}

def apply(root):
    """Skip the 'declared spine ports must cover the uplinks' guard, so a description wires more uplinks than its spines can host. Bound test: test_a_spine_that_cannot_host_its_uplinks_is_refused."""
    import os
    path = os.path.join(root, 'epic_cluster/spine_leaf.py')
    text = open(path).read()
    old = '    if uplinks > per_leaf * spines:'
    if old not in text:
        raise RuntimeError("vg7i_spine_capacity_unchecked: anchor not found")
    open(path, "w").write(text.replace(old, '    if False:  # MUTATED: capacity is not checked', 1))
    return text, path
