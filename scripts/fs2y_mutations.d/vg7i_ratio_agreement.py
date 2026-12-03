MUTATIONS = {"vg7i_ratio_agreement": "vg7i: the declared ratio is no longer compared with the ports (a '4:1' switch loads)"}

def apply(root):
    """Skip the ratio-vs-ports agreement check: a switch declaring 4:1 with 8 ports and 4 uplinks would load. Bound test: test_a_declared_ratio_that_disagrees_with_the_ports_fails."""
    import os
    path = os.path.join(root, 'epic_cluster/fabric_spec.py')
    text = open(path).read()
    old = '        if abs(ratio - declared) > 1e-9:'
    if old not in text:
        raise RuntimeError("vg7i_ratio_agreement: anchor not found")
    open(path, "w").write(text.replace(old, '        if False:  # MUTATED: the ratio no longer has to agree with ports:uplinks', 1))
    return text, path
