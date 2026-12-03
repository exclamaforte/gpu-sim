MUTATIONS = {"vg7i_typed_bw_refused": "vg7i: a switch-attached link may type its own bandwidth (the DERIVED refusal is skipped)"}

def apply(root):
    """Allow a typed bw_gbs on a switch link, which is exactly the 'number nobody declared' the derivation exists to prevent. Bound test: test_switch_links_may_not_type_their_own_bandwidth."""
    import os
    path = os.path.join(root, 'epic_cluster/fabric_spec.py')
    text = open(path).read()
    old = '        if "bw_gbs" in link or "bw_gbps" in link:'
    if old not in text:
        raise RuntimeError("vg7i_typed_bw_refused: anchor not found")
    open(path, "w").write(text.replace(old, '        if False:  # MUTATED: a switch link may type its own rate', 1))
    return text, path
