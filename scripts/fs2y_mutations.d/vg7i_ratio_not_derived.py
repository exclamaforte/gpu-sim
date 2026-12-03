MUTATIONS = {"vg7i_ratio_not_derived": "vg7i: the share is hardcoded to port/2 instead of derived from the declared ports and uplinks"}

def apply(root):
    """Hardcode the share to half the port rate: the declaration stops moving the cost.

    Bound test: tests/test_vg7i_switch_spec.py::SwitchSpecTest::
    test_a_two_to_one_leaf_costs_about_twice_and_the_declaration_moves_it -- with the share fixed, the 1:1
    leaf measures the same as the 2:1 leaf (ratio 1.0) and the 8:3/2:1/1:1 probe becomes flat.
    """
    import os
    path = os.path.join(root, "epic_cluster", "fabric_spec.py")
    text = open(path).read()
    old = '''            share = float(leaf["port_gbs"]) * int(leaf["uplinks"]) / float(int(leaf["ports"]))'''
    if old not in text:
        raise RuntimeError("vg7i_ratio_not_derived: the share derivation is not where it was")
    open(path, "w").write(text.replace(old, '            share = float(leaf["port_gbs"]) / 2.0  # MUTATED', 1))
    return text, path
