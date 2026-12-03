MUTATIONS = {"9pa0_specs_differ_in_more_than_uplinks": "9pa0: the two specs differ in the port rate as well as the uplinks, so the arms are not comparable"}

def apply(root):
    """Change the 2:1 spec's port rate, so the two arms differ in two variables and the ratio stops being attributable to the declaration. Bound test: test_the_two_specs_differ_only_in_the_leaf_uplinks."""
    import os
    path = os.path.join(root, 'experiments/gpu-sim-9pa0/specs.py')
    text = open(path).read()
    old = '    return spine_leaf.describe(RACKS, DEVICES_PER_RACK, DEVICES_PER_RACK, DEVICES_PER_RACK // 2,\n                               port_gbs=PORT_GBS, name="spine_leaf_8ranks_2to1")'
    if old not in text:
        raise RuntimeError("9pa0_specs_differ_in_more_than_uplinks: anchor not found")
    open(path, "w").write(text.replace(old, '    return spine_leaf.describe(RACKS, DEVICES_PER_RACK, DEVICES_PER_RACK, DEVICES_PER_RACK // 2,\n                               port_gbs=PORT_GBS * 0.9, name="spine_leaf_8ranks_2to1")  # MUTATED', 1))
    return text, path
