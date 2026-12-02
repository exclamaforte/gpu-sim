MUTATIONS = {"vg7i_shape_swapped": "vg7i: the description's racks/devices arguments are swapped, so 4x8 emits 8 racks of 4"}

def apply(root):
    """Restore the swapped arguments this branch actually shipped for an hour (caught by its own arm).

    Bound test: tests/test_vg7i_switch_spec.py::SwitchSpecTest::
    test_one_description_generates_every_instance -- it asserts the SHAPE (rack count and per-rack device
    count), not just the device total, so a swapped description cannot pass by having the same number of GPUs.
    """
    import os
    path = os.path.join(root, "epic_cluster", "spine_leaf.py")
    text = open(path).read()
    old = '''    per_rack = [devices_per_rack] * int(racks) if isinstance(racks, int) else list(racks)'''
    if old not in text:
        raise RuntimeError("vg7i_shape_swapped: the description unpacking is not where it was")
    open(path, "w").write(text.replace(old, '    per_rack = [racks] * devices_per_rack if isinstance(racks, int) else list(racks)  # MUTATED', 1))
    return text, path
