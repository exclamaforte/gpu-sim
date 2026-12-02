MUTATIONS = {"vg7i_topo_ignores_description": "vg7i: the NCCL XML ignores the description's rack shape, so the library's view drifts from the model"}

def apply(root):
    """Emit a fixed 8x4 shape whatever the description says: the two views stop agreeing.

    Bound test: tests/test_vg7i_switch_spec.py::NcclTopologyTest::
    test_the_xml_covers_exactly_the_description_s_devices_and_racks -- the uneven 6+10 and 4x8 instances then
    carry the wrong GPU count and the wrong numa sequence.
    """
    import os
    path = os.path.join(root, "epic_cluster", "nccl_topo.py")
    text = open(path).read()
    old = '''    racks = desc["racks"]'''
    if old not in text:
        raise RuntimeError("vg7i_topo_ignores_description: the rack read is not where it was")
    open(path, "w").write(text.replace(old, '    racks = [8, 8, 8, 8]  # MUTATED: the description is ignored', 1))
    return text, path
