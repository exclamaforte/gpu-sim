MUTATIONS = {"9pa0_topo_xml_sees_the_leaf": "9pa0: NCCL's XML grows an invented uplink attribute, pretending the detector can see a leaf"}

def apply(root):
    """Emit an attribute NCCL never emits and that only a DECLARED leaf can supply.

    With it, the two specs' XML stops being identical, so the measured gap ("NCCL's detector cannot see a
    leaf") would be misreported as an invention. Bound test:
    tests/test_9pa0_rate_table.py::NcclTopologyGapTest::test_nccl_s_own_xml_is_identical_for_both_specs.
    """
    import os
    path = os.path.join(root, "epic_cluster/nccl_topo.py")
    text = open(path).read()
    old = """            lines.append('      <gpu dev="%d" sm="%d" rank="-1" gdr="0" mlopart="-1" numa="%d"/>'
                         % (dev, sm, rack))"""
    if old not in text:
        raise RuntimeError("9pa0_topo_xml_sees_the_leaf: anchor not found")
    new = """            lines.append('      <gpu dev="%d" sm="%d" rank="-1" gdr="0" mlopart="-1" numa="%d" '
                         'uplinks="%d"/>' % (dev, sm, rack, desc["leaf"]["uplinks"]))"""
    open(path, "w").write(text.replace(old, new, 1))
    return text, path
