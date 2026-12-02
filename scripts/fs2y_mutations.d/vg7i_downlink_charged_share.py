MUTATIONS = {"vg7i_downlink_charged_share": "vg7i: the downlink is charged the oversubscription share, so intra-rack traffic pays for an uplink it never crosses"}

def apply(root):
    """Charge every downlink the uplink share (port_gbs / ratio) instead of its port rate.

    Bound test: tests/test_vg7i_switch_spec.py::SwitchSpecTest::
    test_intra_rack_keeps_the_port_rate_as_the_rack_grows -- with the share on the downlink an intra-rack
    transfer measures half the port rate, which is exactly the defect acceptance (a) exists to catch.
    """
    import os
    path = os.path.join(root, "epic_cluster", "fabric_spec.py")
    text = open(path).read()
    old = '''            share = float(sw["port_gbs"])'''
    if old not in text:
        raise RuntimeError("vg7i_downlink_charged_share: the downlink derivation is not where it was")
    new = '''            share = float(sw["port_gbs"]) * int(sw["uplinks"]) / float(int(sw["ports"]))  # MUTATED'''
    open(path, "w").write(text.replace(old, new, 1))
    return text, path
