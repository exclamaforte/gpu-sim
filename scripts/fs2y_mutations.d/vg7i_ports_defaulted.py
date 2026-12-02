MUTATIONS = {"vg7i_ports_defaulted": "vg7i: a switch without a declared port count gets a default instead of failing the load"}

def apply(root):
    """Default `ports` to 8 when a switch omits it: the declaration stops being required.

    Bound test: tests/test_vg7i_switch_spec.py::SwitchSpecTest::
    test_a_switch_without_a_declared_port_count_fails_the_load -- the load would succeed instead of refusing.
    """
    import os
    path = os.path.join(root, "epic_cluster", "fabric_spec.py")
    text = open(path).read()
    old = '''        missing = [k for k in REQUIRED_SWITCH_FIELDS if sw.get(k) in (None, "")]'''
    if old not in text:
        raise RuntimeError("vg7i_ports_defaulted: the required-field check is not where it was")
    new = '''        sw.setdefault("ports", 8)  # MUTATED: the missing port count is defaulted
        missing = [k for k in REQUIRED_SWITCH_FIELDS if sw.get(k) in (None, "")]'''
    open(path, "w").write(text.replace(old, new, 1))
    return text, path
