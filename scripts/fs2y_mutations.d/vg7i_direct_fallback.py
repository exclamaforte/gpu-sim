MUTATIONS = {"vg7i_direct_fallback": "vg7i: a missing spine path silently falls back to a direct link -- the decorative-spine bug"}

def apply(root):
    """When the path search finds nothing, price a direct device-to-device link instead of raising.

    Bound test: tests/test_vg7i_switch_spec.py::SwitchSpecTest::
    test_removing_the_spine_path_raises_instead_of_routing_direct -- the spine-less spec would return a
    duration instead of raising, which is the silent degradation acceptance (c) forbids.
    """
    import os
    path = os.path.join(root, "epic_cluster", "link_model.py")
    text = open(path).read()
    old = '''    if path is None:
        raise ValueError(f"no path between rank {src_rank} and {dst_rank}")'''
    if old not in text:
        raise RuntimeError("vg7i_direct_fallback: the no-path raise is not where it was")
    new = '''    if path is None:  # MUTATED: the direct-link fallback
        return size_bytes / (1800.0 * 1e9), "nvlink5"'''
    open(path, "w").write(text.replace(old, new, 1))
    return text, path
