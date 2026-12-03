MUTATIONS = {"vg7i_spine_port_collision": "vg7i: every uplink of a leaf lands on the same spine port (the REQUIRED 1 defect)"}

def apply(root):
    """Restore the pre-fix wiring: port = r for every uplink of leaf r, so an 8x8 spec puts 32 uplinks on 8 declared ports. Bound test: test_no_switch_port_carries_two_links."""
    import os
    path = os.path.join(root, 'epic_cluster/spine_leaf.py')
    text = open(path).read()
    old = '                "b": {"switch": spine,\n                      "port": r * desc["spine_ports_per_leaf"] + (u // desc["spines"])},'
    if old not in text:
        raise RuntimeError("vg7i_spine_port_collision: anchor not found")
    open(path, "w").write(text.replace(old, '                "b": {"switch": spine, "port": r},  # MUTATED: shared port', 1))
    return text, path
