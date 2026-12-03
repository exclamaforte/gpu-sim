MUTATIONS = {"vg7i_header_bypasses_emitter": "vg7i: the C-header CLI writes its own XML instead of the shared emitter's"}

def apply(root):
    """Bypass epic_cluster.nccl_topo in the old CLI (call its pre-vg7i _legacy_main), so the header view and the description view drift. Bound test: test_the_header_generator_and_a_description_share_one_emitter."""
    import os
    path = os.path.join(root, 'experiments/gpu-sim-s2vc/gen_topo_xml.py')
    text = open(path).read()
    old = '    from epic_cluster import nccl_topo'
    if old not in text:
        raise RuntimeError("vg7i_header_bypasses_emitter: anchor not found")
    open(path, "w").write(text.replace(old, '    from epic_cluster import nccl_topo\n    return _legacy_main()  # MUTATED: the CLI no longer shares the emitter', 1))
    return text, path
