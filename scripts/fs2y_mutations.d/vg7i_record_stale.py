MUTATIONS = {"vg7i_record_stale": "vg7i: the committed record's removed_links says 32 while the generator measures 8"}

def apply(root):
    """Make metrics.json disagree with the generator (the prose number the reviewer caught, planted as data). Bound test: test_the_committed_record_is_this_tree_s_measurement."""
    import os
    path = os.path.join(root, 'experiments/gpu-sim-vg7i/metrics.json')
    text = open(path).read()
    old = '"removed_links": 8'
    if old not in text:
        raise RuntimeError("vg7i_record_stale: anchor not found")
    open(path, "w").write(text.replace(old, '"removed_links": 32', 1))
    return text, path
