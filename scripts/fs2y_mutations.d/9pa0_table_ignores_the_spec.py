MUTATIONS = {"9pa0_table_ignores_the_spec": "9pa0: the rate table is the global single rate, not the declared spec's per-pair rates"}

def apply(root):
    """Return one rate for every pair, which is the pre-seam model: the spec stops moving the clock. Bound test: test_two_to_one_halves_the_cross_rack_rate_and_leaves_intra_rack_alone."""
    import os
    path = os.path.join(root, 'experiments/gpu-sim-9pa0/rate_table.py')
    text = open(path).read()
    old = '            out[(src, dst)] = link_model._path_bw(links, path, counts)'
    if old not in text:
        raise RuntimeError("9pa0_table_ignores_the_spec: anchor not found")
    open(path, "w").write(text.replace(old, '            out[(src, dst)] = 400.0  # MUTATED: the global rate, spec not consulted', 1))
    return text, path
