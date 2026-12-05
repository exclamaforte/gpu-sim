MUTATIONS = {"9pa0_table_falls_back_to_global": "9pa0: a table with a missing pair falls back to the global rate instead of refusing"}

def apply(root):
    """Skip the completeness check, so a hole in the table becomes the global rate -- the exact defect the bead says makes the table decorative. Bound test: LinkTableRefusalTest."""
    import os
    path = os.path.join(root, 'experiments/gpu-sim-9pa0/link_table.inc')
    text = open(path).read()
    old = '            if (st != dst && !known[st][dst]) {'
    if old not in text:
        raise RuntimeError("9pa0_table_falls_back_to_global: anchor not found")
    open(path, "w").write(text.replace(old, '            if (0 && st != dst && !known[st][dst]) {  /* MUTATED: holes are not checked */', 1))
    return text, path
