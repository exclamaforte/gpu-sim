MUTATIONS = {"vg7i_committed_spec_stale": "vg7i: a committed spec no longer matches what the generator emits"}

def apply(root):
    """Change one committed spec's derived share, which is what a stale or hand-edited artifact looks like. Bound test: test_the_committed_specs_equal_the_generator_s_output."""
    import os
    path = os.path.join(root, 'specs/generated/spine_leaf_4x8.json')
    text = open(path).read()
    old = '"share_gbs": 900.0'
    if old not in text:
        raise RuntimeError("vg7i_committed_spec_stale: anchor not found")
    open(path, "w").write(text.replace(old, '"share_gbs": 899.75', 1))
    return text, path
