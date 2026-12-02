MUTATIONS = {"vg7i_topo_vocabulary": "vg7i: the NCCL XML emitter accepts tags the reference dump never had, so an invented <switch> passes"}

def apply(root):
    """Drop the vocabulary guard: any tag is accepted.

    Bound test: tests/test_vg7i_switch_spec.py::NcclTopologyTest::
    test_the_xml_vocabulary_is_the_reference_dump_s_and_nothing_else -- it plants a <switch> element and
    requires the validator to refuse it.
    """
    import os
    path = os.path.join(root, "epic_cluster", "nccl_topo.py")
    text = open(path).read()
    old = '''    extra = tags - ALLOWED_TAGS'''
    if old not in text:
        raise RuntimeError("vg7i_topo_vocabulary: the vocabulary guard is not where it was")
    open(path, "w").write(text.replace(old, '    extra = set()  # MUTATED: any tag is accepted', 1))
    return text, path
