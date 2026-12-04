MUTATIONS = {"tbc7_alias_default": "tbc7: the template ships the libcudart.so.13 alias again, so a DT_NEEDED consumer recurses in cudaSetDevice"}

def apply(root):
    """Un-guard the alias: the symlink is created for every build, which is the regression.

    Bound test: tests/test_tbc7_cudart_alias.py::CudartAliasTest::test_the_default_build_ships_no_cudart_alias
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-7q3w.4", "probe_vdev.py")
    text = open(path).read()
    old = """    if cudart_alias:
        cu13.symlink_to(BUILD / "libcudart-vdev.so.1")"""
    if old not in text:
        raise RuntimeError("tbc7_alias_default: anchor not found")
    new = """    if True:  # MUTATED: the alias is unconditional again
        cu13.symlink_to(BUILD / "libcudart-vdev.so.1")"""
    open(path, "w").write(text.replace(old, new, 1))
    return text, path
