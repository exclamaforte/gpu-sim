MUTATIONS = {"ueel_cpu_only_dropped": "ueel: the measuring mode stops exporting the empty device list, so the committed recipe drives the device"}

def apply(root):
    """Remove the CPU-only export: the mode then takes the REAL path when a GPU is visible -- three accidental
    queue jobs, one of which timed out, is what that cost the reviewer.

    Bound test: tests/test_ueel_run_scope.py::UeelRunScopeTest::
    test_the_measuring_and_verifying_modes_export_the_empty_device_list_themselves -- it requires the export to
    exist, to be announced, and to come BEFORE case C's invocation.
    """
    import os, re
    path = os.path.join(root, "experiments", "gpu-sim-ueel", "run.sh")
    text = open(path).read()
    mutated, n = re.subn(r'^\s*export CUDA_VISIBLE_DEVICES=""\s*\n', '    # MUTATED: the export is gone\n', text, count=1, flags=re.M)
    if n != 1:
        raise RuntimeError("ueel_cpu_only_dropped: the export line is not where it was (%d matches)" % n)
    open(path, "w").write(mutated)
    return text, path
