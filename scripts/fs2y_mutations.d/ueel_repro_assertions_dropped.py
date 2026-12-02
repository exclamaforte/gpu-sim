MUTATIONS = {"ueel_repro_assertions_dropped": "case B's reproduction numbers are recorded but not asserted, so a failed reproduction writes an OK record (gpu-sim-ueel)"}

def apply(root):
    """Delete the three chk lines that assert case B's reproduction (PI RULE B).

    Bound test: tests/test_ueel_run_scope.py::UeelRunScopeTest::
    test_every_case_b_number_the_record_carries_is_asserted_by_the_run.
    """
    import os, re
    path = os.path.join(root, "experiments", "gpu-sim-ueel", "run.sh")
    text = open(path).read()
    pattern = re.compile(r'^chk "\$(HANG_RC|SEGS_AFTER|TEARDOWN_SAID)" .*\n', re.M)
    hits = pattern.findall(text)
    if len(hits) != 3:
        raise RuntimeError("ueel_repro_assertions_dropped: expected 3 case-B chk lines, found %d" % len(hits))
    open(path, "w").write(pattern.sub("", text))
    return text, path
