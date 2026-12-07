MUTATIONS = {'6ofy_residual_constant_drift': "RESIDUAL_US hand-edited to 1.281 us instead of the measured 1.184: the edit the ruling's binding catches"}


def apply(root):
    """Drift the shared constant by hand: the edit a reader would make if they believed the table.

    1.281 us is five within-process sigma on the deleted table's premise -- a number this record
    measures but does NOT adopt as the contract. Bound test:
    tests/test_6ofy_residual_floor.py::test_the_code_carries_no_size_table_and_the_constant_is_this_measurement
    -- it reads RESIDUAL_US and requires it to equal the measured launch floor in the record, so the
    hand edit fails without any file being regenerated.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-8zqr", "measure.py")
    text = open(path).read()
    import re
    # the ASSIGNMENT, anchored at line start: the string also appears in prose above it
    pat = re.compile(r"^RESIDUAL_US = 1\.184$", re.M)
    if len(pat.findall(text)) != 1:
        raise RuntimeError("6ofy_residual_constant_drift: the RESIDUAL_US assignment is not where it "
                           "was (%d matches)" % len(pat.findall(text)))
    open(path, "w").write(pat.sub("RESIDUAL_US = 1.281  # MUTATED: hand edit", text, count=1))
    return text, path
