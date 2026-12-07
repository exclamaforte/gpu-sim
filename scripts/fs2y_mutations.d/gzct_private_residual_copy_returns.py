MUTATIONS = {"gzct_private_residual_copy_returns": "a consumer grows its own residual table back, so a deleted measurement lives in code again (gpu-sim-gzct)"}


def apply(root):
    """Put a private five-entry residual copy back into parse_powered.py, exactly as gzct found it.

    Bound test: tests/test_gzct_no_private_residual_copies.py::test_no_consumer_can_drift_because_each_follows_the_source
    -- with the table back, the local nearest_residual keeps returning 0.078 while the one source is
    moved to 1.281, which is the drift the bead exists to make impossible.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-8zqr", "parse_powered.py")
    text = open(path).read()
    old = "from measure import RESIDUAL_US, nearest_residual  # noqa: E402  (the single source)"
    if text.count(old) != 1:
        raise RuntimeError("gzct_private_residual_copy_returns: the single-source import is not where "
                           "it was (%d hits)" % text.count(old))
    mutated = old + "\n\nRESIDUAL={1024:0.018,16384:0.068,262144:0.078,4194304:0.004,16777216:0.027}  # MUTATED\n" \
                    "def nearest_residual(n):\n    ks=sorted(RESIDUAL); return RESIDUAL[min(ks,key=lambda k:abs(k-n))]"
    open(path, "w").write(text.replace(old, mutated, 1))
    return text, path
