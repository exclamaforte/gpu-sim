"""Mutation for 21no_estimator_provenance_invented (gpu-sim-21no).

RE-POINTED by gpu-sim-qfgy, because qfgy PUT the robust estimator in the tree and thereby made the old lie
TRUE: the plant used to force a "called: robust_sigma_us" provenance, and with robust_sigma_us now present
that claim is a fact -- so it killed a different test and the row's own bound test passed (measured under the
old plant: the row's node rc=0, while test_the_provenance_is_computed_and_the_absent_case_is_reachable
failed).  A plant that no longer kills ITS bound test is dead.

The lie that is still a lie, and the one the PI ruling names: a record that says the typed contract constant
was used while the tree DOES define the estimator.  The plant forces the absent branch unconditionally.

Bound test (unchanged):
tests/test_21no_multiplier.py::GpuSim21noMultiplierTest::test_if_the_tree_defines_the_estimator_the_record_must_call_it
requires the "called:" provenance exactly when the tree defines the estimator, so it fails on this lie.
"""
import os

MUTATIONS = {"21no_estimator_provenance_invented":
             "the record claims the typed constant in a tree that DOES define the estimator (invented "
             "provenance, gpu-sim-21no)"}

NEEDLE = "    if fn is None:"
PLANTED = "    if True:  # MUTATED: pretend the estimator is absent, whatever the tree has"


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-21no", "gen_metrics.py")
    text = open(path).read()
    if text.count(NEEDLE) != 1:
        raise RuntimeError("21no_estimator_provenance_invented: the absent/defined branch is not where it was")
    open(path, "w").write(text.replace(NEEDLE, PLANTED, 1))
    return text, path
