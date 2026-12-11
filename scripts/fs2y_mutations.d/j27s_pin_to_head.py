"""Mutation for j27s_pin_to_head (gpu-sim-j27s).

Restores the PRE-FIX shape of scripts/check_metrics_staleness.py: a closed record is judged against
HEAD again, so a later bead editing a sibling file (the shared shim) makes it look stale.  A plant must
go red by TEST OUTCOME -- tests/test_j27s_closed_record_pin.py::...::test_a_sibling_edit_does_not_make_a_closed_record_stale
asserts the PASS, so it fails on the refusal rather than on a collection error.
"""
import os

MUTATIONS = {"j27s_pin_to_head":
             "j27s: judge a closed record against HEAD again (the pre-fix shape)"}


def apply(root):
    path = os.path.join(root, "scripts", "check_metrics_staleness.py")
    src = open(path).read()
    marker = '    rel = str(Path(exp).relative_to(root) / "metrics.json")'
    assert src.count(marker) == 1, "the pin's first line is gone; the mutation is stale"
    out = src.replace(marker, "    return None  # pre-fix: compare against HEAD\n" + marker, 1)
    # gpu-sim-qfgy's record scope also exempts a sibling edit; a plant that reverts only the pin would
    # leave arm A green for the other reason.  Revert the scope with it -- but WITHOUT naming the function
    # qfgy removed (_changed_artifacts), which made this plant die as a NameError instead of biting: the
    # pre-fix shape is "every changed path counts as a record", so that is what the plant restores.
    scope = "        if is_record(Path(rel).name, _declared_outputs(exp)):"
    if out.count(scope) == 1:
        out = out.replace(scope, "        if True:  # PRE-FIX: every changed path is a record", 1)
    open(path, "w").write(out)
    return src, path
