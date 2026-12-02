MUTATIONS = {"ueel_false_provenance": "ueel: the case C transcript claims the queue store holds an outer pytest summary it does not hold"}

def apply(root):
    """Restore the false clause: 'its queue-store record holds ... and the run's own pytest summary'.

    Bound test: tests/test_ueel_run_scope.py::UeelRunScopeTest::
    test_the_external_clause_claims_only_what_the_queue_store_holds -- the transcript must name what the store
    really holds (the INNER ranks' line) and must not claim a summary that is not there.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-ueel", "run.sh")
    text = open(path).read()
    old = '''      echo "          NOT hold an outer pytest summary, and none is claimed here -- the caseC= line above is"'''
    if old not in text:
        raise RuntimeError("ueel_false_provenance: the corrected clause is not where it was")
    new = '''      echo "          holds the INNER ranks' line (run_ranks: ranks exited {1: 0, 0: 0}) and the run's own"
      echo "          pytest summary. That is external evidence and is not re-pasted or re-derived here."'''
    open(path, "w").write(text.replace(old, new, 1))
    return text, path
