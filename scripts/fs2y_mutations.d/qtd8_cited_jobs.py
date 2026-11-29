"""Drop a job from the index; the citation test must fail on the orphaned id.

The index is built FROM the queue store, so an id can only be in it if the store had it.  A
citation that the index cannot resolve is the defect this row exists for (the first two drafts
cited ...080307 and ...054429-ddf3b9df, neither of which exists).
"""
MUTATIONS = {"qtd8_cited_jobs": "every cited job id resolves against the queue store (gpu-sim-qtd8 citations)"}


def apply(root):
    import json
    import os
    path = os.path.join(root, "experiments", "gpu-sim-qtd8", "jobs.json")
    backup = open(path).read()
    doc = json.loads(backup)
    if not doc:
        raise RuntimeError("qtd8_cited_jobs mutation did not apply: the index is empty")
    doc.pop(sorted(doc)[0])
    with open(path, "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
    return backup, path
