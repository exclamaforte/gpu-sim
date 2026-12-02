MUTATIONS = {"nlgf_power_test": "nlgf 3-replicate power test (v1 single-launch target)"}

def apply(root):
    """Mutation for nlgf_power_test: corrupt a scalar in committed metrics_power.json."""
    import json, os
    path = os.path.join(root, "experiments", "gpu-sim-nlgf", "metrics_power.json")
    backup = open(path).read()
    d = json.loads(backup)
    try:
        d["n_cells_total"] = 999
    except Exception:
        pass
    # 96uk: add a key, so the rewrite cannot come out byte-identical to the original
    # (a same-length json rewrite is the defect's exact precondition).
    d["mutation_note"] = "gpu-sim-96uk"
    with open(path, "w") as f:
        json.dump(d, f, indent=2)
    return backup, path
