MUTATIONS = {"pm9b_divergent_restated": "u5r4 divergent_branch restated at configuration unit (gpu-sim-pm9b)"}

def apply(root):
    """Mutation for pm9b_divergent_restated: undo the configuration-unit restatement.

    Reverts both u5r4 divergent_branch records to the landed row-level
    UNRESOLVED label and removes the effective-configuration annotation and
    restatement block, so the config-unit guard test must fail.
    """
    import json, os
    path = os.path.join(root, "experiments", "gpu-sim-u5r4", "metrics.json")
    backup = open(path).read()
    try:
        d = json.loads(backup)
        for rec in (d["per_family"]["divergent_branch"], d["size_scaling_arm"]):
            rec["label"] = "UNRESOLVED"
            for k in ("n_configurations", "n_effective_configurations", "n_units",
                      "source_corpus", "ci_factor_sqrt_rows_over_configs",
                      "ci_factor_note", "unit_of_independence", "label_reason",
                      "superseding_note", "row_level_arithmetic_preserved"):
                rec.pop(k, None)
        d.pop("restatement", None)
        d["four_way_verdicts"]["divergent_branch"] = "UNRESOLVED"
        with open(path, "w") as f:
            json.dump(d, f, indent=2)
            f.write("\n")
    except Exception:
        pass
    return backup, path
