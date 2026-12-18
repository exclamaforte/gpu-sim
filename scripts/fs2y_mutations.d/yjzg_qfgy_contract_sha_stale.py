MUTATIONS = {"yjzg_qfgy_contract_sha_stale": (
    "qfgy metrics.json contract.measure_py_sha256_12 reverted to stale 69e97da6cb94")}


def apply(root):
    """Put the stale contract sha back into qfgy's committed metrics.json.

    Bound test: tests/test_yjzg_qfgy_record_fresh.py::
    test_qfgy_record_matches_the_current_contract_derivation -- it runs
    experiments/gpu-sim-qfgy/run.sh --verify, which refuses the stale record.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-qfgy", "metrics.json")
    backup = open(path).read()
    fresh = '"measure_py_sha256_12": "c1f15b65c757",'
    # gpu-sim-96uk: every registered mutation must change its target's BYTE
    # length. Both shas are 12 chars, so reverting alone is SAME LENGTH
    # (metrics.json 12561 -> 12561 bytes); the trailing space lengthens the
    # line by one byte while keeping valid JSON and the stale value that
    # run.sh --verify refuses.
    stale = '"measure_py_sha256_12": "69e97da6cb94", '
    if backup.count(fresh) != 1:
        raise RuntimeError("yjzg_qfgy_contract_sha_stale: fresh contract sha is not where it was")
    mutated = backup.replace(fresh, stale, 1)
    if mutated == backup:
        raise RuntimeError("yjzg_qfgy_contract_sha_stale: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
