MUTATIONS = {"ae2v_negative_result": "ae2v: the recorded negative result's divergence is load-bearing (gpu-sim-ae2v)"}

def apply(root):
    """Make the recorded A6 divergence look like agreement (168.97% -> 0.0).

    The bound test re-reads experiments/gpu-sim-ae2v/metrics.json and asserts the
    recorded 168.97% divergence; a mutation that erases it must turn the test red.
    """
    import os
    path = os.path.join(root, "experiments", "gpu-sim-ae2v", "metrics.json")
    backup = open(path).read()
    old = '"delta_pct_base": 168.966921'
    new = '"delta_pct_base": 0.0'
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("ae2v_negative_result: recorded divergence not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
