MUTATIONS = {"ugo9_missing_switch": "ugo9/xyy1: restore the RETIRED regime switch in the analytical ring price (gpu-sim-ugo9, gpu-sim-xyy1)"}

def apply(root):
    """Put back the retired pre-xyy1 price: ONE alpha above hop_s == alpha.

    The code under test prices every ring phase as steps*(alpha + hop_s), which is
    NCCL's ring model and is monotone in hop_s.  This mutation restores the
    two-branch form, so the bandwidth-dominated regime charges
    alpha + steps*hop_s -- short by (steps-1)*alpha per phase (60.0 us = 3.27% at
    50.4 MB / 50 GB/s) and jumping 75% at the switch.

    The bound arm (test_bandwidth_dominated_rows_charge_every_hop) asserts the ring
    form on BOTH the analytical and the enforced side at 50.4 MB, so the mutation
    must turn it red.  The small-message arm cannot see this mutation -- below the
    switch the two forms agree -- which is why xyy1 moved the bound arm to the
    bandwidth regime instead of keeping ugo9's original one.

    Only the analytical branch is restored here: one side failing is enough to
    kill the arm, and a second edit span is a second way for the plant to rot.
    """
    import os
    import subprocess
    path = os.path.join(root, "src", "fakegpu_nccl.c")
    backup = open(path).read()
    old = '''            phase_total = (double)steps * (alpha_s + hop_s);
            phase_lat = (double)steps * alpha_s;'''
    new = '''            if (hop_s > alpha_s) { /* ugo9_missing_switch: the RETIRED price */
                phase_total = alpha_s + (double)steps * hop_s;
                phase_lat = alpha_s;
            } else {
                phase_total = (double)steps * (alpha_s + hop_s);
                phase_lat = (double)steps * alpha_s;
            }'''
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("ugo9_missing_switch: the collapsed ring price is not where it was")
    with open(path, "w") as f:
        f.write(mutated)
    # -B: the .o can carry the same-second mtime as the edited .c, so a plain make
    # can answer "up to date" and leave the fixed library in place (gj6k measured
    # it).  Both libraries carry this object: the predictor is in libfakegpu.so and
    # the NCCL entry point the probe loads is libfakenccl.so.
    subprocess.run(["make", "-B", "libfakegpu.so", "libfakenccl.so"], cwd=root,
                   capture_output=True, text=True, timeout=600)
    return backup, path
