MUTATIONS = {"xyy1_phase_collapse": "xyy1: restore the retired one-hop ring price so the collapsed convention goes red (gpu-sim-xyy1)"}

def apply(root):
    """Undo the ring-phase collapse: the bandwidth branch prices one hop.

    The code under test charges `steps*(alpha + hop_s)` per phase in BOTH
    regimes (NCCL's ring model, xyy1's ruling).  This mutation restores the
    retired two-branch form on the analytical side, so a bandwidth-dominated
    phase is short by `(steps-1)*alpha` -- 60.0 us = 3.27% at 50.4 MB over
    n=8, and a 75% jump at the switch where a faster link used to predict a
    slower phase.

    The bound arm (test_bandwidth_dominated_rows_charge_every_hop) asserts the
    ring form on the analytical side at 50.4 MB, so this mutation must turn it
    red.  It is deliberately the same edit span as ugo9_missing_switch: that is
    the point -- when the collapse is reverted, every row that claims the
    collapsed convention has to bite.
    """
    import os
    import subprocess
    path = os.path.join(root, "src", "fakegpu_nccl.c")
    backup = open(path).read()
    old = '''            phase_total = (double)steps * (alpha_s + hop_s);
            phase_lat = (double)steps * alpha_s;'''
    new = '''            if (hop_s > alpha_s) { /* xyy1_phase_collapse: the RETIRED price */
                phase_total = alpha_s + (double)steps * hop_s;
                phase_lat = alpha_s;
            } else {
                phase_total = (double)steps * (alpha_s + hop_s);
                phase_lat = (double)steps * alpha_s;
            }'''
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("xyy1_phase_collapse: the collapsed ring price is not where it was")
    with open(path, "w") as f:
        f.write(mutated)
    # -B: the .o can carry the same-second mtime as the edited .c, so a plain make
    # can answer "up to date" and leave the fixed library in place (gj6k measured
    # it).  Both libraries carry this object: the predictor is in libfakegpu.so and
    # the NCCL entry point the probe loads is libfakenccl.so.
    subprocess.run(["make", "-B"], cwd=root,
                   capture_output=True, text=True, timeout=600)
    return backup, path
