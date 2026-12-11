MUTATIONS = {"ugo9_missing_switch": "ugo9: remove the latency-dominated regime switch from the NCCL enforcement (gpu-sim-ugo9)"}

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
    subprocess.run(["make", "-B"], cwd=root,
                   capture_output=True, text=True, timeout=600)
    return backup, path

# ---------------------------------------------------------------------------
# RETIRED APPLY, KEPT VERBATIM (gpu-sim-xyy1).
# The ring-phase collapse removed the anchor this plant used to paste, so the
# live apply() above is marker-based.  This copy is the pre-collapse plant, byte
# for byte: it is never called, and it is here because the retired per-packet
# reasoning is the history of why this shard exists.  Editing it changes nothing
# the gate runs.
# ---------------------------------------------------------------------------
def _retired_apply(root):
    """Restore the pre-ugo9 calendar: ONE phase window, always.

    That is the code before this bead: the phase is priced alpha + steps*hop in
    every regime, so when hop_s <= alpha_s the calendar charges ONE hop latency
    where the analytical model charges steps and runs fast by (steps-1)*alpha per
    phase (30 us at n=8 over two phases).  The bound test measures a 1 MiB
    allreduce and asserts the enforced time equals the analytical serialised
    form; under this mutation it must fail by the 46.7 vs 106.7 us gap.
    """
    import os
    import subprocess
    path = os.path.join(root, "src", "fakegpu_nccl.c")
    backup = open(path).read()
    old = '''                double _hop_s = (bw > 0.0) ? ((double)_per_step / (bw * 1e9)) : 0.0;
                double _alpha_s = (lat > 0.0) ? (lat * 1e-6) : 0.0;
                int _windows = 1;
                size_t _window_bytes = _phase_bytes;
                if (!(_hop_s > _alpha_s)) {
                    /* Hops serialise: one window per step, each paying its own
                     * hop latency (ugo9). */
                    _windows = _steps;
                    _window_bytes = _per_step;
                }'''
    new = '''                int _windows = 1;
                size_t _window_bytes = _phase_bytes; /* ugo9 mutation: no regime switch */'''
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("ugo9_missing_switch: the regime switch is not where it was")
    with open(path, "w") as f:
        f.write(mutated)
    # -B: the .o can carry the same-second mtime as the edited .c, so a plain make
    # can answer "up to date" and leave the fixed lib in place (gj6k measured it).
    subprocess.run(["make", "-B", "libfakenccl.so"], cwd=root, capture_output=True,
                   text=True, timeout=300)
    return backup, path
