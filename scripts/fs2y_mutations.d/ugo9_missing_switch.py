MUTATIONS = {"ugo9_missing_switch": "ugo9: remove the latency-dominated regime switch from the NCCL enforcement (gpu-sim-ugo9)"}

def apply(root):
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
