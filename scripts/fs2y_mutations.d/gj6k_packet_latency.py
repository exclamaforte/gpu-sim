MUTATIONS = {"gj6k_packet_latency": "gj6k: restore the per-packet latency loop in the NCCL enforcement (gpu-sim-gj6k)"}


def apply(root):
    """Restore the old per-packet loop: _nhops*_P transfers, each passing lat.

    That is the pre-gj6k behaviour (602 latency charges at 8 ranks x 50.4 MB).
    The bound test asserts the enforced time equals the pipelined ring absolute;
    under this mutation it must fail.

    The replaced span is the calendar reservation between two stable markers
    (`int _steps` ... `int _link`).  gpu-sim-ugo9 turned that span into a regime
    switch and gpu-sim-xyy1 collapsed it to one window per ring step; the mutation
    restores per-packet pricing in BOTH regimes, which is what it has always meant.
    The span is located by markers, not pasted as one long literal: xyy1's collapse
    edited the interior, and a literal anchor makes the plant fail for a reason that
    has nothing to do with the physics (PI, 02:28Z).  If either marker disappears,
    the plant still refuses loudly rather than silently matching nothing.
    """
    import os
    import subprocess
    path = os.path.join(root, "src", "fakegpu_nccl.c")
    backup = open(path).read()
    start_marker = "                int _steps = (nr > 1) ? (nr - 1) : 1;"
    end_marker = "                if (_trc == 0) {"
    if start_marker not in backup:
        raise RuntimeError("gj6k_packet_latency: the reservation start marker is gone")
    start = -1
    probe = backup.find(start_marker)
    while probe != -1:
        stop = backup.find(end_marker, probe)
        if stop != -1:
            span = backup[probe:stop]
            if "fg_fab_transfer_ex" in span and "_windows" in span:
                start = probe
                break
        probe = backup.find(start_marker, probe + 1)
    if start < 0:
        raise RuntimeError("gj6k_packet_latency: no reservation span carries the window loop")
    end = backup.index(end_marker, start)
    old = backup[start:end]
    new = '''                int _nhops = (nr > 1) ? 2 * (nr - 1) : 1;
                int _P = 1;
                if (nr > 1 && bytes > 0 && bw > 0) {
                    double _chunk = (double)(nr - 1) / (double)nr;
                    _P = (int)ceil(_chunk * (double)bytes / (double)FG_FAB_MAX_PAYLOAD);
                    if (_P < 1) _P = 1;
                }
                size_t _per = (nr > 0 && _P > 0) ? (bytes / (size_t)nr / (size_t)_P) : bytes;
                if (_per == 0) _per = bytes;
                int _total_hops = _nhops * _P;
                int _link = (bl >= 0) ? bl : 0;
                int _trc = 0;
                for (int _h = 0; _h < _total_hops; _h++) {
                    uint64_t _hop_start = 0;
                    int _r = fg_fab_transfer_ex(f, 0, _per, bw, lat, 0.0, 0, 0, 0.0,
                                             bl >= 0 ? bl : 0, &_hop_start);
                    if (_h == 0) _coll_start = _hop_start;
                    if (_r != 0) { _trc = _r; break; }
                }/* gj6k mutation: per-packet latency restored */
'''
    mutated = backup[:start] + new + backup[end:]
    with open(path, "w") as f:
        f.write(mutated)
    # -B: the .o can carry the same-second mtime as the edited .c (measured), so a
    # plain make can answer "up to date" and leave the fixed lib in place.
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
    """Restore the old per-packet loop: _nhops*_P transfers, each passing lat.

    That is the pre-gj6k behaviour (602 latency charges at 8 ranks x 50.4 MB).
    The bound test asserts the enforced time equals the pipelined ring absolute;
    under this mutation it must fail.

    The block this replaces is the WHOLE calendar reservation, which gpu-sim-ugo9
    turned into a regime switch: the pipelined single window for hop_s > alpha_s
    and steps windows of per_step each for hop_s <= alpha_s.  Replacing the block
    therefore restores per-packet pricing in BOTH regimes, which is what this
    mutation has always meant; the ugo9 small-message arm fails under it too (the
    ugo9 ledger's own mutation is the narrower ugo9_missing_switch).
    """
    import os
    import subprocess
    path = os.path.join(root, "src", "fakegpu_nccl.c")
    backup = open(path).read()
    old = "                int _steps = (nr > 1) ? (nr - 1) : 1;\n                size_t _per_step = (nr > 0) ? (bytes / (size_t)nr) : bytes;\n                if (_per_step == 0) _per_step = bytes;\n                size_t _phase_bytes = _per_step * (size_t)_steps;\n                /* Same ratio and the same units as fg_nccl_predict: bw is GB/s\n                 * here, so a hop's seconds are per_step / (bw * 1e9). */\n                double _hop_s = (bw > 0.0) ? ((double)_per_step / (bw * 1e9)) : 0.0;\n                double _alpha_s = (lat > 0.0) ? (lat * 1e-6) : 0.0;\n                int _windows = 1;\n                size_t _window_bytes = _phase_bytes;\n                if (!(_hop_s > _alpha_s)) {\n                    /* Hops serialise: one window per step, each paying its own\n                     * hop latency (ugo9). */\n                    _windows = _steps;\n                    _window_bytes = _per_step;\n                }\n                int _link = (bl >= 0) ? bl : 0;\n                int _trc = 0;\n                for (int _phase = 0; _phase < 2; _phase++) {\n                    for (int _w = 0; _w < _windows; _w++) {\n                        uint64_t _hop_start = 0;\n                        int _r = fg_fab_transfer_ex(f, 0, _window_bytes, bw, lat, 0.0, 0, 0, 0.0,\n                                                 _link, &_hop_start);\n                        if (_phase == 0 && _w == 0) _coll_start = _hop_start;\n                        if (_r != 0) { _trc = _r; break; }\n                    }\n                    if (_trc != 0) break;\n                }\n"
    new = '                int _nhops = (nr > 1) ? 2 * (nr - 1) : 1;\n                int _P = 1;\n                if (nr > 1 && bytes > 0 && bw > 0) {\n                    double _chunk = (double)(nr - 1) / (double)nr;\n                    _P = (int)ceil(_chunk * (double)bytes / (double)FG_FAB_MAX_PAYLOAD);\n                    if (_P < 1) _P = 1;\n                }\n                size_t _per = (nr > 0 && _P > 0) ? (bytes / (size_t)nr / (size_t)_P) : bytes;\n                if (_per == 0) _per = bytes;\n                int _total_hops = _nhops * _P;\n                int _link = (bl >= 0) ? bl : 0;\n                int _trc = 0;\n                for (int _h = 0; _h < _total_hops; _h++) {\n                    uint64_t _hop_start = 0;\n                    int _r = fg_fab_transfer_ex(f, 0, _per, bw, lat, 0.0, 0, 0, 0.0,\n                                             bl >= 0 ? bl : 0, &_hop_start);\n                    if (_h == 0) _coll_start = _hop_start;\n                    if (_r != 0) { _trc = _r; break; }\n                }/* gj6k mutation: per-packet latency restored */'
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("gj6k_packet_latency: the pipelined block is not where it was")
    with open(path, "w") as f:
        f.write(mutated)
    # -B: the .o can carry the same-second mtime as the edited .c (measured), so a
    # plain make can answer "up to date" and leave the fixed lib in place.
    subprocess.run(["make", "-B", "libfakenccl.so"], cwd=root, capture_output=True, text=True, timeout=300)
    return backup, path
