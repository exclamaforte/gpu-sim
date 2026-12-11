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
