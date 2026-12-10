MUTATIONS = {"gj6k_packet_latency": "gj6k: restore the per-packet latency loop in the NCCL enforcement (gpu-sim-gj6k)"}

def apply(root):
    """Restore the old per-packet loop: _nhops*_P transfers, each passing lat.

    That is the pre-fix behaviour (602 latency charges at 8 ranks x 50.4 MB).
    The bound test asserts the enforced time equals the pipelined ring absolute;
    under this mutation it must fail.
    """
    import os
    import subprocess
    path = os.path.join(root, "src", "fakegpu_nccl.c")
    backup = open(path).read()
    old = '''                int _steps = (nr > 1) ? (nr - 1) : 1;
                size_t _per_step = (nr > 0) ? (bytes / (size_t)nr) : bytes;
                if (_per_step == 0) _per_step = bytes;
                size_t _phase_bytes = _per_step * (size_t)_steps;
                int _link = (bl >= 0) ? bl : 0;
                int _trc = 0;
                for (int _phase = 0; _phase < 2; _phase++) {
                    uint64_t _hop_start = 0;
                    int _r = fg_fab_transfer_ex(f, 0, _phase_bytes, bw, lat, 0.0, 0, 0, 0.0,
                                             _link, &_hop_start);
                    if (_phase == 0) _coll_start = _hop_start;
                    if (_r != 0) { _trc = _r; break; }
                }'''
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
                }/* gj6k mutation: per-packet latency restored */'''
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("gj6k_packet_latency: the pipelined block is not where it was")
    with open(path, "w") as f:
        f.write(mutated)
    # -B: the .o can carry the same-second mtime as the edited .c (measured), so a
    # plain make can answer "up to date" and leave the fixed lib in place.
    subprocess.run(["make", "-B", "libfakenccl.so"], cwd=root, capture_output=True, text=True, timeout=300)
    return backup, path
