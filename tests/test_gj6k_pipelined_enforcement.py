"""gpu-sim-gj6k: the fabric-calendar enforcement must price every hop of a ring phase.

The old loop charged the hop latency once per 1 MiB packet (_nhops * _P
transfers: 602 at 8 ranks x 50.4 MB), so an 8-node ring paid 602 latencies and
could not see a doubled line rate (ratio 0.815 instead of ~0.5).  The fix
reserves each phase as one contiguous window; gpu-sim-xyy1 then collapsed the
price to NCCL's ring form: T_phase = steps*(alpha + per-step/bw), i.e. `steps`
latencies AND `steps` transfers per phase.  Pipelining overlaps the transfers,
never the latencies.  The RETIRED pipelined price (one latency +
steps*per-step/bw, gj6k's original pin) was short by (steps-1)*alpha per phase
-- 60 us = 3.27% at this regime.

This test runs the real fake-NCCL allreduce (not a formula) on a NIC ring whose
ONLY variable is the line rate, and asserts the physics:

  1. doubling the line rate gives an enforced ratio <= 0.55 (bandwidth term
     halves; the remaining latency floor is 2*(n-1)*latency);
  2. |enforced - analytical prediction| <= 5% at BOTH rates;
  3. the absolute value equals 2*(n-1)/n*S/bw + 2*(n-1)*latency within 1%,
     with bw = the topology's effective per-direction rate -- so a per-packet
     latency loop, an undercharged latency term, or a missing bandwidth term
     fails here.

The mutation gj6k_packet_latency restores the per-packet loop; this test must
then fail.
"""
import ctypes
import json
import math
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIB = REPO / "libfakenccl.so"
MAGIC = 0x47535043
COUNTS = 12_609_536  # 12.6M floats = 50,438,144 B, the DDP gradient bucket
LAT_US = 5.0


@pytest.fixture(autouse=True)
def _restore_environ():
    """These tests set GPUSIM_* process-wide; they MUST NOT leak (gpu-sim-gj6k).

    os.environ is process-wide, so GPUSIM_ALLOW_EXTRAPOLATE=1 / GPUSIM_NCCL_LEGACY_TABLE=0
    stayed set for every test collected after this file. The gate's full-suite run then
    failed tests/test_model_agreement.py::test_agreement_refusal_n3_n4: with extrapolation
    allowed, the legacy path PREDICTS for n=3 instead of returning FG_NCCL_REFUSED
    (reproduced: that id passes alone, and fails when this file runs first; the same leak
    class and remedy are documented in tests/test_3v6d3_nccl_enforce.py's _restore_environ).
    """
    saved = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _emit(path, bw_gbs, nranks=8):
    """One rank per node, a ring of NIC links; eff (per direction) = bw/2."""
    eff = bw_gbs / 2.0
    out = bytearray(struct.pack("<IIIII", MAGIC, 1, nranks, nranks, nranks))
    for i in range(nranks):
        out += struct.pack("<II", i, 0)
        out += b"b300".ljust(32, b"\0")
        out += struct.pack("<IIQd", 160, 0, 288 * (1 << 30), 8000.0)
        out += b"sm103".ljust(16, b"\0") + b"\0" * 8
    for i in range(nranks):
        j = (i + 1) % nranks
        out += struct.pack("<IIII", i, 0, j, 0)
        out += struct.pack("<dd", bw_gbs, LAT_US)
        out += struct.pack("<IId", 4096, 0, 0.0)
        out += b"".ljust(32, b"\0") + struct.pack("<d", eff) + b"\0" * 32
    for i in range(nranks):
        out += struct.pack("<III", i, i, 0)
    assert len(out) == 20 + nranks * 88 + nranks * 120 + nranks * 12
    Path(path).write_bytes(bytes(out))
    return {"nranks": nranks, "eff_bw_gbs": eff, "latency_us": LAT_US}


def _run_once(bw_gbs, nranks=8):
    # -B: the .so must match the source under test (the mutation harness copies
    # the tree and a stale lib would hide the mutation).
    subprocess.run(["make", "-B", "libfakenccl.so"], cwd=str(REPO), check=True, capture_output=True)
    outdir = Path(tempfile.mkdtemp(prefix="gj6k-"))
    topo = outdir / "topo.bin"
    meta = _emit(topo, bw_gbs, nranks)
    rid = f"gj6k-{os.getpid()}-{bw_gbs}"
    trace = outdir / "trace.jsonl"
    os.environ.update({
        "GPUSIM_TOPOLOGY": str(topo),
        "GPUSIM_FABRIC_RUN_ID": rid,
        "GPUSIM_TRACE": str(trace),
        "GPUSIM_NCCL_LEGACY_TABLE": "0",
        "GPUSIM_ALLOW_EXTRAPOLATE": "1",
        "RANK": "0",
        "WORLD_SIZE": str(nranks),
    })
    lib = ctypes.CDLL(str(LIB))
    lib.ncclAllReduce.restype = ctypes.c_int
    lib.ncclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                  ctypes.c_void_p]
    comm = (ctypes.c_void_p * nranks)()
    lib.ncclCommInitAll(comm, nranks, None)
    send = (ctypes.c_float * COUNTS)()
    recv = (ctypes.c_float * COUNTS)()
    t0 = time.monotonic()
    rc = lib.ncclAllReduce(send, recv, COUNTS, 7, 0, comm[0], None)
    wall = time.monotonic() - t0
    rec = json.loads(trace.read_text().strip().splitlines()[-1])
    # reclaim the calendar segment
    fab = ctypes.CDLL(str(REPO / "libfakegpu.so"))
    fab.fg_fab_resolve_name.restype = ctypes.c_char_p
    fab.fg_fab_resolve_name.argtypes = [ctypes.c_char_p]
    name = fab.fg_fab_resolve_name(rid.encode())
    if name:
        fab.fg_fab_unlink.argtypes = [ctypes.c_char_p]
        fab.fg_fab_unlink(name)
    for p in (topo, trace):
        p.unlink(missing_ok=True)
    outdir.rmdir()
    assert rc == 0 and rec["enforced_s"] is not None and rec["predicted_s"] is not None
    return rec, meta, wall


def test_enforced_matches_the_pipelined_ring():
    base, meta, _ = _run_once(100.0)
    doubled, meta2, _ = _run_once(200.0)
    S = COUNTS * 4

    for tag, rec, m in (("base", base, meta), ("doubled", doubled, meta2)):
        n = m["nranks"]
        b = m["eff_bw_gbs"] * 1e9
        alpha = m["latency_us"] * 1e-6
        rel = abs(rec["enforced_s"] - rec["predicted_s"]) / rec["predicted_s"]
        assert rel <= 0.05, f"{tag}: enforced {rec['enforced_s']:.6f} vs predicted {rec['predicted_s']:.6f} ({100*rel:.2f}%)"
        # xyy1: a ring phase pays steps*alpha of fill, not one alpha -- NCCL's
        # T = 2(n-1)*alpha + 2(n-1)/n*S/B.  gj6k's one-alpha form was short by
        # (steps-1)*alpha per phase: 60.0 us = 3.27% at this regime.
        absolute = 2.0 * (n - 1) / n * S / b + 2.0 * (n - 1) * alpha
        rel_abs = abs(rec["enforced_s"] - absolute) / absolute
        assert rel_abs <= 0.01, (
            f"{tag}: enforced {rec['enforced_s']:.6f}s != ring form {absolute:.6f}s "
            f"(2*(n-1)/n*S/bw + 2*(n-1)*latency; {100*rel_abs:.2f}%)")

    ratio = doubled["enforced_s"] / base["enforced_s"]
    assert ratio <= 0.55, f"ratio {ratio:.4f} > 0.55: the line rate did not reach the calendar"
    assert doubled["enforced_s"] < base["enforced_s"], "not monotone in bw"
    # The bandwidth term is 1.75*S/b around 0.88 ms; a per-packet loop would
    # land near 4.8 ms. The absolute assertion above is the real guard; this
    # bound names the old behaviour that must not return.
    assert base["enforced_s"] < 0.003, f"base enforced {base['enforced_s']:.6f}s is the per-packet regime"
