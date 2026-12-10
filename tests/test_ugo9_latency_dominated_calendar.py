"""gpu-sim-ugo9: the enforced calendar must switch regimes where the analytical does.

gj6k made the ring phases PIPELINED -- one contiguous window per phase, priced
alpha + steps*hop -- and that is the physical form while hop_s > alpha_s.  When
hop_s <= alpha_s the hops serialise instead, and the analytical model charges
steps*(alpha + hop).  The enforced calendar kept the single window in both
regimes, so a 1 MiB allreduce paid ONE hop latency where the model pays seven
and the calendar ran FAST by (steps-1)*alpha = 30 us per phase (60 us per
allreduce at n=8).  Every gj6k row sits at 50.4 MB, deep in the
bandwidth-dominated regime, so the missing branch was invisible by construction.

This test runs the real fake-NCCL allreduce (not a formula) on a NIC ring, with
the message size as the only variable that changes the regime:

  1. 1 MiB at 100 Gb/s (hop_s = 2.62 us < alpha = 5 us): the enforced time must
     equal the analytical serialised form 2*steps*(alpha + hop) within 1%, and
     the analytical prediction must ALSO equal that form -- so the arm cannot
     pass by both sides being wrong together.  The pre-ugo9 code lands at
     46.70 us against 106.70 us (56% fast) and fails here.
  2. 1 MiB at 200 Gb/s (hop_s = 1.31 us): 88.35 us, same bounds.
  3. 50.4 MB at 100 Gb/s stays on the pipelined branch: 2*alpha + 2*steps*hop,
     so gj6k's rows do not move.

The mutation ugo9_missing_switch removes the switch; arms 1 and 2 must then
fail by the same 30 us/phase gap.
"""
import ctypes
import json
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
COUNTS_SMALL = 262_144          # 1 MiB of float32
COUNTS_BIG = 12_609_536         # 50,438,144 B, gj6k's DDP gradient bucket
LAT_US = 5.0


@pytest.fixture(autouse=True)
def _restore_environ():
    """These tests set GPUSIM_* process-wide; they MUST NOT leak (gpu-sim-gj6k).

    os.environ is process-wide, so GPUSIM_ALLOW_EXTRAPOLATE=1 /
    GPUSIM_NCCL_LEGACY_TABLE=0 stayed set for every test collected after
    test_gj6k_pipelined_enforcement.py, and the full suite then failed
    test_model_agreement.py::test_agreement_refusal_n3_n4.  Same leak class,
    same remedy: save and restore the whole environ.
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


def _run_once(bw_gbs, counts, nranks=8, tag=""):
    # -B: the .so must match the source under test (the mutation harness copies
    # the tree and a stale lib would hide the mutation).
    subprocess.run(["make", "-B", "libfakenccl.so"], cwd=str(REPO), check=True, capture_output=True)
    outdir = Path(tempfile.mkdtemp(prefix="ugo9-"))
    topo = outdir / "topo.bin"
    meta = _emit(topo, bw_gbs, nranks)
    rid = f"ugo9-{os.getpid()}-{bw_gbs}-{counts}{tag}"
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
    send = (ctypes.c_float * counts)()
    recv = (ctypes.c_float * counts)()
    rc = lib.ncclAllReduce(send, recv, counts, 7, 0, comm[0], None)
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
    return rec, meta


def _forms(meta, counts):
    """(serialised, pipelined) phase x2 times, in seconds, from the topology."""
    n = meta["nranks"]
    b = meta["eff_bw_gbs"] * 1e9
    alpha = meta["latency_us"] * 1e-6
    hop = (counts * 4 / n) / b
    serialised = 2.0 * (n - 1) * (alpha + hop)
    pipelined = 2.0 * alpha + 2.0 * (n - 1) * hop
    return serialised, pipelined


def test_small_message_takes_the_serialised_branch():
    """hop_s < alpha_s: steps alphas, one per hop -- 106.70 us, not 46.70 us."""
    for bw in (100.0, 200.0):
        rec, meta = _run_once(bw, COUNTS_SMALL, tag="-small")
        serialised, pipelined = _forms(meta, COUNTS_SMALL)
        assert pipelined <= 0.6 * serialised, (
            "the two forms are not distinguishable at this message size "
            "({0:.6f}s vs {1:.6f}s): the arm would not see the missing "
            "switch".format(pipelined, serialised))
        assert abs(rec["predicted_s"] - serialised) <= 0.01 * serialised, (
            "the ANALYTICAL side is not the serialised form at hop_s < alpha: "
            "{0:.6f}s vs {1:.6f}s -- the reference moved".format(
                rec["predicted_s"], serialised))
        assert abs(rec["enforced_s"] - serialised) <= 0.01 * serialised, (
            "enforced {0:.6f}s != serialised {1:.6f}s at {2:.0f} Gb/s "
            "(the pipelined form would be {3:.6f}s: the calendar is fast by "
            "(steps-1)*alpha per phase)".format(
                rec["enforced_s"], serialised, bw, pipelined))


def test_bandwidth_dominated_rows_stay_pipelined():
    """gj6k's regime is untouched: 50.4 MB at 100 Gb/s is still 2*alpha+2*steps*hop."""
    rec, meta = _run_once(100.0, COUNTS_BIG, tag="-big")
    serialised, pipelined = _forms(meta, COUNTS_BIG)
    assert abs(rec["predicted_s"] - pipelined) <= 0.01 * pipelined, (
        "the analytical side left the pipelined branch at 50.4 MB")
    assert abs(rec["enforced_s"] - pipelined) <= 0.01 * pipelined, (
        "enforced {0:.6f}s != pipelined {1:.6f}s at 50.4 MB ({2:.2f}%): the "
        "single-window reservation must not move in the bandwidth-dominated "
        "regime".format(rec["enforced_s"], pipelined,
                        100.0 * abs(rec["enforced_s"] - pipelined) / pipelined))
    assert abs(rec["enforced_s"] - serialised) > 0.01 * serialised, (
        "the enforced time landed on the serialised form at 50.4 MB -- the switch "
        "is firing in the wrong regime")
