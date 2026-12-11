"""gpu-sim-ugo9: the enforced calendar must price EVERY hop's latency, at every size.

gpu-sim-xyy1 collapsed the ring-phase price to ONE form in both regimes:
T_phase = steps * (alpha + hop_s).  Pipelining overlaps the TRANSFERS at the
head of the ring, never the pipeline's latencies, so a ring of `steps` hops pays
`steps` alphas before its last byte lands, whatever the message size.

The RETIRED bandwidth-bound form -- alpha + steps*hop_s, what gj6k's arm used to
pin -- charged ONE alpha for the whole phase: short by (steps-1)*alpha = 30 us
per phase (60 us per allreduce at n=8) and 3.27% at A6's regime, and it made the
price JUMP 75% at hop_s == alpha, where a faster link predicted a SLOWER phase.
The enforced calendar kept the single window per phase in both regimes, so a
1 MiB allreduce paid ONE hop latency where the model paid seven and the
calendar ran FAST by the same 30 us/phase.  Every gj6k row sits at 50.4 MB, so
the calendar's missing hop latencies were invisible by construction there.

This test runs the real fake-NCCL allreduce (not a formula) on a NIC ring, with
the message size as the only variable:

  1. 1 MiB at 100 Gb/s (hop_s = 2.62 us < alpha = 5 us): the enforced time must
     equal the collapsed form 2*steps*(alpha + hop) within 1%, and the
     analytical prediction must ALSO equal that form -- so the arm cannot pass
     by both sides being wrong together.  The retained one-alpha price lands at
     46.70 us against 106.70 us (56% fast) and fails here.
  2. 1 MiB at 200 Gb/s (hop_s = 1.31 us): 88.35 us, same bounds.
  3. 50.4 MB at 100 Gb/s (hop_s = 126 us > alpha): the collapsed model charges
     2*steps*(alpha + hop).  The RETIRED one-alpha price would have charged
     2*(alpha + steps*hop), i.e. 60 us (3.27%) less; this arm pins the
     collapsed value, so restoring the branch moves it and the arm goes red.

The mutation ugo9_missing_switch restores the retired two-branch price on the
ANALYTICAL side.  Arm 3 (the bandwidth regime) must then go red; arms 1 and 2
cannot see it, because below the switch the retired form reduces to the
collapsed one -- which is why xyy1 moved the bound arm to the bandwidth regime
instead of keeping ugo9's original one.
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
    """(collapsed, retired_one_alpha) phase x2 times, in seconds, from the topology.

    `serialised` is the model's ONE form now (steps*(alpha+hop) per phase, so
    2*steps*(alpha+hop) for the allreduce); `pipelined` is kept under its old name
    because every arm below contrasts the two: it is the RETIRED one-alpha price
    (2*alpha + 2*steps*hop), which undercharged by (steps-1)*alpha per phase.
    """
    n = meta["nranks"]
    b = meta["eff_bw_gbs"] * 1e9
    alpha = meta["latency_us"] * 1e-6
    hop = (counts * 4 / n) / b
    serialised = 2.0 * (n - 1) * (alpha + hop)
    pipelined = 2.0 * alpha + 2.0 * (n - 1) * hop
    return serialised, pipelined


def test_small_message_takes_the_serialised_branch():
    """Small message: the collapsed model charges steps alphas -- 106.70 us.

    The name is historical (there is no branch any more); the arm's job is that
    both sides price the collapsed form at hop_s < alpha, and the retired
    one-alpha price (46.70 us) is REJECTED rather than produced.
    """
    for bw in (100.0, 200.0):
        rec, meta = _run_once(bw, COUNTS_SMALL, tag="-small")
        serialised, pipelined = _forms(meta, COUNTS_SMALL)
        assert pipelined <= 0.6 * serialised, (
            "the two forms are not distinguishable at this message size "
            "({0:.6f}s vs {1:.6f}s): the arm would not see the missing "
            "switch".format(pipelined, serialised))
        assert abs(rec["predicted_s"] - serialised) <= 0.01 * serialised, (
            "the ANALYTICAL side is not the collapsed form steps*(alpha+hop): "
            "{0:.6f}s vs {1:.6f}s -- the reference moved".format(
                rec["predicted_s"], serialised))
        assert abs(rec["enforced_s"] - serialised) <= 0.01 * serialised, (
            "enforced {0:.6f}s != collapsed form {1:.6f}s at {2:.0f} Gb/s "
            "(the RETIRED one-alpha form would be {3:.6f}s: the calendar is fast by "
            "(steps-1)*alpha per phase)".format(
                rec["enforced_s"], serialised, bw, pipelined))


def test_bandwidth_dominated_rows_charge_every_hop():
    """xyy1: the ring phase pays steps*(alpha+hop_s) in BOTH regimes.

    The retired form (alpha + steps*hop_s, what gj6k's arm used to pin) charged
    ONE alpha here, short by (steps-1)*alpha per phase -- 60.0 us = 3.27% at this
    regime -- and it made the price JUMP 75% at hop_s == alpha.  This arm is the
    pin the plant (ugo9_missing_switch) kills: restoring the branch sends both
    times back to the pipelined form, which this arm must reject.
    """
    rec, meta = _run_once(100.0, COUNTS_BIG, tag="-big")
    serialised, pipelined = _forms(meta, COUNTS_BIG)
    # The two forms must be distinguishable here, or the arm proves nothing.
    assert serialised > 1.01 * pipelined, (
        "the two forms are indistinguishable at this message size "
        "({0:.6f}s vs {1:.6f}s): the arm would not see a restored branch"
        .format(serialised, pipelined))
    for side in ("predicted_s", "enforced_s"):
        assert abs(rec[side] - serialised) <= 0.01 * serialised, (
            "{0} is not the ring form steps*(alpha+hop) at 50.4 MB: {1:.6f}s vs "
            "{2:.6f}s (the retired one-hop form would be {3:.6f}s)".format(
                side, rec[side], serialised, pipelined))

    # The bead's acceptance table, pinned where a re-score will see it: the
    # committed record's two assertions and its continuity bound must hold, so a
    # hand-edit or a model drift cannot quietly retire them.
    doc = json.loads((REPO / "experiments" / "gpu-sim-xyy1" / "metrics.json").read_text())
    assert doc["assert_monotone"]["holds"] is True, (
        "the record's table is not monotone in hop_s: %r" % (doc["assert_monotone"],))
    assert doc["assert_phase_ge_steps_alpha"]["holds"] is True, (
        "a row is below steps*alpha: %r" % (doc["assert_phase_ge_steps_alpha"],))
    assert doc["boundary"]["within_tolerance"] is True, (
        "the boundary pair moves %.2f%% (> %.1f%%): a faster link predicts a slower"
        " phase" % (doc["boundary"]["faster_link_is_slower_pct"],
                    doc["boundary"]["tolerance_pct"]))
    times = [r["allreduce_us_code"] for r in doc["rows"]]
    assert times == sorted(times), "the record's allreduce times are not monotone: %r" % (times,)
    assert min(r["phase_total_us_code"] for r in doc["rows"]) >= 35.0 - 1e-9, (
        "the record has a phase below steps*alpha = 35.0 us")
