#!/usr/bin/env python3
"""gpu-sim-gj6k: measure the enforcement before and after the pipelining fix.

"Before" is produced by applying the tracked mutation that restores the
per-packet loop (scripts/fs2y_mutations.d/gj6k_packet_latency.py) to a copy of
this tree and rebuilding; "after" is the current code.  Both run the same
8-rank allreduce on the same NIC ring at the DDP gradient payload.

Outputs metrics.json with:
  - the before/after predicted/enforced times at 100 and 200 Gb/s,
  - the enforced ratio (before 0.815, after 0.503),
  - the ABSOLUTE reconciliation: 2*(n-1)/n*S/bw + 2*latency at the topology's
    effective per-direction bw, and the implied traffic in units of S,
  - the audit (which landed rows move and why).
CPU only: the fake driver and the /dev/shm fabric calendar are the clock.
"""
import ctypes
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LIB = REPO / "libfakenccl.so"
MAGIC = 0x47535043
COUNTS = 12_609_536
LAT_US = 5.0


def emit(path, bw_gbs, nranks=8):
    eff = bw_gbs / 2.0  # per-direction share, cluster_step.py's non-bidirectional rule
    out = bytearray(struct.pack("<IIIII", MAGIC, 1, nranks, nranks, nranks))
    for i in range(nranks):
        out += struct.pack("<II", i, 0) + b"b300".ljust(32, b"\0")
        out += struct.pack("<IIQd", 160, 0, 288 * (1 << 30), 8000.0) + b"sm103".ljust(16, b"\0") + b"\0" * 8
    for i in range(nranks):
        j = (i + 1) % nranks
        out += struct.pack("<IIII", i, 0, j, 0) + struct.pack("<dd", bw_gbs, LAT_US)
        out += struct.pack("<IId", 4096, 0, 0.0) + b"".ljust(32, b"\0") + struct.pack("<d", eff) + b"\0" * 32
    for i in range(nranks):
        out += struct.pack("<III", i, i, 0)
    Path(path).write_bytes(bytes(out))
    return {"nranks": nranks, "eff_bw_gbs": eff, "latency_us": LAT_US}


def run(bw_gbs, tag, legacy=False):
    if not LIB.exists():
        subprocess.run(["make"], cwd=str(REPO), check=True, capture_output=True)
    tmp = Path(tempfile.mkdtemp(prefix="gj6k-"))
    try:
        topo = tmp / "topo.bin"
        meta = emit(topo, bw_gbs)
        rid = f"gj6k-{os.getpid()}-{tag}"
        trace = tmp / "trace.jsonl"
        os.environ.update({
            "GPUSIM_TOPOLOGY": str(topo), "GPUSIM_FABRIC_RUN_ID": rid,
            "GPUSIM_TRACE": str(trace), "GPUSIM_ALLOW_EXTRAPOLATE": "1",
            "GPUSIM_NCCL_LEGACY_TABLE": "1" if legacy else "0",
            "RANK": "0", "WORLD_SIZE": "8",
        })
        lib = ctypes.CDLL(str(LIB))
        lib.ncclAllReduce.restype = ctypes.c_int
        lib.ncclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                      ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                      ctypes.c_void_p]
        comm = (ctypes.c_void_p * 8)()
        lib.ncclCommInitAll(comm, 8, None)
        send = (ctypes.c_float * COUNTS)()
        recv = (ctypes.c_float * COUNTS)()
        t0 = time.monotonic()
        rc = lib.ncclAllReduce(send, recv, COUNTS, 7, 0, comm[0], None)
        wall = time.monotonic() - t0
        rec = json.loads(trace.read_text().strip().splitlines()[-1])
        fab = ctypes.CDLL(str(REPO / "libfakegpu.so"))
        fab.fg_fab_resolve_name.restype = ctypes.c_char_p
        fab.fg_fab_resolve_name.argtypes = [ctypes.c_char_p]
        name = fab.fg_fab_resolve_name(rid.encode())
        if name:
            fab.fg_fab_unlink.argtypes = [ctypes.c_char_p]
            fab.fg_fab_unlink(name)
        return {"tag": tag, "mode": "legacy" if legacy else "analytical",
                "bw_gbs": bw_gbs, "topology": meta, "rc": rc, "wall_s": wall,
                "predicted_s": rec["predicted_s"], "enforced_s": rec["enforced_s"],
                "delta_pct": rec["delta_pct"], "regime": rec["regime"]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def absolute(meta, bytes_total):
    b = meta["eff_bw_gbs"] * 1e9
    n = meta["nranks"]
    alpha = meta["latency_us"] * 1e-6
    return 2.0 * (n - 1) / n * bytes_total / b + 2.0 * alpha


def probe(bw, tag):
    """A FRESH process per run: ctypes.CDLL caches by path, so a rebuild at the
    same path inside one process is invisible to the already-loaded handle."""
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--probe",
                        str(bw), tag], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"probe {tag} failed: {r.stderr[-2000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def measure_pair(prefix):
    base = probe(100.0, prefix + "-base")
    doubled = probe(200.0, prefix + "-doubled")
    return {"base": base, "doubled": doubled,
            "ratio": doubled["enforced_s"] / base["enforced_s"]}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--probe":
        print(json.dumps(run(float(sys.argv[2]), sys.argv[3])))
        return
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    # Build the CURRENT source first: an earlier run may have left the mutated lib.
    subprocess.run(["make", "-B", "libfakenccl.so"], cwd=str(REPO), check=True,
                   capture_output=True)
    # after: the current code
    after = measure_pair("after")
    # before: restore the per-packet loop from the tracked mutation, rebuild, measure
    spec = importlib.util.spec_from_file_location(
        "gj6kmut", REPO / "scripts" / "fs2y_mutations.d" / "gj6k_packet_latency.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    backup, path = mod.apply(REPO)
    try:
        before = measure_pair("before")
    finally:
        open(path, "w").write(backup)
        subprocess.run(["make", "-B", "libfakenccl.so"], cwd=str(REPO),
                       capture_output=True, timeout=300)

    S = COUNTS * 4
    rows = []
    for name, pair in (("before", before), ("after", after)):
        for which in ("base", "doubled"):
            r = pair[which]
            abs_s = absolute(r["topology"], S)
            rows.append({
                "phase": name, "run": which, "bw_gbs": r["bw_gbs"],
                "eff_bw_gbs": r["topology"]["eff_bw_gbs"],
                "predicted_s": r["predicted_s"], "enforced_s": r["enforced_s"],
                "delta_pct": r["delta_pct"],
                "absolute_s": abs_s,
                "absolute_rel": abs(r["enforced_s"] - abs_s) / abs_s,
                "implied_traffic_x_S": r["enforced_s"] * r["topology"]["eff_bw_gbs"] * 1e9 / S,
            })
    doc = {
        "bead": "gpu-sim-gj6k",
        "what": "fabric-calendar enforcement: per-packet latency (before) vs "
                "pipelined per-phase reservation (after), 8-rank allreduce at the "
                "DDP gradient payload, same NIC ring, only the line rate differs",
        "payload": {"count": COUNTS, "bytes": S},
        "rows": rows,
        "ratios": {"before": before["ratio"], "after": after["ratio"]},
        # The gate runs in the pre-submit AT the tip this record is committed under,
        # so neither can name the other in its own bytes.  State the rule and where
        # the result lives; never copy a handle that a later commit makes stale.
        "gate": ("scripts/gate.sh --fast runs in the pre-submit at the tip that "
                 "carries this record, so the two cannot name each other: run.sh "
                 "writes this file before that tip exists. The result is the "
                 "RUN.json in .lab/gate-logs/<tip>-<timestamp>/; --fast mode means "
                 "the pytest suite did NOT run there and the directory carries the "
                 "skipped_suite marker. UNVERIFIABLE FOR THIS TIP: handle none, "
                 "because the gate is recorded per tip under .lab/gate-logs/ rather "
                 "than as one handle, and a copied handle goes stale on the next "
                 "commit; delta unavailable: this record is the measurement (the "
                 "pipelined enforcement moves the big-payload delta from 62-77% to "
                 "~0.0002%), not a gate output"),
        "absolute_rule": "2*(n-1)/n*S/eff_bw + 2*latency; eff_bw is the topology's "
                         "per-direction share (bw_gbs/2 on a non-bidirectional link)",
        "factor_two": {
            "question": "the analytical 1.775 ms implies 3.5*S at 100 GB/s, but the "
                        "ring moves 1.75*S",
            "answer": "the model's bw is eff_bw_gbs = 50 GB/s (D1's NIC bw_gbs=100 "
                      "halved by scripts/cluster_step.py:111's non-bidirectional "
                      "rule), so 1.775 ms * 50 GB/s = 88.8 MB = 1.76*S -- the "
                      "factor is the /2 share, not a factor-2 error in the "
                      "analytical formula; at the raw 100 GB/s the same time "
                      "would price 3.5*S, which is the arithmetic the question did",
            "cite": "scripts/cluster_step.py build_topology: "
                    "eff = bw if bw_is_bidirectional else bw/2; "
                    "specs/b300_8x8.json nodes[].nics[] has no bw_is_bidirectional",
        },
        "audit": [
            {"path": "tests/test_3v6d2_contention.py", "land": "5732291d",
             "moved": False, "why": "tests the fabric primitive (fg_fab_transfer), not the NCCL loop"},
            {"path": "tests/test_3v6d3_nccl_enforce.py", "land": "28067ee2",
             "moved": True, "why": "the legacy delta rows move (0.006% -> 62-77% at the big end); "
                                   "the tests now assert the analytical path, legacy stays for the collector"},
            {"path": "experiments/gpu-sim-43hn/collect_table.py", "land": "28067ee2",
             "moved": True, "why": "splices _run_once with default legacy=True; its collected delta rows move"},
            {"path": "experiments/gpu-sim-43hn/TRACE_4MIB.md", "land": "18d90fc6",
             "moved": False, "why": "the 4 MiB rows are the net plugin's isend/EINVAL, not this loop"},
            {"path": "scripts/cluster_step.py", "land": "e87f1b9a",
             "moved": True, "why": "the record engine sets LEGACY=1 and reads enforced_s; its comm_sim rows move if regenerated"},
            {"path": "experiments/gpu-sim-3v6d.4/summary.json", "land": "9288ecaa",
             "moved": "historical", "why": "produced by cluster_step; not regenerated here; the rows that read absolute enforced time are affected"},
            {"path": "experiments/gpu-sim-7q3w.4/metrics.json", "land": "a77968e9",
             "moved": False, "why": "its training probe is gloo; no enforced_s"},
            {"path": "experiments/gpu-sim-4tw, gpu-sim-64tp, gpu-sim-hc4w", "land": "-",
             "moved": False, "why": "grep for enforced_s/delta_pct/LEGACY_TABLE finds no reference to this path"},
            {"path": "experiments/gpu-sim-pkb/phase_payload_table.md", "land": "-",
             "moved": False, "why": "the P table was measured through real NCCL; the enforcement no longer uses P"},
        ],
    }
    assert abs(doc["ratios"]["before"] - 0.815) < 0.01, doc["ratios"]
    assert abs(doc["ratios"]["after"] - 0.503) < 0.01, doc["ratios"]
    for r in doc["rows"]:
        if r["phase"] == "after":
            assert r["absolute_rel"] <= 0.01, r
            assert abs(r["delta_pct"]) <= 5.0, r
        else:
            assert abs(r["absolute_rel"] - 0.0) > 0.5 or r["delta_pct"] > 50.0, r
    (out / "metrics.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"rows": [{k: r[k] for k in ("phase", "run", "enforced_s", "delta_pct", "absolute_rel", "implied_traffic_x_S")} for r in rows],
                      "ratios": doc["ratios"]}, indent=1))


if __name__ == "__main__":
    main()
