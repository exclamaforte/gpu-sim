#!/usr/bin/env python3
"""gpu-sim-ugo9: measure the regime switch in the fabric-calendar enforcement.

The enforced calendar reserved ONE window per ring phase, priced alpha +
steps*hop, which is the physical form while hop_s > alpha_s.  At small messages
hop_s falls below alpha_s, the hops serialise, and the analytical model charges
steps*(alpha + hop); the calendar kept the single window and ran FAST by
(steps-1)*alpha per phase -- 30 us at n=8, 60 us per allreduce over two phases.

"Before" is produced by applying the tracked mutation that removes the switch
(scripts/fs2y_mutations.d/ugo9_missing_switch.py) to this tree and rebuilding;
"after" is the current code.  Both run the same 8-rank ring allreduce on the
same NIC links at two payloads:

  * 1 MiB (hop_s = 2.62 us at 100 Gb/s, 1.31 us at 200 Gb/s) -- the regime the
    switch exists for;
  * 50.4 MB (gj6k's DDP gradient bucket, hop_s = 126.1 us) -- the control: the
    pipelined branch must not move.

Outputs metrics.json with the measured rows, the regime each row is in, the
analytical form for that regime, and the assertions.  CPU only: the fake driver
and the /dev/shm fabric calendar are the clock.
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
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LIB = REPO / "libfakenccl.so"
MAGIC = 0x47535043
LAT_US = 5.0
SIZES = (("1MiB", 262_144), ("50.4MB", 12_609_536))
RATES = (100.0, 200.0)


def emit(path, bw_gbs, nranks=8):
    eff = bw_gbs / 2.0  # per-direction share, cluster_step.py's non-bidirectional rule
    out = bytearray(struct.pack("<IIIII", MAGIC, 1, nranks, nranks, nranks))
    for i in range(nranks):
        out += struct.pack("<II", i, 0) + b"b300".ljust(32, b"\0")
        out += struct.pack("<IIQd", 160, 0, 288 * (1 << 30), 8000.0)
        out += b"sm103".ljust(16, b"\0") + b"\0" * 8
    for i in range(nranks):
        j = (i + 1) % nranks
        out += struct.pack("<IIII", i, 0, j, 0) + struct.pack("<dd", bw_gbs, LAT_US)
        out += struct.pack("<IId", 4096, 0, 0.0) + b"".ljust(32, b"\0") + struct.pack("<d", eff) + b"\0" * 32
    for i in range(nranks):
        out += struct.pack("<III", i, i, 0)
    Path(path).write_bytes(bytes(out))
    return {"nranks": nranks, "eff_bw_gbs": eff, "latency_us": LAT_US}


def run(bw_gbs, counts, tag):
    if not LIB.exists():
        subprocess.run(["make"], cwd=str(REPO), check=True, capture_output=True)
    tmp = Path(tempfile.mkdtemp(prefix="ugo9-"))
    try:
        topo = tmp / "topo.bin"
        meta = emit(topo, bw_gbs)
        rid = f"ugo9-{os.getpid()}-{tag}"
        trace = tmp / "trace.jsonl"
        os.environ.update({
            "GPUSIM_TOPOLOGY": str(topo), "GPUSIM_FABRIC_RUN_ID": rid,
            "GPUSIM_TRACE": str(trace), "GPUSIM_ALLOW_EXTRAPOLATE": "1",
            "GPUSIM_NCCL_LEGACY_TABLE": "0",
            "RANK": "0", "WORLD_SIZE": "8",
        })
        lib = ctypes.CDLL(str(LIB))
        lib.ncclAllReduce.restype = ctypes.c_int
        lib.ncclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                      ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                      ctypes.c_void_p]
        comm = (ctypes.c_void_p * 8)()
        lib.ncclCommInitAll(comm, 8, None)
        send = (ctypes.c_float * counts)()
        recv = (ctypes.c_float * counts)()
        rc = lib.ncclAllReduce(send, recv, counts, 7, 0, comm[0], None)
        rec = json.loads(trace.read_text().strip().splitlines()[-1])
        fab = ctypes.CDLL(str(REPO / "libfakegpu.so"))
        fab.fg_fab_resolve_name.restype = ctypes.c_char_p
        fab.fg_fab_resolve_name.argtypes = [ctypes.c_char_p]
        name = fab.fg_fab_resolve_name(rid.encode())
        if name:
            fab.fg_fab_unlink.argtypes = [ctypes.c_char_p]
            fab.fg_fab_unlink(name)
        return {"tag": tag, "counts": counts, "bw_gbs": bw_gbs, "topology": meta,
                "rc": rc, "predicted_s": rec["predicted_s"],
                "enforced_s": rec["enforced_s"], "delta_pct": rec["delta_pct"]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def probe(bw, counts, tag):
    """A FRESH process per run: ctypes.CDLL caches by path, so a rebuild at the
    same path inside one process is invisible to the already-loaded handle."""
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--probe",
                        str(bw), str(counts), tag], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"probe {tag} failed: {r.stderr[-2000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def forms(meta, counts):
    """The two analytical forms, in seconds, from the topology and the payload."""
    n = meta["nranks"]
    b = meta["eff_bw_gbs"] * 1e9
    alpha = meta["latency_us"] * 1e-6
    hop = (counts * 4 / n) / b
    serialised = 2.0 * (n - 1) * (alpha + hop)   # hop_s <= alpha_s
    pipelined = 2.0 * alpha + 2.0 * (n - 1) * hop  # hop_s >  alpha_s
    return hop, alpha, serialised, pipelined


def measure(prefix):
    rows = []
    for name, counts in SIZES:
        for bw in RATES:
            r = probe(bw, counts, f"{prefix}-{name}-{int(bw)}")
            hop, alpha, serialised, pipelined = forms(r["topology"], counts)
            branch = "serialised" if hop <= alpha else "pipelined"
            model = serialised if branch == "serialised" else pipelined
            S = counts * 4
            rows.append({
                "phase": prefix, "payload": name, "bw_gbs": bw,
                "nranks": r["topology"]["nranks"],
                "eff_bw_gbs": r["topology"]["eff_bw_gbs"],
                "hop_us": hop * 1e6, "alpha_us": alpha * 1e6, "branch": branch,
                "predicted_s": r["predicted_s"], "enforced_s": r["enforced_s"],
                "delta_pct": r["delta_pct"],
                "model_s": model,
                "model_rel": abs(r["enforced_s"] - model) / model,
                "other_form_s": pipelined if branch == "serialised" else serialised,
                "implied_traffic_x_S": r["enforced_s"] * r["topology"]["eff_bw_gbs"] * 1e9 / S,
            })
    return rows


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--probe":
        print(json.dumps(run(float(sys.argv[2]), int(sys.argv[3]), sys.argv[4])))
        return
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    # Build the CURRENT source first: an earlier run may have left the mutated lib.
    subprocess.run(["make", "-B", "libfakenccl.so"], cwd=str(REPO), check=True,
                   capture_output=True)
    after = measure("after")

    # before: remove the regime switch from the tracked mutation, rebuild, measure
    spec = importlib.util.spec_from_file_location(
        "ugo9mut", REPO / "scripts" / "fs2y_mutations.d" / "ugo9_missing_switch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    backup, path = mod.apply(REPO)
    try:
        before = measure("before")
    finally:
        open(path, "w").write(backup)
        subprocess.run(["make", "-B", "libfakenccl.so"], cwd=str(REPO),
                       capture_output=True, timeout=300)

    checks = []
    small_after = [r for r in after if r["payload"] == "1MiB"]
    small_before = [r for r in before if r["payload"] == "1MiB"]
    big_after = [r for r in after if r["payload"] == "50.4MB"]
    for r in small_after:
        checks.append({
            "check": "after %s @%.0f Gb/s matches the serialised form" % (r["payload"], r["bw_gbs"]),
            "enforced_us": r["enforced_s"] * 1e6, "model_us": r["model_s"] * 1e6,
            "rel": r["model_rel"], "pass": r["model_rel"] <= 0.01,
        })
    for r in small_before:
        # the pre-fix calendar charges one alpha where the model charges steps:
        # serialised - pipelined = 2*steps*alpha - 2*alpha = 2*(steps-1)*alpha
        nsteps = r["nranks"] - 1
        expected_gap = 2.0 * (nsteps - 1) * r["alpha_us"] * 1e-6
        gap_model = r["predicted_s"] - r["enforced_s"]
        checks.append({
            "check": "before %s @%.0f Gb/s is fast by 2*(steps-1)*alpha" % (r["payload"], r["bw_gbs"]),
            "gap_us": gap_model * 1e6,
            "expected_gap_us": expected_gap * 1e6,
            "pass": abs(gap_model - expected_gap) <= 0.02 * expected_gap,
        })
    for r in big_after:
        checks.append({
            "check": "after %s @%.0f Gb/s stays pipelined" % (r["payload"], r["bw_gbs"]),
            "branch": r["branch"], "rel": r["model_rel"],
            "pass": r["branch"] == "pipelined" and r["model_rel"] <= 0.01,
        })
    failed = [c for c in checks if not c["pass"]]
    doc = {
        "bead": "gpu-sim-ugo9",
        "what": "fabric-calendar enforcement regime switch: the pre-ugo9 calendar "
                "(before, the tracked ugo9_missing_switch mutation rebuilt) vs this "
                "tree (after), 8-rank ring allreduce, same links, two payloads",
        "payloads": {name: {"count": counts, "bytes": counts * 4} for name, counts in SIZES},
        "rows": before + after,
        "checks": checks,
        "all_checks_pass": not failed,
        "regime_rule": "hop_s = (S/n)/eff_bw vs alpha = 5 us: hop_s > alpha charges "
                       "one alpha + steps*hop (hops overlap); hop_s <= alpha charges "
                       "steps*(alpha + hop) (hops serialise). ugo9 gives the enforced "
                       "calendar the second form by reserving steps windows of "
                       "per_step each; the reference is always the analytical side.",
        "gate": ("scripts/gate.sh --fast runs in the pre-submit at the tip that "
                 "carries this record, so the two cannot name each other: run.sh "
                 "writes this file before that tip exists. The result is the "
                 "RUN.json in .lab/gate-logs/<tip>-<timestamp>/; --fast mode means "
                 "the pytest suite did NOT run there and the directory carries the "
                 "skipped_suite marker. UNVERIFIABLE FOR THIS TIP: handle none, "
                 "because the gate is recorded per tip under .lab/gate-logs/ rather "
                 "than as one handle; delta unavailable: this record is the "
                 "measurement, not a gate output"),
        "audit": [
            {"path": "tests/test_gj6k_pipelined_enforcement.py", "land": "gj6k",
             "moved": False,
             "why": "50.4 MB rows are in the hop_s > alpha regime: the switch does not "
                    "fire there, and the ugo9 test re-asserts the pipelined form as a "
                    "control arm"},
            {"path": "tests/test_ugo9_latency_dominated_calendar.py", "land": "ugo9",
             "moved": True,
             "why": "new row: 1 MiB at 100 and 200 Gb/s, bound to ugo9_missing_switch "
                    "so the pre-fix calendar fails by the 60 us/allreduce gap"},
            {"path": "experiments/gpu-sim-gj6k/FINDING.md", "land": "joi8",
             "moved": True,
             "why": "the paragraph that says the enforced calendar has no "
                    "latency-dominated branch becomes false once ugo9 lands; it now "
                    "points at this artifact and keeps the 5.86e-05% claim labelled "
                    "as a bandwidth-dominated-regime result"},
        ],
    }
    (out / "metrics.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"checks": len(checks), "failed": len(failed),
                      "after_1MiB": [{"bw": r["bw_gbs"], "enforced_us": round(r["enforced_s"] * 1e6, 2),
                                      "model_us": round(r["model_s"] * 1e6, 2)} for r in small_after],
                      "before_1MiB": [{"bw": r["bw_gbs"], "enforced_us": round(r["enforced_s"] * 1e6, 2),
                                       "predicted_us": round(r["predicted_s"] * 1e6, 2)} for r in small_before]},
                     indent=1))
    if failed:
        raise SystemExit("ugo9 measurement failed: %s" % json.dumps(failed, indent=1))


if __name__ == "__main__":
    main()
