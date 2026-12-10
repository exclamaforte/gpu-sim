#!/usr/bin/env python3
"""One 8-rank allreduce through fake NCCL, priced and enforced by the fabric calendar.

The probe is deliberately one process: `ncclCommInitAll` creates the 8-rank
communicator and `ncclAllReduce` on rank 0 runs the SAME collective code the
DDP step would call, with the fabric calendar in shared memory.  The calendar
serialises the 2*(nranks-1) ring hops, so the enforced time is the model's,
not this process's wall clock (the wall clock is recorded separately as host
overhead).

Output: one JSON object per invocation on stdout, plus a trace jsonl file.
"""
import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topology  # noqa: E402

REPO = HERE.parents[1]


def _unlink(run_id):
    """Reclaim the calendar segment by asking the fabric for the name it resolved."""
    fab = ctypes.CDLL(str(REPO / "libfakegpu.so"))
    fab.fg_fab_resolve_name.restype = ctypes.c_char_p
    fab.fg_fab_resolve_name.argtypes = [ctypes.c_char_p]
    name = fab.fg_fab_resolve_name(run_id.encode())
    if not name:
        return
    fab.fg_fab_unlink.argtypes = [ctypes.c_char_p]
    fab.fg_fab_unlink(name)


def run(spec_path, mode, count, outdir, tag):
    topo = Path(outdir) / f"topo-{tag}.bin"
    meta = topology.build(spec_path, topo)
    run_id = f"ae2v-{os.getpid()}-{tag}"
    trace = Path(outdir) / f"trace-{tag}.jsonl"
    if trace.exists():
        trace.unlink()
    os.environ.update({
        "GPUSIM_TOPOLOGY": str(topo),
        "GPUSIM_FABRIC_RUN_ID": run_id,
        "GPUSIM_TRACE": str(trace),
        "GPUSIM_ALLOW_EXTRAPOLATE": "1",
        "RANK": "0",
        "WORLD_SIZE": str(meta["nranks"]),
    })
    if mode == "legacy":
        os.environ["GPUSIM_NCCL_LEGACY_TABLE"] = "1"
    else:
        os.environ.pop("GPUSIM_NCCL_LEGACY_TABLE", None)

    lib = ctypes.CDLL(str(REPO / "libfakenccl.so"))
    lib.ncclAllReduce.restype = ctypes.c_int
    lib.ncclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                  ctypes.c_void_p]
    comm = (ctypes.c_void_p * meta["nranks"])()
    rc0 = lib.ncclCommInitAll(comm, meta["nranks"], None)
    send = (ctypes.c_float * count)()
    recv = (ctypes.c_float * count)()
    t0 = time.monotonic()
    rc = lib.ncclAllReduce(send, recv, count, 7, 0, comm[0], None)
    wall = time.monotonic() - t0
    lines = [json.loads(l) for l in trace.read_text().splitlines() if l.strip()]
    if not lines:
        raise SystemExit(f"{tag}: no trace written; the collective did not run")
    rec = lines[-1]
    _unlink(run_id)
    if rec.get("predicted_s") is None or rec.get("enforced_s") is None:
        raise SystemExit(f"{tag}: predicted/enforced missing: {rec}")
    return {
        "tag": tag,
        "mode": mode,
        "count": count,
        "bytes": count * 4,
        "rc_init": rc0,
        "rc": rc,
        "wall_s": wall,
        "predicted_s": rec["predicted_s"],
        "enforced_s": rec["enforced_s"],
        "delta_pct": rec["delta_pct"],
        "regime": rec["regime"],
        "bottleneck_link": rec["bottleneck_link"],
        "topology": meta,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--mode", choices=("analytical", "legacy"), required=True)
    ap.add_argument("--count", type=int,
                    default=12609536)  # 12.6M params x 4 B = the DDP gradient bucket
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(a.spec, a.mode, a.count, a.outdir, a.tag)))


if __name__ == "__main__":
    main()
