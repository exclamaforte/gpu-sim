#!/usr/bin/env python3
"""Build the fake-NCCL topology for the DDP allreduce: one rank per node, NIC ring.

The DDP group is dp=8 over the 8 nodes of D1.  Rank i is device 0 of node i,
and the ring uses each node's first ConnectX-8: link i->i+1 carries D1's
`nodes[].nics[].bw_gbs` and `latency_us`.  `eff_bw_gbs` is the per-direction
share `bw_gbs/2`, the same convention scripts/cluster_step.py uses for a
non-bidirectional link (the NIC is shared by the node's traffic, D1 models it
as a line card, not an exclusive pair of wires).

Nothing here is hand-written bandwidth or latency: both come from the spec
file this module is handed, and the returned metadata names the values so the
artifact can compare them with the spec's own leaves.
"""
import json
import struct
from pathlib import Path

MAGIC = 0x47535043
DEVICE_SIZE = 88
LINK_SIZE = 120
RANK_SIZE = 12


def build(spec_path, out_path, nranks=8):
    spec = json.loads(Path(spec_path).read_text())
    nodes = spec["nodes"][:nranks]
    if len(nodes) != nranks:
        raise SystemExit(f"spec has {len(nodes)} nodes, need {nranks}")
    nics = [n["nics"][0] for n in nodes]
    bw = sorted({float(n["bw_gbs"]) for n in nics})
    lat = sorted({float(n["latency_us"]) for n in nics})
    if len(bw) != 1 or len(lat) != 1:
        raise SystemExit(f"the {nranks} NICs are not identical: bw={bw} lat={lat}")

    out = bytearray(struct.pack("<IIIII", MAGIC, 1, nranks, nranks, nranks))
    for i in range(nranks):
        out += struct.pack("<II", i, 0)
        out += b"b300".ljust(32, b"\0")
        out += struct.pack("<IIQd", 160, 0, 288 * (1 << 30), 8000.0)
        out += b"sm103".ljust(16, b"\0")
        out += b"\0" * 8
    for i in range(nranks):
        j = (i + 1) % nranks
        out += struct.pack("<IIII", i, 0, j, 0)
        out += struct.pack("<dd", bw[0], lat[0])
        out += struct.pack("<IId", 4096, 0, 0.0)
        out += b"".ljust(32, b"\0")
        out += struct.pack("<d", bw[0] / 2.0)
        out += b"\0" * 32
    for i in range(nranks):
        out += struct.pack("<III", i, i, 0)
    expect = 20 + nranks * DEVICE_SIZE + nranks * LINK_SIZE + nranks * RANK_SIZE
    assert len(out) == expect, (len(out), expect)
    Path(out_path).write_bytes(bytes(out))
    return {
        "nranks": nranks,
        "bw_gbs": bw[0],
        "eff_bw_gbs": bw[0] / 2.0,
        "latency_us": lat[0],
        "line_rate_gbps": sorted({n["line_rate_gbps"] for n in nics}),
        "topology_sha256": __import__("hashlib").sha256(bytes(out)).hexdigest(),
    }


if __name__ == "__main__":
    import sys
    print(json.dumps(build(sys.argv[1], sys.argv[2]), indent=1))
