#!/usr/bin/env python3
"""gen_shape_specs.py -- derive the two-shape demonstration specs.

The PI's final contract is that the shims present WHATEVER TOPOLOGY THE SPEC
DESCRIBES: nodes, devices per node, intra/inter links.  specs/b300_8x8.json is
one instance (the B300 reference rack), not the law.  This script derives the
two smaller instances from it so they cannot drift from the reference values
(device model, link bandwidths, NICs, bus formula):

    specs/b300_1x8.json   1 node  x 8 devices   (intra-node only)
    specs/b300_2x4.json   2 nodes x 4 devices   (NVLink inside, IB between)

Two shapes are what makes "general" checkable: the SAME binary and run.sh must
produce a document whose device count and node grouping follow the spec.

    python3 gen_shape_specs.py            # writes both files
    python3 gen_shape_specs.py --check    # fails if a file is stale
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REF = REPO / "specs" / "b300_8x8.json"

SHAPES = {
    # name              (nodes, devices-per-node)
    "b300_1x8.json": (1, 8),
    "b300_2x4.json": (2, 4),
}


def derive(ref, n_nodes, n_dev):
    out = copy.deepcopy(ref)
    nodes = out["nodes"][:n_nodes]
    for node in nodes:
        node["devices"] = node["devices"][:n_dev]
    out["nodes"] = nodes
    # Keep only links whose BOTH endpoints survive the subset.  A link to a node
    # this instance does not have is dropped, not invented.
    names = {nd["name"] for nd in nodes}

    def survives(end):
        return end["node"] in names and 0 <= end["device"] < n_dev

    out["links"] = [l for l in out.get("links", [])
                    if survives(l["a"]) and survives(l["b"])]
    out["bead"] = "gpu-sim-s2vc"
    return out


def main():
    ref = json.loads(REF.read_text())
    check = "--check" in sys.argv[1:]
    bad = []
    for name, (n_nodes, n_dev) in SHAPES.items():
        path = REPO / "specs" / name
        text = json.dumps(derive(ref, n_nodes, n_dev), indent=2, sort_keys=True) + "\n"
        if check:
            cur = path.read_text() if path.exists() else ""
            if cur != text:
                bad.append(name)
            continue
        path.write_text(text)
        print(f"wrote {path.relative_to(REPO)}: {n_nodes} node(s) x {n_dev} devices")
    if check:
        if bad:
            sys.exit(f"shape specs stale: {bad}; run gen_shape_specs.py")
        print("shape specs match their derivation")


if __name__ == "__main__":
    main()
