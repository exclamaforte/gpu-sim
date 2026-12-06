#!/usr/bin/env python3
"""gpu-sim-9pa0: the TWO declared specs, from vg7i's generator, differ ONLY in the leaf uplinks.

8 ranks = 2 racks x 4 devices (the experiment's rank count), leaf ports = devices per rack = 4:
  * 1:1 -- 4 uplinks, so a cross-rack pair moves at the port rate;
  * 2:1 -- 2 uplinks, so the leaf's declared oversubscription halves it.

The human's steer named "1:1 with 8 uplinks vs 2:1 with 4", which is the 8-port leaf of vg7i's 2x8
acceptance instance (16 ranks). With EIGHT ranks the leaf has four ports, so the same two ratios are
4 uplinks and 2 uplinks. Nothing else differs: same racks, same devices, same port_gbs, same latencies.
Both come out of epic_cluster.spine_leaf -- no hand-authored spec, which was the point of vg7i piece 2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from epic_cluster import spine_leaf   # noqa: E402

RACKS, DEVICES_PER_RACK, PORT_GBS = 2, 4, 400.0


def one_to_one():
    """4 ports, 4 uplinks: the leaf is not oversubscribed."""
    return spine_leaf.describe(RACKS, DEVICES_PER_RACK, DEVICES_PER_RACK, DEVICES_PER_RACK,
                               port_gbs=PORT_GBS, name="spine_leaf_8ranks_1to1")


def two_to_one():
    """4 ports, 2 uplinks: the SAME leaf declaring 2:1, so a cross-rack share is half the port rate."""
    return spine_leaf.describe(RACKS, DEVICES_PER_RACK, DEVICES_PER_RACK, DEVICES_PER_RACK // 2,
                               port_gbs=PORT_GBS, name="spine_leaf_8ranks_2to1")


def four_to_one():
    """4 ports, 1 uplink: the SAME leaf declaring 4:1 -- the third point on the response curve.

    gpu-sim-n7tp: the plant needs a declaration FURTHER from 1:1 than 2:1, so that
    'the charge follows the declared share' is distinguishable from 'the charge differs
    a bit'.  A 4-port leaf declares an INTEGER uplink count, so the reachable set is
    4:1 / 2:1 / 4:3 / 1:1 -- 8:3 is NOT expressible here (it needs the 16-rank 8-port
    instance of vg7i's 2x8); an acceptance number that cannot be declared is a wish.
    """
    return spine_leaf.describe(RACKS, DEVICES_PER_RACK, DEVICES_PER_RACK, DEVICES_PER_RACK // 4,
                               port_gbs=PORT_GBS, name="spine_leaf_8ranks_4to1")


def both():
    return {"1to1": one_to_one(), "2to1": two_to_one(), "4to1": four_to_one()}


def main(argv=None):
    ap = __import__("argparse").ArgumentParser(description="emit the two 9pa0 specs")
    ap.add_argument("--out", required=True, help="directory; writes spec_1to1.json and spec_2to1.json")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, desc in both().items():
        spec = spine_leaf.build_spec(desc)
        p = out / ("spec_%s.json" % key)
        p.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
        paths[key] = p
        print("wrote %s: %d links, ratio %s, share %.1f GB/s"
              % (p, len(spec["links"]), spine_leaf.oversubscription(desc)[0],
                 spine_leaf.derived_share_gbs(desc)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
