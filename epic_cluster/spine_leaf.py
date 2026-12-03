#!/usr/bin/env python3
"""Declarative spine-leaf: ONE description -> a switch-aware spec (gpu-sim-vg7i, piece 1 + 2).

The defect this closes: a leaf switch was not an object. `nodes[].devices` and `{node, device}` endpoints
were the whole vocabulary, so a spine-leaf had to be drawn as GPU-to-GPU links with the switch implied and the
per-link share of an oversubscribed uplink back-computed by hand. Here the DESCRIPTION is the input (racks,
devices per rack, leaf ports, uplinks, declared oversubscription ratio, spines), and every instance --
8x8, 4x8, the uneven 6+10 -- comes out of the same `build_spec`. No second spec is hand-authored to
demonstrate the abstraction; changing the description changes the spec, and a test asserts that.

WHAT IS DERIVED, never typed:
  share_gbs      = port_gbs * uplinks / ports        the achievable rate of one downlink when the rack is
                                                     saturated == port_gbs / oversubscription_ratio
  uplink pool    = uplinks * share_gbs               the uplink capacity of one leaf, as ONE shared_group, so
                                                     the model's own contention rule (bw / group size)
                                                     reproduces the per-pair share rather than asserting it
  downlink bw    = port_gbs                          intra-rack traffic never crosses the uplink, so a
                                                     downlink is NOT charged the oversubscription
The declared ratio is CHECKED against ports:uplinks: "2:1" with 8 ports and 3 uplinks is refused instead of
being averaged into a number nobody chose. A switch without a declared port count fails the load.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# provenance strings: the one thing here that is a vendor figure is the port rate, and it is a PARAMETER of
# the description (a B300 NVLink5 port at 1800 GB/s per direction is the spec's existing figure). Latency is a
# modelling choice and says so, exactly as specs/b300_4x8.json already does for its NVLink links.
PROV_INTRA = ("MODELLING CHOICE for latency, vendor figure for rate: port_gbs is the B300 NVLink5 per-direction "
              "rate used by specs/b300_4x8.json (link.nvlink5); latency_us is the fabric calendar's per-hop "
              "alpha, not a measured switch hop (that is UNMODELLED -- see FINDINGS)")
PROV_CROSS = ("MODELLING CHOICE: the leaf->spine link is priced as an IB-class port at the declared port_gbs; "
              "the per-hop latency is the calendar's alpha, not a measured switch hop (UNMODELLED: switch "
              "queueing and arbitration)")


def describe(racks, devices_per_rack, leaf_ports, uplinks, port_gbs=1800.0, *, spines=1,
             spine_ports_per_leaf=None, intra_us=1.0, cross_us=1.5, name="spine_leaf"):
    """One description. `racks` is either a count (uniform) or an explicit list of per-rack device counts.

    Everything downstream is derived from this dict: the number of leaves, the number of uplinks, the per-pair
    share, and the shared_group that carries the contention.
    """
    # `racks` is HOW MANY racks; `devices_per_rack` is how many devices each holds. (The first version had
    # these swapped, which made "4 racks of 8" emit 8 racks of 4 -- measured by the instance arm, which is
    # exactly why the arm asserts the SHAPE and not just the device count.)
    per_rack = [devices_per_rack] * int(racks) if isinstance(racks, int) else list(racks)
    if not per_rack or any(n <= 0 for n in per_rack):
        raise ValueError("describe: every rack needs at least one device")
    if leaf_ports < max(per_rack):
        raise ValueError("describe: leaf_ports (%d) cannot be smaller than a rack (%d devices): a leaf "
                         "without a port for every device is not a spine-leaf"
                         % (leaf_ports, max(per_rack)))
    if uplinks <= 0:
        raise ValueError("describe: a leaf needs at least one uplink")
    spines = int(spines)
    if spines < 1:
        raise ValueError("describe: a spine-leaf needs at least one spine")
    per_leaf = int(spine_ports_per_leaf or uplinks)
    # gpu-sim-vg7i REQUIRED 1: the uplinks must land on DISTINCT declared spine ports. If the spines cannot
    # host one port per uplink, the declared port count cannot cover the wiring and the port identity in the
    # spec is decorative -- the same failure mode as a switch whose port count is a default. Refuse instead.
    if uplinks > per_leaf * spines:
        raise ValueError(
            "describe: %d uplinks cannot be wired one-per-port across %d spine(s) declaring %d port(s) each "
            "per leaf (%d available): the declared spine ports must cover the uplinks"
            % (uplinks, spines, per_leaf, per_leaf * spines))
    return {
        "name": name,
        "racks": per_rack,
        "leaf": {"ports": leaf_ports, "uplinks": uplinks, "port_gbs": port_gbs},
        "spines": spines,
        "spine_ports_per_leaf": spine_ports_per_leaf or uplinks,
        "intra_us": intra_us,
        "cross_us": cross_us,
    }


def oversubscription(desc):
    """(declared 'ports:uplinks' string, ratio) -- the ONE definition the generator and the loader share."""
    leaf = desc["leaf"]
    g = _gcd(leaf["ports"], leaf["uplinks"])
    return "%d:%d" % (leaf["ports"] // g, leaf["uplinks"] // g), leaf["ports"] / float(leaf["uplinks"])


def derived_share_gbs(desc):
    """The achievable rate of ONE downlink when the rack is saturated: port_gbs / ratio."""
    leaf = desc["leaf"]
    return leaf["port_gbs"] * leaf["uplinks"] / float(leaf["ports"])


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def build_spec(desc):
    """The generator. One description in, one switch-aware spec out -- provenance blocks included."""
    ratio_label, ratio = oversubscription(desc)
    leaf, port_gbs = desc["leaf"], desc["leaf"]["port_gbs"]
    share = derived_share_gbs(desc)
    pool_gbs = leaf["uplinks"] * share          # == port_gbs * uplinks^2 / ports; the model divides it back
    nodes, switches, links, ranks = [], [], [], []
    rank = 0
    for r, ndev in enumerate(desc["racks"]):
        node = "rack%d" % r
        nodes.append({"name": node, "devices": [{"id": d} for d in range(ndev)]})
        leaf_name = "leaf%d" % r
        switches.append({
            "name": leaf_name, "role": "leaf", "node": node,
            "ports": leaf["ports"], "uplinks": leaf["uplinks"], "port_gbs": port_gbs,
            "oversubscription": ratio_label, "shared_group": "%s/uplinks" % leaf_name,
            "latency_us": desc["intra_us"], "kind": "nvlink5",
        })
        for d in range(ndev):
            ranks.append({"rank": rank, "node": node, "device": d})
            rank += 1
            # downlink: dedicated port rate. bw_gbs is DERIVED here (never typed in the spec file); a flow
            # that stays inside the rack never crosses the uplink, so it is not charged the oversubscription.
            links.append({
                "a": {"node": node, "device": d}, "b": {"switch": leaf_name, "port": d},
                "kind": "nvlink5", "latency_us": desc["intra_us"], "jitter_us": 0, "loss_ppm": 0, "mtu": 4096,
                # NO bw_gbs and NO shared_group: fabric_spec.resolve_switches DERIVES both from the switch
                # declaration, and refuses a switch link that types its own rate.
                "units": "GB/s per direction", "latency_source": PROV_INTRA,
            })
        for u in range(leaf["uplinks"]):
            spine_idx = u % desc["spines"]
            spine = "spine%d" % spine_idx
            # DISTINCT declared spine port per uplink (gpu-sim-vg7i REQUIRED 1). The first version wrote
            # {"switch": spine, "port": r} for every uplink of leaf r, so an 8x8 spec put 32 uplinks on 8
            # ports (4 links each) while the spine DECLARED 32 ports: the declared count was decorative and
            # the instance was not a physically consistent spine-leaf. Each leaf gets spine_ports_per_leaf
            # consecutive ports on every spine, and uplink u lands on its (u // spines)-th one.
            links.append({
                "a": {"switch": leaf_name, "uplink": u},
                "b": {"switch": spine,
                      "port": r * desc["spine_ports_per_leaf"] + (u // desc["spines"])},
                "kind": "ib", "latency_us": desc["cross_us"], "jitter_us": 0, "loss_ppm": 0, "mtu": 4096,
                # CONTENTION IS REAL, and derived: the loader puts every uplink of this leaf in the leaf's
                # pool shared_group with the POOL capacity, so the model's own rule (bw / group size) yields
                # the declared per-pair share. Nothing here is typed; the switch declaration is the input.
                "units": "GB/s per direction", "latency_source": PROV_CROSS,
            })
    for s in range(desc["spines"]):
        switches.append({
            "name": "spine%d" % s, "role": "spine",
            "ports": desc["spine_ports_per_leaf"] * len(desc["racks"]), "uplinks": 0,
            "port_gbs": port_gbs, "oversubscription": "1:1", "shared_group": None,
            "latency_us": desc["cross_us"], "kind": "ib",
        })
    return {
        "bead": "gpu-sim-vg7i",
        "description": desc,
        "oversubscription": ratio_label,
        "derived": {"share_gbs": share, "uplink_pool_gbs": pool_gbs,
                    "ratio": ratio},
        "nodes": nodes,
        "switches": switches,
        "links": links,
        "ranks": ranks,
        "sources": {
            # the loader's provenance gate: every link kind that appears must have a source, and every model
            # must name one. These are the same kinds the hand-written specs use, so the gate is unchanged.
            "link.nvlink5": PROV_INTRA,
            "link.ib": PROV_CROSS,
            "switch.port_gbs": ("modelling parameter of the DESCRIPTION (leaf.port_gbs); the B300 NVLink5 "
                                "per-direction rate is the figure specs/b300_4x8.json already carries"),
        },
        "models": {"spine_leaf": {"source": "this generator; the description below is the only input"}},
        "unverified": ["switch queueing/arbitration (UNMODELLED: the model prices bandwidth sharing and "
                       "per-hop latency, not a load curve)"],
    }


# --- the three instances the bead names ---------------------------------------------------------------------
def eight_by_eight():
    """8 racks x 8 devices, 8 leaf ports, 4 uplinks: the 2:1 leaf."""
    return describe(8, 8, 8, 4)


def four_by_eight():
    """4 racks x 8 devices, same leaf: half the spines' load, same per-pair share."""
    return describe(4, 8, 8, 4)


def uneven_6_10():
    """An UNEVEN rack split (6 + 10 devices): must work from the same description, no code edit."""
    return describe([6, 10], 10, 10, 5)


def one_to_one():
    """The 1:1 CONTROL: the same 8x8 rack shape (8 racks x 8 devices) with ports == uplinks (8), so crossing
    the leaf costs the port rate and the oversubscription arm has something to compare against.

    The `--instance 1x1` CLI label is historical and misleading -- it is NOT a one-rack-one-device topology.
    The label is kept (the committed artifact is specs/generated/spine_leaf_1x1.json) and the help text says
    what it emits, because a rename would move a file the record names.
    """
    return describe(8, 8, 8, 8)


def write(spec, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    return p


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="emit a spine-leaf spec from one description")
    ap.add_argument("--instance", required=True,
                    choices=["8x8", "4x8", "uneven6x10", "1x1"],
                    help="1x1 is the 1:1 CONTROL (8x8 rack shape, ports == uplinks), not a 1 rack/1 device "
                         "topology; the label is historical and the file the record names")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    desc = {"8x8": eight_by_eight, "4x8": four_by_eight, "uneven6x10": uneven_6_10,
            "1x1": one_to_one}[a.instance]()
    p = write(build_spec(desc), a.out)
    print("wrote %s (%d links, %d switches, ratio %s)"
          % (p, len(build_spec(desc)["links"]), len(build_spec(desc)["switches"]),
             oversubscription(desc)[0]))
