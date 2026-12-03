#!/usr/bin/env python3
"""gpu-sim-vg7i record: the switch abstraction's acceptance measurement, derived from this tree.

The numbers come from experiments/gpu-sim-vg7i/acceptance.py, which ASSERTS every property it measures and
raises when one fails -- so a run that does not reproduce cannot produce a record (PI RULE B). This module adds
the record's own cross-checks (the instance table is regenerated, the derived share is recomputed from the
description) and writes metrics.json + output.log.

NOTHING here is a device fact, and nothing is a clock reading: the properties are analytical (a spec and a
path search), so the record is a function of the code and of the committed description alone.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import acceptance   # noqa: E402
from epic_cluster import nccl_topo   # noqa: E402

GATE_RULE = (
    "scripts/gate.sh --fast runs in the pre-submit at the tip being submitted; this record commits the RULE, "
    "not the result. Derive it at read time: the newest GATE OK record under .lab/gate-logs whose tip is an "
    "ancestor of HEAD (records are directories .lab/gate-logs/<tip8>-<timestamp>/), with drift measured by "
    "'git diff --name-only <tip8>..HEAD'. UNVERIFIABLE FOR THIS TIP by design: handle none; delta derived at "
    "read time, not committed -- a copied derived value goes stale by construction."
)

UNMODELLED = [
    "QUEUEING: two flows on one uplink serialise (the calendar is correct) but latency does not grow "
    "superlinearly as utilisation approaches capacity. There is no load curve in this model.",
    "switch arbitration and buffering: the switch is a vertex with a port rate and a per-hop latency, not a "
    "device with queues.",
    "the per-hop switch latency is the fabric calendar's alpha (a modelling choice), not a measured switch hop.",
    "anything about a real NIC or a real spine: this measures the MODEL's declared topology, and the device "
    "half of a spine-leaf is not exercised here at all.",
]


def build():
    m = acceptance.measure()

    # the record's own cross-checks: recompute the derived share from the DESCRIPTION, not from the spec
    for name, desc in (("8x8", acceptance.spine_leaf.eight_by_eight()),
                       ("4x8", acceptance.spine_leaf.four_by_eight()),
                       ("uneven_6_10", acceptance.spine_leaf.uneven_6_10())):
        expected = desc["leaf"]["port_gbs"] * desc["leaf"]["uplinks"] / float(desc["leaf"]["ports"])
        got = m["instances"][name]["share_gbs"]
        if abs(got - expected) > 1e-9:
            raise SystemExit("%s: the spec's derived share %r is not port_gbs*uplinks/ports (%r)"
                             % (name, got, expected))

    # piece 3: NCCL's own view, from the SAME description. The assertions below are what makes the record a
    # measurement of the emitter rather than a restatement of it.
    topo = {}
    for name, desc in (("8x8", acceptance.spine_leaf.eight_by_eight()),
                       ("4x8", acceptance.spine_leaf.four_by_eight()),
                       ("uneven_6_10", acceptance.spine_leaf.uneven_6_10())):
        xml = nccl_topo.emit(desc)
        tags = nccl_topo.validate(xml)
        gpus = xml.count("<gpu ")
        s_summary = nccl_topo.summary(desc)
        if gpus != sum(desc["racks"]) or s_summary["gpus"] != gpus:
            raise SystemExit("%s: the XML has %d GPUs for a description of %d" % (name, gpus, sum(desc["racks"])))
        if not s_summary["buses_unique"]:
            raise SystemExit("%s: two devices share a PCI bus in the emitted XML" % name)
        if "switch" in tags:
            raise SystemExit("%s: the XML invented a <switch> element the reference dump never emits" % name)
        topo[name] = {"gpus": gpus, "racks": s_summary["racks"], "numa_ids": s_summary["numa_ids"],
                      "first_bus": s_summary["first_bus"], "last_bus": s_summary["last_bus"],
                      "tags": sorted(tags)}
    intra = m["intra_rack"]
    cross = m["cross_rack"]
    fallback = m["no_silent_fallback"]
    return {
        "bead": "gpu-sim-vg7i",
        "claim": ("a leaf switch is an OBJECT in the spec: the generator emits it from one description, its "
                  "links' rates are DERIVED from the declared ports and oversubscription, and the three "
                  "acceptance measurements below can each fail"),
        "instances": m["instances"],
        "acceptance": {
            "a_intra_rack_line_rate": {
                "payload_mib": intra["payload_mib"], "port_gbs": intra["port_gbs"],
                "rows": intra["rows"], "spread_pct": intra["spread_pct"],
                "statement": ("an intra-rack transfer keeps the port rate as the rack grows: %d racks x "
                              "{2,4,8,16} devices all measure %.1f GB/s at %d MiB (spread %.3f%%), and the "
                              "time equals S/B + 2 hops of alpha on every size"
                              % (2, intra["rows"][0]["gbs"], intra["payload_mib"], intra["spread_pct"])),
            },
            "b_cross_rack_oversubscription": {
                "payload_mib": cross["payload_mib"],
                "two_to_one": cross["two_to_one"], "one_to_one": cross["one_to_one"],
                "measured_ratio": cross["measured_ratio"],
                "bandwidth_ratio": cross["bandwidth_ratio"],
                "latency_term_us": cross["latency_term_us"],
                "declared_ratio_probe": m["declared_ratio_probe"]["rows"],
                "statement": ("a 2:1 leaf costs %.3fx a 1:1 leaf on %d MiB (%.1f us vs %.1f us); the residual "
                              "is the shared %.1f us latency term, which the declaration does not scale. "
                              "Editing the declaration moves the cost: 8:3, 2:1 and 1:1 measure %s us at "
                              "shares %s GB/s."
                              % (cross["measured_ratio"], cross["payload_mib"], cross["two_to_one"]["us"],
                                 cross["one_to_one"]["us"], cross["latency_term_us"],
                                 [r["us"] for r in m["declared_ratio_probe"]["rows"]],
                                 [r["share_gbs"] for r in m["declared_ratio_probe"]["rows"]])),
            },
            "c_no_silent_direct_link_fallback": {
                "removed_links": fallback["removed_links"], "outcome": fallback["outcome"],
                "silent_fallback": fallback["silent_fallback"],
                "statement": ("removing all %d leaf<->spine links makes the same transfer RAISE (%s); it does "
                              "not route through an implied direct link"
                              % (fallback["removed_links"], fallback["message"])),
            },
        },
        "nccl_topology": {
            "instances": topo,
            "unrepresented": nccl_topo.UNREPRESENTED,
            "statement": ("the device and rack view comes from the same description as the spec (%d/%d/%d GPUs "
                          "with one NUMA domain per rack and unique PCI buses); the leaf/spine graph itself has "
                          "NO element in the captured NCCL schema, so it is not faked"
                          % (topo["8x8"]["gpus"], topo["4x8"]["gpus"], topo["uneven_6_10"]["gpus"])),
        },
        "unmodelled": UNMODELLED,
        "reproduce": "bash run.sh --measure (or --verify); every number is derived from the committed description",
        "gate": GATE_RULE,
    }


def render(doc):
    lines = [
        "gpu-sim-vg7i: switch-aware spine-leaf -- the abstraction measured, not asserted",
        "",
        "INSTANCES (all from spine_leaf.describe/build_spec; nothing hand-authored):",
    ]
    for name, v in doc["instances"].items():
        lines.append("  %-13s racks=%-9s devices=%-3d switches=%d downlinks=%d uplinks=%d declared=%-3s share=%.1f GB/s"
                     % (name, v["racks"], v["devices"], v["switches"], v["downlinks"], v["uplinks"],
                        v["declared"], v["share_gbs"]))
    a = doc["acceptance"]["a_intra_rack_line_rate"]
    lines += ["", "ACCEPTANCE (a) intra-rack line rate as the rack grows:"]
    for r in a["rows"]:
        lines.append("  %2d devices/rack: %8.3f us  %7.1f GB/s  kind=%s"
                     % (r["rack_devices"], r["us"], r["gbs"], r["kind"]))
    lines += ["  spread across rack sizes: %.3f%%" % a["spread_pct"], ""]
    b = doc["acceptance"]["b_cross_rack_oversubscription"]
    lines.append("ACCEPTANCE (b) declared oversubscription, measured through the same path search:")
    lines.append("  2:1 leaf: %8.3f us (share %.1f GB/s)" % (b["two_to_one"]["us"], b["two_to_one"]["share_gbs"]))
    lines.append("  1:1 leaf: %8.3f us (share %.1f GB/s)" % (b["one_to_one"]["us"], b["one_to_one"]["share_gbs"]))
    lines.append("  measured 2:1 / 1:1 = %.3f (latency term %.3f us recovered from both leaves)"
                 % (b["measured_ratio"], b["latency_term_us"]))
    lines.append("  editing the DECLARATION moves the cost: %s"
                 % ", ".join("%s -> %.1f us @ %.0f GB/s" % (r["declared"], r["us"], r["share_gbs"])
                             for r in b["declared_ratio_probe"]))
    c = doc["acceptance"]["c_no_silent_direct_link_fallback"]
    lines += ["", "ACCEPTANCE (c) no silent direct-link fallback: %s (%s)"
              % (c["statement"], "PASS" if not c["silent_fallback"] else "FAIL"), "",
              "NCCL TOPOLOGY (piece 3): " + doc["nccl_topology"]["statement"], ""]
    for name, t in doc["nccl_topology"]["instances"].items():
        lines.append("  %-13s %2d GPUs, buses %s..%s, tags %s"
                     % (name, t["gpus"], t["first_bus"], t["last_bus"], ",".join(t["tags"])))
    lines += ["  UNREPRESENTED in NCCL's schema: " + doc["nccl_topology"]["unrepresented"],
              "", "UNMODELLED (stated, not implied):"]
    lines += ["  - " + u for u in doc["unmodelled"]]
    lines += ["", "METRICS JSON:", json.dumps(doc, indent=2) + ""]
    return "\n".join(lines)


def main(argv):
    write = "--write" in argv
    doc = build()
    text = render(doc)
    if write:
        (HERE / "metrics.json").write_text(json.dumps(doc, indent=2) + "\n")
        (HERE / "output.log").write_text(text + "\n")
        print("wrote metrics.json and output.log")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
