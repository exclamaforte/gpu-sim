#!/usr/bin/env python3
"""gpu-sim-vg7i acceptance: the measurements that decide whether the switch abstraction is worth anything.

Every number this module returns is ASSERTED here, bound to the variable the record prints from (PI RULE B:
a record that cannot fail is not a record). A violated property raises, so the generator refuses to write a
record at all -- the artifact cannot claim a property its own run did not observe.

WHAT IS MEASURED (all CPU-only; the property is analytical, so no device is involved anywhere):
  a. INTRA-RACK stays at line rate as the RACK SIZE grows. A downlink is a dedicated port; the oversubscription
     belongs to the uplink pool, so a transfer that never leaves the rack must not be charged it.
  b. CROSS-RACK costs the DECLARED oversubscription: a 2:1 leaf against a 1:1 leaf on the same payload and the
     same path search. And the ratio is DERIVED: moving the declaration moves the measured cost.
  c. REMOVING THE SPINE PATH FAILS LOUDLY. A spec whose leaf<->spine links are gone must raise, never route
     through an implied direct link -- that silent fallback is what would make a spine-leaf spec decorative.

WHAT IS NOT MODELLED (stated, not implied -- see FINDINGS "UNMODELLED"): bandwidth sharing and per-hop latency
are priced; QUEUEING is not. Two flows on one uplink serialise (the calendar is correct) but latency does not
grow superlinearly with utilisation, so there is no load curve here.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from epic_cluster import fabric_spec, link_model, spine_leaf   # noqa: E402

MIB = 1024 * 1024
PORT_GBS = 1800.0
INTRA_PAYLOAD_MIB = 1024   # latency must be amortised, or 'line rate' would be measuring the hop count
CROSS_PAYLOAD_MIB = 256
INTRA_TOLERANCE = 0.01        # 1%: "line rate" means the port rate within measurement rounding
CROSS_TOLERANCE = 0.10        # 10%: 2:1 must cost ~2x; the residual is the shared latency term, reported


def spec_for(desc):
    """Description -> loaded spec (the switch links' rates are DERIVED at load, never typed)."""
    return fabric_spec.resolve_switches(spine_leaf.build_spec(desc))


def _gbs(payload_bytes, seconds):
    return payload_bytes / (seconds * 1e9)


def measure_intra_rack():
    """(a) as the RACK SIZE grows, an intra-rack transfer keeps the port rate."""
    rows = []
    for rack_devices in (2, 4, 8, 16):
        spec = spec_for(spine_leaf.describe(2, rack_devices, 16, 8))
        seconds, kind = link_model.point_to_point(spec, 0, 1, INTRA_PAYLOAD_MIB * MIB)
        gbs = _gbs(INTRA_PAYLOAD_MIB * MIB, seconds)
        rows.append({"rack_devices": rack_devices, "us": round(seconds * 1e6, 3), "gbs": round(gbs, 1),
                     "kind": kind})
        if kind != "nvlink5":
            raise SystemExit("acceptance (a): the intra-rack path used the %r link, not the downlink" % kind)
        # the model identity itself: t == S/B + hops*alpha, with hops = 2 (device -> leaf -> device)
        hops = 2
        expected = INTRA_PAYLOAD_MIB * MIB / (PORT_GBS * 1e9) + hops * 1.0e-6
        if abs(seconds - expected) > 1e-12:
            raise SystemExit("acceptance (a): the intra-rack time %.9f s is not S/B + %d*alpha (%r)"
                             % (seconds, hops, expected))
        if abs(gbs - PORT_GBS) / PORT_GBS > INTRA_TOLERANCE:
            raise SystemExit("acceptance (a) FAILED: %d devices per rack measured %.1f GB/s, more than %g%% "
                             "below the %g GB/s port rate -- the rack size moved the intra-rack rate"
                             % (rack_devices, gbs, INTRA_TOLERANCE * 100, PORT_GBS))
    rates = [r["gbs"] for r in rows]
    spread = (max(rates) - min(rates)) / max(rates)
    if spread > INTRA_TOLERANCE / 10:
        raise SystemExit("acceptance (a) FAILED: the intra-rack rate varies %.2f%% with rack size (%r)"
                         % (spread * 100, rates))
    return {"payload_mib": INTRA_PAYLOAD_MIB, "port_gbs": PORT_GBS, "rows": rows,
            "spread_pct": round(spread * 100, 3)}


def measure_cross_rack():
    """(b) a 2:1 leaf costs ~2x a 1:1 leaf, and the cost is DERIVED from the declaration."""
    two = spec_for(spine_leaf.describe(2, 8, 8, 4))       # 8 ports : 4 uplinks  = 2:1
    one = spec_for(spine_leaf.describe(2, 8, 8, 8))       # 8 ports : 8 uplinks  = 1:1
    t21, k21 = link_model.point_to_point(two, 0, 8, CROSS_PAYLOAD_MIB * MIB)
    t11, k11 = link_model.point_to_point(one, 0, 8, CROSS_PAYLOAD_MIB * MIB)
    if k21 != "ib" or k11 != "ib":
        raise SystemExit("acceptance (b): the cross-rack path did not cross the leaf uplink (%r/%r)"
                         % (k21, k11))
    ratio = t21 / t11
    if abs(ratio - 2.0) / 2.0 > CROSS_TOLERANCE:
        raise SystemExit("acceptance (b) FAILED: the 2:1 leaf cost %.3fx the 1:1 leaf (%.3f us vs %.3f us) "
                         "-- outside %g%% of the declared 2x" % (ratio, t21 * 1e6, t11 * 1e6,
                                                                CROSS_TOLERANCE * 100))
    # the residual over exactly 2 is the per-hop latency, which the declaration does not scale: report it.
    bw_ratio = two["derived"]["share_gbs"] / one["derived"]["share_gbs"]
    # the residual over exactly 2x is the per-hop latency, which the declaration does not scale. It is
    # RECOVERED from both transfers independently and must agree -- an assertion, not a note.
    lat21 = t21 - (CROSS_PAYLOAD_MIB * MIB / 1e9) / two["derived"]["share_gbs"]
    lat11 = t11 - (CROSS_PAYLOAD_MIB * MIB / 1e9) / one["derived"]["share_gbs"]
    if abs(lat21 - lat11) > 1e-12:
        raise SystemExit("acceptance (b): the recovered latency differs between the two leaves (%r vs %r)"
                         % (lat21, lat11))
    latency_term_us = round(lat21 * 1e6, 3)
    expected_ratio = ((CROSS_PAYLOAD_MIB * MIB / 1e9) / two["derived"]["share_gbs"] + lat21) / \
                     ((CROSS_PAYLOAD_MIB * MIB / 1e9) / one["derived"]["share_gbs"] + lat11)
    if abs(expected_ratio - ratio) > 1e-9:
        raise SystemExit("acceptance (b): the measured ratio %r is not S/B + alpha on both leaves (%r)"
                         % (ratio, expected_ratio))
    return {"payload_mib": CROSS_PAYLOAD_MIB,
            "two_to_one": {"declared": two["oversubscription"], "share_gbs": two["derived"]["share_gbs"],
                           "us": round(t21 * 1e6, 3), "gbs": round(_gbs(CROSS_PAYLOAD_MIB * MIB, t21), 1)},
            "one_to_one": {"declared": one["oversubscription"], "share_gbs": one["derived"]["share_gbs"],
                           "us": round(t11 * 1e6, 3), "gbs": round(_gbs(CROSS_PAYLOAD_MIB * MIB, t11), 1)},
            "measured_ratio": round(ratio, 3),
            "bandwidth_ratio": round(bw_ratio, 3),
            "latency_term_us": latency_term_us,
            "limit_ratio": "2.0 as the payload grows: the residual below is the shared per-hop latency",
            "derived_from_declaration": True}


def probe_declared_ratio():
    """Editing the DECLARATION moves the measured cost: the share is derived, not typed anywhere."""
    rows = []
    base = None
    for uplinks, label in ((3, "8:3"), (4, "2:1"), (8, "1:1")):
        spec = spec_for(spine_leaf.describe(2, 8, 8, uplinks))
        seconds, _kind = link_model.point_to_point(spec, 0, 8, CROSS_PAYLOAD_MIB * MIB)
        rows.append({"uplinks": uplinks, "declared": spec["oversubscription"],
                     "share_gbs": spec["derived"]["share_gbs"], "us": round(seconds * 1e6, 3)})
        base = base or seconds
    # the measured cost must fall as the declared share rises, and the declared share must BE port/uplinks
    shares = [r["share_gbs"] for r in rows]
    times = [r["us"] for r in rows]
    if not (shares[0] < shares[1] < shares[2]):
        raise SystemExit("the declared ratio did not move the derived share: %r" % shares)
    if not (times[0] > times[1] > times[2]):
        raise SystemExit("editing the declared ratio did not move the measured cost: %r us" % times)
    for r in rows:
        expected = PORT_GBS * r["uplinks"] / 8.0
        if abs(r["share_gbs"] - expected) > 1e-9:
            raise SystemExit("the derived share %r is not port_gbs * uplinks / ports for %r"
                             % (r["share_gbs"], r))
    return {"rows": rows}


def measure_no_silent_fallback():
    """(c) a spine-less spec raises; it must not degrade to an implied direct link."""
    spec = spec_for(spine_leaf.describe(2, 8, 8, 4))
    kept = [l for l in spec["links"] if not ("switch" in l["a"] and "switch" in l["b"])]
    removed = len(spec["links"]) - len(kept)
    if removed == 0:
        raise SystemExit("acceptance (c): the generated spec has no leaf<->spine links to remove")
    broken = dict(spec, links=kept)
    try:
        seconds, _kind = link_model.point_to_point(broken, 0, 8, CROSS_PAYLOAD_MIB * MIB)
    except ValueError as exc:
        if "no path" not in str(exc):
            raise SystemExit("acceptance (c): the spine-less spec failed for another reason: %s" % exc)
        return {"removed_links": removed, "outcome": "raised", "message": str(exc), "silent_fallback": False}
    raise SystemExit("acceptance (c) FAILED: with every leaf<->spine link removed the model still priced the "
                     "transfer at %.3f us -- a silent direct-link fallback" % (seconds * 1e6))


def measure():
    return {"instances": instances(), "intra_rack": measure_intra_rack(), "cross_rack": measure_cross_rack(),
            "declared_ratio_probe": probe_declared_ratio(), "no_silent_fallback": measure_no_silent_fallback()}


def instances():
    """The three instances the bead names, all from ONE description constructor, plus the 1:1 control."""
    out = {}
    for name, desc in (("8x8", spine_leaf.eight_by_eight()), ("4x8", spine_leaf.four_by_eight()),
                       ("uneven_6_10", spine_leaf.uneven_6_10()), ("one_to_one", spine_leaf.one_to_one())):
        spec = spec_for(desc)
        dl = [l for l in spec["links"] if not ("switch" in l["a"] and "switch" in l["b"])]
        ul = [l for l in spec["links"] if "switch" in l["a"] and "switch" in l["b"]]
        out[name] = {"racks": desc["racks"], "devices": sum(desc["racks"]), "switches": len(spec["switches"]),
                     "downlinks": len(dl), "uplinks": len(ul), "declared": spec["oversubscription"],
                     "share_gbs": spec["derived"]["share_gbs"]}
        if len(dl) != sum(desc["racks"]):
            raise SystemExit("%s: %d downlinks for %d devices -- not one port per device"
                             % (name, len(dl), sum(desc["racks"])))
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(measure(), indent=2, sort_keys=True))
