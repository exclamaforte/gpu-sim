"""Canonical fabric spec: one source, three consumers (gpu-sim-3v6d.5)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

KIND_TO_FABRIC = {
    "nvlink": "nvlink4_h100",
    "nvlink5": "nvlink5_b300",
    "ib": "ib_400g",
    "pcie": "pcie5_x16",
}


# --- gpu-sim-vg7i: switch-aware specs -----------------------------------------------------------------------
# A switch is an OBJECT with declared ports, NOT an implied corner between GPU links. Everything about a
# switch-attached link is DERIVED from the declaration here, at load time, so a spec cannot type in a number
# the declaration already determines (and a reviewer can move the declaration and see the cost move).
REQUIRED_SWITCH_FIELDS = ("name", "ports", "uplinks", "port_gbs", "oversubscription")


def _ratio_number(label) -> float:
    """'2:1' -> 2.0 (downlinks per uplink). A malformed or non-positive ratio is a load error."""
    if not isinstance(label, str) or ":" not in label:
        raise ValueError(f"oversubscription must be a 'down:up' string, got {label!r}")
    down, _, up = label.partition(":")
    try:
        d, u = float(down), float(up)
    except ValueError:
        raise ValueError(f"oversubscription must be numeric 'down:up', got {label!r}")
    if d <= 0 or u <= 0:
        raise ValueError(f"oversubscription ratio must be positive, got {label!r}")
    return d / u


def validate_switches(doc, p="<spec>"):
    """Every switch must declare its port count -- a missing field FAILS, it does not default."""
    switches = doc.get("switches") or []
    if not isinstance(switches, list):
        raise ValueError(f"{p}: 'switches' must be a list")
    by_name = {}
    for sw in switches:
        if not isinstance(sw, dict):
            raise ValueError(f"{p}: every switch must be an object")
        missing = [k for k in REQUIRED_SWITCH_FIELDS if sw.get(k) in (None, "")]
        if missing:
            raise ValueError(f"{p}: switch {sw.get('name', '?')!r} does not declare {', '.join(missing)} -- a "
                             "switch vertex without a declared port count is refused rather than defaulted")
        if int(sw["ports"]) <= 0:
            raise ValueError(f"{p}: switch {sw['name']!r} declares no ports")
        if by_name.get(sw["name"]) is not None:
            raise ValueError(f"{p}: duplicate switch {sw['name']!r}")
        by_name[sw["name"]] = sw
        ratio = _ratio_number(sw["oversubscription"])
        if int(sw["uplinks"]) == 0:
            continue          # a spine (or any far end): it owns no uplink pool, so there is no ratio to check
        declared = int(sw["ports"]) / float(int(sw["uplinks"]))
        if abs(ratio - declared) > 1e-9:
            raise ValueError(f"{p}: switch {sw['name']!r} declares oversubscription {sw['oversubscription']!r} "
                             f"({ratio:g}:1) but its ports:uplinks are {sw['ports']}:{sw['uplinks']} "
                             f"({declared:g}:1) -- the ratio must AGREE with the port counts, or the derived "
                             "share is a number nobody declared")
    for li, link in enumerate(doc.get("links") or []):
        for end in ("a", "b"):
            ep = link.get(end) or {}
            if "switch" in ep and ep["switch"] not in by_name:
                raise ValueError(f"{p}: link {li} references undeclared switch {ep['switch']!r}")
    return by_name


def resolve_switches(doc, p="<spec>"):
    """Normalize switch-attached links: DERIVE bw_gbs and the shared_group from the declaration.

    * downlink (device <-> switch): the port rate, no shared group. Intra-rack traffic never crosses the
      uplink, so it is not charged the oversubscription.
    * uplink (leaf <-> spine): the leaf's uplink POOL capacity (= uplinks * share_gbs) in the leaf's pool
      shared_group, whose size is the uplink count. The model's own rule (bw / group size) then yields
      share_gbs = port_gbs * uplinks / ports = port_gbs / ratio -- the declared oversubscription, derived.
    """
    out = json.loads(json.dumps(doc))
    by_name = validate_switches(out, p)
    for li, link in enumerate(out.get("links") or []):
        ends = [link.get("a") or {}, link.get("b") or {}]
        sw_ends = [e for e in ends if "switch" in e]
        if not sw_ends:
            continue
        if "bw_gbs" in link or "bw_gbps" in link:
            raise ValueError(f"{p}: link {li} attaches to a switch and types its own bandwidth -- a switch "
                             "link's rate is DERIVED from the port and the declared oversubscription, not "
                             "typed in (remove bw_gbs)")
        dev_ends = [e for e in ends if "switch" not in e]
        if dev_ends:
            sw = by_name[sw_ends[0]["switch"]]
            share = float(sw["port_gbs"])
            # the single bandwidth authority (epic_cluster.topology.effective_bw, which the C emitter also
            # follows) reads `bw_gbps`; older hand-written specs spell the same figure `bw_gbs`, and
            # fabric_spec._one_way_bw already tolerates both. Derived links use the authority's key.
            link["bw_gbps"] = share
            link["shared_group"] = None
            link["derivation"] = ("port_gbs (dedicated downlink; the oversubscription applies to the uplink "
                                  "pool, not inside the rack)")
        else:
            # leaf <-> spine: the leaf end owns the pool. A spine declares uplinks 0.
            leaves = [by_name[e["switch"]] for e in sw_ends if int(by_name[e["switch"]].get("uplinks") or 0) > 0]
            if len(leaves) != 1:
                raise ValueError(f"{p}: link {li} connects two switches and exactly one of them must declare "
                                 "uplinks > 0 (the leaf end of a spine-leaf link)")
            leaf = leaves[0]
            share = float(leaf["port_gbs"]) * int(leaf["uplinks"]) / float(int(leaf["ports"]))
            link["bw_gbps"] = int(leaf["uplinks"]) * share
            link["shared_group"] = leaf.get("shared_group") or f"{leaf['name']}/uplinks"
            link["derivation"] = ("uplinks * share_gbs = %d * %g GB/s (the leaf's uplink POOL; the model "
                                  "divides it by the group size %d, which is share_gbs = port_gbs / ratio)"
                                  % (int(leaf["uplinks"]), share, int(leaf["uplinks"])))
        link.setdefault("bw_is_bidirectional", False)
        link.setdefault("kind", by_name[sw_ends[0]["switch"]].get("kind", "ib"))
        link.setdefault("latency_source", by_name[sw_ends[0]["switch"]].get("provenance", "MODELLING CHOICE"))
    return out


def load_spec(path) -> dict:
    p = Path(path)
    doc = json.loads(p.read_text())
    if not isinstance(doc, dict):
        raise ValueError(f"{p}: spec must be a JSON object")
    if "sources" not in doc or not isinstance(doc["sources"], dict):
        raise ValueError(f"{p}: missing 'sources' provenance block")
    for name, model in (doc.get("models") or {}).items():
        if not isinstance(model, dict) or not model.get("source"):
            raise ValueError(f"{p}: model {name!r} missing provenance 'source'")
    # DERIVE the switch links first: their `kind` comes from the switch declaration, so the provenance gate
    # below can judge every kind that actually reaches the graph.
    doc = resolve_switches(doc, str(p))
    kinds = {l.get("kind") for l in (doc.get("links") or []) if isinstance(l, dict)}
    for kind in kinds:
        key = f"link.{kind}"
        if key not in doc["sources"] or not doc["sources"].get(key):
            raise ValueError(f"{p}: missing provenance for link kind {kind!r}")
    return doc


def classify_links(spec: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for link in spec.get("links") or []:
        out.setdefault(link["kind"], []).append(link)
    return out


def _one_way_bw(link: dict) -> float:
    # D1 uses the unambiguous name bw_gbs (GB/s); older specs still use bw_gbps.
    bw = float(link["bw_gbs"] if "bw_gbs" in link else link["bw_gbps"])
    if link.get("bw_is_bidirectional"):
        bw = bw / 2.0
    return bw


def derive_fabrics(spec: dict) -> dict[str, dict[str, float]]:
    classified = classify_links(spec)
    result = {}
    for kind, links in classified.items():
        bws = {_one_way_bw(l) for l in links}
        alphas = {float(l["latency_us"]) / 1e6 for l in links}
        if len(bws) != 1 or len(alphas) != 1:
            raise ValueError(
                f"link kind {kind!r} is heterogeneous (bw={bws}, alpha={alphas})")
        result[kind] = {"alpha_s": alphas.pop(), "bw_gbps": bws.pop()}
    return result


def fabric_name(kind: str) -> str:
    return KIND_TO_FABRIC.get(kind, kind)


def provenance_for(spec: dict, kind: str) -> str:
    return spec["sources"].get(f"link.{kind}", "")
