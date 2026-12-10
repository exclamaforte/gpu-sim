#!/usr/bin/env python3
"""D1 variants for gpu-sim-ae2v: base, and the same D1 with the per-NIC line rate doubled.

D1 is specs/b300_8x8.json.  The two variants must be identical in every leaf
except `nodes[].nics[].line_rate_gbps` and `nodes[].nics[].bw_gbs`, and the
doubled value must be exactly 2x the base.  The assertion runs over every leaf,
not a hand-written key list, so a future field that silently changes cannot pass.
"""
import copy
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
D1 = REPO / "specs" / "b300_8x8.json"


def doubled(spec):
    out = copy.deepcopy(spec)
    for node in out["nodes"]:
        for nic in node["nics"]:
            nic["line_rate_gbps"] = nic["line_rate_gbps"] * 2
            nic["bw_gbs"] = nic["bw_gbs"] * 2
    return out


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def main():
    import sys
    spec = json.loads(D1.read_text())
    other = doubled(spec)
    a, b = dict(leaves(spec)), dict(leaves(other))
    changed = [(k, a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    expected = 2 * sum(len(n["nics"]) for n in spec["nodes"])
    assert len(changed) == expected, (len(changed), expected)
    for k, x, y in changed:
        assert k.endswith("/line_rate_gbps") or k.endswith("/bw_gbs"), k
        assert isinstance(x, (int, float)) and y == 2 * x, (k, x, y)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / ".lab" / "tmp" / "ae2v"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "d1_base.json").write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n")
    (out / "d1_doubled.json").write_text(json.dumps(other, indent=1, sort_keys=True) + "\n")
    doc = {
        "d1": "specs/b300_8x8.json",
        "changed_leaf_count": len(changed),
        "changed_leaf_kinds": sorted({k.rsplit("/", 1)[-1] for k, _, _ in changed}),
        "base_sha256": hashlib.sha256((out / "d1_base.json").read_bytes()).hexdigest(),
        "doubled_sha256": hashlib.sha256((out / "d1_doubled.json").read_bytes()).hexdigest(),
        "nic_base": sorted({n["nics"][0]["line_rate_gbps"] for n in spec["nodes"]}),
        "nic_doubled": sorted({n["nics"][0]["line_rate_gbps"] for n in other["nodes"]}),
        "nic_bw_gbs_base": sorted({n["nics"][0]["bw_gbs"] for n in spec["nodes"]}),
        "nic_bw_gbs_doubled": sorted({n["nics"][0]["bw_gbs"] for n in other["nodes"]}),
    }
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
