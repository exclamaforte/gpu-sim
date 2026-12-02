#!/usr/bin/env python3
"""NCCL topology XML for a spine-leaf description (gpu-sim-vg7i piece 3).

NCCL_TOPO_FILE is the supported seam: we hand NCCL the topology we claim and it stops detecting. The element
and attribute vocabulary here is **taken from a real dump on this box** (`experiments/gpu-sim-m3d.8/topo_dump.xml`,
captured with NCCL_TOPO_DUMP_FILE and no shims): `<system><cpu><pci><gpu/>` plus `<nic><net/>`. Nothing is
invented, and that is the honest boundary this module enforces:

  * what our model and NCCL can BOTH express -- how many GPUs there are, which PCI bus each is on, and which
    NUMA domain (rack) each belongs to -- is emitted from the SAME description the spec generator uses, so the
    two views cannot drift;
  * what NCCL's schema has no element for -- our leaf/spine graph with a declared oversubscription ratio -- is
    NOT faked with an XML element NCCL never emits. A spine is not a `<switch>` here; that tag does not appear
    in the reference dump and inventing it would make the XML a claim about a library interface we cannot
    check. `UNREPRESENTED` below names the gap in the module and in the record.

`emit()` is the single emitter: `gen_topo_xml.py` (the C-header driven view) and `spine_leaf` descriptions both
come through it, so "one source" is a property of the code rather than a promise in a docstring.
"""
from __future__ import annotations

import re
from pathlib import Path
from xml.sax.saxutils import quoteattr

UNREPRESENTED = ("the leaf/spine graph (ports, uplinks, declared oversubscription ratio) -- NCCL's topology "
                 "schema, as captured on this box, has no element for a modelled switch; we emit the device and "
                 "rack view only and price the switch graph ourselves (GPUSIM_TOPOLOGY)")

ALLOWED_TAGS = {"system", "cpu", "pci", "gpu", "nic", "net"}


def _discover_network(desc):
    return "0x0"


def emit(desc, *, base_bus=0x01, node_stride=0x20, vendor="0x10de", device="0x2b85", sm=120):
    """Description -> NCCL topology XML text. Pure function of the description (plus the PCI base constants)."""
    racks = desc["racks"]
    lines = ['<system version="1">',
             '  <cpu host_hash="0x0" numaid="-1" affinity="" arch="x86_64" vendor="AuthenticAMD" '
             'familyid="26" modelid="68">']
    dev = 0
    for rack, ndev in enumerate(racks):
        bus0 = base_bus + rack * node_stride
        for local in range(ndev):
            bus = bus0 + local
            lines.append('    <pci busid=%s class="0x030200" vendor=%s device=%s '
                         'link_speed="64.0 GT/s PCIe" link_width="16">'
                         % (quoteattr("0000:%02x:00.0" % bus), quoteattr(vendor), quoteattr(device)))
            # numa id carries the RACK: that is how the model says which machines the devices live in, and it
            # is what makes cross-rack traffic leave the rack in the library's own view.
            lines.append('      <gpu dev="%d" sm="%d" rank="-1" gdr="0" mlopart="-1" numa="%d"/>'
                         % (dev, sm, rack))
            lines.append('    </pci>')
            dev += 1
    lines += ['  </cpu>', '</system>', '']
    return "\n".join(lines)


def summary(desc, *, base_bus=0x01, node_stride=0x20):
    """The facts the emitter committed to, so a record can assert them without parsing XML."""
    total = sum(desc["racks"])
    buses = []
    dev = 0
    for rack, ndev in enumerate(desc["racks"]):
        for local in range(ndev):
            buses.append((dev, rack, base_bus + rack * node_stride + local))
            dev += 1
    return {"gpus": total, "racks": len(desc["racks"]),
            "numa_ids": sorted({r for _d, r, _b in buses}),
            "first_bus": "0000:%02x:00.0" % buses[0][2],
            "last_bus": "0000:%02x:00.0" % buses[-1][2],
            "buses_unique": len({b for _d, _r, b in buses}) == len(buses),
            "unrepresented": UNREPRESENTED}


def from_header(path, base_bus=0x01, node_stride=0x20):
    """The C-header view, expressed as a description so it goes through the SAME emitter (one source)."""
    txt = Path(path).read_text()
    out = {}
    for name in ("B300_NVDEV", "B300_NODES", "B300_SM_COUNT", "B300_PCI_BUS_BASE",
                 "B300_PCI_BUS_NODE_STRIDE"):
        m = re.search(rf"#define\s+{name}\s+(\d+)", txt)
        if not m:
            raise ValueError("nccl_topo: %s missing from %s; refusing to guess" % (name, path))
        out[name] = int(m.group(1))
    return {"racks": [out["B300_NVDEV"]] * out["B300_NODES"], "sm": out["B300_SM_COUNT"],
            "base_bus": out["B300_PCI_BUS_BASE"], "node_stride": out["B300_PCI_BUS_NODE_STRIDE"]}


def validate(xml_text):
    """The vocabulary guard: refuse a document with a tag the reference dump never had."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_text)
    tags = {el.tag for el in root.iter()}
    extra = tags - ALLOWED_TAGS
    if extra:
        raise ValueError("nccl_topo: refusing tags the reference dump never emits: %s" % sorted(extra))
    return tags
