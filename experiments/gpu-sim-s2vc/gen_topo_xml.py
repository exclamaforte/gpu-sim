#!/usr/bin/env python3
"""gen_topo_xml.py -- the NCCL topology XML for the modelled cluster.

NCCL derives a device's bus id from the SYSTEM it detects and then formats
'0000:%02x:00.0' from it; that is why instrumenting cudaDeviceGetPCIBusId,
cuDeviceGetPCIBusId, nvmlDeviceGetPciInfo and cudaDeviceGetProperties all showed
zero calls while the physical bus still appeared.  NCCL_TOPO_FILE is the supported
seam: we hand it the topology we claim and it stops detecting.

The schema was taken from a real dump on this box (NCCL_TOPO_DUMP_FILE with no
shims), so the elements and attributes below are NCCL's, not invented.  Every
number comes from b300_spec.h -- the same single source as the shims and the
sysfs views -- so the XML cannot claim a shape the model does not have.

    python3 gen_topo_xml.py <build-dir> <out-file>
"""
import re
import sys
from pathlib import Path

FIELDS = ("B300_PCI_BUS_BASE", "B300_PCI_BUS_NODE_STRIDE", "B300_NVDEV", "B300_NODES",
          "B300_SM_COUNT")


def header(path):
    txt = Path(path).read_text()
    out = {}
    for name in FIELDS:
        m = re.search(rf"#define\s+{name}\s+(\d+)", txt)
        if not m:
            sys.exit(f"gen_topo_xml: {name} missing from {path}; refusing to guess")
        out[name] = int(m.group(1))
    for name in ("B300_PCI_VENDOR", "B300_PCI_DEVICE", "B300_PCI_CLASS"):
        m = re.search(rf'#define\s+{name}\s+"?([0-9a-fx]+)"?', txt)
        if m:
            out[name] = m.group(1)
    return out


def main():
    """gpu-sim-vg7i piece 3: the C-header view and the spine-leaf descriptions now share ONE emitter
    (epic_cluster/nccl_topo.py). This script keeps its CLI and its refusal messages; the XML comes from the
    same code the generated instances use, so the two views cannot drift."""
    build, out_file = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from epic_cluster import nccl_topo
    try:
        derived = nccl_topo.from_header(build / "b300_spec.h")
    except ValueError as exc:            # keeps the old refusal wording for a missing #define
        sys.exit("gen_topo_xml: %s" % exc)
    xml = nccl_topo.emit(derived, base_bus=derived["base_bus"], node_stride=derived["node_stride"],
                         sm=derived["sm"])
    nccl_topo.validate(xml)
    out_file.write_text(xml)
    s = nccl_topo.summary(derived, base_bus=derived["base_bus"], node_stride=derived["node_stride"])
    print(f"gen_topo_xml: {s['gpus']} gpus, buses {s['first_bus']}..{s['last_bus']}")
    return


def _legacy_main():
    build, out_file = Path(sys.argv[1]), Path(sys.argv[2])
    h = header(build / "b300_spec.h")
    base, stride = h["B300_PCI_BUS_BASE"], h["B300_PCI_BUS_NODE_STRIDE"]
    per_node, nodes = h["B300_NVDEV"], h["B300_NODES"]
    vendor = h.get("B300_PCI_VENDOR", "0x10de")
    device = h.get("B300_PCI_DEVICE", "0x2b85")
    sm = h["B300_SM_COUNT"]

    lines = ['<system version="1">',
             '  <cpu host_hash="0x0" numaid="-1" affinity="" arch="x86_64" '
             'vendor="AuthenticAMD" familyid="26" modelid="68">']
    for dev in range(per_node * nodes):
        node, local = divmod(dev, per_node)
        bus = base + node * stride + local
        lines.append(
            f'    <pci busid="0000:{bus:02x}:00.0" class="0x030200" vendor="{vendor}" '
            f'device="{device}" link_speed="64.0 GT/s PCIe" link_width="16">')
        # numa id carries the NODE: that is how the model says which machines the
        # devices live in, and it is what makes cross-node traffic leave the node.
        lines.append(f'      <gpu dev="{dev}" sm="{sm}" rank="-1" gdr="0" '
                     f'mlopart="-1" numa="{node}"/>')
        lines.append('    </pci>')
    lines += ['  </cpu>', '</system>', '']
    out_file.write_text("\n".join(lines))
    print(f"gen_topo_xml: {per_node * nodes} gpus, buses "
          f"{base:02x}..{base + (nodes - 1) * stride + per_node - 1:02x}")


if __name__ == "__main__":
    main()
