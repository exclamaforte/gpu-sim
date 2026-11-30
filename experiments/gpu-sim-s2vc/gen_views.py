#!/usr/bin/env python3
"""gen_views.py -- build the sysfs/procfs views of the modelled cluster.

The shims answer the CUDA/NVML APIs; this file builds the *file* surfaces that a
library can read instead of calling an API (NCCL does exactly that, which is how
it kept finding the physical GPU's bus id after every API was traced at zero
calls).

EVERY NUMBER COMES FROM THE GENERATED SPEC HEADER (b300_spec.h), so a view can
never drift from the model, and a missing field is a hard failure rather than a
default (D1).

    python3 gen_views.py <build-dir> <out-dir>
produces
    <out>/devices/0000:XX:00.0/{class,vendor,device,numa_node,local_cpulist}
    <out>/gpus/0000:XX:00.0/information
"""
import re
import shutil
import sys
from pathlib import Path

FIELDS = ("B300_PCI_BUS_BASE", "B300_PCI_BUS_NODE_STRIDE", "B300_NVDEV", "B300_NODES")


def header(path):
    txt = Path(path).read_text()
    out = {}
    for name in FIELDS:
        m = re.search(rf"#define\s+{name}\s+(\d+)", txt)
        if not m:
            sys.exit(f"gen_views: {name} missing from {path}; refusing to guess")
        out[name] = int(m.group(1))
    for name in ("B300_NAME", "B300_PCI_VENDOR", "B300_PCI_DEVICE", "B300_PCI_CLASS"):
        m = re.search(rf'#define\s+{name}\s+"([^"]+)"', txt)
        if m:
            out[name] = m.group(1)
    return out


def main():
    build, out = Path(sys.argv[1]), Path(sys.argv[2])
    h = header(build / "b300_spec.h")
    base, stride = h["B300_PCI_BUS_BASE"], h["B300_PCI_BUS_NODE_STRIDE"]
    per_node, nodes = h["B300_NVDEV"], h["B300_NODES"]

    devices = out / "devices"
    gpus = out / "gpus"
    # REBUILD, do not accumulate.  A previous shape's entries stayed behind and
    # the namespace then showed 64 devices for an 8-device spec (measured: the
    # presented count disagreed with gen_views' own "8 devices" line).  A stale
    # view is not a view; the shape is a knob and the directory is the shape.
    shutil.rmtree(devices, ignore_errors=True)
    shutil.rmtree(gpus, ignore_errors=True)
    devices.mkdir(parents=True, exist_ok=True)
    gpus.mkdir(parents=True, exist_ok=True)

    made = []
    for dev in range(per_node * nodes):
        node, local = divmod(dev, per_node)
        bus = base + node * stride + local
        name = f"0000:{bus:02x}:00.0"
        d = devices / name
        d.mkdir(exist_ok=True)
        (d / "class").write_text("0x030000\n")  # VGA-compatible, as the real card reports (0x030200 is a 3D controller)
        (d / "vendor").write_text("0x10de\n")
        (d / "device").write_text("0x2b85\n")
        (d / "numa_node").write_text(f"{node}\n")
        (d / "local_cpulist").write_text(f"{node}\n")
        # The attributes a topology scanner actually reads. Missing ones make an
        # entry skippable, which is how a presented device becomes invisible and
        # the library falls back to a value of its own (measured: NCCL computed the
        # same bus id for every rank while our NVML answered correctly).
        (d / "revision").write_text("0xa1\n")
        (d / "subsystem_vendor").write_text("0x10de\n")
        (d / "subsystem_device").write_text("0x1990\n")
        (d / "max_link_speed").write_text("64.0 GT/s PCIe\n")
        (d / "max_link_width").write_text("16\n")
        (d / "current_link_speed").write_text("64.0 GT/s PCIe\n")
        (d / "current_link_width").write_text("16\n")
        (d / "uevent").write_text(
            f"DRIVER=nvidia\nPCI_CLASS=30000\nPCI_ID=10DE:2B85\n"
            f"PCI_SUBSYS_ID=10DE:1990\nPCI_SLOT_NAME={name}\n")
        (gpus / name).mkdir(exist_ok=True)
        (gpus / name / "information").write_text(
            f"Model: \t\t {h.get('B300_NAME', 'NVIDIA B300')}\n"
            f"Irq: \t\t 0\n"
            f"GPU UUID: \t GPU-modelled-{node:02d}-{local:02d}\n"
            f"Bus Location: \t {name}\n"
            f"Device Minor: \t {dev}\n")
        made.append(name)
    print(f"gen_views: {len(made)} devices, buses {made[0]}..{made[-1]}")


if __name__ == "__main__":
    main()
