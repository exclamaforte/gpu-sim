#!/usr/bin/env python3
"""gpu-sim-9pa0: one DISTINCT real PCI bridge per rank, and the child bus under it.

Why this exists. fake_sysfs.sh maps rank -> the rank's real display GPU and pins the fake NIC to that GPU's
bridge, with the header warning: "Ranks are NOT given the same bridge: two ranks sharing a PCI path are merged
into one node by NCCL's cross-rank topology merge". This box has two display GPUs, so at EIGHT ranks that
mapping gives four ranks per bridge -- and the measured consequence was a segfault in NCCL's transport init
(job 20261203t221227-1fc8864f). The box has eighteen distinct real PCI bridges, so each rank can have its own.

For a rank we need TWO facts:
  bridge  the real sysfs directory the fake NIC's `device` link resolves to (sysfs_spoof hands it to realpath,
          so it must be a REAL path);
  bus     a PCI bus number UNDER that bridge, which the aliased-device shim reports as the GPU's bus id, so
          NCCL's topology parser puts that rank's GPU and NIC in the same node and nobody else's there.

Emits, one per line: "<bridge path> <bus>".
"""
from __future__ import annotations

import sys
from pathlib import Path

PCI = Path("/sys/bus/pci/devices")


def _bus_of(name: str) -> int:
    """'0000:01:00.0' -> 1 (the PCI bus number)."""
    try:
        return int(name.split(":")[1], 16)
    except (IndexError, ValueError):
        return -1


def pairs():
    """(bridge, bus) pairs whose bridge AND bus are both unique -- one rank each.

    Greedy over the PCI tree: a device D under parent P gives the pair (P, bus(D)). Two ranks must not share
    either half: sharing the bridge is what merges them into one node (the measured failure), and sharing the
    bus number would make their GPU ids collide in NCCL's parser.
    """
    used_bridges, used_buses, out = set(), set(), []
    for dev in sorted(PCI.iterdir(), key=lambda p: p.name):
        try:
            bridge = (dev / "..").resolve()
        except OSError:
            continue
        try:
            bus = int(dev.name.split(":")[1], 16)
        except (IndexError, ValueError):
            continue
        b = str(bridge)
        if b in used_bridges or bus in used_buses:
            continue
        used_bridges.add(b)
        used_buses.add(bus)
        out.append((b, bus))
    return out


def main(argv):
    need = int(argv[1]) if len(argv) > 1 else 8
    p = pairs()
    if len(p) < need:
        print("pci_pairs: only %d usable distinct bridges, %d needed" % (len(p), need), file=sys.stderr)
        return 1
    for bridge, bus in p[:need]:
        print("%s %d" % (bridge, bus))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
