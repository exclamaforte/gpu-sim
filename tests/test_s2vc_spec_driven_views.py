"""gpu-sim-s2vc: the presented shape must come from the spec, never from a constant.

The shunt under test is the model's own arithmetic: gen_views.py builds the
sysfs/procfs views and gen_topo_xml.py builds the NCCL topology, and BOTH must
produce exactly as many devices as the spec says, at the buses the spec's own
formula defines (base + node*stride + local).  A shim that returns 8 because the
real card sits on an 8-device host would still "work" on this machine and would be
wrong about every other cluster -- which is the defect this file exists to catch.

The header is synthetic on purpose: the test never needs gcc, a GPU, or the real
BUILD directory, so it runs in the ordinary suite.
"""
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "gpu-sim-s2vc"


def make_header(tmp_path, nodes, per_node, base=11, stride=32, sm=160):
    """A b300_spec.h with the fields the generators require, and nothing else."""
    h = tmp_path / "b300_spec.h"
    h.write_text(
        "#define B300_NAME \"NVIDIA B300\"\n"
        f"#define B300_NVDEV {per_node}\n"
        f"#define B300_NODES {nodes}\n"
        f"#define B300_NVDEV_TOTAL ({nodes} * {per_node})\n"
        f"#define B300_SM_COUNT {sm}\n"
        f"#define B300_PCI_BUS_BASE {base}\n"
        f"#define B300_PCI_BUS_NODE_STRIDE {stride}\n"
        "#define B300_PCI_VENDOR \"0x10de\"\n"
        "#define B300_PCI_DEVICE \"0x2b85\"\n"
        "#define B300_PCI_CLASS \"0x030000\"\n"
        "#define B300_TOTAL_MEM_BYTES (288ULL << 30)\n"
        "#define B300_UUID_PREFIX \"GPU-0000\"\n")
    return h


def expected_buses(nodes, per_node, base=11, stride=32):
    return [base + node * stride + local
            for node in range(nodes) for local in range(per_node)]


def run(script, *args):
    cp = subprocess.run([sys.executable, str(EXP / script), *map(str, args)],
                        capture_output=True, text=True)
    return cp


def test_views_and_topo_follow_a_two_by_four_shape(tmp_path):
    """2 nodes x 4 devices: 8 devices, buses 0b..0e then 2b..2e -- not 8 of 8x8."""
    make_header(tmp_path, nodes=2, per_node=4)
    out = tmp_path / "views"
    cp = run("gen_views.py", tmp_path, out)
    assert cp.returncode == 0, cp.stderr
    names = sorted(p.name for p in (out / "devices").iterdir())
    assert len(names) == 8, f"expected 8 device views for 2x4, got {len(names)}: {names}"
    buses = sorted(int(n[5:7], 16) for n in names)
    assert buses == expected_buses(2, 4), f"buses {buses:#x} do not follow the spec"

    xml = tmp_path / "topo.xml"
    cp = run("gen_topo_xml.py", tmp_path, xml)
    assert cp.returncode == 0, cp.stderr
    text = xml.read_text()
    assert len(re.findall(r'<gpu dev="\d+"', text)) == 8, "topology must carry 8 gpus"
    xml_buses = sorted(int(b, 16) for b in re.findall(r'busid="0000:([0-9a-f]{2}):', text))
    assert xml_buses == expected_buses(2, 4), f"xml buses {xml_buses:#x} disagree"


def test_a_wider_shape_changes_the_answer(tmp_path):
    """If the generators were constant, this shape would produce the same counts."""
    make_header(tmp_path, nodes=3, per_node=2)
    out = tmp_path / "views"
    assert run("gen_views.py", tmp_path, out).returncode == 0
    names = sorted(p.name for p in (out / "devices").iterdir())
    assert len(names) == 6, f"3x2 must present 6 devices, got {len(names)}"
    buses = sorted(int(n[5:7], 16) for n in names)
    assert buses == expected_buses(3, 2)


def test_missing_spec_field_is_refused_not_defaulted(tmp_path):
    """D1: a spec field that cannot be read must fail, not fall back to 8."""
    h = tmp_path / "b300_spec.h"
    h.write_text('#define B300_NAME "NVIDIA B300"\n#define B300_NVDEV 8\n')  # no NODES
    cp = run("gen_views.py", tmp_path, tmp_path / "views")
    assert cp.returncode != 0, "a header without B300_NODES must be refused"
    assert "refusing to guess" in cp.stderr or "missing" in cp.stderr, cp.stderr
