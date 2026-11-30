"""gpu-sim-s2vc: a rank's device identity is its OWN NODE's, on every surface.

The defect this binds was measured in a real 8-rank run and reported as blocker 3:
`child-1.log` carried `VDEV_PROPS dev=0 pciBusID=11` (node 0's bus, from the flat
`B300_PCI_BUS_BASE + device` formula in cudart.c) beside
`VDEV_NVML_PCIINFO idx=0 -> 00000000:2B:00.0` (its own node 1 bus).  The runtime
surface then disagreed with ITSELF -- cudaDeviceGetPCIBusId was view-aware while
cudaGetDeviceProperties/cudaDeviceGetAttribute were not -- so a rank could not say
which node its device lived on, and the model's whole cross-node claim rests on
that.

A pytest cannot start a rank process (it needs the namespace and the GPU), but the
FORMULAS are the thing that was wrong, and they live in vdev.c where they can be
called.  So this compiles `shim/vdev.c` with a synthetic 2x4 spec -- one process
per node, exactly the rank view the model presents -- and asks each surface in
turn, with a stub "real" driver whose answers are SENTINELS: any value the shim
forwards instead of computing shows up as the sentinel in the assertion message.

Per node it pins:
  * cuDeviceGetAttribute(PCI_BUS_ID)  == base + node*stride + local  (not 999)
  * cuDeviceGetPCIBusId(dev)          == "0000:<that bus>:00.0"
  * cuDeviceGetUuid(node 1)           != cuDeviceGetUuid(node 0), and != the raw
                                        driver UUID (distinctness is what the model
                                        needs; validity is the driver's)
  * cuDeviceGetByPCIBusId(other node)  == CUDA_ERROR_INVALID_VALUE -- a rank view
                                        cannot address the other node's devices
"""
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SHIM = REPO / "experiments" / "gpu-sim-7q3w.4" / "shim"
VDEV_C = SHIM / "vdev.c"
CUDA_INC = Path.home() / ".local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include"

CUDA_SUCCESS = 0
CUDA_ERROR_INVALID_VALUE = 1
# cuda.h: CU_DEVICE_ATTRIBUTE_PCI_BUS_ID
ATTR_PCI_BUS_ID = 33

NODES, PER_NODE = 2, 4
BASE, STRIDE = 11, 32          # hex 0x0b / 0x20, the b300_2x4 numbers
FORWARDED_ANSWER = 999         # the stub's answer: must never surface as a bus
STUB_UUID = bytes([0xA0 + i for i in range(16)])

HEADER = f"""/* synthetic, tests only */
#ifndef B300_SPEC_H
#define B300_SPEC_H
#define B300_NAME "NVIDIA B300"
#define B300_NVDEV {PER_NODE}
#define B300_NODES {NODES}
#define B300_NVDEV_TOTAL ({NODES} * {PER_NODE})
#define VDEV_NODE_OF(i)  ((unsigned)(i) / (B300_NVDEV))
#define VDEV_LOCAL_OF(i) ((unsigned)(i) % (B300_NVDEV))
#define B300_TOTAL_MEM_BYTES (288ULL << 30)
#define B300_PCI_BUS_BASE {BASE}
#define B300_PCI_BUS_NODE_STRIDE {STRIDE}
#endif
"""

STUB = r"""
#include <string.h>

/* Every answer the shim should NOT forward carries the sentinel 999; the UUID is
 * a fixed, valid-shaped value it may forward for bytes then bends per device. */
static unsigned char uuid_bytes[16] = {0xA0,0xA1,0xA2,0xA3,0xA4,0xA5,0xA6,0xA7,
                                      0xA8,0xA9,0xAA,0xAB,0xAC,0xAD,0xAE,0xAF};

int cuInit(unsigned flags) { (void)flags; return 100; }  /* CUDA_ERROR_NO_DEVICE */

int cuDeviceGetAttribute(int *value, int attr, int dev) {
    (void)attr; (void)dev;
    if (value) *value = 999;
    return 0;
}

int cuDeviceGetUuid(void *uuid, int dev) {
    (void)dev;
    if (!uuid) return 1;
    memcpy(uuid, uuid_bytes, sizeof uuid_bytes);
    return 0;
}
"""


def _build(tmp_path):
    if not VDEV_C.exists():
        pytest.fail(f"shim source missing: {VDEV_C}")
    if not (CUDA_INC / "cuda.h").exists():
        pytest.skip(f"CUDA headers not present at {CUDA_INC}; cannot compile the shim")
    if shutil.which("gcc") is None:
        pytest.skip("gcc not on PATH")
    (tmp_path / "b300_spec.h").write_text(HEADER)
    (tmp_path / "stub_driver.c").write_text(STUB)
    stub = tmp_path / "libcuda-stub.so"
    cp = subprocess.run(["gcc", "-shared", "-fPIC", "-O1", "-o", str(stub),
                         str(tmp_path / "stub_driver.c")], capture_output=True, text=True)
    assert cp.returncode == 0, f"stub build failed: {cp.stderr}"
    so = tmp_path / "libcuda-vdev-node.so"
    cp = subprocess.run(["gcc", "-shared", "-fPIC", "-O1", f"-I{CUDA_INC}",
                         f"-I{tmp_path}", "-o", str(so), str(VDEV_C), "-ldl"],
                        capture_output=True, text=True)
    assert cp.returncode == 0, f"vdev.c build failed: {cp.stderr}"
    return so, stub


def _load(so, stub):
    os.environ["VDEV_REAL_CUDA"] = str(stub)
    lib = ctypes.CDLL(str(so))
    lib.cuDeviceGetAttribute.restype = ctypes.c_int
    lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                         ctypes.c_int]
    lib.cuDeviceGetPCIBusId.restype = ctypes.c_int
    lib.cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.cuDeviceGetUuid.restype = ctypes.c_int
    lib.cuDeviceGetUuid.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.cuDeviceGetByPCIBusId.restype = ctypes.c_int
    lib.cuDeviceGetByPCIBusId.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_char_p]
    lib.cuDeviceGetCount.restype = ctypes.c_int
    lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    return lib


def _view(node):
    """Become the rank view of one node: one process, that node's devices."""
    os.environ["VDEV_VIEW_NODE"] = str(node)


def _expected_bus(node, local):
    return BASE + node * STRIDE + local


def _bus_attr(lib, dev):
    v = ctypes.c_int(-1)
    rc = lib.cuDeviceGetAttribute(ctypes.byref(v), ATTR_PCI_BUS_ID, dev)
    return rc, v.value


def _busid_string(lib, dev):
    buf = ctypes.create_string_buffer(64)
    rc = lib.cuDeviceGetPCIBusId(buf, 64, dev)
    return rc, buf.value.decode()


def test_each_node_presents_its_own_buses_on_both_surfaces(tmp_path):
    """Attribute and bus-id string must agree, per device, AND with the spec.

    The sentinel assert is the guard against a shim that "works" by forwarding the
    real card: 999 is what the stub driver answers, so a forwarded value cannot
    masquerade as a modelled one.
    """
    so, stub = _build(tmp_path)
    lib = _load(so, stub)
    for node in range(NODES):
        _view(node)
        n = ctypes.c_int(-1)
        assert lib.cuDeviceGetCount(ctypes.byref(n)) == CUDA_SUCCESS
        assert n.value == PER_NODE, f"a rank view must present one node: {n.value}"
        for local in range(PER_NODE):
            want = _expected_bus(node, local)
            rc, attr = _bus_attr(lib, local)
            assert rc == CUDA_SUCCESS, f"node {node} dev {local}: attr rc {rc}"
            assert attr != FORWARDED_ANSWER, (
                f"node {node} dev {local}: PCI_BUS_ID was FORWARDED to the driver "
                f"(sentinel {FORWARDED_ANSWER}); the model must answer it")
            assert attr == want, f"node {node} dev {local}: attr bus {attr:#04x} != {want:#04x}"
            rc, s = _busid_string(lib, local)
            assert rc == CUDA_SUCCESS, f"node {node} dev {local}: busid rc {rc}"
            assert s == f"0000:{want:02x}:00.0", (
                f"node {node} dev {local}: bus-id string {s!r} disagrees with the "
                f"attribute {attr:#04x} -- the two surfaces must not disagree")


def test_a_rank_view_cannot_address_the_other_nodes_devices(tmp_path):
    """The reverse lookup is scoped by the view, like the enumeration it mirrors.

    Blocker 3's measured shape was a rank answering ANOTHER node's bus.  With the
    view fixed, node 1's own bus must resolve and node 0's must not exist.
    """
    so, stub = _build(tmp_path)
    lib = _load(so, stub)
    _view(1)
    for local in range(PER_NODE):
        dev = ctypes.c_int(-1)
        rc = lib.cuDeviceGetByPCIBusId(ctypes.byref(dev), f"0000:{_expected_bus(1, local):02x}:00.0".encode())
        assert rc == CUDA_SUCCESS, f"own bus {_expected_bus(1, local):#04x} must resolve"
        assert dev.value == local
    dev = ctypes.c_int(-1)
    rc = lib.cuDeviceGetByPCIBusId(ctypes.byref(dev), f"0000:{_expected_bus(0, 0):02x}:00.0".encode())
    assert rc == CUDA_ERROR_INVALID_VALUE, (
        f"node 1's view resolved node 0's bus {_expected_bus(0, 0):#04x} to device "
        f"{dev.value}: a rank can then address another node's device")


def test_uuid_is_distinct_per_node_and_not_the_drivers(tmp_path):
    """Distinctness is the model's requirement; validity is the driver's.

    The shim bends two UUID bytes by the GLOBAL device index, so node 1's dev 0
    must differ from node 0's dev 0 (a rank must not present another node's UUID),
    and node 1's must differ from the driver's raw value (else the two nodes would
    look identical down to the UUID).
    """
    so, stub = _build(tmp_path)
    lib = _load(so, stub)
    uuids = {}
    for node in range(NODES):
        _view(node)
        buf = ctypes.create_string_buffer(16)
        assert lib.cuDeviceGetUuid(buf, 0) == CUDA_SUCCESS
        uuids[node] = buf.raw
    assert uuids[0] != uuids[1], "node 0 and node 1 present the same UUID"
    assert uuids[0] == STUB_UUID, "node 0 (global 0) must leave the driver's UUID alone"
    assert uuids[1] != STUB_UUID, "node 1's UUID is the driver's raw value"
