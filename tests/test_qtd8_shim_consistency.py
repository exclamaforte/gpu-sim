"""gpu-sim-qtd8: the shim's published identity must resolve back to the same device.

MEASURED DEFECT THIS PINS (job 20261129t054516-83a75ad4): cuDeviceGetPCIBusId published
"0000:0b:00.0".."0000:12:00.0" and cuDeviceGetByPCIBusId -- unimplemented, so trampolined
to the real driver, which has never heard of those buses -- answered
CUDA_ERROR_INVALID_DEVICE for every one of them. A driver that contradicts its own
published identity is the class of defect the runtime reports as
cudaErrorSoftwareValidityNotEstablished, and the same run also measured
cuDeviceGetCount=8 against cudaGetDeviceCount=1 in one process.

The test is behavioural, not a grep of the source: it builds the shim, loads it, and asks
the shim itself.  It needs no GPU -- the enumeration and identity entry points are
answered from the generated spec, and cuInit is not called.
"""
import ctypes
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIM_BEAD = ROOT / "experiments" / "gpu-sim-7q3w.4"
BUILD = ROOT / ".lab" / "tmp" / "vdev-build"

CUDA_SUCCESS = 0
CUDA_ERROR_INVALID_DEVICE = 101
CU_DEVICE_ATTRIBUTE_PCI_BUS_ID = 33


def build_shim():
    sys.path.insert(0, str(SHIM_BEAD))
    from probe_vdev import build  # noqa: E402  (path set above)
    build()
    return BUILD / "libcuda.so.1"


def spec_values():
    """The numbers the shim must agree with, read from the generated header, not copied."""
    header = (BUILD / "b300_spec.h").read_text()
    vals = {}
    for line in header.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "#define":
            vals[parts[1]] = parts[2]
    return vals


class TestQtd8ShimConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib_path = build_shim()
        cls.spec = spec_values()
        cls.lib = ctypes.CDLL(str(cls.lib_path))
        cls.lib.cuDeviceGetPCIBusId.restype = ctypes.c_int
        cls.lib.cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cls.lib.cuDeviceGetByPCIBusId.restype = ctypes.c_int
        cls.lib.cuDeviceGetByPCIBusId.argtypes = [ctypes.POINTER(ctypes.c_int),
                                                  ctypes.c_char_p]
        cls.lib.cuDeviceGetCount.restype = ctypes.c_int
        cls.lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cls.n_dev = int(cls.spec["B300_NVDEV"])
        cls.node = int(os.environ.get("VDEV_NODE", "0") or 0)

    def published(self, dev):
        buf = ctypes.create_string_buffer(64)
        rc = self.lib.cuDeviceGetPCIBusId(buf, 64, dev)
        self.assertEqual(rc, CUDA_SUCCESS, f"cuDeviceGetPCIBusId({dev}) failed")
        return buf.value.decode()

    def resolve(self, busid):
        out = ctypes.c_int(-1)
        rc = self.lib.cuDeviceGetByPCIBusId(ctypes.byref(out), busid.encode())
        return rc, out.value

    def test_roundtrip_every_published_busid(self):
        n = ctypes.c_int(-1)
        self.assertEqual(self.lib.cuDeviceGetCount(ctypes.byref(n)), CUDA_SUCCESS)
        self.assertEqual(n.value, self.n_dev, "the driver's own count must be the spec's")
        for dev in range(self.n_dev):
            bus = self.published(dev)
            rc, back = self.resolve(bus)
            self.assertEqual(rc, CUDA_SUCCESS,
                             f"the shim published {bus} for device {dev} and then refused it "
                             f"(rc={rc}); that contradiction is the qtd8 defect")
            self.assertEqual(back, dev, f"{bus} resolved to device {back}, not {dev}")

    def test_roundtrip_short_spelling(self):
        """The real driver accepts "0b:00.0" as well as "0000:0b:00.0"; so must this."""
        for dev in (0, self.n_dev - 1):
            long_form = self.published(dev)
            domain, rest = long_form.split(":", 1)
            self.assertEqual(domain, "0000")
            short = rest  # "0000:0b:00.0" minus the domain is "0b:00.0"
            rc, back = self.resolve(short)
            self.assertEqual((rc, back), (CUDA_SUCCESS, dev),
                             f"short spelling {short} did not resolve to device {dev}")

    def test_reverse_lookup_is_reachable_through_cuGetProcAddress(self):
        """torch resolves the driver through cuGetProcAddress, not the dynamic linker.

        Without this registration the fix would be invisible to the exact consumer whose
        refusal started the bead.
        """
        fn = ctypes.c_void_p()
        status = ctypes.c_int(-1)
        self.lib.cuGetProcAddress_v2.restype = ctypes.c_int
        self.lib.cuGetProcAddress_v2.argtypes = [ctypes.c_char_p,
                                                 ctypes.POINTER(ctypes.c_void_p),
                                                 ctypes.c_int, ctypes.c_uint64,
                                                 ctypes.POINTER(ctypes.c_int)]
        rc = self.lib.cuGetProcAddress_v2(b"cuDeviceGetByPCIBusId", ctypes.byref(fn), 12000,
                                          0, ctypes.byref(status))
        self.assertEqual(rc, CUDA_SUCCESS, "cuGetProcAddress could not name the reverse lookup")
        self.assertIsNotNone(fn.value, "cuGetProcAddress returned a NULL function")

    def test_a_foreign_bus_is_not_answered_from_the_model(self):
        """A bus outside this node's modelled range must NOT be claimed by the model."""
        base = int(self.spec["B300_PCI_BUS_BASE"], 0)
        stride = int(self.spec["B300_PCI_BUS_NODE_STRIDE"], 0)
        foreign = base + stride * (self.node + 1)   # the NEXT node's first bus
        rc, dev = self.resolve(f"0000:{foreign:02x}:00.0")
        self.assertNotEqual(rc, CUDA_SUCCESS,
                            f"bus 0x{foreign:x} belongs to another node yet resolved to "
                            f"device {dev}")


if __name__ == "__main__":
    unittest.main()
