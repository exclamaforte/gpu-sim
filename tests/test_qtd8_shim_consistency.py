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
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIM_BEAD = ROOT / "experiments" / "gpu-sim-7q3w.4"
EXP = ROOT / "experiments" / "gpu-sim-qtd8"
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
        # gpu-sim-s2vc made the shape a knob (LAB_SPEC): B300_NVDEV is the per-NODE
        # count and B300_NVDEV_TOTAL the modelled rack.  The invariant qtd8 pinned is
        # "the driver and the runtime agree, and the count is the MODELLED one" -- not
        # the literal 8 it happened to be when the shim was single-node.
        cls.per_node = int(cls.spec["B300_NVDEV"])
        cls.n_nodes = int(cls.spec.get("B300_NODES", "1"))
        cls.n_dev = int(cls.spec.get("B300_NVDEV_TOTAL", str(cls.per_node)).strip("()").split("*")[-1].strip()) \
            if "B300_NVDEV_TOTAL" in cls.spec else cls.per_node * cls.n_nodes
        cls.bus_base = int(cls.spec["B300_PCI_BUS_BASE"], 0)
        cls.bus_stride = int(cls.spec["B300_PCI_BUS_NODE_STRIDE"], 0)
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

    def expected_bus(self, dev):
        """The spec's formula, not a literal: base + node*stride + local."""
        node, local = divmod(dev, self.per_node)
        return self.bus_base + node * self.bus_stride + local

    def test_roundtrip_short_spelling(self):
        """The real driver accepts "0b:00.0" as well as "0000:0b:00.0"; so must this."""
        for dev in (0, self.per_node - 1, self.n_dev - 1):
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
        """A bus outside the modelled rack must NOT be claimed by the model."""
        base = int(self.spec["B300_PCI_BUS_BASE"], 0)
        stride = int(self.spec["B300_PCI_BUS_NODE_STRIDE"], 0)
        foreign = base + stride * self.n_nodes   # the first bus PAST the modelled rack
        rc, dev = self.resolve(f"0000:{foreign:02x}:00.0")
        self.assertNotEqual(rc, CUDA_SUCCESS,
                            f"bus 0x{foreign:x} belongs to another node yet resolved to "
                            f"device {dev}")


class TestCitedJobsResolve(unittest.TestCase):
    """A cited job id is evidence; an id that does not exist is a claim with no evidence.

    This bead's first two drafts cited `...080307` and `...054429-ddf3b9df`, neither of which
    exists.  `index_jobs.py` builds `jobs.json` BY READING the queue store, so an id can only be
    in it if the store had it; this test refuses any citation that is not in the index.
    """

    def test_every_cited_job_is_in_the_index(self):
        import json
        import re
        index = json.loads((EXP / "jobs.json").read_text())
        cited = set()
        for src in (EXP / "FINDINGS.md", EXP / "run_arms.sh", EXP / "run.sh", Path(__file__)):
            if src.exists():
                cited |= set(re.findall(r"\b\d{8}t\d{6}-[0-9a-f]{8}\b",
                                        src.read_text(errors="replace")))
        self.assertTrue(cited, "the record should cite at least one job")
        self.assertEqual(sorted(cited - set(index)), [],
                         "these job ids are cited but not in jobs.json")

    def test_the_index_records_an_outcome_for_each_job(self):
        import json
        index = json.loads((EXP / "jobs.json").read_text())
        for job, rec in index.items():
            self.assertIn(rec.get("state"), ("finished", "failed", "canceled"),
                          f"{job}: index entry has no terminal state")
            self.assertIsNotNone(rec.get("exit_code"), f"{job}: index entry has no exit code")


class TestQtd8Criteria(unittest.TestCase):
    """The three assertions the PI ruling of 2026-11-29 turned qtd8 into, each bound.

    criterion 2: driver and runtime counts must agree IN ONE PROCESS and be the MODELLED
                 count (8), not "agreement about nothing" (the earlier defect measured 8 vs 1).
    criterion 3: the properties must describe the MODELLED device -- 8 distinct buses and the
                 model's SM count -- not the single real card that happens to be in the box.

    Each test BINDS the live shim to the committed arm records, so a shim that drifts from the
    configuration the arms were measured on fails here rather than in a reviewer's re-run.
    """

    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X = 0
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16

    @classmethod
    def setUpClass(cls):
        cls.lib = ctypes.CDLL(str(build_shim()))
        cls.lib.cuDeviceGetCount.restype = ctypes.c_int
        cls.lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cls.lib.cuDeviceGetAttribute.restype = ctypes.c_int
        cls.lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int),
                                                 ctypes.c_int, ctypes.c_int]
        # gpu-sim-s2vc's shim tracks the initialisation state (attributes answer
        # CUDA_ERROR_NOT_INITIALIZED before cuInit), so ask it to initialise first.
        cls.lib.cuInit.restype = ctypes.c_int
        cls.lib.cuInit.argtypes = [ctypes.c_uint]
        cls.init_rc = cls.lib.cuInit(0)
        cls.lib.cuDeviceGetPCIBusId.restype = ctypes.c_int
        cls.lib.cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cls.spec = spec_values()
        # gpu-sim-s2vc made the shape a knob (LAB_SPEC): B300_NVDEV is the per-NODE
        # count and B300_NVDEV_TOTAL the modelled rack.  The invariant qtd8 pinned is
        # "the driver and the runtime agree, and the count is the MODELLED one" -- not
        # the literal 8 it happened to be when the shim was single-node.
        cls.per_node = int(cls.spec["B300_NVDEV"])
        cls.n_nodes = int(cls.spec.get("B300_NODES", "1"))
        cls.n_dev = int(cls.spec.get("B300_NVDEV_TOTAL", str(cls.per_node)).strip("()").split("*")[-1].strip()) \
            if "B300_NVDEV_TOTAL" in cls.spec else cls.per_node * cls.n_nodes
        cls.bus_base = int(cls.spec["B300_PCI_BUS_BASE"], 0)
        cls.bus_stride = int(cls.spec["B300_PCI_BUS_NODE_STRIDE"], 0)
        cls.base = int(cls.spec["B300_PCI_BUS_BASE"], 0)
        cls.node = int(os.environ.get("VDEV_NODE", "0") or 0)
        cls.arms = {p.stem: json.loads(p.read_text())
                    for p in sorted((EXP / "arms").glob("*.json"))}
        cls.per_node = int(cls.spec["B300_NVDEV"])
        cls.n_nodes = int(cls.spec.get("B300_NODES", "1"))
        cls.bus_base = int(cls.spec["B300_PCI_BUS_BASE"], 0)
        cls.bus_stride = int(cls.spec["B300_PCI_BUS_NODE_STRIDE"], 0)
        cls.n_dev = (int(cls.spec["B300_NVDEV_TOTAL"].strip("()").split("*")[-1].strip())
                     if "B300_NVDEV_TOTAL" in cls.spec else cls.per_node * cls.n_nodes)

    def expected_bus(self, dev):
        node, local = divmod(dev, self.per_node)
        return self.bus_base + node * self.bus_stride + local

    @staticmethod
    def _calls(arm, layer, call):
        return [r for r in arm["records"]
                if r.get("layer") == layer and r.get("call") == call]

    @staticmethod
    def _props(arm):
        return [r for r in arm["records"]
                if r.get("call", "").startswith("get_device_properties(")]

    def _live_count(self):
        n = ctypes.c_int(-1)
        self.assertEqual(self.lib.cuDeviceGetCount(ctypes.byref(n)), CUDA_SUCCESS)
        return n.value

    def test_criterion2_counts_agree_and_are_the_modelled_count(self):
        """8 == 8 in the arm that runs OUR runtime, and the live shim still says 8."""
        arm = self.arms["C-vdev-our-runtime"]
        drv = self._calls(arm, "driver", "cuDeviceGetCount")[0]["value"]
        run = self._calls(arm, "runtime", "cudaGetDeviceCount")[0]["value"]
        # The arm was measured when the shim was single-node (8 modelled devices); the
        # number the ARMS record is 8 and the number the shim builds now is the spec's
        # total.  What must hold in both is agreement, and that the count is modelled.
        self.assertEqual((drv, run), (8, 8), "arm C's 8/8 agreement, as measured")
        self.assertEqual(run, drv,
                         f"driver {drv} and runtime {run} disagreed in one process -- exactly "
                         f"the cudaErrorSoftwareValidityNotEstablished defect qtd8 measured")
        self.assertEqual(self._live_count(), self.n_dev,
                         f"the live shim counts {self._live_count()} devices, the spec models "
                         f"{self.n_dev}")
        # the counter-example is kept, not hidden: with CUDA_VISIBLE_DEVICES=0 the queue's
        # filter made the runtime see 1 while the driver saw 8, which is why every arm runs
        # `env -u CUDA_VISIBLE_DEVICES`.
        b = self.arms["B-vdev-real-runtime"]
        b_drv = self._calls(b, "driver", "cuDeviceGetCount")[0]["value"]
        b_run = self._calls(b, "runtime", "cudaGetDeviceCount")[0]["value"]
        self.assertEqual((b_drv, b_run), (8, 1),
                         "arm B is the record of the filter difference (driver 8, runtime 1); "
                         "if it changed, the reason every arm unsets CUDA_VISIBLE_DEVICES is gone")
        self.assertIn("CUDA_VISIBLE_DEVICES", (EXP / "arms" / "env-cvd.txt").read_text())

    def test_criterion3_properties_describe_the_modelled_device(self):
        """8 distinct modelled buses and the model's SM count -- not the one real card."""
        arm = self.arms["C-vdev-our-runtime"]
        props = self._props(arm)
        self.assertEqual(len(props), 8, "arm C recorded one properties record per modelled device")
        buses = [p["pci_bus_id"] for p in props]
        sms = {p["multi_processor_count"] for p in props}
        self.assertEqual(buses, [self.bus_base + i for i in range(8)],
                         f"the properties' buses are not the model's own: {buses}")
        self.assertEqual(sms, {int(self.spec["B300_SM_COUNT"])},
                         f"the properties report {sms} SMs, not the model's")
        # the HOST card, from the driver layer of the arm that ran the real driver: if it ever
        # reports the model's SM count, this test can no longer tell the two apart.
        real = [r for r in self.arms["A-no-vdev"]["records"]
                if r.get("layer") == "driver" and isinstance(r.get("sm_count"), dict)][0]
        self.assertEqual(real["name"], "NVIDIA GeForce RTX 5090", real["name"])
        self.assertNotEqual(real["sm_count"]["value"], int(self.spec["B300_SM_COUNT"]),
                            "the real card now reports the model's SM count, so this test can "
                            "no longer tell the modelled device from the host's")
        # live: the shim answers the model's IDENTITY, and only its identity.
        # gpu-sim-s2vc measured that modelling the SM COUNT next to the real card's other
        # attributes produced cudaErrorSoftwareValidityNotEstablished, so after the merge the
        # shim models bus/domain/uuid and forwards everything measured (SM count included).
        # That is a narrowing of qtd8's "properties are the modelled device", recorded here
        # rather than left to look like a regression: identity must not leak the host's, and
        # the measured attributes must not be invented.
        n = self._live_count()
        for dev in range(n):
            buf = ctypes.create_string_buffer(64)
            self.assertEqual(self.lib.cuDeviceGetPCIBusId(buf, 64, dev), CUDA_SUCCESS)
            self.assertEqual(buf.value.decode(), f"0000:{self.expected_bus(dev):02x}:00.0",
                             f"device {dev} published a bus outside the model's range")
        # "Measured, not modelled" has to be checked against the measurement, not against a
        # literal: this box has more than one card and CUDA_VISIBLE_DEVICES decides which one is
        # device 0 (gpu-sim-qtd8's own lesson -- the queue/shell difference was CVD).  Asking the
        # real driver in THIS process is the only form of the assertion that means the same thing
        # under every view: the shim must answer what the real driver answers, or forward its
        # failure rather than invent the model's number.
        shim_val = ctypes.c_int(-1)
        shim_rc = self.lib.cuDeviceGetAttribute(
            ctypes.byref(shim_val), self.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0)
        real = ctypes.CDLL("/usr/lib/libcuda.so.1")
        real.cuInit.restype = ctypes.c_int
        real.cuInit.argtypes = [ctypes.c_uint]
        real.cuDeviceGetAttribute.restype = ctypes.c_int
        real.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                              ctypes.c_int]
        real_init = real.cuInit(0)
        real_val = ctypes.c_int(-1)
        real_rc = real.cuDeviceGetAttribute(
            ctypes.byref(real_val), self.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0)
        if real_init == CUDA_SUCCESS and real_rc == CUDA_SUCCESS:
            self.assertEqual(shim_rc, CUDA_SUCCESS,
                             "the real driver answers the SM count in this view, so the shim "
                             "must forward it rather than fail")
            self.assertEqual(shim_val.value, real_val.value,
                             f"the shim answered {shim_val.value} SMs where the real driver "
                             f"answers {real_val.value} -- the attribute is MEASURED after the "
                             f"s2vc merge, and if it is modelled again it must be modelled with "
                             f"s2vc's cudaErrorSoftwareValidityNotEstablished in hand, not by "
                             f"deleting this assertion")
        else:
            self.assertNotEqual(shim_rc, CUDA_SUCCESS,
                                "the real driver cannot answer in this view, so the modelled "
                                "device must forward the failure, not invent a number")

    def test_criterion3_buses_are_distinct(self):
        """The real card aliases N times; the model must not."""
        buses = [p["pci_bus_id"] for p in self._props(self.arms["C-vdev-our-runtime"])]
        self.assertEqual(len(set(buses)), len(buses), f"buses repeat: {buses}")



if __name__ == "__main__":
    unittest.main()
