"""gpu-sim-7q3w.6: the dma-buf contract is REAL in the model, not asserted away.

The bead exists because the model answered a dmabuf export with a lie: fakecuda's
`cuMemGetHandleForAddressRange` returned CUDA_SUCCESS and wrote nothing into the
caller's handle, so a caller read an uninitialised int as an fd. The arm around it
compensated by asserting the registration counter stays 0 ("not reachable on this
box"), which is honest but means the path was never exercised at all.

This test pins the layer we own with four properties, each of which the old code
fails in a different way:

  1. an export of device memory hands back a REAL fd, and an export of memory
     that is not device memory FAILS (the old stub succeeded in both cases);
  2. NCCL's capability probe (fd < 0) counts as an ATTEMPT only -- it never moves
     the registration counter;
  3. a first registration with offset=0 (what NCCL passes) succeeds: the shim
     resolves the real file offset itself, maps the arena and proves the mapping
     ALIASES the iova before counting, so a write through the device pointer is
     visible through the MR and vice versa -- a TRANSFER THROUGH THE MR IS
     BYTE-IDENTICAL;
  4. an fd that names other memory is REFUSED and does not move the counter.

(3)/(4) are the parts that make the counter mean something: a registration that
cannot read the iova bytes must not be counted as one.
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "gpu-sim-7q3w.3"
NEW = REPO / "experiments" / "gpu-sim-7q3w.6"
CUDA_INC = Path("/home/gabe/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include")

FAKE_DRIVER_SRCS = [
    "src/fakecuda.c", "src/fakegpu_config.c", "src/fakegpu_random.c",
    "src/fakegpu_pool.c", "src/fakegpu_latency.c", "src/fakegpu_topology.c",
]


def _have(tool):
    return shutil.which(tool) is not None


@unittest.skipUnless(_have("gcc") and CUDA_INC.is_dir(), "needs gcc and the CUDA sysroot")
class DmabufContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(dir=str(REPO / ".lab" / "tmp")))
        cls.driver = cls.tmp / "libfakecuda.so"
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O1", "-I", str(REPO / "include"),
             "-I", str(REPO / "shim"), "-I", str(CUDA_INC),
             "-o", str(cls.driver)] + [str(REPO / s) for s in FAKE_DRIVER_SRCS]
            + ["-ldl", "-lpthread", "-lm"],
            check=True, capture_output=True, text=True)
        cls.verbs = cls.tmp / "libibverbs.so.1"
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O1", "-I", str(EXP / "vendor"),
             "-Wl,--version-script=" + str(EXP / "ibverbs.map"),
             "-o", str(cls.verbs), str(EXP / "ibverbs_shim.c"), "-ldl", "-lpthread"],
            check=True, capture_output=True, text=True)
        cls.binary = cls.tmp / "dmabuf_contract"
        subprocess.run(
            ["gcc", "-O1", "-I", str(EXP / "vendor"), "-o", str(cls.binary),
             str(NEW / "dmabuf_contract.c"), "-ldl"],
            check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_contract(self):
        out = subprocess.run([str(self.binary), str(self.driver), str(self.verbs)],
                             capture_output=True, text=True, timeout=120)
        body = out.stdout + out.stderr
        self.assertIn("RESULT: PASS", body, body)
        self.assertEqual(out.returncode, 0, body)
        # every named property is asserted by the binary itself; this keeps the
        # failure readable when one of them regresses.
        for line in ("export writes a real fd",
                     "export refuses non-device memory",
                     "fd<0 probe: counted as attempt, not registration",
                     "exported fd registers (counter moves once)",
                     "write through device pointer is visible through the MR",
                     "write through the MR is visible through device pointer",
                     "transfer through the MR is byte-identical",
                     "an fd for other memory refuses, no registration counted"):
            self.assertIn("ASSERT ok: " + line, body, body)


if __name__ == "__main__":
    unittest.main()
