"""gpu-sim-vpyz: 7q3w.3's arm must report its OWN fd=-1 probe as PROBE ONLY, not as a driver verdict.

Measured defect (experiments/gpu-sim-7q3w.3/gpu_arm.sh): NCCL's net_ib capability
probe calls ibv_reg_dmabuf_mr with its own deliberately invalid fd (-1).  The old
assertion message called that "NOT EXERCISED: dmabuf registration needs a driver
that exports dma-buf; the capability probe returned fd<0 ... owner:
gpu-sim-7q3w.6" -- turning the arm's own invalid input into a claim about what
the driver can export, when the driver was never asked to export.

This test has two arms:
  1. the committed artifact text (gpu_arm.sh, regenerated output.log,
     metrics.json, job.json, provenance.md) has no such claim, and output.log's
     two PROBE ONLY lines per rank quote the call-time values the shim recorded
     (fd=-1, errno=EBADF(9), probe_calls=1, attempts=1, registrations=0);
  2. a freshly built shim really writes those fields: call ibv_reg_dmabuf_mr with
     fd=-1 and read the counters JSON it emits (the old schema keys stay).
"""
import errno
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "gpu-sim-7q3w.3"

# Phrases that inverted the arm's own invalid input into a driver-capability
# outcome.  Scanning the source AND the regenerated records catches a message
# edit and a stale transcript alike.
FORBIDDEN = (
    r"driver\s+cannot\s+export",
    r"driver\s+that\s+exports",
    r"needs\s+a\s+driver\s+that\s+exports",
    r"returned\s+fd\s*<\s*0",
    r"NOT[_ ]EXERCISED",
    r"owner:\s*gpu-sim-7q3w\.6",
)

ARTIFACT_TEXT_FILES = ("gpu_arm.sh", "output.log", "metrics.json", "job.json",
                       "provenance.md")

PROBE_C = r"""
#include <errno.h>
#include <stddef.h>
#include "infiniband/verbs.h"

int main(void) {
    errno = 0;
    struct ibv_mr *mr = ibv_reg_dmabuf_mr(NULL, 0, 0, 0, -1, 0);
    if (mr != NULL) return 10;
    return errno == EBADF ? 0 : 11;
}
"""


class TestProbeOnlyArtifact(unittest.TestCase):
    def test_artifact_reports_own_probe_and_quotes_call_time_values(self):
        for name in ARTIFACT_TEXT_FILES:
            text = (EXP / name).read_text()
            for pat in FORBIDDEN:
                hit = re.search(pat, text, re.I)
                self.assertIsNone(
                    hit,
                    "%s repeats the misleading 7q3w.3 claim %r: %r"
                    % (name, pat, hit.group(0) if hit else ""))

        arm = (EXP / "gpu_arm.sh").read_text()
        for needle in ("PROBE ONLY", "dmabuf_probe_calls", "dmabuf_last_fd",
                       "dmabuf_last_errno", "driver was not asked to export"):
            self.assertIn(needle, arm,
                          "gpu_arm.sh lost the PROBE ONLY message/recorded values: %r" % needle)

        log = (EXP / "output.log").read_text()
        measured = {}
        for rank in ("0", "1"):
            m = re.search(
                r"^ASSERT ok: rank%s: PROBE ONLY: NCCL's capability probe called "
                r"ibv_reg_dmabuf_mr with its own deliberately invalid fd \(-1\); "
                r"recorded at call time: fd=(-?\d+) errno=([A-Z]+)\((\d+)\) "
                r"probe_calls=(\d+) attempts=(\d+) registrations=(\d+) -- "
                r"the driver was not asked to export" % rank, log, re.M)
            self.assertIsNotNone(
                m, "output.log lacks the PROBE ONLY line with recorded values for rank%s" % rank)
            fd, errsym, errnum, probes, attempts, regs = m.groups()
            self.assertEqual(fd, "-1", "the probe input recorded by the shim must be -1")
            self.assertEqual(errsym, "EBADF")
            self.assertEqual(errnum, str(errno.EBADF))
            self.assertGreater(int(probes), 0)
            self.assertEqual(attempts, probes,
                             "a non-probe dmabuf call would make PROBE ONLY false")
            self.assertEqual(regs, "0")
            m2 = re.search(
                r"^ASSERT ok: rank%s: PROBE ONLY: recorded dmabuf_registrations=0; "
                r"fd=-1 errno=EBADF\(9\) probe_calls=(\d+) attempts=(\d+) registrations=0 "
                r"-- the probe registered nothing; this is not a driver export outcome$" % rank,
                log, re.M)
            self.assertIsNotNone(m2, "output.log lacks the second PROBE ONLY line for rank%s" % rank)
            self.assertEqual(m2.groups(), (probes, attempts))
            measured[rank] = (fd, errsym, errnum, probes, attempts, regs)
        self.assertEqual(measured["0"], measured["1"],
                         "the two ranks' recorded probe evidence must agree")

        metrics = json.loads((EXP / "metrics.json").read_text())
        c_dmabuf = metrics["result"]["c_dmabuf"]
        self.assertEqual(c_dmabuf["verdict"], "PROBE_ONLY")
        recorded = c_dmabuf["recorded"]
        self.assertEqual(recorded["dmabuf_last_fd"], -1)
        self.assertEqual(recorded["dmabuf_last_errno"], errno.EBADF)
        self.assertEqual(recorded["dmabuf_probe_calls"], int(measured["0"][3]))
        self.assertEqual(recorded["dmabuf_attempts"], int(measured["0"][4]))
        self.assertEqual(recorded["dmabuf_registrations"], 0)


class TestShimRecordsCallTimeEvidence(unittest.TestCase):
    def test_shim_counter_json_records_probe_fd_errno_and_registration(self):
        scratch = REPO / ".lab" / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="vpyz-shim-", dir=str(scratch)))
        self.addCleanup(shutil.rmtree, tmp, True)

        so = tmp / "libibverbs.so.1"
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O1", "-I" + str(EXP / "vendor"),
             "-Wl,--version-script=" + str(EXP / "ibverbs.map"),
             "-o", str(so), str(EXP / "ibverbs_shim.c"), "-ldl", "-lpthread"],
            check=True, capture_output=True, text=True)
        (tmp / "libibverbs.so").symlink_to("libibverbs.so.1")

        probe_c = tmp / "probe.c"
        probe_c.write_text(PROBE_C)
        probe = tmp / "probe"
        subprocess.run(
            ["gcc", "-O1", "-I" + str(EXP / "vendor"), "-o", str(probe), str(probe_c),
             "-L" + str(tmp), "-libverbs", "-Wl,-rpath," + str(tmp)],
            check=True, capture_output=True, text=True)

        counters = tmp / "counters.json"
        env = dict(os.environ, FAKEIB_COUNTERS_FILE=str(counters), FAKEIB_RANK="0",
                   LD_LIBRARY_PATH=str(tmp))
        out = subprocess.run([str(probe)], env=env, capture_output=True, text=True,
                             timeout=60)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertTrue(counters.is_file(), "the shim did not dump its counters JSON")
        rows = [json.loads(line) for line in counters.read_text().splitlines() if line.strip()]
        self.assertEqual(len(rows), 1)
        d = rows[0]
        # Backward-compatible schema: the old keys stayed where consumers read them.
        for key in ("rank", "dmabuf_registrations", "dmabuf_attempts", "reg_mr_calls",
                    "post_send_calls", "bytes_written"):
            self.assertIn(key, d)
        self.assertEqual(d["dmabuf_attempts"], 1)
        self.assertEqual(d["dmabuf_probe_calls"], 1)
        self.assertEqual(d["dmabuf_last_fd"], -1)
        self.assertEqual(d["dmabuf_last_errno"], errno.EBADF)
        self.assertEqual(d["dmabuf_registrations"], 0)


class TestCanonicalTranscript(unittest.TestCase):
    def test_rank_blocks_canonical_and_lossless(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "vpyz_capture_output", EXP / "capture_output.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def transcript(variant):
            if variant == 0:
                b0 = [
                    "nccl-rank0:111:222 [0] NCCL INFO [Proxy Service] Device 0 CPU core 3",
                    "nccl-rank0:111:222 [0] NCCL INFO proxy listening socket at 10.0.0.1<1234>",
                    "nccl-rank0:111:111 [0] NCCL INFO Init timings - ncclCommInitRank: rank 0 total 0.5",
                    "nccl-rank0:111:111 [0] NCCL INFO Bootstrap timings total 0.25 (create 0.1)",
                    "nccl-rank0:111:111 [0] NCCL INFO Bootstrap: Using eth0:10.0.0.1<0>",
                    "nccl-rank0:111:111 [0] NCCL INFO NET/IB : Using [0]mlx5_0:1/IB [RO]; OOB eth0:10.0.0.1<0>",
                    "nccl-rank0:111:111 [0] NCCL INFO ncclTopoGetCpuAffinity: Affinity for GPU 0 is empty, ignoring. (GPU affinity =  ; CPU affinity = 0-7).",
                    "nccl-rank0:111:111 [0] NCCL INFO comm 0xdeadbeef rank 0 nRanks 2",
                    "ARM FAIL <repo>/experiments/x.c:1: boom",
                    "ARM FAILED: 2 failure(s)",
                    "FAKEIB[0] pump rings=2",
                ]
                b1 = [
                    "nccl-rank1:333:444 [0] NCCL INFO [Proxy Service] Device 0 CPU core 3",
                    "nccl-rank1:333:445 [0] NCCL INFO [Proxy Service UDS] Device 0 CPU core 7",
                    "nccl-rank1:333:444 [0] NCCL INFO proxy listening socket at 10.0.0.1<5678>",
                    "nccl-rank1:333:446 [0] NCCL INFO [Proxy Progress] Device 0 CPU core 9",
                    "nccl-rank1:333:333 [0] NCCL INFO RAS client listening socket at ::1<28028>",
                    "ARM ok allreduce n=1048576 value=-1.0",
                    "FAKEIB[1] pump rings=2",
                ]
            else:
                b0 = [
                    "nccl-rank0:999:999 [0] NCCL INFO Init timings - ncclCommInitRank: rank 0 total 0.9",
                    "nccl-rank0:999:999 [0] NCCL INFO Bootstrap timings total 0.99 (create 0.9)",
                    "nccl-rank0:999:888 [0] NCCL INFO [Proxy Service] Device 0 CPU core 99",
                    "nccl-rank0:999:999 [0] NCCL INFO Bootstrap: Using eth9:10.0.0.9<0>",
                    "nccl-rank0:999:999 [0] NCCL INFO NET/IB : Using [0]mlx5_0:1/IB [RO]; OOB eth9:10.0.0.9<0>",
                    "nccl-rank0:999:999 [0] NCCL INFO ncclTopoGetCpuAffinity: Affinity for GPU 0 is empty, ignoring. (GPU affinity =  ; CPU affinity = 0-63).",
                    "nccl-rank0:999:999 [0] NCCL INFO comm 0xfeedface rank 0 nRanks 2",
                    "ARM FAIL <repo>/experiments/x.c:1: boom",
                    "nccl-rank0:999:888 [0] NCCL INFO proxy listening socket at 10.0.0.9<9999>",
                    "ARM FAILED: 2 failure(s)",
                    "FAKEIB[0] pump rings=2",
                ]
                b1 = [
                    "nccl-rank1:888:777 [0] NCCL INFO [Proxy Service] Device 0 CPU core 6",
                    "nccl-rank1:888:778 [0] NCCL INFO [Proxy Service UDS] Device 0 CPU core 8",
                    "nccl-rank1:888:888 [0] NCCL INFO RAS client listening socket at ::1<11111>",
                    "nccl-rank1:888:779 [0] NCCL INFO [Proxy Progress] Device 0 CPU core 5",
                    "FAKEIB[1] pump rings=2",
                    "nccl-rank1:888:777 [0] NCCL INFO proxy listening socket at 10.0.0.1<5678>",
                    "ARM ok allreduce n=1048576 value=-1.0",
                ]
            lines = (["# header", "--- --- rank0 (full diagnostic log) ---"] + b0 +
                     ["--- --- rank1 (full diagnostic log) ---"] + b1 +
                     ["ASSERT FAIL: rank0 all-reduce numerics (bad=0)",
                      "GPU_ARM_RC=1"])
            return "\n".join(lines) + "\n"

        got0 = mod.normalize(mod.canonicalize_rank_blocks(transcript(0)))
        got1 = mod.normalize(mod.canonicalize_rank_blocks(transcript(1)))
        self.assertEqual(got0, got1,
                         "identical rank logs with different interleaving/volatile tokens "
                         "must canonicalize to the same transcript bytes")
        self.assertTrue(got0.endswith(
            "ASSERT FAIL: rank0 all-reduce numerics (bad=0)\nGPU_ARM_RC=1\n"))
        raw = [mod.normalize(line) for line in transcript(0).splitlines()]
        self.assertEqual(sorted(raw), sorted(got0.splitlines()),
                         "canonicalization must keep every line (no hide/invent)")
        for needle in ("<netdev>", "<cpus>", "<timings>", "<socket>", "<hex>"):
            self.assertIn(needle, got0)

if __name__ == "__main__":
    unittest.main()
