"""gpu-sim-hqxw: the plugin must give the fabric the link table its topology describes.

MEASURED DEFECT THIS PINS: with GPUSIM_TOPOLOGY set, every per-link transfer in the net plugin
returned "plugin: transfer failed: EINVAL" -- at 1 MiB, 2 MiB, 4 MiB and 8 MiB alike, exit 124 on
both ranks, no isend in the trace.  The fabric was correct: fg_fab_transfer_ex() rejects any
link_id >= hdr->n_links with EINVAL.  The plugin never called fg_fab_links_init(), so n_links was
0 while the resolver kept returning link_id 0.  The 4 MiB symptom was read as a 1 MiB payload cap
(the plugin's CAP is exactly FG_FAB_MAX_PAYLOAD, so "4 MiB failed, 2 MiB worked" looked like a
cap) -- and 2 MiB only "worked" in runs that had no topology at all.

The tests are behavioural: the first documents the fabric's contract, the second drives a real
2-rank collective through the plugin with a topology and fails unless the link table is
initialised.  CPU only: the fabric and the plugin are simulated, no CUDA context is created.
"""
import ctypes
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M3D8 = ROOT / "experiments" / "gpu-sim-m3d.8"
PLUGIN_SRC = M3D8 / "src" / "ncclnetsim_fabric.c"
PKG = ROOT / "experiments" / "gpu-sim-hqxw"
# gpu-sim-s11n: how long a 2-rank submission may wait for the queue before the test
# reports a QUEUE fact by name instead of dying on an anonymous timeout. Measured
# queue holds tonight: 1101-3014 s for this row, 169 s on an idle queue.
QUEUE_WAIT_BOUND_S = 1800
# gpu-sim-s11n (c): a submission that this test gives up on must not be left queued
# against a cwd its walk is about to remove. Cancel, then prove the record terminal.
CANCEL_GRACE_S = 60
SCRATCH = ROOT / ".lab" / "tmp" / "hqxw"
# job_lifecycle is the ONE owner of "is this submission still going to run?" (also
# used by scripts/run_append_only_stage.sh's teardown), so the test and the stage
# cannot disagree about what 'terminal' means.
sys.path.insert(0, str(ROOT / "scripts"))
import job_lifecycle  # noqa: E402
FG_FAB_OK = 0
FG_FAB_EINVAL = 2   # include/fakegpu_fabric.h


def sh(*args, **kw):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, **kw)


def build():
    """libfakegpu (the fabric), the net plugin, and the 2-rank test binary."""
    sh("make")
    r = sh("bash", str(M3D8 / "build.sh"))
    assert r.returncode == 0, r.stderr[-2000:]
    so = ROOT / "libfakegpu.so"
    assert so.exists(), "make did not produce libfakegpu.so"
    binary = M3D8 / "build" / "allreduce_test_size"
    if not binary.exists():
        home = Path.home()
        r = sh("gcc", "-O2",
               "-I" + str(home / ".local/lib/python3.14/site-packages/nvidia/nccl/include"),
               "-I" + str(home / ".local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include"),
               str(M3D8 / "allreduce_test_size.c"), "-o", str(binary),
               "-L" + str(home / ".local/lib/python3.14/site-packages/nvidia/nccl/lib"),
               "-L" + str(home / ".local/cuda-sysroot/opt/cuda/targets/x86_64-linux/lib"),
               "-l:libnccl.so.2", "-l:libcudart.so.13",
               "-Wl,-rpath," + str(home / ".local/lib/python3.14/site-packages/nvidia/nccl/lib"),
               "-Wl,-rpath," + str(home / ".local/cuda-sysroot/opt/cuda/targets/x86_64-linux/lib"))
        assert r.returncode == 0, r.stderr[-2000:]
    return so


def emit_topo(path):
    sys.path.insert(0, str(ROOT / "epic_cluster"))
    from topology import emit  # noqa: E402
    spec = {
        "version": 1,
        "models": {"m": {"sm_count": 80, "clock_mhz": 1000, "mem_bytes": 1 << 30,
                         "mem_bw_gbs": 1000.0, "arch": "x", "source": "t"}},
        "nodes": [{"name": "n0", "devices": [{"id": 0, "model": "m"}]},
                  {"name": "n1", "devices": [{"id": 0, "model": "m"}]}],
        "links": [{"a": {"node": "n0", "device": 0}, "b": {"node": "n1", "device": 0},
                   "bw_gbps": 10.0, "latency_us": 5.0, "mtu": 4096, "loss_ppm": 0,
                   "jitter_us": 0.0, "shared_group": None, "kind": "ethernet"}],
        "ranks": [{"rank": 0, "node": "n0", "device": 0},
                  {"rank": 1, "node": "n1", "device": 0}],
    }
    path.write_bytes(emit(spec))
    return path


class TestFabricLinkContract(unittest.TestCase):
    """The fabric refuses a link id it was never told about -- the plugin must tell it."""

    @classmethod
    def setUpClass(cls):
        cls.lib_path = build()

    def test_fabric_rejects_an_unknown_link(self):
        lib = ctypes.CDLL(str(self.lib_path))
        lib.fg_fab_attach.restype = ctypes.c_void_p
        lib.fg_fab_attach.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_uint64,
                                      ctypes.POINTER(ctypes.c_int)]
        lib.fg_fab_transfer.restype = ctypes.c_int
        lib.fg_fab_transfer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t,
                                        ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                        ctypes.c_int, ctypes.c_uint64, ctypes.c_double,
                                        ctypes.c_int]
        lib.fg_fab_detach.argtypes = [ctypes.c_void_p]
        err = ctypes.c_int(0)
        rid = b"hqxw-contract"
        f = lib.fg_fab_attach(rid, 1, 0, 1, 5_000_000, ctypes.byref(err))
        self.assertTrue(f, f"attach failed: {err.value}")
        try:
            # no fg_fab_links_init: n_links is 0, so link 0 does not exist
            rc = lib.fg_fab_transfer(f, 0, 4096, 10.0, 5.0, 0.0, 0, 0, 0.0, 0)
            self.assertEqual(rc, FG_FAB_EINVAL,
                             "the fabric accepted a link id it was never told about; the "
                             "contract this bead's fix relies on is gone")
        finally:
            lib.fg_fab_detach(f)


    def test_source_binding_revert_guard_the_plugin_installs_the_link_table(self):
        """SOURCE-BINDING REVERT GUARD for gpu-sim-hqxw -- a revert guard, NOT a behavioural
        test (the name says so deliberately), CPU-only, no queue and no CUDA device.

        This is a SOURCE-BINDING test on purpose, and it is deliberately weaker than a
        behavioural one: it asserts that the net plugin hands the fabric the link count its
        topology describes. It exists because the row that guards this bead must be able to
        BITE, and the two tests above cannot: test_fabric_rejects_an_unknown_link pins the
        fabric's semantics (n_links == 0 -> EINVAL) but never loads the plugin, so deleting the
        plugin's init call leaves it green (measured at gpu-sim-s11n: 1 passed with the
        hqxw_link_table mutation applied), and the 2-rank collective below SKIPS ITSELF inside
        every gate run (setUpClass raises SkipTest when CUDA_VISIBLE_DEVICES is empty), which is
        why the append-only walk's restored phase had nothing that passed for a whole evening.

        The mutated text IS the text asserted here, so the guard bites by construction; the
        fabric semantics it relies on are asserted separately, just above.
        """
        src = PLUGIN_SRC.read_text()
        call = "fg_fab_links_init(FAB, nlinks > 0 ? nlinks : 1)"
        self.assertEqual(src.count(call), 1, (
            "the net plugin no longer installs the fabric link table from its topology "
            "(%r appears %d times in %s). That call is the gpu-sim-hqxw fix: without it "
            "n_links stays 0 and every per-link transfer is rejected with EINVAL."
            % (call, src.count(call), PLUGIN_SRC)))

    def test_source_binding_revert_guard_the_call_is_reachable_from_the_topology_parse(self):
        """The guard above would still pass on a call that nothing reaches; this binds it to
        the topology: `nlinks` must be computed from the file the plugin was given, in the same
        function that installs the table."""
        src = PLUGIN_SRC.read_text()
        idx = src.index("fg_fab_links_init(FAB")
        window = src[max(0, idx - 2000):idx]
        self.assertIn("nlinks = (int)t->n_links", window,
                      "nlinks is not computed from the topology immediately before the link "
                      "table is installed")
        self.assertIn("fg_topo_load", src,
                      "the topology reader (fg_topo_load) the plugin derives nlinks from is gone")


def classify_submission_output(out):
    """Name a submission failure that is NOT a measurement (gpu-sim-s11n part c).

    Returns None when the output says nothing about the submission boundary, else a
    message naming the condition.  Kept module-level so the classification is testable
    without a queue: the two shapes below were measured on 2026-12-01, and both mean
    'nothing about the fabric was measured', which must never be reported as a row
    defect (or as 'a failure the retry cannot explain').
    """
    if "gpqueue: working directory no longer exists" in (out or ""):
        return (
            "this submission's cwd was removed while it was queued (exit 127, 'gpqueue: "
            "working directory no longer exists') -- the tree/job lifetime invariant "
            "(gpu-sim-s11n part c): a submission's cwd is a borrowed resource, so the "
            "submitting side must settle or cancel the job before removing the tree. "
            "Output: %r" % (out or "")[-400:])
    return None


class TestTwoRankCollectiveWithTopology(unittest.TestCase):
    """End to end: 4 MiB, 2 ranks, a topology supplied -> no transfer failure at all."""

    @classmethod
    def setUpClass(cls):
        # This class drives REAL libcudart and REAL libnccl (ldd on allreduce_test_size shows
        # libcudart.so.13 + libnccl.so.2); only the WIRE is modelled, by the net plugin.  The
        # pre-submit suite forces CUDA_VISIBLE_DEVICES="" because a gate's result is a CPU-side
        # claim, and under that env NCCL says 'no CUDA-capable device is detected' and both ranks
        # exit 1 -- measured (gpu-sim-hqxw round 3, paired run).  Skipping is the honest response:
        # the claim this test makes needs a CUDA device, and the ledger walk that guards the fix
        # runs it where one is visible.
        if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
            raise unittest.SkipTest(
                "CUDA_VISIBLE_DEVICES is explicitly empty (the pre-submit suite's CPU-side "
                "marker): the two-rank collective needs REAL cudart/nccl, the wire is the only "
                "modelled part, and under this env NCCL answers 'no CUDA-capable device is "
                "detected' -- measured on both ranks")
        build()
        SCRATCH.mkdir(parents=True, exist_ok=True)
        cls.topo = emit_topo(SCRATCH / "topo.bin")

    def run_collective(self, size_bytes, tag):
        """One 2-rank collective, submitted to gpqueue -- never spawned here (gpu-sim-qlac).

        Replacing the direct Popen pair is the point: `p.wait(timeout=...)` raises and kills
        nothing, which is how two ranks held the GPU for 2.5 minutes with no queue record. The
        ranks now live in run_ranks.py (own session + PDEATHSIG + group kill) and the whole
        collective is one scripts/gpu_run.sh submission.
        """
        bin_ = M3D8 / "build" / "allreduce_test_size"
        self.assertTrue(bin_.exists(), "the size-flexible test binary was not built")
        nccl_lib = Path.home() / ".local" / "lib" / "python3.14" / "site-packages" / \
            "nvidia" / "nccl" / "lib"
        import uuid
        dic = {
            "LD_LIBRARY_PATH": f"{nccl_lib}:{os.environ.get('LD_LIBRARY_PATH', '')}",
            # gpu-sim-ueel: the ARTIFACT supplies the rid when it runs this test, so the counts it commits
            # are scoped to a name only this run can produce (a foreign gpusim-hqxw-* segment must not enter
            # a committed record). Unset -- the suite's own runs -- the test keeps generating its own.
            "GPUSIM_RUN_ID": (os.environ.get("UEEL_CASE_C_RID")
                              or f"hqxw-{tag}-{uuid.uuid4().hex[:10]}"), "GPUSIM_NRANKS": "2",
            "GPUSIM_TIMEOUT_NS": "5000000", "GPUSIM_ATTACH_TIMEOUT_NS": "5000000000",
            "GPUSIM_FAB_DELAY_US": "0", "GPUSIM_TOPOLOGY": str(self.topo),
            "NCCL_NET_PLUGIN": str(M3D8 / "build" / "libncclNetSimFab.so"),
            "NCCL_P2P_DISABLE": "1", "NCCL_SHM_DISABLE": "1",
            "NCCL_MIN_NCHANNELS": "4", "NCCL_MAX_NCHANNELS": "4", "NCCL_DEBUG": "WARN",
            "GPUSIM_DTYPE": "float32",
        }
        uid = SCRATCH / f"uid-{tag}"
        uid.unlink(missing_ok=True)
        cmd = [os.environ.get("BASH", "/bin/bash"), str(ROOT / "scripts" / "gpu_run.sh"), "180s",
               "--job-file", str(SCRATCH / f"{tag}.jobs"),
               "-L", f"hqxw pytest: {size_bytes} B 2-rank collective",
               "--", sys.executable, str(ROOT / "experiments" / "gpu-sim-hqxw" / "run_ranks.py"),
               "--bin", str(bin_), "--uid", str(uid), "--size-bytes", str(size_bytes),
               "--trace", str(SCRATCH / tag), "--log", str(SCRATCH / tag),
               "--timeout", "60"]
        for k, v in sorted(dic.items()):
            cmd += ["--env", f"{k}={v}"]
        # gpu-sim-s11n (b): the wait is BOUNDED and NAMED. This test is the suite's strong
        # evidence, not the append-only row (a row that needs a 50-minute queue wait cannot be a
        # row), but it must still never die on an anonymous subprocess timeout: a busy queue held
        # this very submission for 1101-3014 s tonight, so the failure a reader sees has to say
        # WHICH submission and HOW LONG, not "TimeoutExpired after 600 s".
        try:
            run = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                                 timeout=QUEUE_WAIT_BOUND_S)
        except subprocess.TimeoutExpired as exc:
            # gpu-sim-s11n (c): giving up on the WAIT is not permission to abandon the
            # SUBMISSION -- its cwd is this tree, which the walk removes next.
            jobs_file = SCRATCH / f"{tag}.jobs"
            report = job_lifecycle.settle(
                job_lifecycle.read_job_file(jobs_file), jobs_dir=None,
                bound_s=0, grace_s=CANCEL_GRACE_S)
            self.fail(
                "the 2-rank collective never started: the queue did not serve this submission "
                "within %ds (submission: %s; job file: %s). This is a QUEUE fact, not a fabric "
                "or plugin defect -- nothing was measured. Submission cleanup: %s. "
                "Partial output: %r"
                % (QUEUE_WAIT_BOUND_S, " ".join(cmd[:6]), jobs_file,
                   job_lifecycle.summarize(report), (exc.stdout or b"")[-400:]))
        out = run.stdout + run.stderr
        failure = classify_submission_output(out)
        if failure:
            self.fail(failure)
        rcs = {}
        if "ranks exited" in out:
            frag = out.split("ranks exited", 1)[1].split("}", 1)[0] + "}"
            for part in frag.strip("{} ").split(","):
                k, _, v = part.partition(":")
                rcs[int(k.strip())] = int(v.strip())
        # gpu-sim-ueel: the run's own segment must not outlive the run. allreduce_test_size ends in
        # _exit(0), so the library's atexit unlink never runs (gpu-sim-k4k9) -- the harness is the
        # only thing that can remove it, and before this assertion nothing checked that it did.
        left = sorted(Path("/dev/shm").glob("gpusim-%s*" % dic["GPUSIM_RUN_ID"]))
        self.assertEqual(left, [], "the collective left its /dev/shm segment behind: %s" % left)
        # counted in-process: `pgrep -f <binary>` is a LOOKUP, but the spawn guard reads command text
        # and cannot tell it from a spawn (measured), and pgrep also matches the shell that names it.
        strays = [p.name for p in Path("/proc").iterdir() if p.name.isdigit() and p.name != str(os.getpid())
                  and self._runs_binary(p, bin_)]
        self.assertEqual(strays, [],
                         "rank processes outlived the collective: %s" % strays)
        trace = "".join((SCRATCH / f"{tag}.r{r}").read_text() for r in (0, 1))
        logs = {r: SCRATCH / f"{tag}.r{r}.log" for r in (0, 1)}
        return rcs, trace, logs

    @staticmethod
    def _runs_binary(proc, bin_):
        try:
            argv = [a.decode("utf-8", "replace")
                    for a in (proc / "cmdline").read_bytes().split(b"\0") if a]
        except OSError:
            return False
        return any(a == str(bin_) for a in argv[:2])

    def test_four_mib_collects_without_a_transfer_failure(self):
        rcs, trace, logs = self.run_collective(4 << 20, "4mib")
        err = "".join(logs[r].read_text() for r in (0, 1))
        self.assertEqual(rcs, {0: 0, 1: 0},
                         f"ranks exited {rcs}; plugin said: "
                         f"{(chr(10).join(l for l in err.splitlines() if 'failed' in l))[:400]}")
        self.assertNotIn("transfer failed", err,
                         "the plugin refused a per-link transfer; that is the defect this "
                         "bead fixed (the fabric's link table was never initialised)")
        isends = [l for l in trace.splitlines() if "isend" in l]
        self.assertEqual(len(isends), 32, f"expected 16 isends per rank, saw {len(isends)}")
        sizes = {int(m.group(1)) for l in isends if (m := re.search(r"bytes=(\d+)", l))}
        self.assertEqual(sizes, {262144},
                         f"4 MiB must arrive as 16 chunks of 256 KiB per rank, saw {sizes}")

    def test_the_per_link_delay_is_chunk_over_rate_plus_latency(self):
        """delay_us = chunk / (bw_gbps * 125) + latency_us, exactly, from the trace."""
        rcs, trace, _ = self.run_collective(4 << 20, "4mib-delay")
        self.assertEqual(rcs, {0: 0, 1: 0})
        delays = [float(m.group(1)) for l in trace.splitlines()
                  if "isend" in l and (m := re.search(r"delay_us=([0-9.]+)", l))]
        self.assertTrue(delays, "no delay_us in the trace: the per-link path did not run")
        expected = 262144 / (10.0 * 125.0) + 5.0      # the topology emitted above
        for d in delays:
            self.assertAlmostEqual(d, expected, places=2,
                                   msg=f"delay {d} us != chunk/(bw*125)+lat = {expected}")


if __name__ == "__main__":
    unittest.main()
