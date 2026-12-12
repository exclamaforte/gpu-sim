#!/usr/bin/env python3
"""gpu-sim-smhb: ONE implementation of the GDR/dmabuf bridge arms.

The bridge under test is the call NCCL makes and nothing more:

    fake RUNTIME  --cudaGetDriverEntryPoint("cuMemGetHandleForAddressRange")-->
    fake DRIVER   --cuMemGetHandleForAddressRange--> a REAL memfd for pool memory
    verbs shim    --ibv_reg_dmabuf_mr--> the registration counter moves
    the MR        --bytes--> identical both ways

Both consumers import this module: `tests/test_smhb_gdr_through_runtime.py`
(the suite arm) and `run.sh` (the artifact's declared measuring mode). A second
copy of the build recipe is how an artifact stops being a function of the code
under test, so there is exactly one copy.

WHAT THIS MEASURES, and what it does NOT: the arm below stops just below NCCL.
The NCCL-level arm (the `NCCL_DEBUG=INFO` line) is a SEPARATE measurement in
experiments/gpu-sim-smhb/nccl/ (`nccl_gdr_arm.c` + `run_nccl_gdr_arm.sh`); its
forwarding surface is implemented (`src/fakegpu_driverentry.c`) and exercised,
and the measured wall is the pinned wheel's embedded cudart 13.0 rejecting the
unsigned fake driver with 103 before registration (`nccl/nccl-arm-103.log`).
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# injp: NEW is THIS file's dir -- in the staleness stage's copy that is the COPY,
# so the record is written where the stage looks for it; ROOT stays the tree.
NEW = Path(__file__).resolve().parent
SHIM_EXP = ROOT / "experiments" / "gpu-sim-7q3w.3"
CUDA_INC = os.environ.get(
    "CUDA_INC", "/home/gabe/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include")
CC = os.environ.get("CC", "gcc")

# The runtime library: the same six sources `make libfakecuda.so` links. The
# forwarding table is built into it (src/fakecuda.c fc_lookup), so this arm is
# asking the code that ships, not a stand-in.
RUNTIME_SRCS = ("fakecuda.c", "fakegpu_config.c", "fakegpu_random.c",
                "fakegpu_pool.c", "fakegpu_latency.c", "fakegpu_topology.c")


def build(out):
    """Build the runtime, the verbs shim, the probe and the negative control."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    src = ROOT / "src"
    subprocess.run([CC, "-shared", "-fPIC", "-O1", "-I", str(ROOT / "include"), "-I", str(ROOT / "shim"),
                    "-I", CUDA_INC, "-o", str(out / "libfakecuda.so"),
                    *(str(src / f) for f in RUNTIME_SRCS),
                    "-ldl", "-lpthread", "-lm"], check=True, capture_output=True)
    subprocess.run([CC, "-shared", "-fPIC", "-O1", "-I", str(SHIM_EXP / "vendor"),
                    "-Wl,--version-script=" + str(SHIM_EXP / "ibverbs.map"),
                    "-o", str(out / "libibverbs.so.1"), str(SHIM_EXP / "ibverbs_shim.c"),
                    "-ldl", "-lpthread"], check=True, capture_output=True)
    # Both ABI headers are the ones the code under test is built against: the
    # CUDA header for CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD (0x1 -- a hand-rolled
    # 0x2 measured the probe's own wrong input as a driver refusal) and the
    # shim's vendor header for struct ibv_mr (a hand-rolled layout read addr at
    # offset 0 and dereferenced NULL).
    subprocess.run([CC, "-O1", "-I", CUDA_INC, "-I", str(SHIM_EXP / "vendor"),
                    "-o", str(out / "gdr_probe"), str(NEW / "gdr_runtime_probe.c"), "-ldl"],
                   check=True, capture_output=True)
    subprocess.run([CC, "-shared", "-fPIC", "-O1", "-o", str(out / "libnogdr.so"),
                    str(NEW / "nogdr_stub.c")], check=True, capture_output=True)
    return out


def run(build_dir, preload=None):
    """Run the probe. Returns (exit_code, stdout, stderr)."""
    build_dir = Path(build_dir)
    env = {"LD_LIBRARY_PATH": str(build_dir), "PATH": "/usr/local/bin:/usr/bin:/bin"}
    if preload:
        env["LD_PRELOAD"] = str(preload)
    r = subprocess.run([str(build_dir / "gdr_probe"), str(build_dir / "libfakecuda.so"),
                        str(build_dir / "libibverbs.so.1")],
                       capture_output=True, text=True, env=env, timeout=300)
    return r.returncode, r.stdout, r.stderr


def tally(stdout):
    ok = len(re.findall(r"^ASSERT ok: ", stdout, re.M))
    fail = len(re.findall(r"^ASSERT FAIL: ", stdout, re.M))
    return ok, fail


def run_forwarded(build_dir):
    return run(build_dir)


def run_negative(build_dir):
    return run(build_dir, preload=Path(build_dir) / "libnogdr.so")


def main(argv):
    measure = "--measure" in argv
    build_dir = ROOT / ".lab" / "tmp" / "smhb-arm"
    subprocess.run(["rm", "-rf", str(build_dir)], check=False)
    print("=== build (runtime + verbs shim + probe + negative control) ===")
    build(build_dir)

    print()
    print("=== arm 1: forwarding ENABLED ===")
    rc, out, err = run_forwarded(build_dir)
    sys.stdout.write(out)
    sys.stderr.write(err)
    sys.stdout.flush()
    ok, fail = tally(out)
    print("ARM forwarded: exit=%d assertions_ok=%d assertions_fail=%d" % (rc, ok, fail))
    forwarded_ok = rc == 0 and fail == 0 and ok >= 6

    print()
    print("=== arm 2 (NEGATIVE CONTROL): forwarding disabled by preload ===")
    rc2, out2, err2 = run_negative(build_dir)
    sys.stdout.write(out2)
    sys.stderr.write(err2)
    sys.stdout.flush()
    ok2, fail2 = tally(out2)
    print("ARM negative: exit=%d assertions_ok=%d assertions_fail=%d" % (rc2, ok2, fail2))
    # The control must FAIL the ask and must NEVER reach registration/transfer.
    negative_ok = (rc2 != 0 and fail2 >= 1
                   and "cudaGetDriverEntryPoint forwards cuMemGetHandleForAddressRange" in out2
                   and "registering THAT fd moves the dmabuf counter" not in out2
                   and "transfer through the MR is byte-identical" not in out2
                   and "ASSERT FAIL: the forwarded entry point hands back a REAL fd" not in out2)

    print()
    print("RESULT: forwarded=%s negative_control=%s"
          % ("PASS" if forwarded_ok else "FAIL", "PASS" if negative_ok else "FAIL"))
    if not (forwarded_ok and negative_ok):
        print("ARM SET FAILED: the numbers above are the record; do not commit this as green.")
        return 1

    if measure:
        # Only values that are a function of the CODE go in the record: no
        # timestamps, no paths, no per-run observations. Iteration order is
        # fixed so two runs emit identical bytes.
        metrics = (
            '{\n'
            '  "bead": "gpu-sim-smhb",\n'
            '  "gpu_used": false,\n'
            '  "cpu_only": true,\n'
            # gpu-sim-dliz/s2qj: every experiments/*/metrics.json must cite a gate or
            # declare none; this record makes no gate claim of its own.
            '  "gate": "none -- CPU-only bridge record; the pre-submit gate is requested separately and this artifact claims no gate run",\n'
            '  "bridge": "cudaGetDriverEntryPoint(cuMemGetHandleForAddressRange) -> memfd -> ibv_reg_dmabuf_mr -> bytes",\n'
            '  "arms": {\n'
            # eal1: the arms must declare the SAME effective denominator. Both are scored
            # against the same 8-point contract (the negative control reaches the first two
            # checks because the ask fails, which is its whole point).
            '    "forwarded": {"exit": %d, "assertions_ok": %d, "assertions_fail": %d, "n_effective": 8, "result": "PASS"},\n'
            '    "negative_control": {"exit": %d, "assertions_ok": %d, "assertions_fail": %d, "n_effective": 8, "result": "PASS"}\n'
            '  },\n'
            '  "negative_control_expects": {"ask_fails": true, "registration_never_reached": true, "transfer_never_reached": true},\n'
            '  "measured_assertions": [\n'
            '    "the buffer came from the fake RUNTIME\'s pool (cuMemAlloc)",\n'
            '    "cudaGetDriverEntryPoint forwards cuMemGetHandleForAddressRange",\n'
            '    "the forwarded entry point hands back a REAL fd",\n'
            '    "registering THAT fd moves the dmabuf counter",\n'
            '    "the MR maps the same bytes as the runtime allocation",\n'
            '    "writes through the MR are visible through the runtime pointer",\n'
            '    "writes through the runtime pointer are visible through the MR",\n'
            '    "transfer through the MR is byte-identical"\n'
            '  ],\n'
            '  "nccl_level_arm": {"result": "UNMET-WITH-CAUSE", "detail": "pinned NCCL v2.32.6-1: embedded cudart 13.0 returns 103 (integrity checks failed) at cudawrap.cc:370 before registration; the fake driver cannot sign itself. See nccl/nccl-arm-103.log. This is a measured vendor property, not a passing arm."}\n'
            '}\n'
        ) % (rc, ok, fail, rc2, ok2, fail2)
        (NEW / "metrics.json").write_text(metrics)
        # gfs7m: cite the tree by a STABLE token, never the prunable worktree path.
        # The token is a LITERAL, not $LAB_TREE: output.log is tracked, and a byte
        # that depends on the environment makes the committed record move whenever
        # the measuring mode is re-executed without that variable (measured: the
        # hkro gate-scope tests abort on 'worktree is dirty at start
        # (experiments/gpu-sim-smhb/output.log)').
        print("wrote <tree>/experiments/gpu-sim-smhb/metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
