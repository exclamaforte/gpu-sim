#!/usr/bin/env python3
"""gpu-sim-21no: how much repetition inside the timed region does a small cell need?

THE QUESTION (the bead's, from the reviewer): the v2 arm's small cells do 1-2 us of kernel work per dispatch
against an empty-launch floor that jitters by ~1-5 us, so their signal sits INSIDE the noise (admission under
the session-floor estimator: 2 of 56 on the measured corpus). Option A is to accept that and rescope
"in-range"; option B is to raise the work per cell. Option B needs ONE number: the batch multiplier m such
that the SMALLEST cell's measured work clears the floor by a wide margin -- the SAME m for every cell, since a
per-cell m would make the axis incomparable by construction.

WHAT THIS MEASURES: for a small cell (grid 4096x1x1, block 64x1x1) and a large one (65536x1x1 x 256x1x1),
compile a bench that repeats the SAME dispatch m times inside ONE cudaEvent pair, and do the same for the
empty kernel at the same grid/block. Then

    kernel_us(m) = (median warm time for m dispatches - median warm time for m empty dispatches) / m

which is the per-dispatch work with the per-REGION overhead amortized by m (the per-dispatch launch cost
stays, because it is what a dispatch costs). Everything is measured at the same m on both sides, so the
subtraction is like for like.

USAGE
  python3 bench.py --collect --out rows.jsonl        # compiles and runs (device needed)
  python3 bench.py --emit <cell> <m> <kind> <path>   # write one .cu (no device)
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = ROOT / "experiments" / "gpu-sim-u5r4" / "build_div_v2" / "manifest.json"
SCRATCH = ROOT / ".lab" / "tmp" / "gpu-sim-21no"
NVCC = ["nvcc", "-arch=sm_120", "-O2"]
M_VALUES = [1, 2, 4, 8, 16, 32]
CELLS = {"small": 0, "large": 55}          # build_idx in the sizescale manifest
TRIALS = 20
WARM = 20


def spec(build_idx):
    for s in json.loads(MANIFEST.read_text())["specs"]:
        if s["build_idx"] == build_idx:
            return s
    raise SystemExit("no spec with build_idx=%d" % build_idx)


def emit(cell, m, kind, path):
    """Write one bench .cu: `m` dispatches inside a single timed region."""
    s = spec(CELLS[cell])
    grid = ", ".join(str(x) for x in s["grid"])
    block = ", ".join(str(x) for x in s["block"])
    n = s["problem_size"]
    body = ("__global__ void k_empty() {}" if kind == "empty" else s["source"])
    call = ("k_empty<<<grid, block>>>()" if kind == "empty"
            else "divergent_branch<<<grid, block>>>(in, out, n)")
    if kind != "empty":
        body = body.replace("divergent_branch", "k_div", 1) if "divergent_branch" in body else body
        call = "k_div<<<grid, block>>>(in, out, n)"
    src = """#include <cuda_runtime.h>
#include <stdio.h>
%s
int main(){
  dim3 grid(%s), block(%s);
  const int n = %d;
  float *in = 0, *out = 0;
  cudaMalloc(&in, sizeof(float) * n); cudaMalloc(&out, sizeof(float) * n);
  cudaMemset(in, 0, sizeof(float) * n); cudaMemset(out, 0, sizeof(float) * n);
  cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
  for (int w = 0; w < %d; w++) { for (int r = 0; r < %d; r++) { %s; } } cudaDeviceSynchronize();
  for (int t = 0; t < %d; t++) {
    cudaEventRecord(s);
    for (int r = 0; r < %d; r++) { %s; }
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms = 0; cudaEventElapsedTime(&ms, s, e);
    printf("{\\"trial\\": %%d, \\"time_ms\\": %%.6f}\\n", t, ms);
  }
  return 0;
}
""" % (body, grid, block, n, WARM, m, call, TRIALS, m, call)
    Path(path).write_text(src)
    return Path(path)


def compile_and_run(cu):
    exe = cu.with_suffix("")
    r = subprocess.run(NVCC + [str(cu), "-o", str(exe)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("nvcc failed for %s:\n%s" % (cu.name, r.stderr[-2000:]))
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    if run.returncode != 0:
        raise SystemExit("bench %s failed rc=%d: %s" % (cu.name, run.returncode, run.stderr[-800:]))
    trials = []
    for line in run.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            trials.append(json.loads(line)["time_ms"])
    if len(trials) != TRIALS:
        raise SystemExit("bench %s produced %d trials, expected %d" % (cu.name, len(trials), TRIALS))
    return trials


def collect(out_path):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    rows = []
    for cell in CELLS:
        for m in M_VALUES:
            got = {}
            for kind in ("empty", "scale"):
                cu = emit(cell, m, kind, SCRATCH / ("%s_m%d_%s.cu" % (cell, m, kind)))
                got[kind] = compile_and_run(cu)
            e = statistics.median(got["empty"][5:])          # warm only: the first 5 launches are cold
            w = statistics.median(got["scale"][5:])
            rows.append({
                "cell": cell, "build_idx": CELLS[cell], "m": m,
                "empty_ms": round(e, 6), "scale_ms": round(w, 6),
                "kernel_us": round((w - e) / m * 1000.0, 4),
                "trials": len(got["scale"]),
            })
            print("%s m=%-3d empty=%.4f ms scale=%.4f ms -> kernel=%.3f us"
                  % (cell, m, e, w, rows[-1]["kernel_us"]), flush=True)
    Path(out_path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--out", default=str(HERE / "rows.jsonl"))
    ap.add_argument("--emit", nargs=4, metavar=("CELL", "M", "KIND", "PATH"))
    a = ap.parse_args(argv)
    if a.emit:
        cell, m, kind, path = a.emit
        print(emit(cell, int(m), kind, path))
        return 0
    if a.collect:
        rows = collect(a.out)
        print("wrote %d rows to %s" % (len(rows), a.out))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
