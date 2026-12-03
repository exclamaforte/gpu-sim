#!/usr/bin/env python3
"""gpu-sim-21no, second sweep: the multiplier that DOES raise the signal is passes over the buffer, not
repetitions of the dispatch.

WHY THERE ARE TWO SWEEPS: bench.py repeated the SAME dispatch m times inside one timed region and divided by
m. Measured (job 20261202t144221-268ee7cf): the derived marginal work does not grow with m -- small cell
0.544 us at m=1, 0.313 us at m=32, while the timed region grows 4.4 -> 81 us; large cell 0.896 -> 0.512 us.
Repetition lengthens the region and leaves the per-dispatch work exactly where it was, so that half of
"raise the work per cell" cannot move a cell out of the floor's noise.

THIS SWEEP changes what ONE dispatch does: each dispatch makes K passes over the whole buffer (the cell's
grid/block is unchanged, so the sweep axis stays the sweep axis), and K is passed on the command line so the
sweep needs no recompiles. kernel_us(K) = (median warm scale region - median warm empty region) / R, where the
region holds R dispatches and every dispatch does K passes; both sides are measured at the same R.

USAGE
  python3 bench_inner.py --collect --out rows_inner.jsonl     # device needed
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
CELLS = {"small": 0, "large": 55}
SWEEP = [("small", k, 1) for k in (1, 2, 4, 8, 16, 32, 64)] + \
        [("large", k, 1) for k in (1, 16, 64)] + \
        [("small", 64, 8)]          # independence check: does R change the answer at the same K?
TRIALS = 20


def spec(build_idx):
    for s in json.loads(MANIFEST.read_text())["specs"]:
        if s["build_idx"] == build_idx:
            return s
    raise SystemExit("no spec with build_idx=%d" % build_idx)


def emit(cell, kind):
    """One binary per (cell, kind); K (passes per dispatch) and R (dispatches per region) come from argv."""
    s = spec(CELLS[cell])
    grid = ", ".join(str(x) for x in s["grid"])
    block = ", ".join(str(x) for x in s["block"])
    n = s["problem_size"]
    body = """__global__ void k_empty() {}""" if kind == "empty" else """
__global__ void k_div(const float* __restrict__ in, float* __restrict__ out, int n, int K) {
  const int T = gridDim.x * blockDim.x;
  const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
  for (int r = 0; r < K; r++) {
    for (int i = i0; i < n; i += T) {
      float v = in[i];
      if ((i & 1) == 0) out[i] = v * 2.0f + 1.0f;
      else out[i] = v * 0.5f - 1.0f;
    }
  }
}"""
    call = "k_empty<<<grid, block>>>()" if kind == "empty" else "k_div<<<grid, block>>>(in, out, n, K)"
    src = """#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
%s
int main(int argc, char** argv){
  const int K = argc > 1 ? atoi(argv[1]) : 1;
  const int R = argc > 2 ? atoi(argv[2]) : 1;
  dim3 grid(%s), block(%s);
  const int n = %d;
  float *in = 0, *out = 0;
  cudaMalloc(&in, sizeof(float) * n); cudaMalloc(&out, sizeof(float) * n);
  cudaMemset(in, 0, sizeof(float) * n); cudaMemset(out, 0, sizeof(float) * n);
  cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
  for (int w = 0; w < 20; w++) { for (int r = 0; r < R; r++) { %s; } } cudaDeviceSynchronize();
  for (int t = 0; t < %d; t++) {
    cudaEventRecord(s);
    for (int r = 0; r < R; r++) { %s; }
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms = 0; cudaEventElapsedTime(&ms, s, e);
    printf("{\\"trial\\": %%d, \\"time_ms\\": %%.6f}\\n", t, ms);
  }
  return 0;
}
""" % (body, grid, block, n, call, TRIALS, call)
    path = SCRATCH / ("inner_%s_%s.cu" % (cell, kind))
    path.write_text(src)
    exe = path.with_suffix("")
    r = subprocess.run(NVCC + [str(path), "-o", str(exe)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("nvcc failed for %s:\n%s" % (path.name, r.stderr[-2000:]))
    return exe


def run(exe, k, r_):
    got = subprocess.run([str(exe), str(k), str(r_)], capture_output=True, text=True, timeout=300)
    if got.returncode != 0:
        raise SystemExit("bench %s rc=%d: %s" % (exe.name, got.returncode, got.stderr[-800:]))
    trials = [json.loads(l)["time_ms"] for l in got.stdout.splitlines() if l.strip().startswith("{")]
    if len(trials) != TRIALS:
        raise SystemExit("bench %s produced %d trials, expected %d" % (exe.name, len(trials), TRIALS))
    return trials


def collect(out_path):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    exes = {(c, kind): emit(c, kind) for c in CELLS for kind in ("empty", "scale")}
    rows = []
    for cell, k, r_ in SWEEP:
        e = statistics.median(run(exes[(cell, "empty")], k, r_)[5:])
        w = statistics.median(run(exes[(cell, "scale")], k, r_)[5:])
        rows.append({"cell": cell, "build_idx": CELLS[cell], "passes": k, "dispatches": r_,
                     "empty_ms": round(e, 6), "scale_ms": round(w, 6),
                     "kernel_us": round((w - e) / r_ * 1000.0, 4), "trials": TRIALS})
        print("%-5s K=%-3d R=%-2d empty=%.4f scale=%.4f -> %8.3f us/dispatch"
              % (cell, k, r_, e, w, rows[-1]["kernel_us"]), flush=True)
    Path(out_path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--out", default=str(HERE / "rows_inner.jsonl"))
    a = ap.parse_args(argv)
    if a.collect:
        rows = collect(a.out)
        print("wrote %d rows to %s" % (len(rows), a.out))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
