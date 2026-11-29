#!/usr/bin/env bash
# qtd8: the three arms.  Each arm is the SAME probe against a different stack, so the
# layer that refuses is the only variable:
#   A  real libcuda + our NVML + our cudart      -- what s2vc ran when it saw the error
#   B  OUR libcuda  + real runtime               -- the PI's question: does the REAL
#                                                   runtime refuse a modelled, internally
#                                                   consistent driver?
#   C  OUR libcuda  + OUR cudart                 -- does our own stack agree with itself?
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(cd "$HERE/../.." && pwd)
# The builder writes into ITS OWN build dir (probe_vdev.BUILD), not into a path this
# script invents; asking it where that is, is the difference between preloading the
# shims and preloading nothing (measured: job 20261129t054456 ran with an empty dir and
# three "cannot be preloaded ... ignored" lines, and all three arms saw the real card).
B=${B:-$(python3 -c "import sys;sys.path.insert(0,'$W/experiments/gpu-sim-7q3w.4');import probe_vdev;print(probe_vdev.BUILD)")}
OUT=${OUT:-$HERE/arms}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$B" "$OUT"

echo "== building the shims (7q3w.4's builder; libcuda-vdev.so.1 + link libcuda.so.1)"
python3 - "$W" <<'PY'
import sys
w = sys.argv[1]
sys.path.insert(0, f"{w}/experiments/gpu-sim-7q3w.4")
from probe_vdev import build
build()
PY
# The queue shell's `python3` need not be the one with torch (measured: arm A of job
# 20261129t054429 came back "No module named torch"), so derive it the way run_one.sh
# does -- from the nvidia wheel that carries libcudart.
# THE RUNTIME HAS TO ANSWER WITH OUR LIBRARY, not merely sit beside it: torch's
# libtorch_cuda.so has DT_NEEDED libcudart.so.13, and our shim's soname is
# libcudart-vdev.so.1, so the REAL cudart satisfied that dependency and the runtime
# answered 1 device while the driver answered 8 (measured, job 20261129t054516).
# Same source, same flags, the soname a real consumer asks for -- additive: the
# existing libcudart-vdev.so.1 is untouched.
INC=${INC:-$HOME/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include}
# It also needs the pass-through half: cudart.c overrides six entry points, and a
# library that defines ONLY those cannot stand in for the runtime at all (measured:
# `import torch` failed on the first build that tried).  The trampolines are generated
# from the real libcudart's export list, minus the names cudart.c implements.
python3 "$HERE/gen_cudart_forwarders.py" "$B"
# And a VERSION NODE: libtorch asks for `cudaDriverGetVersion@libcudart.so.13`, a
# versioned reference that an unversioned export does not satisfy (measured: "undefined
# symbol: cudaDriverGetVersion, version libcudart.so.13" from libtorch_cpu.so).
printf 'libcudart.so.13 {\n  global: cuda*; __cuda*;\n  local: *;\n};\n' > "$B/cudart.map"
"${CC:-gcc}" -shared -fPIC -O1 -I"$INC" -I"$B" -Wl,-soname,libcudart.so.13 \
    -Wl,--version-script="$B/cudart.map" \
    -o "$B/libcudart.so.13" "$W/experiments/gpu-sim-7q3w.4/shim/cudart.c" \
    "$B/cudart_forwarders.c" "$B/cudart_forwarders.S" -ldl
LAB_PY=${LAB_PY:-$(python3 -c "import glob;w=sorted(glob.glob(\"/home/*/pi-research-lab/lib/python3*/site-packages/nvidia/cu*/lib/libcudart.so.13\"))[-1];print(w.split(\"/lib/python\")[0]+\"/bin/python3\")")}
"$LAB_PY" -c "import torch" || { echo "lab python $LAB_PY cannot import torch"; exit 1; }
# NO global LD_LIBRARY_PATH: once $B holds a file named libcudart.so.13, a global path
# makes EVERY arm's torch load it, and arms A/C then die in the dlmopen forward path
# (measured: A, C and D all came back empty, and only D is supposed to be that
# configuration).  Arm D sets the path for itself, where it is the point.
# THE QUEUE ALLOCATES A GPU BY SETTING CUDA_VISIBLE_DEVICES=0.  The modelled stack answers
# eight devices, but the CUDA runtime applies that filter on top, so the runtime sees ONE --
# which is exactly the 8-in-a-shell / 1-in-the-queue split that kept criterion 2 open.
# Measured in the queue (job 20261129t080303-9e2687c2): CVD=[0] -> 1, CVD unset -> 8.  Every arm below
# therefore unsets it, and the fact is recorded rather than remembered.
{
  echo "queue CUDA_VISIBLE_DEVICES=[${CUDA_VISIBLE_DEVICES-unset}]"
  echo -n "with the queue's filter: "
  LD_LIBRARY_PATH="$B" LD_PRELOAD="$B/libcuda.so.1:$B/libnvidia-ml.so.1:$B/libcudart.so.13" \
      "$LAB_PY" -c "import torch;print(torch.cuda.device_count())" 2>/dev/null || echo "(failed)"
  echo -n "with it unset:          "
  env -u CUDA_VISIBLE_DEVICES LD_LIBRARY_PATH="$B" \
      LD_PRELOAD="$B/libcuda.so.1:$B/libnvidia-ml.so.1:$B/libcudart.so.13" \
      "$LAB_PY" -c "import torch;print(torch.cuda.device_count())" 2>/dev/null || echo "(failed)"
} > "$OUT/env-cvd.txt" 2>&1
cat "$OUT/env-cvd.txt"

echo "== arm A: real libcuda, our NVML + our cudart (s2vc's preload)"
env -u CUDA_VISIBLE_DEVICES LD_PRELOAD="$B/libnvidia-ml.so.1:$B/libcudart-vdev.so.1" \
    "$LAB_PY" "$HERE/probe_layers.py" --json > "$OUT/A-no-vdev.json" 2>"$OUT/A-no-vdev.err" || true
echo "== arm B: OUR libcuda, real runtime"
env -u CUDA_VISIBLE_DEVICES LD_PRELOAD="$B/libcuda.so.1" \
    "$LAB_PY" "$HERE/probe_layers.py" --json > "$OUT/B-vdev-real-runtime.json" 2>"$OUT/B-vdev-real-runtime.err" || true
echo "== arm C: OUR libcuda, OUR cudart, our NVML"
env -u CUDA_VISIBLE_DEVICES LD_PRELOAD="$B/libcuda.so.1:$B/libnvidia-ml.so.1:$B/libcudart-vdev.so.1" \
    "$LAB_PY" "$HERE/probe_layers.py" --json > "$OUT/C-vdev-our-runtime.json" 2>"$OUT/C-vdev-our-runtime.err" || true

echo "== arm D: OUR libcuda + OUR cudart under the soname the runtime asks for"
QTD8_COUNT_ONLY=1 env -u CUDA_VISIBLE_DEVICES \
LD_LIBRARY_PATH="$B${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
LD_PRELOAD="$B/libcuda.so.1:$B/libnvidia-ml.so.1:$B/libcudart.so.13" \
    "$LAB_PY" "$HERE/probe_layers.py" --json > "$OUT/D-soname-agreement.json" 2>"$OUT/D-soname-agreement.err" || true
# Which libcudart actually answered: the count alone cannot tell "our runtime agreed"
# from "the real runtime was asked and said 1" (that ambiguity cost a job round trip).
QTD8_COUNT_ONLY=1 LD_LIBRARY_PATH="$B" \
LD_PRELOAD="$B/libcuda.so.1:$B/libnvidia-ml.so.1:$B/libcudart.so.13" \
    "$LAB_PY" -c "import torch,os; \
print('LDP', os.environ.get('LD_LIBRARY_PATH')); \
print('count', torch.cuda.device_count()); \
print([l.split()[-1] for l in open('/proc/self/maps') if 'libcudart' in l][:2])" \
    > "$OUT/D-loaded-libs.txt" 2>&1 || true

python3 - "$OUT" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
for p in sorted(out.glob("*.json")):
    try:
        d = json.loads(p.read_text())
    except Exception as exc:  # noqa: BLE001
        print(f"{p.name}: UNPARSEABLE ({exc})")
        continue
    print(f"{p.name}: {d['verdict']} -- {d['why']['why']}")
PY
