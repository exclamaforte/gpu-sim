#!/bin/bash
# run_one.sh -- present the modelled cluster to a REAL torch+NCCL job (ONE invocation).
#
# This is the measurement for gpu-sim-s2vc.  It builds the shims from
# specs/$LAB_SPEC, assembles a mount namespace whose visible identity is the
# spec's (NVML, driver API, runtime API, /sys, /proc, /sys/class/infiniband),
# and runs NCCL ranks whose only GPU is the physical card aliased N times.
#
# It runs INSIDE the queue job, never on the login shell: run.sh (the entry point
# a reader executes) submits run_all.sh, which runs this file three times with
# OUT set to one directory per invocation, and then records each directory's
# job.json from the queue store.  The two files are split for the reason the
# pre-submit gate measured on 2026-11-29: a run.sh the gate cannot recognise as
# GPU work gets executed CPU-side, and that re-execution rewrote this bead's
# committed record.
#
# The shape is a KNOB, never a constant: nodes, devices per node, bus formula,
# NICs and links all come from the spec.  Two shapes, same binary, same script:
#
#   OUT=<dir> LAB_SPEC=b300_2x4.json RANKS=2 ./run_one.sh   # one invocation
#   NCCL_IB_DISABLE=1 OUT=<dir> ... ./run_one.sh            # control: Socket
#
# Every path is derived from this file's location: running it from another
# checkout must not silently import that checkout's shims (measured once: a
# CWD-relative import built the MAIN tree's spec while LAB_SPEC said otherwise).
set -euo pipefail
# CUDA_VISIBLE_DEVICES is the ONE variable that can veto the entire modelled cluster:
# an EMPTY value means "no devices", and torch reports it as "no CUDA-capable device is
# detected" while every other surface answers correctly.  Measured: three 8-rank runs
# launched by a wrapper that hid CUDA failed exactly this way.  Unset it and say so.
if [ -n "${CUDA_VISIBLE_DEVICES+x}" ] && [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    echo "run.sh: CUDA_VISIBLE_DEVICES is set but EMPTY (= no devices); unsetting it"
    unset CUDA_VISIBLE_DEVICES
fi
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(cd "$HERE/../.." && pwd)
EXP3="$W/experiments/gpu-sim-7q3w.3"
EXP5="$W/experiments/gpu-sim-7q3w.5"
# Project invariant (tests/test_pin_coverage.py): every experiment run.sh pins
# the BLAS/OpenMP thread pools, so a measurement is not contaminated by
# whatever load the box happens to be under.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LAB_SPEC=${LAB_SPEC:-b300_4x8.json}
RANKS=${RANKS:-2}
# DEVS is derived from the spec when unset (present.py), so no shape literal lives here.
DEVS=${DEVS:-}
B=${B:-$W/.lab/tmp/vdev-build}
VIEWS=${VIEWS:-$W/.lab/tmp/ov}
# ONE INVOCATION, ONE SET OF ARTIFACTS: the four files land in $OUT, which is
# this directory for the submitted run and a subdirectory for a shape demo.
OUT=${OUT:-$HERE}
mkdir -p "$B" "$VIEWS" "$OUT/logs"

echo "== building shims for $LAB_SPEC"
python3 - "$HERE" "$W" "$B" <<'PY'
import sys
here, w, build = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, f"{w}/experiments/gpu-sim-7q3w.4")
from probe_vdev import build as do_build
do_build()
PY
python3 "$HERE/gen_views.py" "$B" "$VIEWS"

# The modelled inter-node link: 7q3w.3's libibverbs shim IS the wire, and
# sysfs_spoof.c is what points NCCL's one sysfs read at the per-rank tree.
echo "== building the modelled fabric (libibverbs + sysfs spoof)"
"${CC:-gcc}" -O2 -Wall -Wextra -I"$EXP3/vendor" -Wl,--version-script="$EXP3/ibverbs.map" \
    -Dibv_query_ece=fakeib_query_ece_orig -Dibv_set_ece=fakeib_set_ece_orig \
    -o "$B/libibverbs.so.1" "$EXP3/ibverbs_shim.c" "$EXP5/ece_shim.c" \
    -shared -fPIC -ldl -lpthread
ln -sfn libibverbs.so.1 "$B/libibverbs.so"
"${CC:-gcc}" -O1 -Wall -Wextra -fPIC -shared -o "$B/sysfs_spoof.so" "$EXP3/sysfs_spoof.c" -ldl

# The namespace is where the illusion is assembled.  Nothing here writes to the
# host: every change disappears when the process exits.
exec unshare -m -r bash -c '
set -euo pipefail
# defaults, so an unset/empty argument can never abort the namespace before a
# single rank starts (it did once, with set -u: "line 3: $1: unbound variable").
W="${1:?}"; B="${2:?}"; VIEWS="${3:?}"; HERE="${4:?}"
RANKS="${5:-2}"; DEVS="${6:-}"; OUT="${7:?}"
mount --bind "$VIEWS/devices" /sys/bus/pci/devices
# the real card must not be reachable through its own sysfs path either
mkdir -p "$VIEWS/empty"
# Hiding the device directory is NOT enough: its PARENT still lists the name in
# readdir, and NCCL derives the bus number from directory names without opening
# any file (measured: every API traced at zero calls, 21 file opens, no PCI ones).
# So the bridge directory is shadowed too.
for real in /sys/devices/pci*/*/0000:01:00.0; do
    [ -e "$real" ] || continue
    mount --bind "$VIEWS/empty" "$real" || true
    # present OUR devices where the parent used to list the physical one: the
    # listing itself is the identity source, so it must be ours, not absent.
    mount --bind "$VIEWS/devices" "$(dirname "$real")" || true
done
mount --bind "$VIEWS/gpus" /proc/driver/nvidia/gpus

# cudart: torch has NEEDED libcudart.so.13 and its RPATH outranks
# LD_LIBRARY_PATH, so the shim must OCCUPY that file name.  The real library is
# kept as a soname-rewritten copy: a copy that keeps the soname is what glibc
# hands to a by-name dlopen, and that is how the real runtime answered after the
# mount was already in place.
WHEEL=$(python3 -c "import glob;print(sorted(glob.glob(\"/home/*/pi-research-lab/lib/python3*/site-packages/nvidia/cu*/lib/libcudart.so.13\"))[-1])")
# The ranks need torch AND the wheel NCCL; the queue PATH is not the lab venv
# (measured: "No module named torch" from a queued job whose python3 was
# /usr/bin/python3).  The interpreter is DERIVED from the wheel path this run
# already requires, so there is one source of truth for the environment.
# The venv root is the part BEFORE /lib/pythonX.Y in the wheel path -- a
# glob for bin/python3 under the venv found nothing (the venv has no
# lib/python3*/bin), so derive it from the file this run already locates.
LAB_PY=$(python3 -c "import glob;w=sorted(glob.glob(\"/home/*/pi-research-lab/lib/python3*/site-packages/nvidia/cu*/lib/libcudart.so.13\"))[-1];print(w.split(\"/lib/python\")[0]+\"/bin/python3\")")
"$LAB_PY" -c "import torch" || { echo "lab python $LAB_PY cannot import torch"; exit 1; }
export S2VC_PYTHON="$LAB_PY"
echo "lab python: $LAB_PY"
cp -f "$WHEEL" "$B/libcudart-real.so.13"
python3 - "$B/libcudart-real.so.13" <<PY
import sys
p = sys.argv[1]; b = open(p, "rb").read()
old, new = b"libcudart.so.13\x00", b"libcudart-real1\x00"
assert len(old) == len(new)
if b.count(old):
    open(p, "wb").write(b.replace(old, new, 1))
PY
mount --bind "$B/libcudart.so.13" "$WHEEL"

# libcuda: same trap.  Our own forwarders load the real driver, whose soname is
# libcuda.so.1, so a later dlopen("libcuda.so.1") returns the REAL driver.
REAL_CUDA=$(readlink -f /usr/lib/libcuda.so.1)
cp -f "$REAL_CUDA" "$B/libcuda-real.so.1"
python3 - "$B/libcuda-real.so.1" <<PY
import sys
p = sys.argv[1]; b = open(p, "rb").read()
old, new = b"libcuda.so.1\x00", b"libcuda-real\x00"
assert len(old) == len(new)
if b.count(old):
    open(p, "wb").write(b.replace(old, new, 1))
PY
mount --bind "$B/libcuda.so.1" "$REAL_CUDA"

# libnvidia-ml: the SAME trap a third time, and the one that actually held the
# physical bus id.  Our NVML forwarders dlopen the real library to forward the
# calls we do not model; its soname is libnvidia-ml.so.1, so any later
# dlopen("libnvidia-ml.so.1") -- NCCL does exactly that -- returns the REAL NVML,
# which enumerates the physical card.  Measured: /proc/self/maps in the rank
# process contained BOTH our shim and /usr/lib/libnvidia-ml.so.615.78.08.
REAL_NVML=$(readlink -f /usr/lib/libnvidia-ml.so.1)
cp -f "$REAL_NVML" "$B/libnvidia-ml-real.so.1"
python3 - "$B/libnvidia-ml-real.so.1" <<PY
import sys
p = sys.argv[1]; b = open(p, "rb").read()
old, new = b"libnvidia-ml.so.1\x00", b"libnvidia-ml-real\x00"
assert len(old) == len(new)
if b.count(old):
    open(p, "wb").write(b.replace(old, new, 1))
PY
mount --bind "$B/libnvidia-ml.so.1" "$REAL_NVML"
export NVML_REAL_LIB="$B/libnvidia-ml-real.so.1"
echo "nvml: $REAL_NVML -> our shim"

# The topology XML we generate is a DOCUMENT of the model, not the input NCCL
# is asked to trust: with NCCL_TOPO_FILE set, NCCL stops detecting and this
# configuration breaks the graph ("ring 0 does not loop back to start"), with
# the REAL dump as well as ours.  So it stays off by default and is written to
# this run log dir for comparison.
python3 "$HERE/gen_topo_xml.py" "$B" "$OUT/logs/topo_ours.xml"
if [ "${USE_TOPO_FILE:-0}" = "1" ]; then
    export NCCL_TOPO_FILE="$OUT/logs/topo_ours.xml"
fi
export CUDA_REAL_LIB="$B/libcudart-real.so.13"
export VDEV_REAL_CUDA="$B/libcuda-real.so.1"
export LD_LIBRARY_PATH="$B${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# sysfs_spoof.c must come first: it is what turns the per-rank fake IB tree into
# the /sys/class/infiniband path NCCL reads.
# libcuda-vdev is deliberately NOT preloaded.  Measured (jobs 20261128t063612,
# 20261128t070637, 20261128t071710, 20261128t072553): putting the modelled
# driver in the global scope does put our attribute answers on the CUDA path, but
# the runtime then rejects the modelled PCI bus with
# cudaErrorSoftwareValidityNotEstablished, and torch init fails.  With the real
# bus forwarded by BOTH surfaces the same binary initialises and NCCL reports
# the physical bus id.  The modelled bus is a runtime-refused value, so the
# driver surface stays out of the preload and identity is carried by the node
# layer (UTS hostname, sysfs/NVML views, IB tree) instead.
export LD_PRELOAD="$B/sysfs_spoof.so:$B/libnvidia-ml.so.1:$B/libcudart-vdev.so.1"
# identity disagreements must be VISIBLE: the shims print every PCI lookup
# they are asked about, with the value, when this is set.
export VDEV_DEBUG_PCI=${VDEV_DEBUG_PCI:-1} VDEV_FALLBACK_BUSID=${VDEV_FALLBACK_BUSID:-1} VDEV_DEBUG_ATTR=${VDEV_DEBUG_ATTR:-1}
echo "namespace: $(ls /sys/bus/pci/devices | wc -l) pci devices, $(ls /proc/driver/nvidia/gpus | wc -l) proc gpus"
# The metrics schema requires a gate citation, and the generator cannot NAME the
# gate it will be judged by: metrics.json is written by the run, the run precedes
# the commit, and the commit precedes the gate.  So the default is the schema
# DECLARED-UNVERIFIABLE form (marker + handle token + delta listing), with the
# reason measured rather than blank: scripts/check_gate_citations.py accepts it
# as UNVERIFIABLE and would mark a missing token INVALID (this file used to ship
# exactly that, and the stage went red for it on 2026-11-28).  A caller that has
# the gate may pass the real citation in.  NOTE: no apostrophes anywhere inside
# this single-quoted script -- one closed the quote and cost two runs already.
export S2VC_GATE_CITATION="${S2VC_GATE_CITATION:-UNVERIFIABLE FOR THIS TIP: handle none, this metrics.json is written by the run that measures and the gate for the submitted tip does not exist yet; delta none: run.sh cannot name the tip it will be committed under}"
export S2VC_OUT="$OUT"
# the live IB view must not be the committed artifact (see present.py:IB_VIEWS)
export S2VC_IB_VIEWS="${S2VC_IB_VIEWS:-$VIEWS/ib}"
mkdir -p "$S2VC_IB_VIEWS"

# output.log is the transcript of THIS invocation: blocker 1 was that the
# committed transcript came from a different run.
exec python3 "$HERE/present.py" "$RANKS" "$DEVS" 2>&1 | tee "$OUT/output.log"
' bash "$W" "$B" "$VIEWS" "$HERE" "$RANKS" "$DEVS" "$OUT"
