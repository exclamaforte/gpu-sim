#!/usr/bin/env bash
# gpu-sim-n7tp rework, item (3): run ONE flag-OFF workload in ONE tree.
#
# The workload is 9pa0's 1:1 ARM (both its sizes, small 1 MiB x 10 iters and
# large 16 MiB x 3 iters, 8 ranks) -- the same workload the acceptance job ran,
# except that GPUSIM_WIRE_ACCOUNTING is stripped from the environment with
# `env -u` rather than set.  Everything the workload writes is left in OUT:
#
#   OUT/run/                  RUN_DIR (counters-*.json, rings/, *-rank*.log, specs/, ...)
#   OUT/stdout.log            the workload's own stdout+stderr
#   OUT/exit_code             run.sh's exit status
#   OUT/tree.json             git HEAD / cleanliness / hashes of the code under test
#   OUT/command.txt           the exact command line, with the flag-stripping visible
#
# The flag is ABSENT in the child environment: `env -u` removes it even if the
# submitting shell has it exported.  This script deliberately does not assert
# the run "passed" -- a failed arm is a finding, recorded through exit_code.
set -euo pipefail

OUT=${1:?usage: one.sh OUT_DIR}
TREE=${TREE:?TREE must name the tree whose code is under test}
ARM=${ARM:-1to1}

mkdir -p "$OUT"
RUN_DIR="$OUT/run"
rm -rf "$RUN_DIR"

python3 - "$TREE" "$OUT/tree.json" <<'PY'
import hashlib, json, os, subprocess, sys
tree, out = sys.argv[1], sys.argv[2]
def sh(*a):
    return subprocess.run(a, cwd=tree, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE).stdout.strip()
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
files = ["experiments/gpu-sim-7q3w.3/ibverbs_shim.c",
         "experiments/gpu-sim-7q3w.3/ibverbs_ring.inc",
         "experiments/gpu-sim-9pa0/run.sh",
         "experiments/gpu-sim-9pa0/specs.py"]
json.dump({
    "tree": tree,
    "head": sh("git", "rev-parse", "HEAD"),
    "branch": sh("git", "rev-parse", "--abbrev-ref", "HEAD"),
    "dirty": sh("git", "status", "--porcelain"),
    "sha256": {p: sha(os.path.join(tree, p)) for p in files},
}, open(out, "w"), indent=2)
PY

cat > "$OUT/command.txt" <<EOF
cd $TREE && env -u GPUSIM_WIRE_ACCOUNTING -u GPUSIM_WIRE_ACCOUNTING_OUT \\
  GPUSIM_DEVICE_RUN=1 ARM=$ARM RUN_DIR=$RUN_DIR bash experiments/gpu-sim-9pa0/run.sh
EOF

set +e
( cd "$TREE" && env -u GPUSIM_WIRE_ACCOUNTING -u GPUSIM_WIRE_ACCOUNTING_OUT \
    GPUSIM_DEVICE_RUN=1 ARM="$ARM" RUN_DIR="$RUN_DIR" \
    bash experiments/gpu-sim-9pa0/run.sh ) > "$OUT/stdout.log" 2>&1
rc=$?
set -e
printf '%s\n' "$rc" > "$OUT/exit_code"
# the flag is ABSENT in the same environment the workload ran in, and the
# workload wrote no accounting file: the two lines below are the evidence.
env -u GPUSIM_WIRE_ACCOUNTING -u GPUSIM_WIRE_ACCOUNTING_OUT \
    GPUSIM_DEVICE_RUN=1 ARM="$ARM" RUN_DIR="$RUN_DIR" \
    bash -c 'env | grep -E "^(GPUSIM|FAKEIB)" | sort' > "$OUT/env.txt" || true
find "$OUT" \( -name '*.jsonl' -o -name '*wire*' \) -printf '%P\n' \
    > "$OUT/extra_outputs.txt" 2>/dev/null || true

echo "flagoff-one: tree=$TREE head=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["head"])' "$OUT/tree.json") arm=$ARM rc=$rc out=$OUT"
exit 0
