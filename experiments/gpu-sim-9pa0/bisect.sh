#!/usr/bin/env bash
# gpu-sim-9pa0: attribute the NCCL-init segfault by MEASUREMENT, in ONE GPU job (each iteration costs a queue
# wait, so the four combinations run back to back here).
#
#   20261203t221227 8 ranks -> segfault | 20261203t225327 2 ranks -> segfault  => not the rank count
#   the suspects are the two things this harness ADDS to the validated 7q3w.5 arm: the per-pair table
#   (FAKEIB_LINK_TABLE -> the shim's new charge path) and NCCL_TOPO_DUMP_FILE.
set -uo pipefail
ROOT=${GPU_SIM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
# injp: THIS artifact's dir (the COPY the staleness stage runs in);
# ROOT stays the tree, for src/ and the landed siblings.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fail=0
for combo in "1 1" "1 0" "0 1" "0 0"; do
    set -- $combo
    table=$1; topo=$2
    run="$ROOT/.lab/tmp/build-9pa0/bisect-${table}${topo}-$(date +%H%M%S)"
    echo "=== BISECT link_table=$table topo_dump=$topo (run dir $run) ==="
    LINK_TABLE=$table TOPO_DUMP=$topo RUN_DIR=$run N=2 ITERS=1 \
        BYTES_SMALL=262144 BYTES_LARGE=262144 \
        bash "$EXP/run.sh" >"$run.log" 2>&1
    rc=$?
    if grep -q "9PA0 ARM DONE" "$run.log"; then
        echo "BISECT link_table=$table topo_dump=$topo: COMPLETED"
    else
        echo "BISECT link_table=$table topo_dump=$topo: FAILED rc=$rc"
        grep -E "Segmentation fault|9PA0 RUN FAIL" "$run.log" | head -3
        fail=$((fail+1))
    fi
done
echo "BISECT SUMMARY: $((4-fail))/4 combinations completed"
exit $(( fail ? 1 : 0 ))
