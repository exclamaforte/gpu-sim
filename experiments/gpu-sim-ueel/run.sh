#!/usr/bin/env bash
# gpu-sim-ueel: a rank that overruns must leave NOTHING behind -- no process, no /dev/shm segment.
#   run.sh            verify    run.sh --measure   the same, recorded into output.log + metrics.json
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WT="$(cd "$HERE/../.." && pwd)"
cd "$WT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mode="${1:-}"
if [ "$mode" = "--measure" ]; then exec > >(tee "$HERE/output.log") 2>&1; fi

echo "== A: the teardown tests (CPU-only: the ranks are a script that makes the segment and hangs)"
python3 -m pytest tests/test_ueel_rank_teardown.py -q -p no:cacheprovider 2>&1 | tail -1

echo "== B: the measured defect, reproduced: fake ranks that overrun a 3 s bound"
RID="ueel-art-$$"
BIN=.lab/tmp/ueel_fake_rank.sh
mkdir -p .lab/tmp
printf '#!/bin/sh\ntouch "/dev/shm/gpusim-$GPUSIM_RUN_ID-$$"\nsleep 120\n' > "$BIN"
chmod +x "$BIN"
echo "segments_before=$(ls /dev/shm | grep -c "gpusim-$RID" || true)"
set +e
python3 experiments/gpu-sim-hqxw/run_ranks.py --bin "$BIN" --uid .lab/tmp/ueel_uid \
  --size-bytes 4194304 --trace .lab/tmp/ueel_tr --log .lab/tmp/ueel_tr --timeout 3 \
  --env "GPUSIM_RUN_ID=$RID" > .lab/tmp/ueel_hang.log 2>&1
echo "hang_rc=$?"
set -e
echo "stray_procs=$(python3 experiments/gpu-sim-ueel/scan_ranks.py "$BIN")"
echo "segments_after=$(ls /dev/shm | grep -c "gpusim-$RID" || true)"
echo "teardown_said=$(grep -c 'every rank group was killed' .lab/tmp/ueel_hang.log || true)"

echo "== C: one REAL collective through gpqueue (the subject this bead's acceptance names)"
BIN_C=experiments/gpu-sim-m3d.8/build/allreduce_test_size
echo "segments_before_c=$(ls /dev/shm 2>/dev/null | grep -c '^gpusim-hqxw' || true)"
echo "procs_before_c=$(python3 experiments/gpu-sim-ueel/scan_ranks.py "$BIN_C")"
python3 -m pytest tests/test_hqxw_link_table.py -q -p no:cacheprovider -k four_mib 2>&1 | tail -1
echo "procs_after_c=$(python3 experiments/gpu-sim-ueel/scan_ranks.py "$BIN_C")"
echo "segments_after_c=$(ls /dev/shm 2>/dev/null | grep -c '^gpusim-hqxw' || true)"
echo "newest_queue_job=$(ls -t "$HOME/.local/state/gpqueue/jobs" 2>/dev/null | head -1)"
echo "pre_existing_leftovers_note=six segments from the 2026-11-29 runs were reaped AFTER an owner check (no live allreduce_test_size process, fuser silent); the counts above are this run's, and the test also asserts its own rid is empty"

if [ "$mode" = "--measure" ]; then python3 "$HERE/make_metrics.py" --write; else python3 "$HERE/make_metrics.py" --verify; fi
