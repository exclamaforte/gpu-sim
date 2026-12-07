#!/usr/bin/env bash
# gpu-sim-qseq: reproduce the plant and run every arm of the rule.
# CPU-only. Writes only under .lab/tmp (QSEQ_OUT overrides), never /tmp.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=""
export QSEQ_OUT="${QSEQ_OUT:-$PWD/.lab/tmp/qseq-plant}"
python3 experiments/gpu-sim-qseq/plants.py --write
python3 -m pytest tests/test_qseq_delta_claim.py tests/test_check_gate_citations.py \
    tests/test_dliz_gate_citations.py -q
echo "--- the checker on this tree (what the gate stage reports) ---"
python3 scripts/check_gate_citations.py | tail -1
