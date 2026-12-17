#!/usr/bin/env bash
# gpu-sim-1fl2: the fabric-band paragraph quotes the LANDED bbx5 record.
#
# check_numbers.py verifies every decimal in the paragraph occurs in
# experiments/gpu-sim-bbx5/metrics.json at the quoted precision and that no
# pre-bbx5 claim survives; the section-0 gate is then run because this edit
# touches the same document (it must stay green).
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$EXP/../.." && pwd)"
cd "$ROOT"
fail() { echo "1FL2 FAIL: $*" >&2; exit 1; }

echo "record sha256: $(sha256sum experiments/gpu-sim-bbx5/metrics.json | cut -d' ' -f1)"
python3 "$EXP/check_numbers.py" || fail "the paragraph does not quote the landed record (see above)"
python3 scripts/check_docs_model_numbers.py 2>&1 | grep -E "^OK: every decimal|^FAIL|^RETRACTED" \
    | sed 's/^/docs-model gate: /' || fail "the section-0 gate is red"
