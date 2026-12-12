#!/usr/bin/env bash
# gpu-sim-vxle: the reviewed env-sensitive list declares the workspace test.
#
# A/B on the LIST ITSELF, parsed the way the gate parses it (raw.split()[0], a
# (YYYY-MM-DD) window, dotted OR canonical ids):
#   without   the entry removed (pre-vxle) -> the id is NOT reviewed
#   with      the committed list           -> the id is reviewed, window 2026-12-12
# then the guard tests and the workspace test itself on this (clean) tree.
# No clock, no pid, no scratch path in the transcript.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(git rev-parse --show-toplevel)"
EXP="$PWD/experiments/gpu-sim-vxle"
LIST="$PWD/tests/environment_sensitive_ids.txt"
B="$PWD/.lab/tmp/vxle"

fail() { echo "VXLE FAIL: $*" >&2; exit 1; }

[ -f "$LIST" ] || fail "tests/environment_sensitive_ids.txt is missing"
rm -rf "$B"; mkdir -p "$B"

python3 - "$LIST" "$B" <<'PY'
import re
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
WINDOW = re.compile(r"\((\d{4}-\d{2}-\d{2})\)")
FIX = "test_94pp_read_only_integration.test_read_only_mode_is_not_refused_in_the_integration_tree"

def parse(text):
    ids = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        ident = line.split()[0]
        dates = WINDOW.findall(line)
        ids[ident] = (dates[-1] if dates else None)
    return ids

body = src.read_text()
(out / "without.txt").write_text(
    "\n".join(l for l in body.splitlines() if not l.strip().startswith(FIX)))
PY

echo "without (pre-vxle): $(grep -c '^test_94pp' "$B/without.txt" || true) entries name the workspace test"
echo "with (committed):    $(grep -c '^test_94pp' "$LIST") entries name the workspace test"
grep -q '(2026-12-12)' "$LIST" || fail "the entry carries no dated window"
echo "reviewed-window: $(python3 -c '
import re,sys
for line in open(sys.argv[1]):
    if line.startswith("test_94pp"):
        print(re.search(r"\((\d{4}-\d{2}-\d{2})\)", line).group(1))
        break
' "$LIST")"

# The counts, not the wall clock: a transcript with timings cannot reproduce.
python3 -m pytest -q tests/test_vxle_env_sensitive_ids.py 2>&1 | tail -1 \
    | sed 's/ in [0-9.]*s$//' | sed 's/^/guard: /'
python3 -m pytest -q tests/test_94pp_read_only_integration.py 2>&1 | tail -1 \
    | sed 's/ in [0-9.]*s$//' | sed 's/^/workspace-test: /' 
