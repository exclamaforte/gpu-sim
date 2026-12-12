#!/bin/bash
# gpu-sim-d47g verification.
#
# 1. the shims are covered by the CONTENT freshness check (ask 1: already done
#    by gpu-sim-ffcc; this shows it names all three).
# 2. test_3v6d3 now builds if STALE, not if absent (ask 2).
# 3. fg_fab_unlink removes a stale shim's LEGACY unsuffixed segment name (ask 3),
#    including the explicit demonstration that the current resolved-name unlink
#    ALONE leaves the legacy segment behind (the measured leak).
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-python3}
TMPDIR=$("$PY" scripts/gate_tmpdir.py); export TMPDIR

echo "== 1. every preload shim is freshness-checked by content =="
"$PY" scripts/check_libfakegpu_fresh.py

echo
echo "== 2+3 arms (the new legacy-unlink file + the build-if-stale test file) =="
"$PY" -m pytest tests/test_d47g_legacy_unlink.py -q -p no:cacheprovider
"$PY" -m pytest tests/test_3v6d3_nccl_enforce.py -q -p no:cacheprovider

echo
echo "== 3b. the OLD behaviour leaks; the fixed unlink reclaims =="
"$PY" - <<'PY'
import ctypes, os, uuid
from pathlib import Path
REPO = Path(".").resolve()
lib = ctypes.CDLL(str(REPO / "libfakegpu.so"))
lib.fg_fab_unlink.argtypes = [ctypes.c_char_p]
lib.fg_fab_resolve_name.restype = ctypes.c_char_p
lib.fg_fab_resolve_name.argtypes = [ctypes.c_char_p]
rid = "d47g-demo-%d-%s" % (os.getpid(), uuid.uuid4().hex[:8])
legacy = Path("/dev/shm") / ("gpusim-" + rid)
resolved = lib.fg_fab_resolve_name(rid.encode()).decode()
legacy.write_bytes(b"segment a STALE shim would have created")
print("legacy name the stale shim used:  /dev/shm/gpusim-%s" % rid)
print("name the current library resolves: %s" % resolved)
# PRE-FIX unlink: only the resolved name (what the library did before d47g)
try:
    (Path("/dev/shm") / resolved.lstrip("/")).unlink()
except FileNotFoundError:
    pass
print("after the pre-fix resolved-name unlink, legacy exists:", legacy.exists())
lib.fg_fab_unlink(rid.encode())
print("after fg_fab_unlink (d47g), legacy exists:", legacy.exists())
legacy.unlink(missing_ok=True)
PY
