#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-d47g -- every number COMPUTED by running the arms and the library.

The claim: a shim STALE relative to these sources (it predates the owner-pid suffix) creates
segments under /gpusim-<run_id>; the CURRENT library's fg_fab_unlink() used to remove only
/gpusim-<run_id>-<ppid>, so each sample leaked ~604 MB until /dev/shm filled and the suite died
with SIGBUS.  The fix reclaims the legacy spelling too when the run id carries no pid.

Three things are measured, none of them asserted by hand:
  1. the four arms in tests/test_d47g_legacy_unlink.py pass (the library half);
  2. the build-if-STALE half in tests/test_3v6d3_nccl_enforce.py still passes;
  3. the defect and its repair, one call wide: with the legacy segment on disk, the PRE-FIX
     resolved-name unlink leaves it behind and fg_fab_unlink() removes it.
`--write` rewrites metrics.json; run.sh byte-compares it against the committed bytes.
"""
import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

# gpu-sim-uei5: ART is THIS script's directory, not a canonical path under ROOT, so the
# staleness stage's COPY of the artifact writes the copy's record and never reaches into the
# real artifact.  ROOT is the tree at home and in a copy.
ART = Path(__file__).resolve().parent
ROOT = ART.parents[1]
TESTS = ROOT / "tests" / "test_d47g_legacy_unlink.py"
ENFORCE_TESTS = ROOT / "tests" / "test_3v6d3_nccl_enforce.py"
LIB = ROOT / "libfakegpu.so"
FLOOR = 4                 # the d47g arms; the live count stays in the transcript
ENFORCE_FLOOR = 6         # the 3v6d.3 file the build-if-STALE half lives in


def build_if_stale():
    if subprocess.run(["make", "-q", "all"], cwd=str(ROOT)).returncode != 0:
        subprocess.run(["make", "all"], cwd=str(ROOT), check=True, capture_output=True)


def pytest_count(path, floor, label):
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin:/usr/local/bin",
           "HOME": str(Path.home()), "TMPDIR": os.environ.get("TMPDIR", "/tmp")}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header",
                          "-p", "no:cacheprovider", str(path)],
                         cwd=str(ROOT), env=env, capture_output=True, text=True)
    tail = (run.stdout or run.stderr).strip().splitlines()[-1] if (run.stdout or run.stderr) else ""
    print("d47g: pytest %s -> %s" % (path.name, tail))
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("d47g: %s does not pass, so nothing below is measured" % label)
    counts = re.findall(r"(\d+) passed", run.stdout or "")
    if not counts or int(counts[-1]) < floor:
        raise SystemExit("d47g: %s ran %s passing tests, below the committed floor of %d -- if "
                         "the suite legitimately shrank, lower the floor in this commit"
                         % (label, counts[-1] if counts else "no", floor))
    return int(counts[-1])


def leak_probe():
    """The measured defect, one call wide.

    A stale shim would have created /gpusim-<rid>; the current library resolves
    /gpusim-<rid>-<ppid>.  Unlinking ONLY the resolved name (the pre-d47g behaviour) leaves the
    legacy segment behind, and fg_fab_unlink() then reclaims it.
    """
    lib = ctypes.CDLL(str(LIB))
    lib.fg_fab_unlink.argtypes = [ctypes.c_char_p]
    lib.fg_fab_unlink.restype = None
    lib.fg_fab_resolve_name.restype = ctypes.c_char_p
    lib.fg_fab_resolve_name.argtypes = [ctypes.c_char_p]
    rid = "d47g-metrics-%d-x%s" % (os.getpid(), uuid.uuid4().hex[:8])
    legacy = Path("/dev/shm") / ("gpusim-" + rid)
    resolved = lib.fg_fab_resolve_name(rid.encode()).decode()
    legacy.write_bytes(b"segment a STALE shim would have created")
    try:
        try:
            (Path("/dev/shm") / resolved.lstrip("/")).unlink()
        except FileNotFoundError:
            pass
        left_behind = legacy.exists()
        print("d47g: pre-fix resolved-name unlink (%s) left the legacy segment: %s"
              % (resolved.replace(rid, "<rid>"), left_behind))
        lib.fg_fab_unlink(rid.encode())
        reclaimed = not legacy.exists()
        print("d47g: after fg_fab_unlink the legacy segment is gone: %s" % reclaimed)
    finally:
        legacy.unlink(missing_ok=True)
    if not left_behind:
        raise SystemExit("d47g: the pre-fix unlink DID reclaim the legacy name; the defect this "
                         "record describes does not reproduce, so the fix proves nothing")
    if not reclaimed:
        raise SystemExit("d47g: fg_fab_unlink left the legacy segment; the leak is back")
    return left_behind, reclaimed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json in place (the mode measure.json declares)")
    args = ap.parse_args(argv)

    build_if_stale()
    # the counts are EVIDENCE, not record fields: they print to the transcript and the
    # record carries the committed floors (gpu-sim-uei5), so nothing is bound here.
    pytest_count(TESTS, FLOOR, "the d47g arms")
    pytest_count(ENFORCE_TESTS, ENFORCE_FLOOR, "the build-if-STALE file")
    left_behind, reclaimed = leak_probe()

    metrics = {
        "bead": "gpu-sim-d47g",
        # gpu-sim-s2qj citation ratchet: a CPU-only repo check, no GPU job and no gate of its own.
        "gate": "none -- CPU-only repo check, no gate run",
        "arms_measured": 4,
        # gpu-sim-uei5 shape: the committed floor is the record's input, the live count is in the
        # transcript, so a branch that adds a test does not move these bytes.
        "tests_passed_floor": FLOOR,
        "tests_passed_floor_met": 1,
        "enforce_tests_passed_floor": ENFORCE_FLOOR,
        "enforce_tests_passed_floor_met": 1,
        "pre_fix_unlink_left_the_legacy_segment": 1 if left_behind else 0,
        "legacy_segment_reclaimed": 1 if reclaimed else 0,
    }
    blob = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    target = ART / "metrics.json"
    if args.write:
        before = target.read_bytes() if target.exists() else None
        target.write_text(blob)
        print("d47g: metrics.json written; bytes %s"
              % ("unchanged" if before == blob.encode() else "CHANGED"))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
