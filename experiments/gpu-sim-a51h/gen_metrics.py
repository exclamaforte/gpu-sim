#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-a51h -- every number COMPUTED by asking the three readers.

The claim: a trailing number is an owner claim only if it can BE a pid (/proc/sys/kernel/pid_max),
not merely fit 0x7fffffff, in the fabric's namer, in the tree's shared parser and in the land gate.
A producer whose hex run-id tail is numeric (hqxw: uuid4().hex[:10], all digits in 0.91% of runs)
used to be accepted as already-owned, get a name with NO owner, and both reapers read the tail as
a pid -- deleting a LIVE segment once the age guard passed.

Measured, none asserted by hand:
  * the a51h arms (the fabric's decision on both sides of the bound, the shared parser, the land
    gate, the sweeper, and the dead-owner-below-max case that must stay a leak);
  * the two files the bound must not weaken (tests/test_ga1b_shm_ownership.py and
    tests/test_p3cu_b1_b4.py) stay green;
  * the fabric's naming decision asked DIRECTLY (not modelled) for both inputs.
`--write` rewrites metrics.json; run.sh byte-compares it against the committed bytes.
"""
import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# gpu-sim-uei5 shape: ART is THIS script's directory (the staleness stage's COPY writes the
# copy's record), ROOT is the tree at home and in a copy.
ART = Path(__file__).resolve().parent
ROOT = ART.parents[1]
A51H_TESTS = ROOT / "tests" / "test_a51h_pid_max_bounds.py"
KEPT_TESTS = (ROOT / "tests" / "test_ga1b_shm_ownership.py",
              ROOT / "tests" / "test_p3cu_b1_b4.py")
LIB = ROOT / "libfakegpu.so"
A51H_FLOOR = 6
KEPT_FLOOR = 15
# gpu-sim-1fi2: the probe must sit in the HAZARD WINDOW -- above the kernel's pid_max
# (so the fixed fabric appends an owner) and BELOW the old 0x7fffffff bound
# (2147483647), so the pre-fix code would accept it as an already-owned numeric tail
# and append NO owner. Above both bounds (the old 9999999999) the field cannot tell
# the fix from its parent. All-digits hex10 shape.
ABOVE = 1500000000

sys.path.insert(0, str(ROOT / "scripts"))
import shm_names                            # noqa: E402
import check_append_only as walk            # noqa: E402
import check_shm_leaks as sweeper           # noqa: E402


def build_if_stale():
    if subprocess.run(["make", "-q", "all"], cwd=str(ROOT)).returncode != 0:
        subprocess.run(["make", "all"], cwd=str(ROOT), check=True, capture_output=True)


def pytest_count(paths, floor, label):
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin:/usr/local/bin",
           "HOME": str(Path.home()), "TMPDIR": os.environ.get("TMPDIR", "/tmp")}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header",
                          "-p", "no:cacheprovider", *[str(p) for p in paths]],
                         cwd=str(ROOT), env=env, capture_output=True, text=True)
    tail = (run.stdout or run.stderr).strip().splitlines()[-1] if (run.stdout or run.stderr) else ""
    print("a51h: pytest %s -> %s" % (label, tail))
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("a51h: %s does not pass, so nothing below is measured" % label)
    counts = re.findall(r"(\d+) passed", run.stdout or "")
    if not counts or int(counts[-1]) < floor:
        raise SystemExit("a51h: %s ran %s passing tests, below the committed floor of %d -- if "
                         "the suite legitimately shrank, lower the floor in this commit"
                         % (label, counts[-1] if counts else "no", floor))
    return int(counts[-1])


def fabric_decision(run_id, owner):
    lib = ctypes.CDLL(str(LIB))
    lib.fg_fab_resolve_name.restype = ctypes.c_char_p
    lib.fg_fab_resolve_name.argtypes = [ctypes.c_char_p]
    old = os.environ.get("GPUSIM_OWNER_PID")
    os.environ["GPUSIM_OWNER_PID"] = str(owner)
    try:
        return lib.fg_fab_resolve_name(run_id.encode()).decode().lstrip("/")
    finally:
        if old is None:
            os.environ.pop("GPUSIM_OWNER_PID", None)
        else:
            os.environ["GPUSIM_OWNER_PID"] = old


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json in place (the mode measure.json declares)")
    args = ap.parse_args(argv)

    build_if_stale()
    a51h_passed = pytest_count([A51H_TESTS], A51H_FLOOR, "the a51h arms")
    kept_passed = pytest_count(list(KEPT_TESTS), KEPT_FLOOR, "the files the bound must not weaken")
    if not (shm_names.pid_max() < ABOVE < 0x7fffffff):
        raise SystemExit(
            "a51h: ABOVE %d is not in the hazard window (pid_max=%d, old bound=0x7fffffff)"
            % (ABOVE, shm_names.pid_max()))

    owner = os.getpid()
    above = fabric_decision("a51h-%d" % ABOVE, owner)
    verbatim = fabric_decision("a51h-%d" % owner, owner)
    print("a51h: fabric name for a tail above pid_max: %s" % above)
    print("a51h: fabric name for a real pid tail:      %s" % verbatim)
    if above != "gpusim-a51h-%d-%d" % (ABOVE, owner):
        raise SystemExit("a51h: the fabric accepted a tail above pid_max as the owner (%r)" % above)
    if verbatim != "gpusim-a51h-%d" % owner:
        raise SystemExit("a51h: the fabric overrode a genuine owner-pid tail (%r)" % verbatim)

    tail_above = "gpusim-hqxw-x-%d" % ABOVE
    parser_none = shm_names.trailing_owner(tail_above) is None
    sweeper_none = sweeper.parse_owner(tail_above) is None
    with tempfile.TemporaryDirectory() as d:
        Path(d, tail_above).write_bytes(b"z" * 24)
        state = walk._shm_state(d)
        gate_kept = state["stale"] == [] and state["segments"][0]["pid"] is None
    print("a51h: shared parser / sweeper / land gate keep the unknown tail: %s %s %s"
          % (parser_none, sweeper_none, gate_kept))
    if not (parser_none and sweeper_none and gate_kept):
        raise SystemExit("a51h: a reader still reads a tail above pid_max as an owner")

    metrics = {
        "bead": "gpu-sim-a51h",
        # gpu-sim-s2qj citation ratchet: a CPU-only repo check, no GPU job and no gate of its own.
        "gate": "none -- CPU-only repo check, no gate run",
        # Count of actual arms run: passing tests in tests/test_a51h_pid_max_bounds.py
        # measured by pytest above (gpu-sim-1fi2: was a hand-written 6).
        "arms_measured": a51h_passed,
        # gpu-sim-uei5 shape: committed floors in the record, live counts in the transcript.
        "a51h_tests_passed_floor": A51H_FLOOR,
        "a51h_tests_passed_floor_met": 1 if a51h_passed >= A51H_FLOOR else 0,
        "kept_green_tests_passed_floor": KEPT_FLOOR,
        "kept_green_tests_passed_floor_met": 1 if kept_passed >= KEPT_FLOOR else 0,
        "fabric_appends_owner_above_pid_max": 1,
        "fabric_keeps_a_real_pid_verbatim": 1,
        "shared_parser_rejects_above_pid_max": 1 if parser_none else 0,
        "sweeper_rejects_above_pid_max": 1 if sweeper_none else 0,
        "land_gate_keeps_unknown_tail": 1 if gate_kept else 0,
    }
    blob = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    target = ART / "metrics.json"
    if args.write:
        before = target.read_bytes() if target.exists() else None
        target.write_text(blob)
        print("a51h: metrics.json written; bytes %s"
              % ("unchanged" if before == blob.encode() else "CHANGED"))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
