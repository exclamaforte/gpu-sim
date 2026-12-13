"""gpu-sim-a51h: a trailing number is an owner claim only if it can BE a pid.

The naming contract (gpu-sim-64tp) decides "the run id already ends in an owner pid" by SHAPE.
fg_trailing_pid() accepted any trailing -<digits> that fits 0x7fffffff, so a producer whose hex
suffix happened to be numeric (experiments/gpu-sim-hqxw/measure.py: uuid4().hex[:10], all digits
in 0.91% of runs) was accepted as already-owned, the fabric wrote /gpusim-<rid> with NO owner, and
both reapers read the tail as a pid -- deleting a LIVE segment once the age guard passed.

The bound is the kernel's own ceiling, /proc/sys/kernel/pid_max, in all three readers:
  * src/fakegpu_fabric.c: fg_trailing_pid()  (the naming decision),
  * scripts/shm_names.py: trailing_owner()    (sweeper, preflight, reaper),
  * scripts/check_append_only.py: the land gate's _shm_state(), through that same parser.
A suffix above pid_max cannot be an owner, so the fabric appends one (the name becomes readable
and correct) and a pid-less segment of that shape stays "unknown" and is KEPT -- which is the
defensive rule both parsers already promise.
"""
import ctypes
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))

import check_append_only as walk          # noqa: E402
import check_shm_leaks as sweeper         # noqa: E402
import shm_names                          # noqa: E402

LIB = REPO / "libfakegpu.so"


@pytest.fixture(scope="module", autouse=True)
def _fresh_shims():
    """The naming contract under test lives in the LIBRARY: build it from the sources on disk.

    Without this the arms ask a previously built libfakegpu.so, so a source-level mutation
    (scripts/fs2y_mutations.d/a51h_pid_max_bound.py rewrites fg_trailing_pid's comparison) would
    be measured against stale bytes and the bound arm could not red.  `make -q` is the staleness
    question; a non-zero answer means "rebuild", which is exactly what a plant needs.
    """
    if subprocess.run(["make", "-q", "all"], cwd=str(REPO)).returncode != 0:
        subprocess.run(["make", "all"], cwd=str(REPO), check=True, capture_output=True)
# The bead's producer shape: a ten-hex-char tail that is ALL DIGITS.  The value must sit in the
# HAZARD WINDOW -- above pid_max (no such pid can exist) and BELOW 0x7fffffff (so the old bound,
# which is what a plant restores, would accept it).  A value above INT_MAX would be rejected by
# both bounds and the arm could not tell them apart.
ABOVE = 1500000000          # pid_max (4194304) < ABOVE < 0x7fffffff (2147483647)
HEX_ALL_DIGITS = "1500000000"


def _lib():
    assert LIB.exists(), "build libfakegpu.so first (make libfakegpu.so); the naming contract " \
                         "under test lives in it"
    lib = ctypes.CDLL(str(LIB))
    lib.fg_fab_resolve_name.restype = ctypes.c_char_p
    lib.fg_fab_resolve_name.argtypes = [ctypes.c_char_p]
    return lib


def _fabric_name(run_id, owner):
    """The name the FABRIC chooses for `run_id` owned by `owner` -- asked, not modelled."""
    lib = _lib()
    old = os.environ.get("GPUSIM_OWNER_PID")
    os.environ["GPUSIM_OWNER_PID"] = str(owner)
    try:
        return lib.fg_fab_resolve_name(run_id.encode()).decode().lstrip("/")
    finally:
        if old is None:
            os.environ.pop("GPUSIM_OWNER_PID", None)
        else:
            os.environ["GPUSIM_OWNER_PID"] = old


def _dead_pid():
    p = subprocess.Popen(["/bin/true"])
    p.wait(timeout=10)
    return p.pid


def test_the_fabric_appends_an_owner_to_a_numeric_tail_above_pid_max():
    """The hazard itself: a hex tail that reads as a number must NOT be taken as the owner.

    Before a51h the fabric formatted /gpusim-hqxw-x-9999999999 at this input -- a name whose
    tail claimed an owner that cannot exist as a pid, so a LIVE job's segment looked dead.
    """
    assert shm_names.pid_max() < ABOVE, "this host's pid_max is above the fixture value"
    owner = os.getpid()
    run_id = "a51h-%s" % HEX_ALL_DIGITS
    name = _fabric_name(run_id, owner)
    assert name == "gpusim-a51h-%s-%d" % (HEX_ALL_DIGITS, owner), (
        "the fabric accepted a tail above pid_max as the owner: %r" % name)


def test_a_real_pid_tail_is_still_taken_verbatim():
    """The ga1b contract this bead must not break: a tail that CAN be a pid is the owner."""
    owner = os.getpid()
    run_id = "a51h-%d" % owner
    name = _fabric_name(run_id, 1)
    assert name == "gpusim-a51h-%d" % owner, (
        "a genuine owner-pid tail was overridden: %r" % name)


def test_the_shared_parser_rejects_a_tail_above_pid_max():
    assert shm_names.trailing_owner("gpusim-hqxw-x-%s" % HEX_ALL_DIGITS) is None
    assert shm_names.trailing_owner("gpusim-hqxw-x-%d" % os.getpid()) == os.getpid()
    # and the sweeper, which re-exports the parser, answers with it
    assert sweeper.parse_owner("gpusim-hqxw-x-%s" % HEX_ALL_DIGITS) is None


def test_the_land_gate_keeps_a_segment_whose_tail_cannot_be_a_pid(tmp_path):
    """The land gate is the third reader; it must call such a name unknown and KEEP it."""
    name = "gpusim-hqxw-x-%s" % HEX_ALL_DIGITS
    (tmp_path / name).write_bytes(b"z" * 24)
    state = walk._shm_state(tmp_path)
    assert [e["name"] for e in state["stale"]] == [], (
        "a tail above pid_max was read as a dead owner: %r" % state["stale"])
    entry = [e for e in state["segments"] if e["name"] == name][0]
    assert entry["pid"] is None and entry["alive"] is None, entry


def test_the_sweeper_does_not_reap_a_segment_whose_tail_cannot_be_a_pid(tmp_path):
    name = "gpusim-hqxw-x-%s" % HEX_ALL_DIGITS
    seg = tmp_path / name
    seg.write_bytes(b"z" * 24)
    run = subprocess.run([sys.executable, str(SCRIPTS / "check_shm_leaks.py"),
                          "--dir", str(tmp_path), "--strict", "--reap", "--older-than", "0"],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert seg.exists() is True, "an unreadable tail is not a licence to delete a segment"


def test_a_dead_owner_below_pid_max_is_still_a_leak(tmp_path):
    """The bound must not weaken the fix it bounds: a real dead owner is still reaped."""
    owner = _dead_pid()
    assert owner <= shm_names.pid_max()
    name = "gpusim-a51h-x-%d" % owner
    (tmp_path / name).write_bytes(b"y" * 40)
    state = walk._shm_state(tmp_path)
    assert [e["name"] for e in state["stale"]] == [name], state
