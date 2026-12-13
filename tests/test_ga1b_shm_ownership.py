"""gpu-sim-ga1b: /dev/shm ownership has ONE convention, and every parser reads it.

Measured 2026-11-30 (gpu-sim-64tp review): 17 segments, 1.59 GiB of a 16 GiB tmpfs,
and 0 of them matched the parsers' trailing-pid pattern -- because the producers
wrote hex run ids (GPUSIM_RUN_ID=hqxw-4mib-<uuid4 hex10>) and the fabric formatted
"/gpusim-%s" from whatever it was given. Both consumers were therefore blind: 64tp's
sweeper called every one "unknown" and kept it, and p3cu's measure-before-blaming
called every one "not stale", so a REPO-caused leak was reported as host memory.

The fix that landed with 64tp put the contract on the producer side (the fabric
appends the owner pid when the run id ends in none). These arms do what the bead
asks and the earlier tests did not:

  * the MEASURED name shape, with the bead's own regression value, is reaped -- and
    the expected name is asserted against the FABRIC's own answer (fg_fab_resolve_name),
    never against a re-implementation of its rule in this file;
  * WHY THERE IS NO PRODUCER SCAN: the bead proposed one, and with the fix at the
    fabric layer it cannot fail -- shm_name() appends an owner for ANY run id, so every
    producer value yields a readable name and a scan would pass no matter what a new
    producer wrote. A test that cannot fail is not a test, so the falsifiable seam is the
    fabric's own answer (asked through fg_fab_resolve_name, never modelled here) plus
    both parsers reading it;
  * a name with no owner is still reported-and-kept by both (defensive, not a guess).
"""
import ctypes
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))

import check_append_only as walk          # noqa: E402
import check_shm_leaks as sweeper         # noqa: E402

LIB = REPO / "libfakegpu.so"
REGRESSION_RUN_ID = "hqxw-4mib-3e031b9c40"     # the measured producer value (uuid4().hex[:10])
def _lib():
    assert LIB.exists(), "build libfakegpu.so first (make libfakegpu.so); the naming " \
                         "contract under test lives in it"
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


def _sweep(directory, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / "check_shm_leaks.py"),
                           "--dir", str(directory), *args],
                          capture_output=True, text=True, timeout=60)


def test_the_measured_name_is_reaped_by_the_sweeper(tmp_path):
    """gpu-sim-ga1b acceptance (a), with the bead's own regression value."""
    owner = _dead_pid()
    name = _fabric_name(REGRESSION_RUN_ID, owner)
    assert name == "gpusim-hqxw-4mib-3e031b9c40-%d" % owner, \
        "the fabric and the bead disagree about the name: %r" % name
    seg = tmp_path / name
    seg.write_bytes(b"x" * 8)
    strict = _sweep(tmp_path, "--strict")
    assert strict.returncode == 1, strict.stdout + strict.stderr
    assert "LEAK %s" % name in strict.stdout, strict.stdout
    reap = _sweep(tmp_path, "--reap", "--older-than", "0")
    assert reap.returncode == 0, reap.stdout + reap.stderr
    assert "reaped %s" % name in reap.stdout, reap.stdout
    assert seg.exists() is False, "the sweeper named the leak and left it on disk"


def test_the_same_name_is_stale_for_p3cus_parser(tmp_path):
    """gpu-sim-ga1b acceptance (b): the land gate's parser must FAIL on it, not defer."""
    owner = _dead_pid()
    name = _fabric_name(REGRESSION_RUN_ID, owner)
    (tmp_path / name).write_bytes(b"y" * 40)
    state = walk._shm_state(tmp_path)
    assert [e["name"] for e in state["stale"]] == [name], state
    assert state["stale_bytes"] == 40
    assert "DEAD owner" in walk._shm_summary(state)


def test_a_pid_less_name_is_unknown_and_kept_by_both_parsers(tmp_path):
    """The defensive rule, for names this repo no longer creates: report, never guess."""
    name = "gpusim-%s" % REGRESSION_RUN_ID      # the OLD fabric's shape, hand-written
    assert sweeper.parse_owner(name) is None
    # gpu-sim-a51h: the land gate reads owners through scripts/shm_names.py now, so the
    # question is asked of the shared parser (the same answer SHM_NAME_RE gave).
    assert walk.trailing_owner(name) is None
    seg = tmp_path / name
    seg.write_bytes(b"z" * 24)
    strict = _sweep(tmp_path, "--strict", "--reap", "--older-than", "0")
    assert strict.returncode == 0, strict.stdout + strict.stderr
    assert seg.exists() is True, "an unreadable name is not a licence to delete it"
    assert walk._shm_state(tmp_path)["stale"] == [], \
        "a pid-less name must not be called this repo's leak"
