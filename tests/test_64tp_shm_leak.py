"""gpu-sim-64tp: a killed run must not be able to fill /dev/shm for the next one.

Measured before this test existed: every process killed between `fg_fab_attach()` and its
`shm_unlink()` leaves a 75,505,664-byte `/dev/shm/gpusim-<run_id>` segment behind, because neither
SIGKILL nor SIGSEGV can run a handler. 170 such segments filled a 16 GiB tmpfs to 80%, and the next
attach died in its `memset` with SIGBUS -- which read as "host memory pressure" for a day.

These tests are the leak detector: they spawn real children against the real library, kill them in
the ways that leak, and assert on what /dev/shm holds afterwards. A reaper that stops working fails
them by assertion; vigilance would not.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIB = REPO / "libfakegpu.so"
SHM = Path(os.environ.get("GPUSIM_SHM_DIR") or "/dev/shm")

# A child that attaches under "<tag>-<its own pid>" and then either holds or exits. Its own pid in
# the name is the convention the reaper keys on, so the parent can predict the segment's path from
# the child's pid.
CHILD = r'''
import ctypes, os, sys, time
lib = ctypes.CDLL(sys.argv[1])
lib.fg_fab_attach.restype = ctypes.c_void_p
lib.fg_fab_attach.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int,
                              ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int)]
lib.fg_fab_name.restype = ctypes.c_char_p
lib.fg_fab_name.argtypes = [ctypes.c_void_p]
# ga1b: the run id is PID-LESS and the name is READ BACK from the producer. A hand-written
# "tag-<pid>" tests the test, not the fabric: it would keep passing if the producer stopped
# appending an owner, which is the defect this file exists to catch.
run_id = sys.argv[2]
print("RUNID %s" % run_id, flush=True)
err = ctypes.c_int(0)
f = lib.fg_fab_attach(run_id.encode(), 1, 0, 1, 10_000_000_000, ctypes.byref(err))
if not f or err.value != 0:
    print("ATTACH-FAILED %d" % err.value, flush=True)
    sys.exit(3)
print("SEGNAME %s" % lib.fg_fab_name(f).decode(), flush=True)
print("ATTACHED", flush=True)
if len(sys.argv) > 3 and sys.argv[3] == "exit":
    sys.exit(0)
while True:
    time.sleep(0.05)
'''


def _dead_pid():
    """A pid that is provably gone: the owner of a run that ended, as the reaper sees it."""
    d = subprocess.Popen(["/bin/true"])
    d.wait(timeout=10)
    return d.pid


def _env(min_age=None, owner_pid=None):
    env = dict(os.environ)
    if min_age is not None:
        env["GPUSIM_REAP_MIN_AGE_S"] = str(min_age)
    if owner_pid is not None:
        env["GPUSIM_OWNER_PID"] = str(owner_pid)
    return env


def _spawn(tag, mode="hold", min_age=None, timeout=30.0, owner_pid=None):
    """Start a child that attaches to a PID-LESS run id; return (proc, the name the FABRIC made).

    The name comes from `fg_fab_name()`, not from this file: a hand-written "gpusim-<tag>-<pid>"
    would keep passing if the producer stopped appending an owner (gpu-sim-ga1b).
    """
    p = subprocess.Popen([sys.executable, "-c", CHILD, str(LIB), tag, mode],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         env=_env(min_age, owner_pid))
    deadline = time.time() + timeout
    seg = None
    while time.time() < deadline:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith("SEGNAME "):
            seg = SHM / line.split(None, 1)[1].strip().lstrip("/")
        if line.startswith("ATTACHED"):
            if seg is None:
                pytest.fail("the child attached but the fabric returned no name")
            return p, seg
        if line.startswith("ATTACH-FAILED"):
            break
    out, err = p.communicate(timeout=5)
    pytest.fail("child did not attach: rc=%s out=%r err=%r" % (p.returncode, out, err))


def _attach_once(tag, min_age, owner_pid=None):
    """Run one attach-and-exit in its own process: the reaper runs once per process."""
    p = subprocess.run([sys.executable, "-c", CHILD, str(LIB), tag, "exit"],
                       capture_output=True, text=True, env=_env(min_age, owner_pid), timeout=60)
    assert p.returncode == 0, p.stderr


def _kill(p, sig=None):
    """Kill ONE child this test started. `Popen.kill()` is SIGKILL without spelling it, which is the
    form the fleet-kill lint allows a test to use: a test may kill its own child, never a fleet."""
    if p.poll() is None:
        if sig is None:
            p.kill()
        else:
            p.send_signal(sig)
    p.wait(timeout=30)


@pytest.fixture
def owned():
    """Segments these tests create are removed even when an assertion fires."""
    paths = []
    yield paths
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def test_a_killed_run_leaves_a_segment_and_the_next_attach_reaps_it(owned):
    """THE LEAK, measured: kill a run, see the file, prove the next attach removes it."""
    # The owner is the run's launcher, and a killed rank whose launcher is STILL ALIVE is not a
    # leak the reaper may touch -- so the run has to be over. GPUSIM_OWNER_PID names a launcher that
    # has provably exited, which is exactly the state the 170 real leaks were in.
    owner = _dead_pid()
    p, seg = _spawn("64tp-killed", owner_pid=owner)
    owned.append(seg)
    _kill(p)
    assert seg.exists() is True, "a SIGKILLed run must leave its segment (the defect)"
    _attach_once("64tp-reaper", 0)
    assert seg.exists() is False, "the next attach must reclaim a dead owner's segment"


def test_a_live_owners_segment_is_never_reaped(owned):
    """The reaper must not be a glob delete: a running run's segment survives."""
    p, seg = _spawn("64tp-live")
    owned.append(seg)
    try:
        assert seg.exists() is True
        _attach_once("64tp-reaper", 0)
        # 75,505,664 B is the measured leak size: the real fabric segment, not a fixture
        assert (seg.exists(), seg.stat().st_size) == (True, 75505664), \
            "reaping a LIVE owner's segment would corrupt that run"
    finally:
        _kill(p)


def test_the_age_guard_keeps_a_young_dead_segment(owned):
    """A dead pid alone is not enough: a segment younger than the guard is left alone."""
    # A REAL segment from the producer, with a dead owner and a young file: the two conditions the
    # guard has to weigh. Nothing here is hand-written -- the name and the size are the fabric's.
    dead = _dead_pid()
    p, seg = _spawn("64tp-young", owner_pid=dead)
    owned.append(seg)
    size_before = seg.stat().st_size
    _kill(p)
    _attach_once("64tp-ageguard", 3600)
    assert (seg.exists(), seg.stat().st_size) == (True, size_before), \
        "age guard ignored: a just-killed run's segment was reaped on the spot"


def test_sigterm_unlinks_the_segment(owned):
    """The handler path: a launcher's SIGTERM must not leak."""
    p, seg = _spawn("64tp-term")
    owned.append(seg)
    _kill(p, signal.SIGTERM)
    assert seg.exists() is False, "SIGTERM left the segment behind"


def test_a_clean_exit_unlinks_the_segment(owned):
    """The atexit path."""
    p, seg = _spawn("64tp-exit", mode="exit")
    owned.append(seg)
    p.wait(timeout=30)
    assert seg.exists() is False, "atexit path left the segment behind"


SMALL_SHM = r'''
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.fg_fab_attach.restype = ctypes.c_void_p
lib.fg_fab_attach.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int,
                              ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int)]
err = ctypes.c_int(0)
f = lib.fg_fab_attach(b"64tp-small", 1, 0, 1, 10_000_000_000, ctypes.byref(err))
print("ATTACH-RETURNED", bool(f), err.value)
'''


def test_a_full_dev_shm_is_REFUSED_not_a_SIGBUS(owned):
    """Measure before blaming, at the point of failure.

    With an 8 MB tmpfs in a private mount namespace (the host's /dev/shm is untouched), the attach
    must return FG_FAB_ENOMEM with a message, NOT die in its memset with SIGBUS. Before this
    change the same command printed 'Fatal Python error: Bus error' and took the whole suite with it.
    """
    import shutil
    if shutil.which("unshare") is None:
        pytest.skip("unshare not available")
    import shlex
    script = "mount -t tmpfs -o size=8M tmpfs /dev/shm && exec %s -c %s %s" % (
        shlex.quote(sys.executable), shlex.quote(SMALL_SHM), shlex.quote(str(LIB)))
    p = subprocess.run(["unshare", "-rm", "bash", "-c", script],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
    assert "Fatal Python error" not in p.stderr, p.stderr
    assert "Bus error" not in p.stderr, p.stderr
    assert "refusing instead of dying on SIGBUS" in p.stderr, p.stderr
    assert "ATTACH-RETURNED False 6" in p.stdout, (p.stdout, p.stderr)
    assert "bytes free but this segment needs" in p.stderr, p.stderr
