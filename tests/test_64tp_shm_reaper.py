"""gpu-sim-64tp: the sweeper's rule -- dead owners are leaks, live owners are somebody's job.

`scripts/check_shm_leaks.py` is the tool the fabric's init-time reaper mirrors and the one a
preflight can call. These tests pin the rule that makes it safe to run against the real /dev/shm:
reap a dead owner, never touch a live one, respect the age guard, and leave names it cannot read.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "check_shm_leaks.py"


def _dead_pid():
    p = subprocess.Popen(["/bin/true"])
    p.wait(timeout=10)
    return p.pid


def _run(directory, *args):
    return subprocess.run([sys.executable, str(SCRIPT), "--dir", str(directory), *args],
                          capture_output=True, text=True, timeout=60)


def test_a_dead_owners_segment_is_reported_and_reaped(tmp_path):
    seg = tmp_path / ("gpusim-probe-%d" % _dead_pid())
    seg.write_bytes(b"x" * 16)
    r = _run(tmp_path, "--strict")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "LEAK %s" % seg.name in r.stdout
    r = _run(tmp_path, "--reap", "--older-than", "0")
    assert r.returncode == 0, r.stderr
    assert "reaped %s" % seg.name in r.stdout
    assert seg.exists() is False, "the sweeper reported the leak and then left it on disk"


def test_a_live_owners_segment_is_not_reported(tmp_path):
    seg = tmp_path / ("gpusim-probe-%d" % os.getpid())
    seg.write_bytes(b"x" * 16)
    r = _run(tmp_path, "--strict")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "LEAK" not in r.stdout
    r = _run(tmp_path, "--reap", "--older-than", "0")
    assert seg.exists() is True, "reaping a LIVE owner's segment would corrupt a running job"
    assert "segments=1 live=1 dead=0 unknown=0" in r.stdout


def test_the_age_guard_keeps_a_young_dead_segment(tmp_path):
    seg = tmp_path / ("gpusim-probe-%d" % _dead_pid())
    seg.write_bytes(b"x")
    r = _run(tmp_path, "--reap", "--older-than", "3600")
    assert seg.exists() is True, "a young segment was reaped: fork->attach would be a race"
    assert "reaped" not in r.stdout


def test_a_name_without_a_pid_is_reported_unknown_and_kept(tmp_path):
    """A DEFENSIVE rule, not a shape this repo's producer can make any more (gpu-sim-ga1b).

    The fabric now appends an owner to a pid-less run id, so every name it creates ends in "-<pid>";
    this fixture exists so the sweeper keeps its promise about names it cannot read -- report, never
    guess. The real-name test below is the one that covers the producer.
    """
    seg = tmp_path / "gpusim-nopidhere"
    seg.write_bytes(b"x")
    r = _run(tmp_path, "--strict", "--reap", "--older-than", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert seg.exists() is True, "an unreadable name is not a licence to delete it"
    assert "unknown=1" in r.stdout


def test_the_sweeper_reaps_a_name_the_fabric_made():
    """The contract end to end, with no hand-written name anywhere (gpu-sim-ga1b).

    A child attaches to a PID-LESS run id while GPUSIM_OWNER_PID names a launcher that has exited --
    the state every one of the 170 real leaks was in. The sweeper must recognise the name the FABRIC
    chose (not one this test invented), call it a leak, and reap it.
    """
    tag = "64tp-realname"
    d = subprocess.Popen(["/bin/true"])
    d.wait(timeout=10)
    dead = d.pid
    code = (
        "import ctypes, sys;"
        "lib = ctypes.CDLL(sys.argv[1]);"
        "lib.fg_fab_attach.restype = ctypes.c_void_p;"
        "lib.fg_fab_attach.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int,"
        " ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int)];"
        "lib.fg_fab_name.restype = ctypes.c_char_p;"
        "lib.fg_fab_name.argtypes = [ctypes.c_void_p];"
        "e = ctypes.c_int(0);"
        "f = lib.fg_fab_attach(sys.argv[2].encode(), 1, 0, 1, 10**10, ctypes.byref(e));"
        "print(lib.fg_fab_name(f).decode(), flush=True);"
        "sys.exit(0 if f else 3)"
    )
    env = dict(os.environ, GPUSIM_OWNER_PID=str(dead))
    # Hold the child open and kill it: a clean exit would run the atexit unlink, and this test is
    # about a run that never got that far (a SIGKILL is how the 170 real segments were left).
    child = subprocess.Popen([sys.executable, "-c", code, str(REPO / "libfakegpu.so"), tag],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    name = ""
    while True:
        line = child.stdout.readline()
        if not line:
            break
        name = line.strip().lstrip("/")
        break
    if not name:
        err = child.communicate(timeout=30)[1]
        raise AssertionError("the child never named a segment: %r" % err)
    child.kill()
    child.wait(timeout=30)
    seg = Path("/dev/shm") / name
    try:
        assert name.endswith("-%d" % dead), "the fabric did not carry the owner into the name: %r" % name
        assert (seg.exists(), seg.stat().st_size) == (True, 75505664), "not a real fabric segment"
        strict = _run(Path("/dev/shm"), "--strict", "--prefix", tag)
        assert "LEAK %s" % name in strict.stdout, strict.stdout + strict.stderr
        reap = _run(Path("/dev/shm"), "--reap", "--older-than", "0", "--prefix", tag)
        assert "reaped %s" % name in reap.stdout, reap.stdout + reap.stderr
        assert seg.exists() is False, "the sweeper left a name the fabric itself created"
    finally:
        try:
            seg.unlink()
        except OSError:
            pass


def test_the_real_dev_shm_is_clean_after_the_fabric_tests():
    """The invariant on this box: no dead owner's segment anywhere in /dev/shm."""
    r = subprocess.run([sys.executable, str(SCRIPT), "--strict"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, "a dead run's segment is holding /dev/shm:\n" + r.stdout + r.stderr
