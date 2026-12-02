"""gpu-sim-ueel: a rank that overruns must leave NOTHING behind -- no process, no segment.

The failure this pins, measured 2026-11-30: nine `allreduce_test_size` processes, spawned by this
repo's hqxw collective test, ran for 11 h 40 m after their parent died -- 942 MiB of VRAM each
(9.2 GiB total, 100% util at 106 W: spin-wait) and 19 `/dev/shm/gpusim-hqxw-4mib-*` segments
(1.8 GB) left unowned. The processes survived because `p.wait(timeout=...)` raises and kills
nothing; the segments survived because the "leave nothing behind" loop was a stub that unlinked
nothing.

These tests are CPU-ONLY on purpose. The teardown is the subject, so the ranks are replaced by a
small script that creates the segment it would create and then hangs; the real ranks only add a
GPU. It also means this check can run in every suite without a queue job -- the device time is
spent where the device is the subject, not here.
"""
import atexit
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_RANKS = ROOT / "experiments" / "gpu-sim-hqxw" / "run_ranks.py"

pytestmark = pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="no /dev/shm on this host")


def _fake_rank(tmp, segment=True, hang=True, body_extra=""):
    """A stand-in rank: makes the shm name the fabric would make, then hangs (or exits at once)."""
    script = tmp / "fake_rank.sh"
    script.write_text(
        "#!/bin/sh\n"
        'RID="$GPUSIM_RUN_ID"\n'
        + ('touch "/dev/shm/gpusim-$RID-$$"\n' if segment else "")
        + ("sleep 120\n" if hang else "")
        + body_extra
        + "exit 0\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def _segments(run_id):
    return sorted(Path("/dev/shm").glob("gpusim-%s*" % run_id))


def _run(tmp, run_id, bin_, timeout):
    trace = tmp / "tr"
    return subprocess.run(
        [sys.executable, str(RUN_RANKS), "--bin", str(bin_), "--uid", str(tmp / "uid"),
         "--size-bytes", "4194304", "--trace", str(trace), "--log", str(trace),
         "--timeout", str(timeout), "--env", "GPUSIM_RUN_ID=%s" % run_id],
        capture_output=True, text=True, timeout=300)


def test_an_overrunning_rank_leaves_no_process_and_no_segment(tmp_path):
    """The measured failure: the parent gives up, the children keep running and keep their segment."""
    run_id = "ueel-hang-%d" % os.getpid()
    for p in _segments(run_id):
        p.unlink(missing_ok=True)
    # The mutant this row plants (ueel_segment_reap) legitimately leaves the ranks' segments behind, and the
    # START cleanup above is pid-scoped, so a run that fails cannot remove what it just made. Reap this run's
    # own rid on the way out as well -- on every path, including a failed assertion (reviewer's note on the
    # append-only walk, which had accumulated 2 zero-byte gpusim-ueel-hang-* names per replay).
    atexit.register(lambda rid=run_id: [q.unlink(missing_ok=True) for q in _segments(rid)])
    bin_ = _fake_rank(tmp_path)
    t0 = time.time()
    r = _run(tmp_path, run_id, bin_, timeout=3)
    elapsed = time.time() - t0
    assert r.returncode == 2, "run_ranks must return its OWN bound code (2), not a queue code: %r" % r
    assert elapsed < 60, "the run waited %.1fs for a bound of 3s" % elapsed
    assert _segments(run_id) == [], "the killed ranks' segments were left in /dev/shm"
    # and the ranks themselves: every pid run_ranks spawned must be gone
    assert "every rank group was killed" in (r.stderr + r.stdout)
    assert _no_stray_fake_ranks(tmp_path), "a fake rank survived the teardown"


def _no_stray_fake_ranks(tmp_path):
    """Count processes that RUN the fake rank, in-process.

    Not `pgrep -f <path>`: the spawn guard reads command text and cannot tell a lookup from a spawn,
    and pgrep matches the SHELL whose command line contains the pattern (measured: it reported a stray
    with nothing running). Walk /proc and look at argv[0]/argv[1] only.
    """
    needle = str(tmp_path / "fake_rank.sh")
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            argv = [a.decode("utf-8", "replace")
                    for a in (proc / "cmdline").read_bytes().split(b"\0") if a]
        except OSError:
            continue
        if any(a == needle for a in argv[:2]):
            return False
    return True


def test_a_clean_exit_also_leaves_no_segment(tmp_path):
    """allreduce_test_size ends in _exit(0), which skips the library's atexit unlink (gpu-sim-k4k9).

    So a SUCCESSFUL run leaves the segment just as a killed one does; the harness must remove both.
    """
    run_id = "ueel-clean-%d" % os.getpid()
    for p in _segments(run_id):
        p.unlink(missing_ok=True)
    bin_ = _fake_rank(tmp_path, hang=False)
    r = _run(tmp_path, run_id, bin_, timeout=30)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert _segments(run_id) == [], "a clean run left its segment behind (the _exit(0) path)"


def test_a_segment_this_run_does_not_own_is_reported_and_kept(tmp_path):
    """The safety half: an unattributable name must never be removed by this code path."""
    run_id = "ueel-foreign-%d" % os.getpid()
    foreign = Path("/dev/shm/gpusim-%s-999999" % run_id)   # a pid this run never spawned
    foreign.write_text("not ours")
    try:
        r = _run(tmp_path, run_id, _fake_rank(tmp_path, segment=False, hang=False), timeout=30)
        assert r.returncode == 0, (r.stdout, r.stderr)
        assert foreign.exists(), "run_ranks removed a segment it could not attribute to its ranks"
        assert "NOT removed" in r.stderr, r.stderr
    finally:
        foreign.unlink(missing_ok=True)
