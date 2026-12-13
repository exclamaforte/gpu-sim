"""d47g: a STALE shim's legacy /dev/shm name must not survive fg_fab_unlink.

Measured 2026-12-03: libfakenccl.so predated the change that appends the owner
pid to a fabric segment name. A test that CREATED via the stale shim
(/dev/shm/gpusim-<rid>) and UNLINKED via the current fabric library
(/gpusim-<rid>-<ppid>) removed a name that did not exist, so each sample leaked
604 MB until /dev/shm filled and the suite died with SIGBUS.

The fix has two halves; this file pins the library half:
  * fg_fab_unlink() also unlinks the LEGACY unsuffixed name when the run id
    carries no pid, so a stale shim's segments are reclaimed instead of leaking;
  * the current suffixed name is still the one it removes first.
The test half (build-if-STALE) lives in tests/test_3v6d3_nccl_enforce.py.
"""
import ctypes
import os
import subprocess
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIB = REPO / "libfakegpu.so"
SHM = Path("/dev/shm")


@pytest.fixture(scope="module", autouse=True)
def _fresh_shims():
    # d47g: the library under test must be built from the sources on disk; a
    # reused worktree is exactly where the stale-shim poisoning happened.
    if subprocess.run(["make", "-q", "all"], cwd=str(REPO)).returncode != 0:
        subprocess.run(["make", "all"], cwd=str(REPO), check=True)


@pytest.fixture
def fabric():
    lib = ctypes.CDLL(str(LIB))
    lib.fg_fab_unlink.argtypes = [ctypes.c_char_p]
    lib.fg_fab_unlink.restype = None
    lib.fg_fab_resolve_name.restype = ctypes.c_char_p
    lib.fg_fab_resolve_name.argtypes = [ctypes.c_char_p]
    return lib


def _rid():
    # d47g rework: the tail MUST NOT be able to read as an owner pid.  An 8-char hex
    # tail is all digits with probability (10/16)**8 = 2.3%, and fg_trailing_pid()
    # would then treat it as one, take the verbatim-name branch and skip the legacy
    # unlink this file exists to pin -- a ~2% flake in the arm the ledger row binds.
    return "d47g-%d-x%s" % (os.getpid(), uuid.uuid4().hex[:8])


def _seg(name):
    """The /dev/shm path of a shm NAME ("/gpusim-...")."""
    return SHM / name.lstrip("/")


def test_a_legacy_unsuffixed_segment_is_unlinked(fabric):
    # what a STALE shim would have created for this run id
    rid = _rid()
    legacy = _seg("/gpusim-%s" % rid)
    legacy.write_bytes(b"legacy segment")
    try:
        fabric.fg_fab_unlink(rid.encode())
        assert not legacy.exists(), (
            "the legacy segment survived fg_fab_unlink; a stale shim would leak "
            "it (d47g: 604 MB per sample)")
    finally:
        legacy.unlink(missing_ok=True)


def test_the_current_suffixed_segment_is_still_unlinked(fabric):
    rid = _rid()
    name = fabric.fg_fab_resolve_name(rid.encode()).decode()
    assert name == "/gpusim-%s-%d" % (rid, os.getppid()) or name.startswith(
        "/gpusim-%s-" % rid), name
    seg = _seg(name)
    seg.write_bytes(b"current segment")
    try:
        fabric.fg_fab_unlink(rid.encode())
        assert not seg.exists(), "the current segment was not unlinked"
    finally:
        seg.unlink(missing_ok=True)


def test_an_absent_legacy_name_is_a_quiet_noop(fabric):
    # ENOENT is the normal case on every call; it must not raise, and it must not INVENT a
    # segment: the prefix must be unchanged before and after, twice.
    rid = _rid()
    before = sorted(p.name for p in SHM.glob("gpusim-%s*" % rid))
    fabric.fg_fab_unlink(rid.encode())          # nothing exists for this id
    fabric.fg_fab_unlink(rid.encode())          # and a second call is equally quiet
    after = sorted(p.name for p in SHM.glob("gpusim-%s*" % rid))
    assert after == before == [], (
        "an unlink for an absent name created or left segments: %r -> %r" % (before, after))


def test_a_pid_carrying_run_id_has_no_unsuffixed_spelling(fabric):
    # when the id already ends in a pid, shm_name() uses it verbatim: there is
    # no second legacy name to remove, and the unlink must not invent one.
    rid = "d47g-pid-%d" % os.getpid()
    seg = _seg("/gpusim-%s" % rid)
    seg.write_bytes(b"this IS the current segment")
    try:
        fabric.fg_fab_unlink(rid.encode())
        assert not seg.exists(), "the segment was not unlinked"
    finally:
        seg.unlink(missing_ok=True)
