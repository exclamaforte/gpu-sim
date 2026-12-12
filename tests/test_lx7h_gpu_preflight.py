"""gpu-sim-lx7h: gpu_run.sh's preflight reads the quantity that actually fails.

Measured 2026-12-07T05:10Z: `df -kP` reported 156,324,536 KiB (149 GiB) available
on a filesystem whose btrfs METADATA was 96.80% used (519-525 MiB free) and whose
writes were BLOCKING -- 16-17 processes in D state, the lab daemon blocked 4.2 h.
A GPU run started under that reading would hang on its own log write, which reads
like a hung job rather than a refused one.

The preflight now reads BOTH profiles and prints BOTH numbers on refusal, naming
which one tripped. The metadata floor is not re-guessed here: the extracted
function calls scripts/check_fs_headroom.py, whose 1.05 GiB free-metadata floor is
justified by measurement (0.512 GiB free was the rename() failure point; the lab
suite's peak is 0.542 GiB, so the floor is 1.054 GiB -- gpu-sim-cywp2/36ug).

The positive arm CONSTRUCTS the metadata-low condition instead of depending on
the host: it mkfs.btrfs's a small loopback image, mounts it (root mount, or
udisksctl when non-root), and fills metadata with xattrs until the real
scripts/check_fs_headroom.py refuses. A stubbed `df` then reports the incident's
149 GiB data-available, proving the refusal is the METADATA limb. The negative
control mounts a healthy 1.5 GiB loopback btrfs image and requires a real pass.
"""
import contextlib
import errno
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GPU_RUN = REPO / "scripts" / "gpu_run.sh"
HEADROOM = REPO / "scripts" / "check_fs_headroom.py"
INCIDENT_AVAIL_KIB = 156324536


def _extract_preflight():
    """The function's own lines, drift-guarded.

    A test that runs a COPY of the function must notice when the function moves:
    otherwise it measures a shape the script no longer has.
    """
    text = GPU_RUN.read_text()
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith("gpu_run_preflight() {"):
            start = i
            break
    assert start is not None, "gpu_run_preflight() is gone from scripts/gpu_run.sh"
    end = None
    for j in range(start + 1, len(lines)):
        if lines[j] == "}":
            end = j
            break
    assert end is not None, "gpu_run_preflight() has no closing brace"
    body = "\n".join(lines[start:end + 1])
    # The two halves of the fix, named so a revert cannot pass this test.
    assert "check_fs_headroom.py" in body, (
        "the preflight no longer consults scripts/check_fs_headroom.py: the btrfs "
        "metadata profile is unmeasured again")
    assert "METADATA profile tripped" in body and "DATA profile tripped" in body, (
        "the refusal no longer NAMES which quantity tripped")
    assert "1048576" in body, "the existing 1 GiB data floor is gone"
    return body


def _make_fake_df(tmp_path, avail_kb):
    """A `df` that reports exactly avail_kb on the data line, or no value."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    if avail_kb in (None, ""):
        script = (
            "#!/usr/bin/env bash\n"
            "echo 'Filesystem 1024-blocks Used Available Capacity Mounted on'\n")
    else:
        script = (
            "#!/usr/bin/env bash\n"
            "echo 'Filesystem 1024-blocks Used Available Capacity Mounted on'\n"
            "echo 'fake 999999999 1 %d 1%% /'\n" % avail_kb)
    df = bindir / "df"
    df.write_text(script)
    df.chmod(0o755)
    return bindir


def _run_preflight(tmp_path, env_extra=None, fake_df=None, target=None,
                   checker_text=None):
    """Run the extracted function in its own bash process."""
    script = tmp_path / "preflight.sh"
    script.write_text(_extract_preflight() + "\n")
    # The function resolves the checker from its OWN directory (the o4ke lesson).
    checker = tmp_path / "check_fs_headroom.py"
    if checker_text is None:
        shutil.copy(HEADROOM, checker)
    else:
        checker.write_text(checker_text)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    if fake_df is not None:
        bindir = _make_fake_df(tmp_path, fake_df)
        env["PATH"] = "%s:/usr/bin:/bin" % bindir
    if env_extra:
        env.update(env_extra)
    workdir = tmp_path / "work"
    workdir.mkdir(exist_ok=True)
    return subprocess.run(
        ["bash", "-c", 'source "$1"; gpu_run_preflight "$2"', "_", str(script),
         str(target or workdir)],
        capture_output=True, text=True, env=env, timeout=180)


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, **kw)


@contextlib.contextmanager
def _loopback_btrfs(tmp_path, size_mb):
    """Mount a fresh btrfs image made from this tree's own mkfs.btrfs.

    Root mounts directly; a non-root user goes through udisksctl (the same
    polkit-authorized loop mount desktop tools use). A non-root host with neither
    root nor udisksctl has no loopback btrfs path at all, so the arm skips with
    that condition (registered in tests/skip_allowlist.json) rather than
    pretending to construct the filesystem.
    """
    if shutil.which("mkfs.btrfs") is None or (
            os.geteuid() != 0 and shutil.which("udisksctl") is None):
        pytest.skip("loopback btrfs unavailable: mkfs.btrfs absent, or not root and no udisksctl")
    sd = tmp_path / f"lx7h-{size_mb}m"
    sd.mkdir()
    img = sd / "fs.img"
    with open(img, "wb") as f:
        f.truncate(size_mb * 1024 * 1024)
    # --rootdir gives the new fs a root owned by the caller, so the fill arm can
    # write into the udisks mount without root.
    rootdir = sd / "rootdir"
    rootdir.mkdir()
    mkfs = _run(["mkfs.btrfs", "-f", "--rootdir", str(rootdir), str(img)])
    assert mkfs.returncode == 0, "mkfs.btrfs failed: " + (mkfs.stderr or mkfs.stdout)[-1000:]

    dev = None
    mnt = None
    root_mount = os.geteuid() == 0
    try:
        if root_mount:
            r = _run(["losetup", "--find", "--show", str(img)])
            assert r.returncode == 0, r.stderr
            dev = r.stdout.strip()
            mnt = sd / "mnt"
            mnt.mkdir()
            r = _run(["mount", "-t", "btrfs", dev, str(mnt)])
            assert r.returncode == 0, "mount failed: " + r.stderr
        else:
            r = _run(["udisksctl", "loop-setup", "--file", str(img),
                      "--no-user-interaction"])
            assert r.returncode == 0 and " as /dev/loop" in r.stdout, (
                "udisksctl loop-setup failed: " + (r.stdout + r.stderr)[-1000:])
            m = re.search(r" as (/dev/loop\d+)", r.stdout)
            assert m, "no loop device in udisksctl output: " + r.stdout
            dev = m.group(1)
            mountpoint = ""
            for _ in range(80):
                f = _run(["findmnt", "-n", "-o", "TARGET", dev])
                if f.returncode == 0 and f.stdout.strip():
                    mountpoint = f.stdout.strip().splitlines()[0]
                    break
                time.sleep(0.1)
            if not mountpoint:
                r = _run(["udisksctl", "mount", "-b", dev,
                          "--no-user-interaction"])
                for _ in range(50):
                    f = _run(["findmnt", "-n", "-o", "TARGET", dev])
                    if f.returncode == 0 and f.stdout.strip():
                        mountpoint = f.stdout.strip().splitlines()[0]
                        break
                    time.sleep(0.1)
            assert mountpoint, "loopback btrfs did not mount: " + (r.stdout + r.stderr)
            mnt = Path(mountpoint)
        yield mnt, Path(dev)
    finally:
        if dev:
            if root_mount:
                if mnt:
                    _run(["umount", str(mnt)])
                _run(["losetup", "-d", dev])
            else:
                _run(["udisksctl", "unmount", "-b", dev, "--no-user-interaction"])
                for _ in range(50):
                    r = _run(["udisksctl", "loop-delete", "-b", dev,
                              "--no-user-interaction"])
                    if r.returncode == 0:
                        break
                    time.sleep(0.1)


def _fill_metadata_until_checker_refuses(mnt):
    """Fill a mounted btrfs image's metadata through real xattr writes."""
    fill = mnt / "lx7h-metadata-fill"
    fill.write_bytes(b"")
    value = b"v" * 8000
    idx = 0
    for idx in range(1, 40001):
        try:
            os.setxattr(fill, ("user.lx7h%05d" % idx).encode(), value)
        except OSError as exc:
            if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise
            break
        if idx % 250 == 0:
            r = _run(["python3", str(HEADROOM), "--path", str(mnt)])
            if r.returncode == 1:
                return idx
    r = _run(["python3", str(HEADROOM), "--path", str(mnt)])
    assert r.returncode == 1, (
        "the loopback metadata never reached the checker's failure band after "
        "%d xattrs; checker said: %s" % (idx, (r.stdout + r.stderr)[-600:]))
    return idx


def test_healthy_loopback_btrfs_path_passes_and_prints_both_numbers(tmp_path):
    """Negative control: a real, healthy btrfs path with df's data above 1 GiB passes."""
    with _loopback_btrfs(tmp_path, 1536) as (mnt, _dev):
        proc = _run_preflight(tmp_path, target=str(mnt))
        assert proc.returncode == 0, proc.stderr
        assert "preflight OK" in proc.stderr, proc.stderr
        m = re.search(r"data avail=(\d+) KiB", proc.stderr)
        assert m and int(m.group(1)) >= 1048576, proc.stderr
        assert "metadata profile:" in proc.stderr, proc.stderr
        assert "fs metadata headroom OK" in proc.stderr, proc.stderr
        assert "metadata " in proc.stderr, proc.stderr


def test_metadata_low_loopback_with_df_reporting_plenty_is_refused_naming_metadata(tmp_path):
    """Positive arm: a real btrfs image with metadata nearly full and df reporting
    the incident's 149 GiB must REFUSE and name METADATA while printing both numbers."""
    with _loopback_btrfs(tmp_path, 256) as (mnt, _dev):
        _fill_metadata_until_checker_refuses(mnt)
        # The real checker agrees this mounted image is in the metadata failure band
        # before the preflight sees it; only the DATA limb is stubbed (as the
        # incident's df did).
        assert _run([sys.executable, str(HEADROOM), "--path", str(mnt)]).returncode == 1
        proc = _run_preflight(tmp_path, fake_df=INCIDENT_AVAIL_KIB, target=str(mnt))
        assert proc.returncode == 2, proc.stderr
        out = proc.stderr
        assert "the METADATA profile tripped" in out, out
        assert "the DATA profile tripped" not in out, out
        assert "data profile    : avail=%d KiB" % INCIDENT_AVAIL_KIB in out, out
        assert "metadata profile: FS METADATA HEADROOM: FAIL" in out, out
        assert "metadata " in out and "free " in out, out


def test_a_data_shortfall_is_named_as_data_and_metadata_number_is_printed(tmp_path):
    with _loopback_btrfs(tmp_path, 1536) as (mnt, _dev):
        proc = _run_preflight(tmp_path, fake_df=100, target=str(mnt))
        assert proc.returncode == 2, proc.stderr
        assert "the DATA profile tripped" in proc.stderr, proc.stderr
        assert "the METADATA profile tripped" not in proc.stderr, proc.stderr
        assert "avail=100 KiB" in proc.stderr, proc.stderr
        # ... and the metadata number is still printed, so the reader sees both.
        assert "metadata profile:" in proc.stderr, proc.stderr
        assert "fs metadata headroom OK" in proc.stderr, proc.stderr


def test_an_unreadable_df_is_refused_as_data_not_silently_passed(tmp_path):
    with _loopback_btrfs(tmp_path, 1536) as (mnt, _dev):
        # A df that emits only its header leaves avail_kb empty: "could not
        # measure" must fail closed as a DATA shortfall, not pass silently.
        proc = _run_preflight(tmp_path, fake_df="", target=str(mnt))
        assert proc.returncode == 2, (proc.stdout, proc.stderr)
        assert "the DATA profile tripped" in proc.stderr, proc.stderr
        assert "avail=unknown KiB" in proc.stderr, proc.stderr
        assert "the METADATA profile tripped" not in proc.stderr, proc.stderr
        assert "metadata profile:" in proc.stderr, proc.stderr


def test_the_existing_one_gibibyte_data_floor_is_kept(tmp_path):
    # /dev/shm is tmpfs (the checker reports not btrfs and exits 0), so these arms
    # isolate the data floor itself.
    ok = _run_preflight(tmp_path, fake_df=1048576, target="/dev/shm")
    assert ok.returncode == 0, ok.stderr
    low = _run_preflight(tmp_path, fake_df=1048575, target="/dev/shm")
    assert low.returncode == 2, low.stderr
    assert "the DATA profile tripped" in low.stderr, low.stderr


def test_the_warm_but_writable_metadata_state_still_passes(tmp_path):
    # gpu-sim-cywp2: 92.5% used with 1.20 GiB free is a state where writes worked;
    # the preflight must follow the checker's rc, not re-refuse on the raw ratio.
    fake_checker = (
        "import sys\n"
        "print('fs metadata headroom OK: metadata 14.80 GiB/16.00 GiB = 92.5% "
        "(limit 97%), free 1.20 GiB (warm floor 1.05 GiB), device unallocated "
        "1.00 MiB.')\n"
        "sys.exit(0)\n")
    proc = _run_preflight(tmp_path, fake_df=INCIDENT_AVAIL_KIB,
                          checker_text=fake_checker)
    assert proc.returncode == 0, proc.stderr
    assert "preflight OK" in proc.stderr, proc.stderr
    assert "92.5%" in proc.stderr, proc.stderr


def test_an_unrunnable_metadata_checker_is_refused_with_both_lines(tmp_path):
    fake_checker = "import sys\nprint('boom', file=sys.stderr)\nsys.exit(2)\n"
    proc = _run_preflight(tmp_path, fake_df=INCIDENT_AVAIL_KIB,
                          checker_text=fake_checker)
    assert proc.returncode == 2, proc.stderr
    assert "could not run" in proc.stderr, proc.stderr
    assert "check_fs_headroom.py exited 2" in proc.stderr, proc.stderr
    assert "data profile    : avail=%d KiB" % INCIDENT_AVAIL_KIB in proc.stderr, proc.stderr
    assert "metadata profile: unavailable" in proc.stderr, proc.stderr
    # An unrunnable checker is not evidence that either quantity tripped.
    assert "the DATA profile tripped" not in proc.stderr, proc.stderr
    assert "the METADATA profile tripped" not in proc.stderr, proc.stderr


def test_the_checker_is_used_for_a_real_non_btrfs_target(tmp_path):
    """The function calls the real checker on a non-btrfs path (tmpfs /dev/shm)."""
    proc = _run_preflight(tmp_path, fake_df=INCIDENT_AVAIL_KIB, target="/dev/shm")
    assert proc.returncode == 0, proc.stderr
    assert "not btrfs" in proc.stderr, proc.stderr


def test_the_script_still_runs_the_preflight_before_parsing_arguments():
    """A preflight that is defined but not called is not a guard."""
    text = GPU_RUN.read_text()
    call = text.find('\ngpu_run_preflight "."')
    parse = text.find("while [ $# -gt 0 ]; do")
    assert call >= 0, "gpu_run.sh no longer calls gpu_run_preflight"
    assert parse >= 0 and call < parse, (
        "gpu_run_preflight is called AFTER argument parsing: a submit could reach "
        "the queue before the headroom check")
