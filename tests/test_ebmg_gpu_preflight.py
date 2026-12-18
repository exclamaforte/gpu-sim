"""gpu-sim-ebmg: gpu_run preflight distinguishes btrfs metadata N/A from unreadable.

Gap 1 (lx7h follow-up): scripts/check_fs_headroom.py deliberately treats an
unreadable btrfs metadata profile as a note (exit 0) for the gate, pinned by
tests/test_cywp_headroom.py.  scripts/gpu_run.sh mapped every checker exit 0 to
OK, so a btrfs filesystem whose metadata usage could not be read passed the GPU
preflight.  check_fs_headroom.py now has an opt-in
--require-readable-metadata that exits 3 (FAIL) for btrfs-with-unreadable-
metadata while leaving non-btrfs as the existing exit-0 metadata-N/A skip; the
GPU preflight opts in and fails closed on 3.

Gap 2: on a metadata refusal gpu_run.sh used to say "The remedy is the
checker's REMEDY text (needs root)" while printing only the checker's first
summary line.  The remedy list starts with user-space reclamation (reap gate
scratch, reap append-only worktrees, git worktree prune, remove leaked pytest
scratch) and only the final balance step requires root.  The preflight now
prints the checker's full output (including the remedy list) and its refusal
text points at those printed steps accurately.

The tests construct btrfs-like and non-btrfs filesystems with fake stat/btrfs
tools in PATH, so they need neither root nor a loopback mount and use the real
scripts/check_fs_headroom.py.
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GPU_RUN = REPO / "scripts" / "gpu_run.sh"
HEADROOM = REPO / "scripts" / "check_fs_headroom.py"
INCIDENT_AVAIL_KIB = 156324536


def _extract_preflight():
    """The function's own lines, drift-guarded."""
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
    assert "check_fs_headroom.py" in body, (
        "the preflight no longer consults scripts/check_fs_headroom.py")
    assert "--require-readable-metadata" in body, (
        "the preflight no longer opts in to the fail-closed unreadable-metadata "
        "classification (gpu-sim-ebmg)")
    assert '"$hrc" -eq 3' in body and "meta_kind=unreadable" in body, (
        "the preflight no longer handles the checker's unreadable-btrfs exit 3")
    assert "metadata detail" in body, (
        "the preflight no longer prints the checker's full remedy detail")
    assert "METADATA profile tripped" in body and "DATA profile tripped" in body, (
        "the refusal no longer NAMES which quantity tripped")
    assert "1048576" in body, "the existing 1 GiB data floor is gone"
    return body


def _run(cmd, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)


def _make_fake_bin(tmp_path, *, stat_fs, btrfs_mode,
                   avail_kb=INCIDENT_AVAIL_KIB):
    """Fake df + stat + btrfs so the real checker sees a chosen filesystem."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    df = bindir / "df"
    df.write_text(
        "#!/usr/bin/env bash\n"
        "echo 'Filesystem 1024-blocks Used Available Capacity Mounted on'\n"
        "echo 'fake 999999999 1 %d 1%% /'\n" % avail_kb)
    df.chmod(0o755)
    stat = bindir / "stat"
    stat.write_text("#!/usr/bin/env bash\necho %s\n" % stat_fs)
    stat.chmod(0o755)
    if btrfs_mode == "unreadable":
        body = (
            "#!/usr/bin/env bash\n"
            "echo 'ERROR: cannot read btrfs metadata: simulated unreadable profile' >&2\n"
            "exit 1\n")
    elif btrfs_mode == "metadata_full":
        body = (
            "#!/usr/bin/env bash\n"
            "if [ \"${1:-}\" = filesystem ] && [ \"${2:-}\" = df ]; then\n"
            "    echo 'Data, single: total=1073741824, used=1'\n"
            "    echo 'Metadata, DUP: total=10737418240, used=10659000000'\n"
            "    exit 0\n"
            "fi\n"
            "if [ \"${1:-}\" = filesystem ] && [ \"${2:-}\" = usage ]; then\n"
            "    echo 'Device unallocated: 1048576'\n"
            "    exit 0\n"
            "fi\n"
            "echo \"unexpected btrfs args: $*\" >&2\n"
            "exit 1\n")
    elif btrfs_mode == "must_not_run":
        body = (
            "#!/usr/bin/env bash\n"
            "echo 'btrfs should not be called on a non-btrfs path' >&2\n"
            "exit 99\n")
    else:
        raise ValueError("unknown btrfs_mode %r" % (btrfs_mode,))
    btrfs = bindir / "btrfs"
    btrfs.write_text(body)
    btrfs.chmod(0o755)
    return bindir


def _env(tmp_path, bindir):
    return {"PATH": "%s:/usr/bin:/bin" % bindir, "HOME": str(tmp_path)}


def _run_preflight(tmp_path, bindir, target):
    script = tmp_path / "preflight.sh"
    script.write_text(_extract_preflight() + "\n")
    checker = tmp_path / "check_fs_headroom.py"
    shutil.copy(HEADROOM, checker)
    return _run(
        ["bash", "-c", 'source "$1"; gpu_run_preflight "$2"', "_",
         str(script), str(target)],
        env=_env(tmp_path, bindir))


def test_unreadable_btrfs_metadata_is_refused_not_ok(tmp_path):
    """Gap 1: btrfs-with-unreadable-metadata fails closed; gate default stays note."""
    work = tmp_path / "work"
    work.mkdir()
    bindir = _make_fake_bin(tmp_path, stat_fs="btrfs", btrfs_mode="unreadable")
    env = _env(tmp_path, bindir)

    # Default checker semantics are unchanged for the gate (cywp pinned behavior).
    default = _run([sys.executable, str(HEADROOM), "--path", str(work)], env=env)
    assert default.returncode == 0, default.stdout + default.stderr
    assert "could not read btrfs metadata usage" in default.stdout, default.stdout

    # The opt-in classifies the same target as FAIL, not as non-btrfs N/A.
    strict = _run(
        [sys.executable, str(HEADROOM), "--path", str(work),
         "--require-readable-metadata"], env=env)
    assert strict.returncode == 3, strict.stdout + strict.stderr
    assert "FS METADATA HEADROOM: FAIL -- could not read btrfs metadata usage" in strict.stdout
    assert "not btrfs" not in strict.stdout

    # The preflight refuses instead of mapping the exit-3 classification to OK.
    proc = _run_preflight(tmp_path, bindir, target=str(work))
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    assert "the METADATA profile tripped" in proc.stderr, proc.stderr
    assert "metadata profile: FS METADATA HEADROOM: FAIL" in proc.stderr, proc.stderr
    assert "could not read btrfs metadata usage" in proc.stderr, proc.stderr
    assert "is unreadable" in proc.stderr, proc.stderr
    assert "measurement failure, not a data-space shortage" in proc.stderr, proc.stderr
    assert "preflight OK" not in proc.stderr
    # gpu-sim-rg0s: the detail lines are printed BELOW this refusal, not above.
    assert "see the metadata detail below." in proc.stderr, proc.stderr
    assert "metadata detail above" not in proc.stderr, proc.stderr
    assert (proc.stderr.index("see the metadata detail below.")
            < proc.stderr.index("metadata detail :")), proc.stderr


def test_non_btrfs_metadata_is_not_applicable_and_passes(tmp_path):
    """Gap 1 control: non-btrfs is explicitly metadata-N/A -> OK."""
    work = tmp_path / "work"
    work.mkdir()
    bindir = _make_fake_bin(tmp_path, stat_fs="tmpfs", btrfs_mode="must_not_run")
    env = _env(tmp_path, bindir)

    strict = _run(
        [sys.executable, str(HEADROOM), "--path", str(work),
         "--require-readable-metadata"], env=env)
    assert strict.returncode == 0, strict.stdout + strict.stderr
    assert "not btrfs" in strict.stdout and "nothing to check here" in strict.stdout

    proc = _run_preflight(tmp_path, bindir, target=str(work))
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "preflight OK" in proc.stderr, proc.stderr
    assert "not btrfs" in proc.stderr, proc.stderr
    assert "the METADATA profile tripped" not in proc.stderr, proc.stderr


def test_metadata_refusal_prints_actual_remedy_not_root_only_claim(tmp_path):
    """Gap 2: refusal carries the printed remedy, whose last step only needs root."""
    work = tmp_path / "work"
    work.mkdir()
    bindir = _make_fake_bin(tmp_path, stat_fs="btrfs", btrfs_mode="metadata_full")
    proc = _run_preflight(tmp_path, bindir, target=str(work))
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    out = proc.stderr
    assert "the METADATA profile tripped" in out, out
    assert "The remedy is the checker's REMEDY text (needs root)" not in out, out
    steps = [
        "Remedies, in the order that actually worked",
        "python3 scripts/reap_scratch_labs.py --root",
        "python3 scripts/reap_appendonly_worktrees.py",
        "git worktree prune",
        "rm -rf .lab/tmp/implementer/lab-suite-*",
        "sudo btrfs balance start -musage=50 /home",
    ]
    missing = [step for step in steps if step not in out]
    assert not missing, "missing printed remedy steps %r in:\n%s" % (missing, out)
    positions = [out.index(step) for step in steps]
    assert positions == sorted(positions), "remedy steps printed out of order:\n%s" % out
    assert "steps 1-4 are user-space reclamation" in out, out
    assert "only step 5 (sudo btrfs balance) requires root" in out, out
    assert "not more data-space cleanup" in out, out
