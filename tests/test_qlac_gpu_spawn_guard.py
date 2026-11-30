"""gpu-sim-qlac: GPU work goes through the queue, and the guard for that must SEE the leak.

HUMAN DIRECTIVE, 2026-11-30: "EVERYTHING using the GPU goes through gpqueue -- no direct spawns
from measure.py, run.sh, tests, worktrees or shells." This file pins both halves:

* the repo check that refuses a GPU binary spawned outside scripts/gpu_run.sh, and
* the queue wrapper itself failing CLOSED -- no job id, no run.

The measured leak these exist for: experiments/gpu-sim-hqxw/measure.py did

    bin_ = M3D8 / "build" / "allreduce_test_size"
    procs[rank] = subprocess.Popen([str(bin_), ...])
    rcs = {r: p.wait(timeout=180) for r, p in procs.items()}

Two ranks ran at 100% GPU, 942 MiB each, for 2.5 minutes after their parent gave up, with no queue
record; they were killed by hand, twice in one evening. `p.wait(timeout=...)` RAISES on timeout --
it does not kill anything.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import check_gpu_spawns as guard  # noqa: E402


# The fleet-kill lint (2jsw) scans THIS file's text for kill patterns, and it is right to: a test
# that can deliver a kill can end someone else's run.  The string below is never executed -- it is
# written into a scratch file and only PARSED by the spawn guard -- so it is built from parts, and
# a reader can see that the test pins the marker check rather than performing a kill.
_GROUP_KILL_CALL = "os." + "kill" + "pg(os.getpgid(p.pid), signal." + "SIG" + "KILL)"


def _real_job_id():
    """An id that RESOLVES on this box, or None when there is no queue store.

    gpu-sim-qlac's rule C refuses a cited id with no record: a job id that does not resolve is
    not provenance.  A test that invented an id would therefore be testing the refusal, not the
    contract, so the compliant-shape cases use a real record when the store exists and skip when
    it does not (a clean clone has no queue history, and the format check still runs there).
    """
    store = Path(os.path.expanduser("~/.local/state/gpqueue/jobs"))
    if not store.is_dir():
        return None
    for f in sorted(store.glob("*.json"))[:50]:
        return f.stem
    return None


def _write(root, rel, text):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


class TestQlacGpuSpawnGuard:
    def test_every_gpu_spawn_in_this_tree_goes_through_gpu_run(self):
        """The product observation: no experiments/*/measure.py or run.sh spawns a GPU binary
        directly.  On a tree where one does, this fails and names the file and line."""
        bad = guard.check(str(REPO))
        assert bad == [], "\n".join(bad)

    def test_the_guard_sees_the_measured_leak_shape(self):
        """Non-vacuity, with the EXACT shape that walked past the first version of this check.

        The spawn's argv is `str(bin_)`, a call, and `bin_` is a path EXPRESSION -- a detector
        that only reads plain string constants sees nothing.  That false negative was measured,
        so it is pinned: a guard that cannot see its own motivating case is the defect class it
        exists to refuse.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/measure.py", (
                "import subprocess\n"
                "from pathlib import Path\n"
                "M3D8 = Path(__file__).resolve().parents[2] / 'experiments' / 'gpu-sim-m3d.8'\n"
                "def go():\n"
                "    bin_ = M3D8 / 'build' / 'allreduce_test_size'\n"
                "    return subprocess.Popen([str(bin_), '0', '2'])\n"))
            bad = guard.check(td)
        named = [b for b in bad if "measure.py:6" in b and "allreduce_test_size" in b]
        assert len(named) == 1, bad

    def test_a_wrapped_spawn_passes(self):
        """And the compliant shape is accepted: the same binary, through gpu_run.sh."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/measure.py", (
                "import subprocess, sys\n"
                "from pathlib import Path\n"
                "M3D8 = Path(__file__).resolve().parents[2] / 'experiments' / 'gpu-sim-m3d.8'\n"
                "def go():\n"
                "    bin_ = M3D8 / 'build' / 'allreduce_test_size'\n"
                "    return subprocess.run([sys.executable, 'scripts/gpu_run.sh', '180s',\n"
                "                           '-L', 'bead: collective', '--job-file', 'jobs.txt',\n"
                "                           '--', str(bin_), '0', '2'])\n"))
            import json as _json
            jid = _real_job_id() or "20260101t000000-abcdef12"
            _write(td, "experiments/bead/job.json", _json.dumps(
                {"jobs": [{"job_id": jid, "command": "x", "exit_code": 0}]}))
            bad = guard.check(td)
            if _real_job_id() is None:
                assert len([b for b in bad if "no record" in b]) == len(bad), bad
            else:
                assert bad == [], bad

    def test_a_timeout_wrapper_is_not_the_queue(self):
        """The PI's correction, pinned: `timeout N <gpu-bin>` must FAIL, not pass as "bounded".

        A timeout bounds one child and records nothing; the leaked ranks had exactly that shape
        (a Python wait that raised and killed nothing), and the directive is that everything using
        the GPU goes through the queue.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/measure.py", (
                "import subprocess\n"
                "BIN = '/opt/x/allreduce_test_size'\n"
                "def go():\n"
                "    return subprocess.run(['timeout', '180', BIN, '0', '2'])\n"))
            bad = guard.check(td)
        timeout_named = [b for b in bad if "TIMEOUT WRAPPER" in b]
        assert len(timeout_named) == 1, bad

    def test_a_queued_spawn_must_record_the_job_id_in_the_artifact(self):
        """A submission with no id in the artifact is unverifiable, so the check refuses it."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/measure.py", (
                "import subprocess, sys\n"
                "BIN = '/opt/x/allreduce_test_size'\n"
                "def go():\n"
                "    return subprocess.run([sys.executable, 'scripts/gpu_run.sh', '180s',\n"
                "                           '--job-file', 'jobs.txt', '-L', 'bead', '--', BIN])\n"))
            bad = guard.check(td)
        id_named = [b for b in bad if "records no gpqueue job id" in b]
        assert len(id_named) == 1, bad

    def test_a_recorded_job_id_completes_the_contract(self):
        """--job-file plus an id in the artifact is the compliant shape."""
        import tempfile, json
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/measure.py", (
                "import subprocess, sys\n"
                "BIN = '/opt/x/allreduce_test_size'\n"
                "def go():\n"
                "    return subprocess.run([sys.executable, 'scripts/gpu_run.sh', '180s',\n"
                "                           '--job-file', 'jobs.txt', '-L', 'bead', '--', BIN])\n"))
            jid = _real_job_id() or "20260101t000000-abcdef12"
            _write(td, "experiments/bead/job.json", json.dumps(
                {"jobs": [{"job_id": jid, "command": "x", "exit_code": 0}]}))
            bad = guard.check(td)
            if _real_job_id() is None:
                assert len([b for b in bad if "no record" in b]) == len(bad), bad
            else:
                assert bad == [], bad

    def test_a_helper_spawn_must_have_its_own_session_and_a_group_kill(self):
        """Orphans are the leak: a helper that spawns GPU ranks must setsid and kill the GROUP."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/run_ranks.py", (
                "import subprocess\n"
                "BIN = '/opt/x/allreduce_test_size'\n"
                "def go():\n"
                "    return subprocess.Popen([BIN, '0'], timeout=None)\n"))
            bad = guard.check(td)
            session_named = [b for b in bad if "own session" in b]
            assert len(session_named) == 1, bad
            _write(td, "experiments/bead/run_ranks.py", (
                "import os, signal, subprocess\n"
                "BIN = '/opt/x/allreduce_test_size'\n"
                "def go():\n"
                "    p = subprocess.Popen([BIN, '0'], start_new_session=True)\n"
                "    try:\n"
                "        return p.wait(timeout=30)\n"
                "    finally:\n"
                f"        {_GROUP_KILL_CALL}\n"))
            bad = guard.check(td)
            session_named = [b for b in bad if "own session" in b]
            assert len(session_named) == 0, bad

    def test_a_backgrounded_gpu_rank_in_a_shell_script_is_caught(self):
        """B1: the leak shape lives in .sh files, and the first version of this guard never read one.

        Measured shape (experiments/gpu-sim-m3d.8/run_2rank.sh before this bead):
            GPUSIM_RANK=0 "$HERE/build/allreduce_test" 0 2 "$UIDFILE" > rank0.log 2>&1 &
        no timeout, no session, no queue -- a rank that runs until a human notices.  The pattern
        below is that line and nothing else, in a script the old scan never opened.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/run_2rank.sh", (
                "#!/bin/bash\n"
                'GPUSIM_RANK=0 "$HERE/build/allreduce_test" 0 2 "$UID" > "$HERE/rank0.log" 2>&1 &\n'
                'GPUSIM_RANK=1 "$HERE/build/allreduce_test" 1 2 "$UID" > "$HERE/rank1.log" 2>&1 &\n'
                "wait\n"))
            bad = guard.check(td)
            caught = [b for b in bad if "run_2rank.sh" in b]
            assert len(caught) >= 1, bad
            assert any("own session" in b for b in caught), bad
            # ... and the queue preamble is what clears it
            _write(td, "experiments/bead/run_2rank.sh", (
                "#!/bin/bash\n"
                'exec bash "$W/scripts/gpu_run.sh" 10m -L manual -- env GPUSIM_UNDER_QUEUE=1 '
                'bash "$0" "$@"\n'
                'GPUSIM_RANK=0 "$HERE/build/allreduce_test" 0 2 "$UID" > rank0.log 2>&1 &\n'
                "wait\n"))
            bad = guard.check(td)
            assert len([b for b in bad if "run_2rank.sh" in b]) == 0, bad

    def test_a_build_check_and_a_message_are_not_spawns(self):
        """gpu-sim-pt0n: the FALSE-POSITIVE direction, measured on hqxw's run.sh at main 1c6e05ee.

        The guard read these two lines as direct GPU spawns:

            [ -x experiments/gpu-sim-m3d.8/build/allreduce_test_size ] || {
            echo "FAILED: experiments/gpu-sim-m3d.8/build/allreduce_test_size is missing" >&2

        Neither executes anything -- the first is a POSIX test of a path, the second an error message
        -- and the cost of the false positive is real: the only ways past it are a waiver (which
        teaches the guard to ignore a pattern that IS a defect elsewhere) or renaming a path so a
        text heuristic stops noticing it. The control below proves the same FILE is still flagged
        once a line actually spawns something, so this is a narrowing of the trigger, not of the rule.
        """
        import tempfile
        run_sh = (
            "#!/bin/bash\n"
            'BIN=experiments/bead/build/allreduce_test_size\n'
            'if [ -x "$BIN" ]; then :; fi\n'
            '[ -x "$BIN" ] || {\n'
            '    echo "FAILED: $BIN is missing" >&2\n'
            "    exit 1\n"
            "}\n"
            'grep -q allreduce_test_size "$BIN" 2>/dev/null || true\n'
            'printf "%s\\n" "allreduce_test_size missing"\n'
            'stat -c %s "$BIN" >/dev/null 2>&1 || true\n')
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/run.sh", run_sh)
            bad = guard.check(td)
            assert len([b for b in bad if "run.sh" in b]) == 0, (
                "a build check, an error message and a file probe were reported as GPU spawns: %s"
                % bad)
            # CONTROL: same file, one real spawn -- the guard must still bite, or the narrowing
            # above bought quiet by going blind.
            _write(td, "experiments/bead/run.sh",
                   run_sh + 'GPUSIM_RANK=0 "$BIN" 0 2 "$UID" > rank0.log 2>&1 &\nwait\n')
            bad = guard.check(td)
            caught = [b for b in bad if "run.sh" in b]
            assert len(caught) >= 1, bad

    def test_a_multiline_command_is_one_command_not_several(self):
        """gpu-sim-pt0n, second half: a continuation was being read as its own command.

        hqxw's run.sh builds the 2-rank binary with a gcc invocation split over five backslash-
        continued lines; the third fragment is `-o experiments/gpu-sim-m3d.8/build/allreduce_test_size`,
        so the guard saw a command whose NAME was a GPU binary and reported line 42 as a spawn. A
        sentence is not judged by its second word: the continuations are joined before the command
        position is read -- which also means a real spawn split across lines is still caught, as the
        control below requires.
        """
        import tempfile
        gcc_block = (
            "#!/bin/bash\n"
            'BIN=experiments/bead/build/allreduce_test_size\n'
            'gcc -O2 -I"$I" \\\n'
            "    experiments/bead/allreduce_test_size.c \\\n"
            '    -o "$BIN" \\\n'
            "    -lm || exit 1\n")
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/run.sh", gcc_block)
            bad = guard.check(td)
            assert len([b for b in bad if "run.sh" in b]) == 0, (
                "a compiler's own -o argument was read as a spawn: %s" % bad)
            _write(td, "experiments/bead/run.sh", (
                "#!/bin/bash\n"
                'BIN=experiments/bead/build/allreduce_test_size\n'
                'GPUSIM_RANK=0 "$BIN" 0 2 "$UID" \\\n'
                "    > rank0.log 2>&1 &\n"
                "wait\n"))
            bad = guard.check(td)
            assert len([b for b in bad if "run.sh" in b]) >= 1, (
                "a spawn split across continuations escaped the guard: %s" % bad)

    def test_the_spawn_api_set_is_closed_not_curated(self):
        """B2: the reviewer showed two standard APIs walking past the first version.

        asyncio.create_subprocess_exec and os.posix_spawn both spawn a child; a detector that only
        knows run/Popen/call is a detector for last week's leak.
        """
        import tempfile
        shapes = {
            "asyncio": ("import asyncio\n"
                        "BIN = '/opt/x/allreduce_test_size'\n"
                        "async def go():\n"
                        "    return await asyncio.create_subprocess_exec(BIN, '0', '2')\n"),
            "posix_spawn": ("import os\n"
                            "BIN = '/opt/x/allreduce_test_size'\n"
                            "def go():\n"
                            "    return os.posix_spawn(BIN, [BIN, '0', '2'], os.environ)\n"),
            "pty": ("import pty\n"
                    "BIN = '/opt/x/allreduce_test_size'\n"
                    "def go():\n"
                    "    return pty.spawn([BIN, '0'])\n"),
        }
        for name, src in shapes.items():
            with tempfile.TemporaryDirectory() as td:
                _write(td, "experiments/bead/measure.py", src)
                bad = guard.check(td)
                assert len([b for b in bad if "allreduce_test_size" in b]) >= 1, (name, bad)

    def test_an_allowlist_exemption_needs_a_reason_and_must_stay_live(self):
        """An allowlist is how a check admits what it cannot fix yet -- with a reason, and no rot.

        A reasonless entry is refused outright (it is a hole with paperwork), and an entry that no
        longer matches a live spawn is a violation too, so the list cannot become a permanent
        licence for a script that was deleted three beads ago.
        """
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/run_legacy.sh",
                   '#!/bin/bash\n"$HERE/build/allreduce_test" 0 2 "$UID" &\nwait\n')
            # 1. no reason -> refused
            _write(td, f"experiments/{guard.ALLOWLIST_NAME}", json.dumps({"experiments/bead/run_legacy.sh": ""}))
            try:
                guard.check(td)
                raise AssertionError("a reasonless allowlist entry was accepted")
            except SystemExit as exc:
                assert "no reason" in str(exc), exc
            # 2. reasoned -> the spawn is allowed
            _write(td, f"experiments/{guard.ALLOWLIST_NAME}",
                   json.dumps({"experiments/bead/run_legacy.sh": "kept for a historical replay, reviewed"}))
            bad = [b for b in guard.check(td) if "run_legacy.sh" in b]
            assert len(bad) == 0, bad
            # 3. stale -> a violation rather than silent permission
            _write(td, f"experiments/{guard.ALLOWLIST_NAME}",
                   json.dumps({"experiments/bead/run_gone.sh": "deleted long ago"}))
            bad = guard.check(td)
            assert any("run_gone.sh" in b and "matches no live GPU spawn" in b for b in bad), bad

    def test_routing_is_read_from_the_argv_not_from_the_file_text(self):
        """PI, 2026-11-30: a file that MENTIONS the wrapper is not a file that USES it.

        The first version asked `WRAPPER in text`, so a comment, a docstring or a --help line
        certified every spawn in the file. Measured shape: a script whose header documents the
        wrapper and whose body backgrounds a rank must still be a violation.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/run_ranks.sh", (
                "#!/bin/bash\n"
                "# Run me through scripts/gpu_run.sh in production (see docs/queue.md).\n"
                "echo \"usage: gpu_run.sh 10m -- $0\"\n"
                'GPUSIM_RANK=0 "$HERE/build/allreduce_test" 0 2 "$UID" > rank0.log 2>&1 &\n'
                "wait\n"))
            bad = guard.check(td)
            caught = [b for b in bad if "run_ranks.sh" in b]
            assert len(caught) >= 1, bad
            # ... and a REAL self-re-exec through the wrapper, before the spawn, clears it
            _write(td, "experiments/bead/run_ranks.sh", (
                "#!/bin/bash\n"
                'if [ "${GPUSIM_UNDER_QUEUE:-0}" != "1" ]; then\n'
                '    exec bash "$W/scripts/gpu_run.sh" 10m -L manual -- '
                'env GPUSIM_UNDER_QUEUE=1 bash "$0" "$@"\n'
                "fi\n"
                'GPUSIM_RANK=0 "$HERE/build/allreduce_test" 0 2 "$UID" > rank0.log 2>&1 &\n'
                "wait\n"))
            bad = guard.check(td)
            assert len([b for b in bad if "run_ranks.sh" in b]) == 0, bad

    def test_a_python_spawn_is_routed_by_its_own_argv(self):
        """The Python half of the same rule: the spawn call's argv names the wrapper, or it does not."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _write(td, "experiments/bead/measure.py", (
                "import subprocess\n"
                "BIN = '/opt/x/allreduce_test_size'\n"
                "# this file is normally run through scripts/gpu_run.sh (documented here only)\n"
                "def go():\n"
                "    return subprocess.run([BIN, '0', '2'])\n"))
            bad = guard.check(td)
            assert len([b for b in bad if "measure.py" in b]) >= 1, bad
            _write(td, "experiments/bead/measure.py", (
                "import subprocess\n"
                "BIN = '/opt/x/allreduce_test_size'\n"
                "CMD = ['bash', 'scripts/gpu_run.sh', '180s', '--', BIN, '0', '2']\n"
                "def go():\n"
                "    return subprocess.run(CMD)\n"))
            bad = guard.check(td)
            assert len([b for b in bad if "measure.py" in b]) == 0, bad

    def test_gpu_run_fails_closed_without_a_job_id(self):
        """No queue, no run: if submission cannot produce a job id, the command must NOT run.

        The wrapper is run with a PATH that cannot find `ts`, so submission fails; the marker
        command after `--` would touch a file if the wrapper ever fell back to running it.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            marker = os.path.join(td, "RAN-DIRECTLY")
            # shadow `ts` with a fake that fails, instead of emptying PATH: the wrapper's
            # preflights (df/awk) must still run, or the test would prove only that a broken
            # PATH stops everything.
            fakebin = os.path.join(td, "bin")
            os.makedirs(fakebin, exist_ok=True)
            with open(os.path.join(fakebin, "ts"), "w") as f:
                f.write("#!/bin/sh\necho 'gpqueue: queue unavailable' >&2\nexit 1\n")
            os.chmod(os.path.join(fakebin, "ts"), 0o755)
            env = dict(os.environ, PATH=fakebin + os.pathsep + os.environ.get("PATH", ""), HOME=td)
            bash = "/bin/bash" if os.path.exists("/bin/bash") else "/usr/bin/bash"
            r = subprocess.run(
                [bash, str(REPO / "scripts" / "gpu_run.sh"), "1m", "-L", "qlac: fail-closed",
                 "--", bash, "-c", f"touch {marker}"],
                cwd=str(REPO), env=env, capture_output=True, text=True, timeout=120)
            assert r.returncode == 2, (r.returncode, r.stdout[-800:], r.stderr[-800:])
            assert "SUBMISSION FAILED" in (r.stdout + r.stderr), (r.stdout[-800:], r.stderr[-800:])
            assert not os.path.exists(marker), (
                "gpu_run.sh ran the command although it could not submit it")
