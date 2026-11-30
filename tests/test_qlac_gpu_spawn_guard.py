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
        assert len(bad) == 1, bad
        assert "measure.py:6" in bad[0], bad
        assert "allreduce_test_size" in bad[0], bad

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
                "                           '-L', 'bead: collective', '--', str(bin_), '0', '2'])\n"))
            assert guard.check(td) == []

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
