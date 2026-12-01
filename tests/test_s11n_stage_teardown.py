"""gpu-sim-s11n (c): the REAL append-only stage and its disposable-tree teardown.

Drives scripts/run_append_only_stage.sh end to end in a throwaway git repository with a
fake queue (a fake `ts` client and fake gpqueue job records), because the observable is
the stage's behaviour, not its text.  Measured defect this pins: five jobs submitted by
the walk exited 127 with "gpqueue: working directory no longer exists" because the
walk's scratch tree was removed while they were still queued.

This module is separate from tests/test_job_lifecycle.py on purpose: the fs2y ledger
binds the teardown test there, and a bound test's module must not mention the append-only
checker at all (a walker that is exec'd by the test would make the row self-referential,
gpu-sim-sxtg).  Only this file builds a fake walker.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_job_lifecycle import FAKE_TS, JOB_A, make_scratch  # noqa: E402


FAKE_WALK = """\
#!/usr/bin/env python3
# Fake append-only walk for the stage test: submits S11N_FAKE_NJOBS jobs from this
# cwd through the stage's registry, then exits with S11N_FAKE_WALK_RC.
import json, os, sys
from pathlib import Path
jobs = Path.home() / ".local" / "state" / "gpqueue" / "jobs"
jobs.mkdir(parents=True, exist_ok=True)
reg = os.environ.get("GPU_RUN_JOB_REGISTRY")
print("fake walk: registry=%r cwd=%s" % (reg, os.getcwd()))
if not reg:
    print("fake walk: the stage did not export GPU_RUN_JOB_REGISTRY", file=sys.stderr)
    sys.exit(2)
state = "finished" if os.environ.get("S11N_FAKE_TERMINAL") == "1" else "queued"
for i in range(int(os.environ.get("S11N_FAKE_NJOBS", "1"))):
    jid = "20261201t12000%d-%08x" % (i, 0xdeadbeef - i)
    (jobs / (jid + ".json")).write_text(json.dumps(
        {"id": jid, "state": state, "exit_code": 0 if state == "finished" else None,
         "cwd": os.getcwd(), "created_at": "2026-12-01T12:00:00+00:00",
         "started_at": None, "finished_at": None}))
    with open(reg, "a") as f:
        f.write(jid + "\\n")
print("fake walk: submitted " + jid, flush=True)
if os.environ.get("S11N_FAKE_HANG") == "1":
    import time
    time.sleep(300)   # the stage must settle this submission when it is killed
sys.exit(int(os.environ.get("S11N_FAKE_WALK_RC", "0")))
"""


class TestStageTeardown(unittest.TestCase):
    """End to end: the REAL stage script in a throwaway git repo with a fake queue."""

    def setUp(self):
        self.td = make_scratch("s11n-stage")
        self.repo = self.td / "repo"
        self.home = self.td / "home"
        self.bin = self.td / "bin"
        self.trace = self.td / "cancel-trace.jsonl"
        for d in (self.repo, self.home, self.bin):
            d.mkdir(parents=True)
        (self.repo / "scripts").mkdir()
        # The code under test, copied from THIS tree (never from a stale checkout).
        for name in ("job_lifecycle.py", "appendonly_worktrees.py"):
            (self.repo / "scripts" / name).write_text(
                (ROOT / "scripts" / name).read_text())
        (self.repo / "scripts" / "check_append_only.py").write_text(FAKE_WALK)
        (self.bin / "ts").write_text(FAKE_TS)
        (self.bin / "ts").chmod(0o755)
        self.git("init", "-q")
        self.git("config", "user.email", "s11n@example.invalid")
        self.git("config", "user.name", "s11n test")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "fake walk")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), *args],
                              capture_output=True, text=True)

    def run_stage(self, **env_extra):
        env = dict(os.environ)
        env.update({
            "HOME": str(self.home),
            "PATH": str(self.bin) + ":" + env.get("PATH", ""),
            "S11N_TRACE": str(self.trace),
            # no waiting in a unit test: cancel at once, then allow the cancellation
            # a full grace window to show up in the record.
            "SETTLE_BOUND_S": "0",
            "CANCEL_GRACE_S": "10",
        })
        env.update(env_extra)
        return subprocess.run(["bash", str(ROOT / "scripts" / "run_append_only_stage.sh")],
                              cwd=str(self.repo), env=env, capture_output=True,
                              text=True, timeout=180)

    def leftover_trees(self):
        base = self.repo / ".lab" / "tmp"
        return sorted(p for p in base.glob("appendonly.*") if p.is_dir()) \
            if base.is_dir() else []

    def test_a_queued_job_is_cancelled_before_the_stage_removes_its_tree(self):
        r = self.run_stage(S11N_FAKE_NJOBS="1")
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, out)
        self.assertEqual(self.leftover_trees(), [],
                         "the stage left its disposable tree behind: " + out)
        record = json.loads((self.home / ".local" / "state" / "gpqueue" / "jobs" /
                             (JOB_A + ".json")).read_text())
        self.assertEqual(record["state"], "canceled",
                         "the job still pointed at a tree the stage removed: " + out)
        trace = [json.loads(l) for l in self.trace.read_text().splitlines() if l.strip()]
        self.assertEqual([t["id"] for t in trace], [JOB_A], out)
        self.assertTrue(trace[0]["cwd_exists"],
                        "the cancellation arrived after the cwd was already gone")

    def test_terminal_jobs_are_not_cancelled_and_the_tree_is_removed(self):
        r = self.run_stage(S11N_FAKE_TERMINAL="1")
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, out)
        self.assertEqual(self.leftover_trees(), [], out)
        self.assertFalse(self.trace.exists(),
                         "a finished job was cancelled: " + out)

    def test_the_stage_refuses_to_remove_a_tree_whose_job_cannot_be_settled(self):
        r = self.run_stage(S11N_FAKE_CANCEL="ignore")
        out = r.stdout + r.stderr
        self.assertNotEqual(r.returncode, 0,
                            "the stage removed/settled a tree under a job it could not "
                            "cancel -- it must refuse: " + out)
        self.assertIn(JOB_A, out, "the refusal must name the job it could not settle")
        self.assertIn("REFUSING", out, out)
        self.assertTrue(self.leftover_trees(),
                        "the tree was removed although its job was never settled: " + out)

    def test_an_interrupted_walk_settles_its_jobs_before_the_trap_removes_the_tree(self):
        # The land-abort path: the gate kills the stage's process group, the walk dies,
        # and the EXIT/TERM trap must cancel the queued submission before teardown.
        env = dict(os.environ)
        env.update({
            "HOME": str(self.home),
            "PATH": str(self.bin) + ":" + env.get("PATH", ""),
            "S11N_TRACE": str(self.trace),
            "SETTLE_BOUND_S": "0",
            "CANCEL_GRACE_S": "10",
            # the fake walk registers a queued job and then hangs, like a walk waiting
            # on a 50-minute queue hold
            "S11N_FAKE_NJOBS": "1",
            "S11N_FAKE_HANG": "1",
        })
        stage = subprocess.Popen(
            ["bash", str(ROOT / "scripts" / "run_append_only_stage.sh")],
            cwd=str(self.repo), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, start_new_session=True)
        deadline = time.time() + 60
        registered = False
        while time.time() < deadline:
            regs = list((self.repo / ".lab" / "tmp").glob("appendonly.*.jobs")) \
                if (self.repo / ".lab" / "tmp").is_dir() else []
            if any(r.read_text().strip() for r in regs):
                registered = True
                break
            if stage.poll() is not None:
                break
            time.sleep(0.1)
        self.assertTrue(registered,
                        "the fake walk never registered a submission before the abort")
        # Let bash settle into the wait for the foreground walk (measured: a group TERM
        # arriving within microseconds of the registration can kill bash before its
        # TERM handler is reached; that leaves the tree in place, which is the safe
        # side, but it is not the path this test is about).
        time.sleep(0.3)
        # Now kill the group the way a gate abort does.
        os.killpg(stage.pid, 15)
        out = stage.communicate(timeout=180)[0]
        self.assertNotEqual(stage.returncode, 0, out)
        record = json.loads((self.home / ".local" / "state" / "gpqueue" / "jobs" /
                             (JOB_A + ".json")).read_text())
        self.assertEqual(record["state"], "canceled",
                         "an aborted stage left the submission queued: " + out)
        self.assertEqual(self.leftover_trees(), [],
                         "an aborted stage left its tree behind: " + out)


if __name__ == "__main__":
    unittest.main()
