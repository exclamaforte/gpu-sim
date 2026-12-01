"""gpu-sim-s11n: the tree/job lifetime invariant, and the bounded NAMED queue wait.

MEASURED DEFECT THIS PINS.  On 2026-12-01 the append-only walk's `hqxw_link_table` row
submitted a 2-rank collective to gpqueue from inside a DISPOSABLE worktree.  Three
different things then happened to the SAME row, all decided by what another project was
training:

* the first attempt timed out at its 60 s attach bound and the retry passed (7/7
  batches that day),
* a queued job outlived the tree and gpqueue answered `working directory no longer
  exists` (exit 127) -- five times: 20261201t130848-9978e9a3, t132025-8a5eb82e,
  t132527-3ecb1b40, t134034-bf8f097c, t134536-8f4781de,
* the row's restored phase failed with rc=1 in three consecutive land gates.

This module tests the two halves of the fix that do not need a GPU:

PART (c) -- a tree's lifetime must be a SUPERSET of its jobs' lifetimes.  The owner is
scripts/job_lifecycle.py: it settles a registry of ids (appended by gpu_run.sh to a path
OUTSIDE the tree), cancels what is still queued at the bound, and only then lets the
tree be removed -- and REFUSES the removal, naming the id and its state, when it cannot
prove every job is terminal.  The stage tests below run the REAL
scripts/run_append_only_stage.sh end to end in a throwaway git repository with a fake
queue (a fake `ts` and fake job records), because the observable is the stage's
behaviour, not its text.

PART (b) -- giving up on the WAIT must not abandon the SUBMISSION.  The suite's strong
GPU evidence (tests/test_hqxw_link_table.py) now cancels a timed-out submission and
names the queue wait; both directions are tested here with a fake submission.
"""
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import job_lifecycle  # noqa: E402
import test_hqxw_link_table as hqxw  # noqa: E402

SCRATCH = ROOT / ".lab" / "tmp"
JOB_A = "20261201t120000-deadbeef"
JOB_B = "20261201t120001-feedface"


def make_scratch(prefix):
    d = SCRATCH / f"{prefix}-{os.getpid()}-{int(time.time() * 1000) % 1000000}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_record(jobs_dir, job_id, state, *, created=None, started=None,
                 finished=None, cwd=None):
    jobs_dir = Path(jobs_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "id": job_id, "state": state, "created_at": created,
        "started_at": started, "finished_at": finished,
        "cwd": str(cwd) if cwd else None, "exit_code": None,
    }
    (jobs_dir / f"{job_id}.json").write_text(json.dumps(rec))


def flip_to(jobs_dir, job_id, state):
    p = Path(jobs_dir) / f"{job_id}.json"
    rec = json.loads(p.read_text())
    rec["state"] = state
    p.write_text(json.dumps(rec))


class TestSettle(unittest.TestCase):
    """The policy: wait, then cancel, then PROVE -- and never silently drop an id."""

    def setUp(self):
        self.td = make_scratch("s11n-settle")
        self.jobs = self.td / "jobs"

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_every_job_already_terminal_is_not_cancelled(self):
        write_record(self.jobs, JOB_A, "finished", cwd=self.td)
        calls = []

        def cancel(ids):
            calls.append(list(ids))
            return [], {}

        r = job_lifecycle.settle([JOB_A], jobs_dir=self.jobs, bound_s=0, cancel=cancel)
        self.assertEqual(calls, [], "a terminal job must never be cancelled")
        self.assertTrue(r["settled"])
        self.assertEqual(r["terminal"], {JOB_A: "finished"})

    def test_a_queued_job_is_cancelled_at_the_bound_and_the_cancel_is_verified(self):
        write_record(self.jobs, JOB_A, "queued", cwd=self.td)
        seen = []

        def cancel(ids):
            seen.extend(ids)
            flip_to(self.jobs, JOB_A, "canceled")
            return list(ids), {}

        r = job_lifecycle.settle([JOB_A], jobs_dir=self.jobs, bound_s=0,
                                 grace_s=5, sleep=lambda s: None, cancel=cancel)
        self.assertEqual(seen, [JOB_A], "the queued id must be the one cancelled")
        self.assertTrue(r["settled"], r)
        self.assertEqual(r["terminal"][JOB_A], "canceled",
                         "the verdict must come from the RECORD, not from the request")
        self.assertEqual(r["cancel_requested"], [JOB_A])

    def test_a_job_that_does_not_end_is_named_with_its_state(self):
        write_record(self.jobs, JOB_A, "running", cwd=self.td)

        def cancel(ids):
            return list(ids), {}

        r = job_lifecycle.settle([JOB_A], jobs_dir=self.jobs, bound_s=0,
                                 grace_s=0, sleep=lambda s: None, cancel=cancel)
        self.assertFalse(r["settled"])
        self.assertEqual(r["unsettled"], [{"id": JOB_A, "state": "running",
                                           "record": str(self.jobs / f"{JOB_A}.json")}])

    def test_an_unreadable_record_is_not_permission_to_remove_the_tree(self):
        (self.jobs).mkdir(parents=True, exist_ok=True)
        (self.jobs / f"{JOB_A}.json").write_text("{not json")
        r = job_lifecycle.settle([JOB_A], jobs_dir=self.jobs, bound_s=0, grace_s=0,
                                 sleep=lambda s: None, cancel=lambda ids: ([], {}))
        self.assertFalse(r["settled"])
        self.assertEqual(r["unsettled"][0]["state"], "unreadable")

    def test_an_absent_record_is_named_and_is_not_running(self):
        # gpqueue keeps a record until a TERMINAL job is cleared, so an id with no
        # record is not running anything -- but the id is still reported by name.
        r = job_lifecycle.settle([JOB_B], jobs_dir=self.jobs, bound_s=0,
                                 sleep=lambda s: None, cancel=lambda ids: ([], {}))
        self.assertTrue(r["settled"])
        self.assertEqual(r["absent"], [JOB_B])
        self.assertEqual(r["terminal"], {JOB_B: "absent"})

    def test_the_queue_share_is_computed_from_the_record(self):
        write_record(self.jobs, JOB_A, "finished",
                     created="2026-12-01T09:42:06+00:00",
                     started="2026-12-01T10:31:13+00:00",
                     finished="2026-12-01T10:32:14+00:00", cwd=self.td)
        r = job_lifecycle.settle([JOB_A], jobs_dir=self.jobs, bound_s=0,
                                 cancel=lambda ids: ([], {}))
        # the measured job 20261201t094205-f704848f: 2947 s queued, 61 s run.
        self.assertEqual(r["jobs"][0]["queued_s"], 2947)
        self.assertEqual(r["jobs"][0]["run_s"], 61)
        self.assertEqual(r["queue_wait_s"], 2947)


class TestTeardown(unittest.TestCase):
    """The invariant, in the direction that hurt: never remove a tree under a live job."""

    def setUp(self):
        self.td = make_scratch("s11n-teardown")
        self.jobs = self.td / "jobs"
        self.tree = self.td / "appendonly.1"
        self.tree.mkdir()
        self.registry = self.td / "appendonly.1.jobs"

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_it_refuses_and_keeps_the_tree_when_a_job_is_still_queued(self):
        write_record(self.jobs, JOB_A, "queued", cwd=self.tree)
        self.registry.write_text(JOB_A + "\n")
        r = job_lifecycle.teardown(self.tree, self.registry, jobs_dir=self.jobs,
                                   bound_s=0, grace_s=0, cancel=lambda ids: ([], {}))
        self.assertTrue(self.tree.exists(),
                        "the tree was removed while a job it submitted was still queued")
        self.assertTrue(r["refused"])
        self.assertFalse(r["removed"])
        self.assertEqual(r["unsettled"][0]["id"], JOB_A)

    def test_it_cancels_before_removing_and_removes_only_after_the_record_is_terminal(self):
        write_record(self.jobs, JOB_A, "queued", cwd=self.tree)
        self.registry.write_text(JOB_A + "\n")
        observed = {}

        def cancel(ids):
            # The ordering IS the invariant: at cancellation time the cwd the job is
            # still pointing at must exist.
            observed["tree_existed_at_cancel"] = self.tree.exists()
            flip_to(self.jobs, JOB_A, "canceled")
            return list(ids), {}

        r = job_lifecycle.teardown(self.tree, self.registry, jobs_dir=self.jobs,
                                   bound_s=0, grace_s=5, sleep=lambda s: None,
                                   cancel=cancel)
        self.assertTrue(observed.get("tree_existed_at_cancel"),
                        "the job was cancelled after its cwd was already gone")
        self.assertFalse(r["refused"], r)
        self.assertTrue(r["removed"])
        self.assertFalse(self.tree.exists())

    def test_a_terminal_job_does_not_hold_the_tree(self):
        write_record(self.jobs, JOB_A, "finished", cwd=self.tree)
        self.registry.write_text(JOB_A + "\n")
        r = job_lifecycle.teardown(self.tree, self.registry, jobs_dir=self.jobs,
                                   bound_s=0, cancel=lambda ids: ([], {}))
        self.assertTrue(r["removed"])
        self.assertFalse(self.tree.exists())


FAKE_TS = """\
#!/usr/bin/env python3
# Fake gpqueue client for the stage test: `ts -k <id>` either applies the
# cancellation to the job record or (S11N_FAKE_CANCEL=ignore) only asks for it.
import json, os, sys
from pathlib import Path
if len(sys.argv) == 3 and sys.argv[1] == "-k":
    jid = sys.argv[2]
    rec = Path.home() / ".local" / "state" / "gpqueue" / "jobs" / (jid + ".json")
    d = json.loads(rec.read_text())
    trace = os.environ.get("S11N_TRACE")
    if trace:
        with open(trace, "a") as f:
            f.write(json.dumps({"id": jid, "cwd": d.get("cwd"),
                                "cwd_exists": bool(d.get("cwd")) and os.path.isdir(d["cwd"])}) + "\\n")
    if os.environ.get("S11N_FAKE_CANCEL") != "ignore":
        d["state"] = "canceled"
        d["canceled"] = True
        rec.write_text(json.dumps(d))
        print("canceled " + jid)
    else:
        print("cancellation requested for " + jid)
    sys.exit(0)
sys.exit(2)
"""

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


class TestNamedSubmissionBoundary(unittest.TestCase):
    """Part (b): giving up on the wait cancels the submission and names the condition."""

    def setUp(self):
        self.td = make_scratch("s11n-named")
        self.home = self.td / "home"
        self.bin = self.td / "bin"
        self.bin.mkdir(parents=True)
        (self.bin / "ts").write_text(FAKE_TS)
        (self.bin / "ts").chmod(0o755)
        self.tag = f"s11n-bound-{os.getpid()}"
        self.jobs_file = hqxw.SCRATCH / f"{self.tag}.jobs"
        self.jobs_file.parent.mkdir(parents=True, exist_ok=True)
        self.jobs_file.write_text(JOB_A + "\n")
        write_record(self.home / ".local" / "state" / "gpqueue" / "jobs", JOB_A,
                     "queued")

    def tearDown(self):
        self.jobs_file.unlink(missing_ok=True)
        shutil.rmtree(self.td, ignore_errors=True)

    def _instance(self):
        inst = hqxw.TestTwoRankCollectiveWithTopology(
            "test_four_mib_collects_without_a_transfer_failure")
        inst.topo = Path("/nonexistent/topo.bin")  # the submission is faked below
        return inst

    def _patched(self, behaviour):
        real = subprocess.run

        def fake(cmd, *a, **kw):
            if isinstance(cmd, (list, tuple)) and len(cmd) > 1 \
                    and str(cmd[1]).endswith("gpu_run.sh"):
                return behaviour(cmd, kw)
            return real(cmd, *a, **kw)

        return mock.patch.object(hqxw.subprocess, "run", fake), \
            mock.patch.dict(os.environ, {"HOME": str(self.home),
                                         "PATH": str(self.bin) + ":"
                                                 + os.environ.get("PATH", ""),
                                         "S11N_FAKE_CANCEL": "apply"})

    def test_a_timed_out_wait_is_named_and_the_submission_is_cancelled(self):
        hqxw.build()   # the real binary must exist; the submission itself is faked
        def timeout(cmd, kw):
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
        patcher, env = self._patched(timeout)
        with patcher, env:
            with self.assertRaises(AssertionError) as cm:
                self._instance().run_collective(4 << 20, self.tag)
        msg = str(cm.exception)
        self.assertIn("within %ds" % hqxw.QUEUE_WAIT_BOUND_S, msg)
        self.assertIn("QUEUE fact", msg)
        self.assertIn("Submission cleanup", msg)
        record = json.loads((self.home / ".local" / "state" / "gpqueue" / "jobs" /
                             (JOB_A + ".json")).read_text())
        self.assertEqual(record["state"], "canceled",
                         "a timed-out submission was left queued against its tree: " + msg)

    def test_a_removed_cwd_is_reported_as_the_tree_job_invariant(self):
        hqxw.build()   # the real binary must exist; the submission itself is faked
        out = "gpqueue: working directory no longer exists: /gone/.lab/tmp/appendonly.9"

        def removed_cwd(cmd, kw):
            return subprocess.CompletedProcess(cmd, 127, stdout="", stderr=out)
        patcher, env = self._patched(removed_cwd)
        with patcher, env:
            with self.assertRaises(AssertionError) as cm:
                self._instance().run_collective(4 << 20, self.tag)
        msg = str(cm.exception)
        self.assertIn("tree/job lifetime invariant", msg)
        self.assertIn("working directory no longer exists", msg)
        self.assertIn("borrowed resource", msg)


if __name__ == "__main__":
    unittest.main()
