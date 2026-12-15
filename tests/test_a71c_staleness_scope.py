#!/usr/bin/env python3
"""The staleness stage is scoped to RECORDS, not to every file under experiments/<id>/ (gpu-sim-a71c,
split out of gpu-sim-qfgy by PI ruling 2026-12-06).

PI ruling 2026-12-02: "Scope the stage to artifacts whose RECORDS the branch CHANGES (metrics/journal
rows), not every artifact whose files it touches ... demanding a declared measuring mode for 8zqr forces a
FABRICATION -- its metrics.json embeds gpqueue job ids/states/timestamps and hand-authored prose, so a
generator would have to invent queue state."

Every arm here drives the CHECKER'S CLI in a scratch git repo and asserts its verdict -- exit status and the
sentence it prints -- because the property is about what the gate refuses, not about a helper's return value
(the lesson from gpu-sim-hyhk).
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECKER = REPO / "scripts" / "check_metrics_staleness.py"


def _git(root, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid")
    out = subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True, text=True, env=env)
    if out.returncode != 0:
        raise AssertionError("git %s failed: %s%s" % (" ".join(args), out.stdout, out.stderr))
    return out.stdout


class _ScratchRepo:
    """A throwaway git repo holding one artifact, so 'the branch changes X' is a fact, not a mock."""

    def __init__(self, tmp):
        self.root = Path(tmp)
        _git(self.root, "init", "-q", "-b", "main")
        _git(self.root, "config", "user.email", "t@example.invalid")
        _git(self.root, "config", "user.name", "t")
        (self.root / "scripts").mkdir()
        (self.root / "scripts" / "resolve_trunk.py").write_text("print('main')\n")

    def write(self, rel, text):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def commit(self, msg):
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-q", "-m", msg)

    def branch_and_commit(self, rel, text, msg):
        _git(self.root, "checkout", "-q", "-b", "lab/x")
        self.write(rel, text)
        self.commit(msg)

    def run_checker(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, str(CHECKER), "--root", str(self.root), "--base", "main"],
                              capture_output=True, text=True, env=env, timeout=300)


class A71cStalenessScopeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="a71c-scope-")
        self.repo = _ScratchRepo(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _base_artifact(self, name="demo"):
        """An artifact with a record and NO measure.json -- the state 8zqr is actually in."""
        self.repo.write("experiments/%s/metrics.json" % name, json.dumps({"n": 1}, indent=2) + "\n")
        self.repo.write("experiments/%s/run.sh" % name, "#!/bin/bash\necho ran\n")
        self.repo.commit("base")

    def test_a_code_only_edit_is_not_asked_for_a_declaration(self):
        """The plant: a branch that only edits an artifact's code must NOT be refused for a declaration."""
        self._base_artifact()
        self.repo.branch_and_commit("experiments/demo/run.sh", "#!/bin/bash\necho changed\n", "code only")
        out = self.repo.run_checker()
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("declares no measuring mode", out.stdout)
        self.assertIn("code-only: experiments/demo changes no record (run.sh)", out.stdout)

    def test_a_record_edit_still_demands_a_declaration(self):
        """The rule is NOT loosened: change the record and the missing declaration still refuses, by name."""
        self._base_artifact()
        self.repo.branch_and_commit("experiments/demo/metrics.json", json.dumps({"n": 2}, indent=2) + "\n",
                                    "record only")
        out = self.repo.run_checker()
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("demo: declares no measuring mode", out.stdout)

    def test_editing_a_shared_measurer_is_code_not_a_record(self):
        """8zqr's exact shape: a measurer living in another artifact's directory, edited by a branch."""
        self._base_artifact("shared")
        self._base_artifact("target")
        self.repo.write("experiments/shared/measure.py", "THRESHOLD = 1\n")
        self.repo.commit("add the shared measurer")
        self.repo.branch_and_commit("experiments/shared/measure.py", "THRESHOLD = 2\n", "shared code")
        out = self.repo.run_checker()
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("code-only: experiments/shared changes no record (measure.py)", out.stdout)

    def test_a_new_row_file_is_a_record(self):
        """Journal rows are records: adding one claims measurements, so the declaration is required."""
        self._base_artifact()
        self.repo.branch_and_commit("experiments/demo/measured_rows_v2.jsonl", '{"cell": 0}\n', "rows")
        out = self.repo.run_checker()
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("demo: declares no measuring mode", out.stdout)

    def test_a_declared_output_is_a_record_even_if_it_is_code_shaped(self):
        """measure.json may declare any file as generated; editing that file then IS a record change."""
        self._base_artifact()
        self.repo.write("experiments/demo/measure.json", json.dumps({
            "command": ["bash", "-c", "python3 gen.py"], "gpu": False, "wall_bound_s": 60,
            "outputs": ["metrics.json", "gen.py"]}, indent=2) + "\n")
        self.repo.write("experiments/demo/gen.py", "print('nope')\n")
        self.repo.commit("declare gen.py as an output")
        self.repo.branch_and_commit("experiments/demo/gen.py", "print('generated')\n", "edit declared output")
        out = self.repo.run_checker()
        # the artifact has a declaration, so it is CHECKED (and fails, because gen.py above does not write
        # metrics.json) -- the point is that it was NOT skipped as code-only
        self.assertNotIn("code-only: experiments/demo", out.stdout)

    def test_every_record_name_says_why_it_is_a_record(self):
        """The registry is the rule: a name that cannot state its reason is not a record."""
        sys.path.insert(0, str(REPO / "scripts"))
        try:
            import check_metrics_staleness as S
        finally:
            sys.path.pop(0)
        self.assertEqual(sorted(S.RECORD_NAMES), ["RUN.json", "job.json", "manifest.json",
                                                  "measure.json", "metrics.json"])
        for name, why in S.RECORD_NAMES.items():
            with self.subTest(name=name):
                self.assertTrue(why.strip(), "%s must state why it is a record" % name)
        self.assertEqual(sorted(S.RECORD_SUFFIXES), [".csv", ".jsonl"])


class A71cHistoricalRecordTest(unittest.TestCase):
    """The declaration contract (PI, 2026-12-11): a historical record is VERIFIED, never re-derived.

    measured_at <commit> + a sha256 per record file + why.  The commit must exist, the bytes must match,
    and the branch must not touch the record itself.  This is what lets an append-only record (ae2v) be
    audited on a later tree without being forced to reproduce there (which would be a fabrication).
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="a71c-hist-")
        self.repo = _ScratchRepo(self._tmp.name)
        self.repo.write("experiments/demo/metrics.json", json.dumps({"n": 1}, indent=2) + "\n")
        self.repo.write("experiments/demo/run.sh", "#!/bin/bash\necho ran\n")
        self.repo.write("experiments/demo/job.json", json.dumps({"job": "old"}, indent=2) + "\n")
        self.repo.commit("base")

    def tearDown(self):
        self._tmp.cleanup()

    def _declare(self, measured_at=None, digest=None, why="history measured before the model moved"):
        rec = self.repo.root / "experiments" / "demo" / "metrics.json"
        digest = digest or hashlib.sha256(rec.read_bytes()).hexdigest()
        measured_at = measured_at or _git(self.repo.root, "rev-parse", "HEAD").strip()
        self.repo.write("experiments/demo/historical_record.json",
                        json.dumps({"measured_at": measured_at,
                                    "record_sha256": {"metrics.json": digest},
                                    "why": why}, indent=2) + "\n")
        # the artifact is in scope (a declared artifact stays in scope even for code-only
        # edits) while measured_at stays the base commit whose tree is pinned.
        _git(self.repo.root, "checkout", "-q", "-b", "lab/declare")
        self.repo.commit("declare the record historical")

    def test_a_historical_record_is_verified_when_the_tree_is_untouched(self):
        """PASS arm: nothing under the artifact moved; the declaration itself is excluded."""
        self._declare()
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("HISTORICAL record verified", r.stdout)
        self.assertNotIn("does not produce", r.stdout)

    def test_a_code_edit_under_the_artifact_passes_and_is_named(self):
        """The RECORD SET is pinned, not the directory: code may move, and the report says so.

        gpu-sim-yc8k's whole change is ae2v's check.py; a directory pin would block the bead
        this one unblocks, so the pass must NAME the allowed edit instead of hiding it.
        """
        self._declare()
        self.repo.branch_and_commit("experiments/demo/check.py", "print('checker edit')\n",
                                    "edit the artifact's code only")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("HISTORICAL record verified", r.stdout)
        self.assertIn("code changed under the artifact (allowed, not a record): "
                      "experiments/demo/check.py", r.stdout)

    def test_a_new_code_file_is_allowed_and_named(self):
        self._declare()
        self.repo.branch_and_commit("experiments/demo/probe.py", "print('new probe')\n",
                                    "add a probe (code, not a record)")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("experiments/demo/probe.py", r.stdout)

    def test_a_new_untracked_record_still_fails(self):
        """'code allowed' must not become 'anything not committed is allowed'."""
        self._declare()
        self.repo.write("experiments/demo/extra.jsonl", '{"row": 1}\n')
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("experiments/demo/extra.jsonl is new under the artifact", r.stdout)

    def test_a_deleted_record_fails_naming_the_path(self):
        """The rule names DELETED as well as changed: dropping a record is still a record-set change."""
        self._declare()
        _git(self.repo.root, "checkout", "-q", "-b", "lab/delete")
        _git(self.repo.root, "rm", "-q", "experiments/demo/job.json")
        self.repo.commit("delete the queue record")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("experiments/demo/job.json differs from measured_at", r.stdout)
        self.assertIn("RECORD set", r.stdout)

    def test_a_changed_job_json_fails_even_with_the_hashed_record_intact(self):
        """The RECORD SET is pinned: job.json is not in record_sha256, and it still fails."""
        self._declare()
        self.repo.branch_and_commit("experiments/demo/job.json",
                                    json.dumps({"job": "new"}, indent=2) + "\n",
                                    "rewrite the queue record")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("experiments/demo/job.json differs from measured_at", r.stdout)

    def test_a_new_jsonl_fails(self):
        self._declare()
        self.repo.branch_and_commit("experiments/demo/rows.jsonl", '{"n": 2}\n', "add a row file")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("experiments/demo/rows.jsonl differs from measured_at", r.stdout)

    def test_an_untracked_file_under_the_artifact_fails(self):
        """Untracked is still a tree change: the pin cannot be dodged by not committing."""
        self._declare()
        self.repo.branch_and_commit("experiments/demo/check.py", "print('x')\n", "code only")
        self.repo.write("experiments/demo/notes.jsonl", '{"n": 3}\n')
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("experiments/demo/notes.jsonl is new under the artifact", r.stdout)

    def test_a_whitespace_only_edit_fails(self):
        """The pin is bytes, not JSON semantics: a reformat is a rewrite and says so."""
        self._declare()
        self.repo.branch_and_commit("experiments/demo/metrics.json",
                                    json.dumps({"n": 1}) + "\n",
                                    "reformat the record (same JSON, one line)")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("experiments/demo/metrics.json differs from measured_at", r.stdout)

    def test_a_rename_fails_naming_both_paths(self):
        """The pin is path-level: a rename is a change, and both names are reported."""
        self._declare()
        _git(self.repo.root, "checkout", "-q", "-b", "lab/rename")
        _git(self.repo.root, "mv", "experiments/demo/job.json", "experiments/demo/job2.json")
        self.repo.commit("rename the queue record")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("experiments/demo/job.json", r.stdout)
        self.assertIn("experiments/demo/job2.json", r.stdout)

    def test_rewriting_the_historical_record_fails(self):
        self._declare()
        self.repo.branch_and_commit("experiments/demo/metrics.json",
                                    json.dumps({"n": 2}, indent=2) + "\n", "rewrite the record")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("changes the historical record itself", r.stdout)

    def test_a_wrong_hash_fails(self):
        self._declare(digest="0" * 64)
        self.repo.branch_and_commit("experiments/demo/check.py", "print('x')\n", "code only")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("hashes to", r.stdout)

    def test_a_measured_at_that_is_not_a_commit_fails(self):
        self._declare(measured_at="f" * 40)
        self.repo.branch_and_commit("experiments/demo/check.py", "print('x')\n", "code only")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("is not a commit", r.stdout)


class NhsmHistoricalDeclarationMigrationTest(unittest.TestCase):
    """nhsm rework 2: a historical record's measure.json may migrate outputs->transcripts
    without re-pinning measured_at, provided the declared set is identical and the ORIGINAL
    bytes hash stays pinned; re-pinning measured_at to a branch commit is refused."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="a71c-migrate-")
        self.repo = _ScratchRepo(self._tmp.name)
        art = "experiments/demo/"
        self.repo.write(art + "gen.py", "print('gen')\n")
        self.repo.write(art + "metrics.json", json.dumps({"n": 1}, indent=2) + "\n")
        self.repo.write(art + "job.json", json.dumps({"job": "old"}, indent=2) + "\n")
        old = {"command": ["python3", "gen.py"], "gpu": False, "wall_bound_s": 60,
               "outputs": ["metrics.json", "job.json"]}
        self.repo.write(art + "measure.json", json.dumps(old, indent=2) + "\n")
        self.repo.commit("base with a two-output declaration")
        self.base = _git(self.repo.root, "rev-parse", "HEAD").strip()
        self.old_hashes = {
            rel: hashlib.sha256((self.repo.root / art / rel).read_bytes()).hexdigest()
            for rel in ("metrics.json", "job.json", "measure.json")
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _historical_text(self, measured_at, hashes):
        return json.dumps({"measured_at": measured_at, "record_sha256": hashes,
                           "why": "history measured at the base tree"}, indent=2) + "\n"

    def _migrate(self):
        new = {"command": ["python3", "gen.py"], "gpu": False, "wall_bound_s": 60,
               "outputs": ["metrics.json"], "transcripts": ["job.json"]}
        self.repo.write("experiments/demo/measure.json", json.dumps(new, indent=2) + "\n")

    def test_outputs_to_transcripts_migration_keeps_the_original_anchor_and_passes(self):
        _git(self.repo.root, "checkout", "-q", "-b", "lab/migrate")
        self._migrate()
        self.repo.write("experiments/demo/historical_record.json",
                        self._historical_text(self.base, self.old_hashes))
        self.repo.commit("migrate the declaration and declare the record historical")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("HISTORICAL record verified", r.stdout)
        self.assertIn("measure.json differs from measured_at only by the outputs/transcripts "
                      "declaration migration", r.stdout)

    def test_re_pinning_measured_at_to_the_migration_commit_fails(self):
        _git(self.repo.root, "checkout", "-q", "-b", "lab/migrate")
        self._migrate()
        self.repo.write("experiments/demo/historical_record.json",
                        self._historical_text(self.base, self.old_hashes))
        self.repo.commit("migrate")
        tip = _git(self.repo.root, "rev-parse", "HEAD").strip()
        new_hashes = dict(self.old_hashes)
        new_hashes["measure.json"] = hashlib.sha256(
            (self.repo.root / "experiments/demo/measure.json").read_bytes()).hexdigest()
        self.repo.write("experiments/demo/historical_record.json",
                        self._historical_text(tip, new_hashes))
        self.repo.commit("re-pin measured_at to the migration commit")
        r = self.repo.run_checker()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("not an ancestor of base", r.stdout)
        self.assertIn("may not be re-pinned to a branch commit", r.stdout)


if __name__ == "__main__":
    unittest.main()
