#!/usr/bin/env python3
"""The committed record is a function of THIS RUN, not of the host (gpu-sim-ueel, PI ruling 2026-12-02).

The reviewer's plant that earned this file: with a foreign zero-byte `/dev/shm/gpusim-hqxw-4mib-REVIEWFOREIGN`
present, the 96l8 stage refused the artifact -- `segments_before: 1`, `segments_after: 1` -- because run.sh
counted every `^gpusim-hqxw` name on the host and every process running a shared binary. So a leftover from
another run, or another tenant's concurrent job, changed the record: the defect inverted, since cleaning that
host state is what this bead is FOR.

The arms below assert the PROPERTY (nothing host-wide enters the record), not a helper's return value:
`build()` is the function that writes metrics.json, and each arm drives it with the two environments the
ruling names and compares what a reader would get.
"""
import importlib.util
import json
import re
import unittest
from pathlib import Path

ART = Path(__file__).resolve().parents[1] / "experiments" / "gpu-sim-ueel"
LOG = ART / "output.log"
METRICS = ART / "metrics.json"
EVIDENCE = ART / "case_c_evidence.txt"


def _module():
    spec = importlib.util.spec_from_file_location("ueel_make_metrics", ART / "make_metrics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _flatten(doc, prefix=""):
    for k, v in doc.items():
        if isinstance(v, dict):
            yield from _flatten(v, prefix + k + ".")
        else:
            yield prefix + k, v


class UeelRunScopeTest(unittest.TestCase):

    def test_the_committed_record_carries_no_host_wide_count(self):
        """A host-wide observation in the record is the defect: name every field and refuse the class."""
        doc = json.loads(METRICS.read_text())
        flat = dict(_flatten(doc))
        forbidden = [k for k in flat if re.search(r"process|procs|_stray|segments?_all|host_note", k)]
        self.assertEqual(forbidden, [],
                         "host-wide observations must stay in output.log as host_note_* lines, never in "
                         "the record")
        # and the counts that ARE recorded must be the rid-scoped ones, by name
        self.assertEqual(set(doc["real_collective_through_the_queue"]),
                         {"pytest", "segments_before", "segments_after", "job_named", "mode",
                          "cpu_fallback_summary", "case_c_verdict"})
        self.assertEqual(set(doc["overrun_reproduced"]),
                         {"hang_return_code", "segments_for_the_run_after", "teardown_message_present"})

    def test_a_host_wide_observation_cannot_move_the_record(self):
        """BOUND ARM: the two host states the ruling names must produce ONE record.

        The synthetic logs are this tree's own committed transcript with only the host-wide note changed --
        the difference a foreign segment or a concurrent run would make.
        """
        mod = _module()
        text = LOG.read_text()
        m = re.search(r"^host_note_shared_bin_procs_after=(\d+)$", text, re.M)
        self.assertIsNotNone(m, "run.sh no longer emits the host-wide note this arm varies")
        quiet = text
        busy = re.sub(r"^host_note_shared_bin_procs_after=\d+$",
                      "host_note_shared_bin_procs_after=17", text, flags=re.M)
        self.assertNotEqual(quiet, busy)
        self.assertEqual(mod.build(quiet), mod.build(busy),
                         "a count taken over the whole host moved the committed record: scope it to this "
                         "run's rid")


    def test_every_case_b_number_the_record_carries_is_asserted_by_the_run(self):
        """PI RULE B (2026-12-02): a record that cannot fail is not a record.

        The reviewer's sharpest item and the gh9a shape: case B's hang_rc / segments_after / teardown_said were
        WRITTEN into the record but never asserted, so a reproduction that did not reproduce (run_ranks
        returned something else, the segment survived, the teardown never spoke) still produced an OK record.
        This arm ties each recorded field to the assertion of the variable it is printed from.
        """
        run_sh = (ART / "run.sh").read_text()
        for key in ("hang_rc", "segments_after", "teardown_said"):
            with self.subTest(key=key):
                printed = re.search(r'^echo "%s=\$([A-Z_]+)"' % key, run_sh, re.M)
                self.assertIsNotNone(
                    printed,
                    "%s is printed from a literal, not from a captured variable -- there is nothing to assert"
                    % key)
                var = printed.group(1)
                self.assertIn('chk "$%s" ' % var, run_sh,
                              "%s is recorded from \$%s but \$%s is never asserted, so a failed "
                              "reproduction writes an OK record" % (key, var, var))

    def test_a_failed_verdict_cannot_produce_a_record(self):
        """The verdict line is the gate between a failed run and a committed record."""
        mod = _module()
        text = LOG.read_text()
        self.assertIn("caseC_verdict=OK", text)
        broken = text.replace("caseC_verdict=OK", "caseC_verdict=FAIL")
        with self.assertRaises(SystemExit):
            mod.build(broken)

    def test_the_evidence_transcript_names_the_job_it_cites(self):
        """The device path is CITED, not pasted: the transcript names the id job.json names, and says which
        part of it is external. It must mean the same thing on the device and (as the gate runs it) with the
        device hidden, so the citation comes from job.json rather than from this run's own submission."""
        self.assertTrue(EVIDENCE.is_file(), "the case C transcript is missing (run.sh --measure writes it)")
        text = EVIDENCE.read_text()
        job_id = json.loads((ART / "job.json").read_text())["jobs"][0]["job_id"]
        cited = re.search(r"^cited_job=(\S+)$", text, re.M)
        self.assertIsNotNone(cited, "the transcript does not say which queue job it cites")
        self.assertEqual(cited.group(1), job_id,
                         "the transcript cites %r but job.json cites %r -- one of the two is stale"
                         % (cited.group(1), job_id))
        self.assertIn("external:", text, "the transcript must mark what part is external evidence")
        self.assertIn(job_id, text.split("external:", 1)[1],
                      "the job id must appear next to the sentence that cites it")
        run_job = re.search(r"^caseC_job=(\S+)$", text, re.M)
        self.assertIsNotNone(run_job, "the transcript must say whether THIS run submitted a job")

    def test_the_external_clause_claims_only_what_the_queue_store_holds(self):
        """Item (a), as the reviewer wrote it: the transcript claimed the queue record holds 'the run's own
        pytest summary'. It does not -- the store holds the INNER ranks' line and nothing else -- so the
        sentence asserted a provenance the record lacks. This arm asserts the CLAIM, not a number: the
        external clause must name the inner line and must not claim an outer pytest summary."""
        text = EVIDENCE.read_text()
        clause = text.split("external:", 1)[1] if "external:" in text else ""
        self.assertTrue(clause, "the transcript must mark what part is external evidence")
        self.assertIn("INNER ranks' line", clause,
                      "the clause must say what the queue-store record actually holds")
        self.assertNotIn("pytest summary. That is external", clause,
                         "the clause claims the store holds a pytest summary, which it does not")
        # the one true place for a pytest summary is this run's own line, and the clause must point there
        self.assertIn("caseC=", clause,
                      "the clause must say where the only pytest summary in this file comes from")
        # AND the SENTENCE'S SOURCE is checked, not only today's rendered copy: the committed file is
        # regenerated by every run, so a reader who follows the recipe would get the false clause back if
        # only the artifact were asserted (measured: a mutation that restored it in run.sh left this arm green).
        src = " ".join(re.findall(r'^\s*echo "([^"]*)"\s*$', (ART / "run.sh").read_text(), re.M))
        self.assertIn("INNER ranks' line", src,
                      "run.sh no longer prints what the queue store actually holds")
        self.assertNotIn("pytest summary. That is external", src,
                         "run.sh still prints the false clause: the store does not hold an outer pytest summary")

    def test_a_mode_that_submits_no_job_says_the_citation_is_not_its_own(self):
        """Item (b): `caseC_job=<none>` beside a literal job id reads as a provenance the record lacks.
        Whatever the mode, the file says in the SAME file which run submitted what -- so a reader cannot
        take the cited id for the source of these numbers."""
        text = EVIDENCE.read_text()
        run_job = re.search(r"^caseC_job=(\S+)$", text, re.M)
        note = re.search(r"^caseC_job_note=(.+)$", text, re.M)
        self.assertIsNotNone(run_job, "the transcript must say whether THIS run submitted a job")
        self.assertIsNotNone(note, "the transcript must say whose job the citation is, next to caseC_job")
        if run_job.group(1) == "<none>":
            self.assertIn("NO job", note.group(1))
            self.assertIn("SEPARATE", note.group(1))
            self.assertIn("not the source", note.group(1))
        else:
            self.assertIn("this run submitted that job", note.group(1))

    def test_the_measuring_and_verifying_modes_export_the_empty_device_list_themselves(self):
        """Item (c), PI steer: CPU-only BY CONSTRUCTION, not by instruction.

        The committed reproduce line is literally `bash run.sh --measure`; a reader who follows it must not
        reach the device. So the export must happen in the script BEFORE the case-C invocation, and the run
        must announce it. A recipe that needed an environment variable is what produced three accidental
        queue jobs (one timed out) in a reviewer's disposable tree.
        """
        run_sh = (ART / "run.sh").read_text()
        export = re.search(r'^\s*export CUDA_VISIBLE_DEVICES=""\s*$', run_sh, re.M)
        self.assertIsNotNone(export, "run.sh does not export the empty device list itself")
        announced = re.search(r'^\s*echo "cpu_only=1"\s*$', run_sh, re.M)
        self.assertIsNotNone(announced, "the CPU-only guarantee must be announced in the run's own output")
        case_c = re.search(r"^C_LINE=\"\$\(python3 -m pytest tests/test_hqxw_link_table\.py", run_sh, re.M)
        self.assertIsNotNone(case_c, "case C's invocation moved; this arm no longer locates the boundary")
        self.assertLess(export.start(), case_c.start(),
                        "the export must come BEFORE case C runs, or the real path can still submit a job")
        self.assertLess(announced.start(), case_c.start())
        self.assertIn('cpu_only_note=', run_sh,
                      "the run must SAY it exported the empty list, not only do it")
        # and the record derives the property from the run instead of repeating a literal
        self.assertIn("cpu_only=1", LOG.read_text(),
                      "the committed log carries no cpu_only line: it was not produced by this mode")
        doc = _module().build(LOG.read_text().replace("cpu_only=1", "cpu_only=0"))
        self.assertIs(doc["cpu_only"], False,
                      "metrics.json's cpu_only is a literal, not the run's own statement")
