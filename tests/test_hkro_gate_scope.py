"""gpu-sim-hkro: a gate record must say what it ran, and the next land must be able to read it.

The defect: `scripts/gate.sh --fast` runs every static stage and SKIPS the pytest suite, and nothing
in the gate's log directory said so. A green `--fast 15/15` was recorded and cited as if it covered
the suite; gpu-sim-vuoq landed that way with a post-land suite of 4 failed / 1333 passed.

These arms pin the three pieces that close it:
  * `scripts/gate_record.py` writes RUN.json into the gate dir, and a `skipped_suite` marker in fast
    mode only (so `ls` answers the question without parsing JSON);
  * `scripts/check_gate_citation_scope.py` refuses a citation that points at a fast gate dir without
    saying the suite did not run, reports a legacy dir as unknown, and passes a full-run citation;
  * `scripts/record_suite.py` parses a real pytest summary, records it, and its --check refuses a
    missing record, a failing record and a record whose tip is not in this branch's history.
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _git(root, *args):
    out = subprocess.run(["git"] + list(args), cwd=str(root), capture_output=True, text=True)
    assert out.returncode == 0, (args, out.stdout, out.stderr)
    return out.stdout.strip()


def _init_repo(td):
    root = Path(td) / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@e.com")
    _git(root, "config", "user.name", "t")
    (root / "README").write_text("x\n")
    _git(root, "add", "README")
    _git(root, "commit", "-qm", "initial")
    return root


def _load(name, path):
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- gate_record

def test_fast_mode_writes_the_marker_and_run_json():
    gr = _load("hkro_gate_record", ROOT / "scripts" / "gate_record.py")
    with tempfile.TemporaryDirectory() as td:
        written = gr.write_record(td, "fast", passed=17, failed=0, advisory=2, tip="abc1234")
        # the marker path is bound to a name on purpose: tests/test_no_unconditional_skips.py
        # flags any CALL whose function name contains "skip", and '(dir / "skipped_suite").exists'
        # reads as one (it is a path, not a skip site).
        marker = Path(td) / "skipped_suite"
        assert marker.exists(), written
        doc = json.loads((Path(td) / "RUN.json").read_text())
        # one comparison per assert on purpose: a single `and`-chain classifies as one BoolOp,
        # and the pre-submit's vacuous-test rule only counts plain comparisons (lab.py
        # _strength_of_assert_expr), so a chained test reads as having no assertions at all.
        assert doc["mode"] == "fast", doc
        assert doc["suite_ran"] is False, doc
        assert doc["stages_passed"] == 17, doc
        assert doc["advisory"] == 2, doc
        assert any("did NOT run" in c for c in doc["criteria"]), doc


def test_full_mode_records_that_the_suite_ran():
    gr = _load("hkro_gate_record2", ROOT / "scripts" / "gate_record.py")
    with tempfile.TemporaryDirectory() as td:
        gr.write_record(td, "full", passed=18, failed=0)
        marker = Path(td) / "skipped_suite"
        assert not marker.exists()
        doc = json.loads((Path(td) / "RUN.json").read_text())
        assert doc["suite_ran"] is True, doc
        assert doc["mode"] == "full", doc


def test_a_full_rerun_clears_a_stale_marker():
    """A directory reused for a full run must not keep claiming the suite was skipped."""
    gr = _load("hkro_gate_record3", ROOT / "scripts" / "gate_record.py")
    with tempfile.TemporaryDirectory() as td:
        marker = Path(td) / "skipped_suite"
        gr.write_record(td, "fast")
        assert marker.exists()
        gr.write_record(td, "full")
        assert not marker.exists()
        assert json.loads((Path(td) / "RUN.json").read_text())["suite_ran"] is True


# ---------------------------------------------------- check_gate_citation_scope

def _scope_repo(td, gate_text):
    """A repo with one artifact whose `gate` field is `gate_text`, committed on a branch."""
    root = _init_repo(td)
    (root / "scripts").mkdir()
    shutil.copy(str(ROOT / "scripts" / "check_gate_citation_scope.py"),
                str(root / "scripts" / "check_gate_citation_scope.py"))
    _git(root, "checkout", "-q", "-b", "lab/t")
    art = root / "experiments" / "gpu-sim-x"
    art.mkdir(parents=True)
    (art / "metrics.json").write_text(json.dumps({"gate": gate_text}, indent=2) + "\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "artifact")
    return root


def _run_scope(root):
    return subprocess.run([sys.executable, str(root / "scripts" / "check_gate_citation_scope.py"),
                           "--base", "main"], cwd=str(root), capture_output=True, text=True)


def test_a_citation_of_a_fast_gate_must_say_the_suite_did_not_run():
    with tempfile.TemporaryDirectory() as td:
        root = _scope_repo(td, "scripts/gate.sh --fast PASS; gate logs .lab/gate-logs/abc12345-20261202T000000Z")
        d = root / ".lab" / "gate-logs" / "abc12345-20261202T000000Z"
        d.mkdir(parents=True)
        marker = d / "skipped_suite"
        marker.write_text("suite NOT RUN\n")
        r = _run_scope(root)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "did NOT run" in r.stdout and "abc12345-20261202T000000Z" in r.stdout, r.stdout


def test_a_citation_that_says_the_suite_did_not_run_passes():
    with tempfile.TemporaryDirectory() as td:
        root = _scope_repo(td, "scripts/gate.sh --fast PASS, 18 hard stages; suite NOT RUN; "
                                 "gate logs .lab/gate-logs/beef1234-20261202T000000Z")
        d = root / ".lab" / "gate-logs" / "beef1234-20261202T000000Z"
        d.mkdir(parents=True)
        marker = d / "skipped_suite"
        marker.write_text("suite NOT RUN\n")
        r = _run_scope(root)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "OK: gate citation scope: 1 citation(s)" in r.stdout, r.stdout


def test_a_full_run_citation_needs_no_qualification():
    with tempfile.TemporaryDirectory() as td:
        root = _scope_repo(td, "gate logs .lab/gate-logs/cafe1234-20261202T000000Z")
        d = root / ".lab" / "gate-logs" / "cafe1234-20261202T000000Z"
        d.mkdir(parents=True)
        (d / "RUN.json").write_text(json.dumps({"mode": "full", "suite_ran": True}) + "\n")
        r = _run_scope(root)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)


def test_a_legacy_gate_dir_is_unknown_not_failed():
    """A gate dir written before this bead has no marker: report it, do not blame the branch."""
    with tempfile.TemporaryDirectory() as td:
        root = _scope_repo(td, "gate logs .lab/gate-logs/d00d1234-20260101T000000Z")
        (root / ".lab" / "gate-logs" / "d00d1234-20260101T000000Z").mkdir(parents=True)
        r = _run_scope(root)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "UNVERIFIABLE" in r.stdout, r.stdout


# ------------------------------------------------------------- record_suite

def test_pytest_summary_is_parsed():
    rs = _load("hkro_record_suite", ROOT / "scripts" / "record_suite.py")
    counts, elapsed = rs.parse_pytest_output(
        "some output\n4 failed, 1333 passed, 21 skipped in 1039.00s\n")
    assert counts == {"failed": 4, "passed": 1333, "skipped": 21}, counts
    assert elapsed == 1039.0, elapsed


def test_pytest_summary_that_is_absent_records_nothing():
    rs = _load("hkro_record_suite2", ROOT / "scripts" / "record_suite.py")
    assert rs.parse_pytest_output("killed before the summary\n") == (None, None)


def _suite_mod(root):
    rs = _load("hkro_record_suite_mod", ROOT / "scripts" / "record_suite.py")
    rs.ROOT = root
    rs.RECORD = Path(root) / "docs" / "suite_record.json"
    return rs


def test_check_refuses_a_missing_record():
    with tempfile.TemporaryDirectory() as td:
        root = _init_repo(td)
        rs = _suite_mod(root)
        assert rs.do_check() == 1
        assert rs.RECORD.parent.exists() is False or not rs.RECORD.exists()


def test_check_refuses_a_record_from_a_tip_not_in_this_history():
    """A record from a rewritten tip is not evidence about this branch."""
    with tempfile.TemporaryDirectory() as td:
        root = _init_repo(td)
        _git(root, "checkout", "-q", "--orphan", "side")
        (root / "side").write_text("y\n")
        _git(root, "add", "side")
        _git(root, "commit", "-qm", "side")
        side = _git(root, "rev-parse", "HEAD")
        _git(root, "checkout", "-q", "main")
        rs = _suite_mod(root)
        rs.RECORD.parent.mkdir(parents=True, exist_ok=True)
        rs.RECORD.write_text(json.dumps({"tip": side, "rc": 0, "passed": 1, "failed": 0}) + "\n")
        assert rs.do_check() == 1


def test_check_refuses_a_record_of_a_failing_suite():
    """'main was red at tip X' must be visible, not converted into a pass by being recorded."""
    with tempfile.TemporaryDirectory() as td:
        root = _init_repo(td)
        head = _git(root, "rev-parse", "HEAD")
        rs = _suite_mod(root)
        rs.RECORD.parent.mkdir(parents=True, exist_ok=True)
        rs.RECORD.write_text(json.dumps({"tip": head, "rc": 1, "passed": 1333, "failed": 4,
                                         "skipped": 21}) + "\n")
        assert rs.do_check() == 1


def test_check_accepts_a_green_record_on_this_history():
    with tempfile.TemporaryDirectory() as td:
        root = _init_repo(td)
        head = _git(root, "rev-parse", "HEAD")
        rs = _suite_mod(root)
        rs.RECORD.parent.mkdir(parents=True, exist_ok=True)
        rs.RECORD.write_text(json.dumps({"tip": head, "rc": 0, "passed": 1500, "failed": 0,
                                         "skipped": 21, "recorded_at": "2026-12-02T00:00:00Z"}) + "\n")
        assert rs.do_check() == 0


def test_from_log_records_a_run_that_already_happened():
    """The land path already runs the suite; recording must not require running it twice."""
    with tempfile.TemporaryDirectory() as td:
        root = _init_repo(td)
        log = Path(td) / "suite.log"
        log.write_text("....\n1500 passed, 21 skipped in 480.00s\n")
        rs = _suite_mod(root)
        assert rs.do_from_log(str(log)) == 0
        doc = json.loads(rs.RECORD.read_text())
        assert doc["passed"] == 1500, doc
        assert doc["skipped"] == 21, doc
        assert doc["rc"] == 0, doc
        assert doc["tip"] == _git(root, "rev-parse", "HEAD"), doc


def test_the_written_record_carries_the_load_the_run_saw():
    """PI ruling item 3: the durable record is 'tip + rc + counts + LOAD + wall'.

    The reviewer's blocking item: load was absent, so a green record could not say whether it was measured on an
    idle box or next to other labs' suites -- and this box runs ~20 under other projects' work. This arm pins the
    FIELD SET, so a future edit that drops load goes red instead of passing (the arms before it asserted rc and
    counts only, which is how the omission survived).
    """
    with tempfile.TemporaryDirectory() as td:
        root = _init_repo(td)
        rs = _suite_mod(root)
        doc = rs._record("deadbee", {"passed": 3, "failed": 0, "skipped": 0}, 12.5,
                         "python3 -m pytest tests/ -q")
        assert set(doc) >= {"tip", "rc", "passed", "failed", "errors", "skipped",
                            "elapsed_s", "load_1_5_15", "command", "recorded_at"}, sorted(doc)
        load = doc["load_1_5_15"]
        assert isinstance(load, list) and len(load) == 3, load
        # either the real load or an explicit unknown ([None,None,None]) -- never a fabricated 0.0
        assert all(x is None for x in load) or all(isinstance(x, float) for x in load), load


def test_a_record_parsed_from_a_log_says_the_load_is_UNKNOWN():
    """A parsed log does not carry the load, so --from-log must record UNKNOWN explicitly, not omit it."""
    with tempfile.TemporaryDirectory() as td:
        root = _init_repo(td)
        rs = _suite_mod(root)
        log = Path(td) / "suite.log"
        log.write_text("1333 passed, 2 skipped in 41.00s\n")
        doc = rs._record(_git(root, "rev-parse", "HEAD"),
                         {"passed": 1333, "skipped": 2}, 41.0, "pytest (from log)",
                         load=[None, None, None])
        assert doc["load_1_5_15"] == [None, None, None], doc


def test_the_production_entry_writes_the_record():
    """The arms must drive the PRODUCTION entry, not write_record on a temp dir.

    Reviewer verdict on dbb04ed2, blocking item 1: all sixteen arms called
    write_record directly, so a gate that never invoked the writer passed every
    arm -- the check-that-cannot-fail shape this bead exists to remove. This arm
    runs the exact command line gate.sh runs (the module's CLI), and it covers
    the ACTUAL-suite fact: a full-mode run that never reached the suite stage
    must record suite_ran false, not 'full therefore the suite ran'.
    """
    with tempfile.TemporaryDirectory() as td:
        fast = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gate_record.py"),
             "--dir", td, "--mode", "fast", "--suite-ran", "false",
             "--passed", "3", "--failed", "0", "--advisory", "0",
             "--tip", "abc1234", "--started", "2026-12-06T00:00:00Z"],
            capture_output=True, text=True)
        assert fast.returncode == 0, fast.stderr
        doc = json.loads((Path(td) / "RUN.json").read_text())
        assert doc["mode"] == "fast", doc
        assert doc["suite_ran"] is False, doc
        assert doc["stages_passed"] == 3, doc
        marker = Path(td) / "skipped_suite"
        assert marker.exists(), doc
    with tempfile.TemporaryDirectory() as td:
        full = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gate_record.py"),
             "--dir", td, "--mode", "full", "--suite-ran", "false",
             "--passed", "0", "--failed", "1", "--tip", "abc1234"],
            capture_output=True, text=True)
        assert full.returncode == 0, full.stderr
        doc = json.loads((Path(td) / "RUN.json").read_text())
        assert doc["suite_ran"] is False, doc
        assert any("did NOT run" in c for c in doc["criteria"]), doc


def test_gate_sh_writes_the_record_on_every_exit_path():
    """Pin the CALL SITE against gate.sh: the writer must run from the EXIT trap.

    The measured regression this round: scripts/gate_record.py had NO production
    caller (a rebase conflict resolution dropped the block), so every new gate
    dir stayed 'legacy', and the citation checker passed it as UNVERIFIABLE.
    A pin on the source is the arm that goes red when the invocation is removed
    again -- the same shape as tests/test_cywp_headroom.py's stage pin.
    """
    src = (ROOT / "scripts" / "gate.sh").read_text()
    assert "trap end_report EXIT" in src, "the single record site is the EXIT trap"
    assert "end_report() {" in src, src[-2000:]
    body = src.split("end_report() {", 1)[1].split("\ntrap end_report EXIT", 1)[0]
    assert "gate_record.py" in body, "gate.sh does not call the record writer"
    assert "--dir \"$GATE_RUN_LOG_DIR\"" in body, body
    assert "--suite-ran" in body, "the record must carry the ACTUAL suite fact"
    assert "record_suite.py --check" in src, \
        "the durable suite record is not read by any gate stage"
    # reviewer item 1 on 7cb0578c: installed after the aborts, the trap recorded nothing for them.
    # The behavioral arms above force both aborts; this pins the ORDER in the source too.
    assert src.index("trap end_report EXIT") < src.index("if [ -d /dev/shm ]"), \
        "the EXIT trap must be installed BEFORE the preflight that can abort"
    assert src.index("trap end_report EXIT") < src.index('GATE_LOG="$GATE_TMP/gate.$$.out"'), \
        "the EXIT trap must be installed BEFORE the log-creation abort"


def test_the_citation_scope_states_its_boundary_on_every_run():
    """A green citation line must say what the stage did NOT read.

    Reviewer item 3: the stage reads artifact 'gate' fields only; the four
    measured 15/15 citations lived in comments/verdicts, which are post-gate and
    cannot be read here. The boundary is printed on every run (and the
    zero-citation case says VACUOUS instead of a bare OK).
    """
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_gate_citation_scope.py"), "--all"],
        capture_output=True, text=True, cwd=str(ROOT))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "scope: artifact metrics.json 'gate' fields only" in out.stdout, out.stdout
    assert "bead comments and" in out.stdout, out.stdout


def _run_gate(env_extra=None, read_only_tmp=False, dirty=False, timeout=900):
    """Run the PRODUCTION gate entry with --fast; return (CompletedProcess, gate run dir or None).

    dirty=True dirties one TRACKED file for the duration of the run, so the dirty-at-start guard (and
    only it) fires; the file's bytes are restored in finally, never via a tree-scoped git command.
    """
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    tmp = ROOT / ".lab" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    old_mode = None
    dirty_path = old_bytes = None
    try:
        if read_only_tmp:
            old_mode = tmp.stat().st_mode
            tmp.chmod(0o555)
        if dirty:
            rel = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"],
                                          text=True).splitlines()[0]
            dirty_path = ROOT / rel
            old_bytes = dirty_path.read_bytes()
            dirty_path.write_bytes(old_bytes + b"\n")
        out = subprocess.run(["bash", "scripts/gate.sh", "--fast"], cwd=str(ROOT), env=env,
                             capture_output=True, text=True, timeout=timeout)
    finally:
        if dirty_path is not None:
            dirty_path.write_bytes(old_bytes)
        if old_mode is not None:
            tmp.chmod(old_mode)
    match = re.search(r"^gate logs: (.+)$", out.stdout, re.M)
    return out, (Path(match.group(1).strip()) if match else None)


def test_an_abort_before_the_stage_loop_still_writes_the_record():
    """Reviewer item 1 on 7cb0578c: the EXIT trap must be installed BEFORE the preflight aborts.

    The first fix installed the trap after the two abort_early exits, so an abort wrote no RUN.json --
    the same shape as a headroom guard after the suite. This arm FORCES the first abort (the shm
    preflight refuses any usage at threshold 0) and asserts the record exists for the aborted run.
    """
    out, rundir = _run_gate({"SHM_THRESHOLD_PCT": "0"})
    assert out.returncode == 1, out.stdout + out.stderr
    assert "GATE ABORTED" in out.stderr, out.stdout + out.stderr
    assert "no stage ran" in (out.stdout + out.stderr), out.stdout + out.stderr
    assert rundir is not None, "the gate printed no 'gate logs:' line: %s" % (out.stdout + out.stderr)
    doc = json.loads((rundir / "RUN.json").read_text())
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    assert doc["tip"] == head, doc
    assert (doc["stages_passed"], doc["stages_failed"]) == (0, 0), doc
    # PI 2026-12-06: the zeros must say WHY they are zeros, and where the gate stopped.
    assert "shared-memory preflight refused" in doc.get("aborted_early", ""), doc
    assert "scripts/gate.sh:" in doc["aborted_early"], doc
    assert doc.get("expected_stages") == 19, doc


def test_an_unwritable_gate_log_still_writes_the_record():
    """The SECOND early abort (gate.sh's own `: > "$GATE_LOG"`), forced with a read-only .lab/tmp."""
    out, rundir = _run_gate(read_only_tmp=True)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "cannot write" in out.stderr, out.stdout + out.stderr
    assert rundir is not None, "the gate printed no 'gate logs:' line: %s" % (out.stdout + out.stderr)
    doc = json.loads((rundir / "RUN.json").read_text())
    assert (doc["stages_passed"], doc["stages_failed"]) == (0, 0), doc
    assert "cannot write" in doc.get("aborted_early", ""), doc
    assert "scripts/gate.sh:" in doc["aborted_early"], doc


def test_a_dirty_worktree_abort_names_the_reason_and_the_path():
    """PI 2026-12-06: the CHEAPEST early abort is a dirty worktree, and it must say so.

    The 18:48 records carried stages_passed 0 / stages_failed 0 / suite_ran false with no reason, so a
    land predicate could not tell a refused gate from an empty one. This arm forces the dirty-at-start
    guard (the gate now refuses it), and asserts the record carries the guard label, the path and the
    call site -- not just the zeros.
    """
    out, rundir = _run_gate(dirty=True)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "worktree is dirty at start" in out.stderr, out.stdout + out.stderr
    assert rundir is not None, "the gate printed no 'gate logs:' line: %s" % (out.stdout + out.stderr)
    doc = json.loads((rundir / "RUN.json").read_text())
    reason = doc.get("aborted_early", "")
    assert "dirty at start" in reason, doc
    assert "[scripts/gate.sh:" in reason, doc
    rel = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True).splitlines()[0]
    assert rel in reason, (rel, reason)   # the guard must name the path whose CONTENT differs
    assert (doc["stages_passed"], doc["stages_failed"]) == (0, 0), doc


def test_the_land_predicate_refuses_a_zero_stage_record_without_a_reason():
    """PI 2026-12-06's rule, encoded: a record must name its stages, and a subset must be visible.

    A record with stages_passed == 0 and no aborted_early reason is UNVERIFIABLE; a record with counts
    but no stages[] list is unreadable (3 stages cannot be told from a truncated 19); a record whose
    stage logs are absent is not evidence. The 18:48 shape is the fixture, because it made the rule.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import gate_record
    # one plain comparison per assert on purpose: the pre-submit's vacuous-test rule only counts
    # Compare nodes (lab.py _strength_of_assert_expr), so an `and`-chain reads as no assertions.
    shape_1848 = {"mode": "fast", "suite_ran": False, "stages_passed": 0,
                  "stages_failed": 0, "advisory": 0}
    ok, why = gate_record.is_landable(shape_1848)
    assert ok is False, (ok, why)
    assert "UNVERIFIABLE" in why, (ok, why)
    ok, why = gate_record.is_landable(dict(shape_1848, aborted_early="dirty at start [scripts/gate.sh:174]"))
    assert ok is False, (ok, why)
    assert "aborted" in why, (ok, why)
    # counts without the stage list: the 19:23 shape (3 stages, no logs, no reason)
    ok, why = gate_record.is_landable({"mode": "fast", "suite_ran": False,
                                       "stages_passed": 3, "stages_failed": 0})
    assert ok is False, (ok, why)
    assert "no stages" in why, (ok, why)
    # a named-but-truncated run is a subset, not a scope
    truncated = {"mode": "fast", "suite_ran": False, "stages_passed": 1, "stages_failed": 0,
                 "stages": [{"name": "docs section 0 vs model", "outcome": "pass"}],
                 "expected_stages": 19}
    ok, why = gate_record.is_landable(truncated)
    assert ok is False, (ok, why)
    assert "truncated" in why, (ok, why)
    # a complete run with every log present IS landable
    with tempfile.TemporaryDirectory() as td:
        stages = [{"name": "docs section 0 vs model", "outcome": "pass"},
                  {"name": "deletes landed", "outcome": "pass"}]
        (Path(td) / "docs_section_0_vs_model.log").write_text("ok\n")
        (Path(td) / "deletes_landed.log").write_text("ok\n")
        complete = {"mode": "fast", "suite_ran": False, "stages_passed": 2, "stages_failed": 0,
                    "stages": stages, "expected_stages": 2}
        ok, why = gate_record.is_landable(complete, directory=td)
        assert ok is True, (ok, why)
        ok, why = gate_record.is_landable(complete)
        assert ok is False, (ok, why)
        assert "directory" in why, (ok, why)
        (Path(td) / "deletes_landed.log").unlink()
        ok, why = gate_record.is_landable(complete, directory=td)
        assert ok is False, (ok, why)
        assert "no stage log" in why, (ok, why)


def test_a_citation_of_an_aborted_gate_must_say_it_aborted():
    with tempfile.TemporaryDirectory() as td:
        root = _scope_repo(td, "scripts/gate.sh --fast PASS; gate logs .lab/gate-logs/abc12345-20261202T000000Z")
        d = root / ".lab" / "gate-logs" / "abc12345-20261202T000000Z"
        d.mkdir(parents=True)
        (d / "RUN.json").write_text(json.dumps({
            "mode": "fast", "suite_ran": False, "stages_passed": 0,
            "aborted_early": "worktree is dirty at start (README) [scripts/gate.sh:174]",
        }) + "\n")
        r = _run_scope(root)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "ABORTED" in r.stdout and "dirty at start" in r.stdout, r.stdout


def test_a_zero_stage_record_without_a_reason_is_unverifiable():
    with tempfile.TemporaryDirectory() as td:
        root = _scope_repo(td, "scripts/gate.sh --fast PASS; suite NOT RUN; "
                              "gate logs .lab/gate-logs/abc12345-20261202T000000Z")
        d = root / ".lab" / "gate-logs" / "abc12345-20261202T000000Z"
        d.mkdir(parents=True)
        (d / "RUN.json").write_text(json.dumps({"mode": "fast", "suite_ran": False,
                                                 "stages_passed": 0}) + "\n")
        r = _run_scope(root)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "UNVERIFIABLE" in r.stdout and "0 and no aborted_early" in r.stdout, r.stdout


def test_a_non_ignored_lab_file_does_not_abort_the_gate(capfd):
    """NEGATIVE CONTROL for the dirty-worktree refusal (reviewer ruling, PI 2026-12-06).

    TWO false-positive classes, one real gate run:
      * the digest has excluded .lab since gpu-sim-4l2s; snapshot_paths had not, so the guard
        refused every gate run with untracked .lab state (the fourth shape-of-the-night instance);
      * at 22:18:31 the guard named .agents/skills/beads/SKILL.md dirty while its mtime was EIGHT
        HOURS old -- a stale index stat / race. The guard now re-confirms dirt by CONTENT
        (git diff --quiet HEAD) and refuses only when the bytes differ.
    This arm creates a NON-IGNORED .lab file AND touches a tracked file's mtime without changing
    its bytes, runs the PRODUCTION gate, and asserts it does NOT abort and keeps a real stage count.
    (The dirty arm above drives the firing side; a guard is a predicate and needs both arms.)

    gpu-sim-c7dk: this arm runs the PRODUCTION fast gate, whose append-only stage takes ~480s --
    right at the outer gate's no-output stall window (nested gate log 20:44-20:52). The heartbeat
    writes live lines to fd 1 (pytest capture disabled only around _run_gate) every 45s so the
    outer gate monitor sees progress; it changes no assertion and no gate-output parsing.
    """
    probe = ROOT / ".lab" / "negative-control-probe"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("lab runtime state, not what a gate grades\n")
    rel = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True).splitlines()[0]
    tracked = ROOT / rel
    st = tracked.stat()
    stop = threading.Event()

    def _heartbeat():
        while not stop.wait(45.0):
            os.write(1, b"[hkro] nested fast gate still running\n")

    beat = threading.Thread(target=_heartbeat, daemon=True)
    beat.start()
    try:
        os.utime(tracked, ns=(st.st_atime_ns, st.st_mtime_ns + 3600 * 10**9))
        with capfd.disabled():
            out, rundir = _run_gate(timeout=900)
    finally:
        stop.set()
        beat.join(timeout=5)
        os.utime(tracked, ns=(st.st_atime_ns, st.st_mtime_ns))
        probe.unlink()
    assert "GATE ABORTED" not in out.stderr, out.stdout + out.stderr
    assert rundir is not None, "the gate printed no 'gate logs:' line: %s" % (out.stdout + out.stderr)
    doc = json.loads((rundir / "RUN.json").read_text())
    assert "aborted_early" not in doc, doc
    assert doc["stages_passed"] + doc["stages_failed"] >= 1, doc
    # the record must name what ran (reviewer re-measure, 2026-12-06): counts alone let a truncated
    # gate look like a scoped one, and a record whose logs are absent is not evidence.
    assert isinstance(doc.get("stages"), list), doc
    assert len(doc["stages"]) >= doc["stages_passed"] + doc["stages_failed"], doc
    assert doc.get("expected_stages") == 19, doc
    sys.path.insert(0, str(ROOT / "scripts"))
    import gate_record
    landable, why = gate_record.is_landable(doc, directory=rundir)
    # this arm proves the DIRTY GUARD stayed silent and the record is READABLE; whether the gate is
    # green is another question (other stages may be red on this host). The only acceptable refusal
    # here is a named failing stage -- never aborted_early, truncation or a missing log.
    if not landable:
        assert why.startswith("stage(s) failed"), (landable, why)
