"""gpu-sim-q2lx: one stage slug for pass and fail; withheld counted by position.

Two defects from the VALIDATED review of gpu-sim-3s8w:
  * gate.sh run_hard computes a slug with tr and gate_stage_report.py recomputed
    it with re.sub, so close audit (concrete artifacts) was written under two
    different names on the pass and fail paths;
  * the withheld count used a set of line TEXTS, so repeated lines counted once
    (the 100-identical-line log claimed 98 withheld where 74 lines were hidden).
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts" / "gate.sh"
REPORT = ROOT / "scripts" / "gate_stage_report.py"


def _tmp_root():
    tmp = ROOT / ".lab" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp


def _run_report(stage, log_path, outdir, slug=None):
    cmd = [sys.executable, str(REPORT), "--stage", stage,
           "--log", str(log_path), "--copy-to", str(outdir)]
    if slug is not None:
        cmd += ["--slug", slug]
    return subprocess.run(cmd, capture_output=True, text=True)


def _withheld(stdout):
    m = re.search(r"\.\.\. (\d+) more lines withheld", stdout)
    assert m is not None, f"no withheld line in report stdout: {stdout!r}"
    return int(m.group(1))


def _stage_names():
    text = GATE.read_text()
    names = re.findall(r'^\s*run_hard "([^"]+)"', text, re.M)
    assert len(names) >= 13, (
        f"parsed only {len(names)} run_hard stage names from gate.sh: {names}")
    return text, names


def _shell_slug(name):
    """Run the slug expression gate.sh actually uses for this stage name."""
    text = GATE.read_text()
    m = re.search(r"^\s*slug=\$\(printf '%s' \"\$name\" \| ([^)]+)\)\s*$", text, re.M)
    assert m is not None, (
        "gate.sh must keep one shell slug computation of the form "
        "slug=$(printf '%s' \"$name\" | <pipeline>) so this test can execute it")
    cmd = "printf '%s' \"$1\" | " + m.group(1)
    out = subprocess.run(["/bin/bash", "-c", cmd, "slug", name],
                         capture_output=True, text=True)
    assert out.returncode == 0, (name, out.returncode, out.stderr)
    return out.stdout


def _close_audit_like_lines():
    """Synthetic 169-line close-audit-shaped log, without reading live .lab state.

    Shape pinned to the real log's properties (measured 2026-11-20): 169 lines,
    83 distinct lines (86 duplicate extras), a 25-line tail containing 22
    distinct lines, and no id/summary line.
    """
    repeated = [
        "    {",
        '      "concrete": false,',
        '      "why": [],',
        '      "disqualified_by": [],',
        '      "bare_close": false,',
        '      "wont_fix": false,',
        '      "close_reason": "Closed",',
        '      "acknowledged": true,',
        '      "scope": "fab-audit",',
        '      "kind": "close-audit",',
        '      "reports_only": true,',
        '      "id_prefix": "gpu-sim-u2o",',
        '      "violations": [',
        '      "count": 10,',
        '      "closed": 67,',
        '      "in_scope": 76,',
        '      "audit_id": "920bc3db77ccaad9",',
        '      "acceptance": "concrete artifact path",',
        '      "coverage_proven": true,',
        '      "primary_rc": 0,',
        '      "independent_rc": 0,',
        "    },",
    ]
    counts = [10] * 7 + [9, 8, 5, 4, 2] + [1] * 10
    assert len(repeated) == 22
    assert len(counts) == 22
    assert sum(counts) == 108
    singles = [f'      "note_{i:02d}": "audit record {i:02d}",' for i in range(61)]
    tail = repeated + [repeated[0], repeated[1], repeated[7]]
    first = []
    for value, count in zip(repeated, counts):
        first += [value] * (count - tail.count(value))
    first += singles
    lines = first + tail
    assert len(lines) == 169
    assert len(set(lines)) == 83
    assert len(set(lines[-25:])) == 22
    id_matches = [ln for ln in lines
                  if re.match(r"^(FAILED|ERROR) ", ln)
                  or "failed," in ln
                  or "error during collection" in ln]
    assert len(id_matches) == 0, id_matches[:3]
    return lines


def test_one_slug_for_every_stage_and_pass_fail_copies_match():
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as td:
        td = Path(td)
        text, names = _stage_names()
        assert "pytest tests/" in names
        assert "close audit (concrete artifacts)" in names
        assert "metrics staleness (re-measured)" in names

        # The failing path copies through gate_stage_report.py; gate.sh must pass
        # the slug computed once in run_hard, the same slug the passing path uses.
        call_lines = [ln for ln in text.splitlines()
                      if "scripts/gate_stage_report.py" in ln]
        assert len(call_lines) == 1, call_lines
        call = call_lines[0]
        assert '--stage "$name"' in call
        assert '--copy-to "$GATE_RUN_LOG_DIR"' in call
        assert '--slug "$slug"' in call

        shells = {}
        for name in names:
            sh = _shell_slug(name)
            assert sh != "", f"empty slug for stage {name!r}"
            shells[name] = sh
        assert len(set(shells.values())) == len(shells), f"slug collision: {shells}"
        assert shells["close audit (concrete artifacts)"] == "close_audit_concrete_artifacts"
        assert shells["metrics staleness (re-measured)"] == "metrics_staleness_re-measured"

        log = td / "stage.log"
        log.write_text("FAILED tests/a.py::test_x\n")
        for i, name in enumerate(names):
            # default transform (no --slug) must equal the shell passing-run name
            outdir = td / f"default-{i}"
            r = _run_report(name, log, outdir)
            assert r.returncode == 0, (name, r.stdout, r.stderr)
            copied = sorted(p.name for p in outdir.iterdir())
            assert copied == [shells[name] + ".log"], (
                f"stage {name!r}: report copy {copied} != shell passing-run name "
                f"[{shells[name]!r} + '.log']")

        # the previously divergent stages through the gate.sh argument form
        for name in ("close audit (concrete artifacts)",
                     "metrics staleness (re-measured)"):
            outdir = td / ("explicit-" + shells[name])
            r = _run_report(name, log, outdir, slug=shells[name])
            assert r.returncode == 0, (name, r.stdout, r.stderr)
            copied = sorted(p.name for p in outdir.iterdir())
            assert copied == [shells[name] + ".log"], copied
            assert "__" not in copied[0], copied


def test_withheld_counts_positions_for_three_shapes():
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as td:
        td = Path(td)

        # shape 1: distinct 63-line plant -> 38 withheld
        distinct63 = ["progress %02d" % i for i in range(60)]
        distinct63 += ["FAILED tests/a.py::test_one", "FAILED tests/b.py::test_two"]
        distinct63 += ["2 failed, 3 passed in 0.02s"]
        assert len(distinct63) == 63
        assert len(set(distinct63)) == 63

        # shape 2: 100 lines, 99 identical + one id line outside the tail -> 74
        identical100 = ["FAILED tests/a.py::test_one"] + ["same progress line"] * 99
        assert len(identical100) == 100
        assert len(set(identical100)) == 2

        # shape 3: 169-line close-audit-shaped log -> 144 (text-set count said 147)
        close169 = _close_audit_like_lines()

        for label, lines, expected in (
                ("distinct_63", distinct63, 38),
                ("identical_100", identical100, 74),
                ("close_audit_169", close169, 144)):
            # expected by position, computed independently of the examples
            id_pos = [i for i, ln in enumerate(lines)
                      if re.match(r"^(FAILED|ERROR) ", ln)
                      or "failed," in ln
                      or "error during collection" in ln]
            tail = set(range(len(lines) - min(len(lines), 25), len(lines)))
            printed_pos = set(id_pos[-40:]) | tail
            by_position = len(lines) - len(printed_pos)
            assert by_position == expected, (label, by_position, expected)

            log = td / (label + ".log")
            log.write_text("\n".join(lines) + "\n")
            out = td / (label + "_out")
            r = _run_report("trunk refs agree", log, out)
            assert r.returncode == 0, (label, r.stdout, r.stderr)
            got = _withheld(r.stdout)
            assert got == expected, (
                f"{label}: report withheld {got} != {expected}; stdout={r.stdout}")


def test_comma_passing_summary_prints_no_ids_header():
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as td:
        td = Path(td)
        log = td / "passing.log"
        log.write_text("all good\n3 passed, 1 skipped in 2s\n")
        out = td / "out"
        r = _run_report("docs section 0 vs model", log, out)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "--- failing ids / summary ---" not in r.stdout
        assert "full log:" in r.stdout
        assert (out / "docs_section_0_vs_model.log").is_file()

        # positive control: a real failing comma summary still prints the header
        fail_log = td / "failing.log"
        fail_log.write_text("all good\n1 failed, 2 passed in 2s\n")
        out2 = td / "out2"
        r2 = _run_report("docs section 0 vs model", fail_log, out2)
        assert r2.returncode == 0, (r2.returncode, r2.stdout, r2.stderr)
        assert "--- failing ids / summary ---" in r2.stdout
