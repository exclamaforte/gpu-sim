"""gpu-sim-r4pp: nine measure.json declarations that could not produce what they declared.

The record (experiments/gpu-sim-r4pp/metrics.json) is derived by make_metrics.py from the
transcript of run.sh, which re-executes each artifact's own measuring mode through the gate's
copy-based checker. These tests are the CHEAP half: they import the same verify_declarations
module the artifact's audit uses (so the document, the record and the pin cannot drift) and
pin the SHAPE that made the nine fail, with negative controls that plant each shape.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "experiments" / "gpu-sim-r4pp"


def load_verify():
    spec = importlib.util.spec_from_file_location("r4pp_verify", ART / "verify_declarations.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V = load_verify()


def _artifact(tmp_path, aid, measure, metrics="{}"):
    exp = tmp_path / "experiments" / aid
    exp.mkdir(parents=True)
    (exp / "measure.json").write_text(json.dumps(measure))
    if metrics is not None:
        (exp / "metrics.json").write_text(metrics)
    return exp


def test_every_declaration_has_the_kind_the_bead_decided():
    rows, problems = V.audit(ROOT)
    assert problems == [], problems
    got = {r["id"]: r["kind"] for r in rows}
    want = {aid: kind for aid, (kind, _why) in V.EXPECTED.items()}
    assert got == want, got


def test_the_nine_are_all_reported_and_the_kinds_are_both_present():
    rows, problems = V.audit(ROOT)
    assert problems == []
    assert len(rows) == 9, rows
    kinds = sorted({r["kind"] for r in rows})
    assert kinds == ["generator", "historical"], kinds


def test_legacy_string_command_is_refused_by_name(tmp_path):
    # the tbc7 shape: a string command and tree-relative outputs, predating the copy contract
    exp = _artifact(tmp_path, "bead1", {"command": "python3 experiments/bead1/gen_metrics.py --check"})
    problems = V.validate_generator(json.loads((exp / "measure.json").read_text()), exp, tmp_path)
    assert any("legacy schema" in p for p in problems), problems


def test_declared_output_outside_the_artifact_is_refused(tmp_path):
    exp = _artifact(tmp_path, "bead2", {"command": ["bash", "run.sh"],
                                        "outputs": ["metrics.json", "../other/metrics.json"]})
    problems = V.validate_generator(json.loads((exp / "measure.json").read_text()), exp, tmp_path)
    assert any("outside the artifact" in p for p in problems), problems


def test_metrics_json_must_be_declared(tmp_path):
    exp = _artifact(tmp_path, "bead3", {"command": ["bash", "run.sh"], "outputs": ["job.json"]})
    (exp / "job.json").write_text("{}")
    (exp / "run.sh").write_text("true\n")
    problems = V.validate_generator(json.loads((exp / "measure.json").read_text()), exp, tmp_path)
    assert any("must list metrics.json" in p for p in problems), problems


def test_a_command_that_names_no_artifact_file_is_refused(tmp_path):
    # the legacy tbc7 shape also pointed the command at a path that does not exist in a copy
    exp = _artifact(tmp_path, "bead4", {"command": ["bash", "missing.sh"]})
    problems = V.validate_generator(json.loads((exp / "measure.json").read_text()), exp, tmp_path)
    assert any("names no file that exists" in p for p in problems), problems


def test_a_well_formed_generator_passes_the_controls(tmp_path):
    # NEGATIVE CONTROL for the four refusals above: the same validators accept the shape
    exp = _artifact(tmp_path, "bead5", {"command": ["bash", "run.sh"], "gpu": False,
                                        "wall_bound_s": 60, "outputs": ["metrics.json"]})
    (exp / "run.sh").write_text("echo '{}' > metrics.json\n")
    problems = V.validate_generator(json.loads((exp / "measure.json").read_text()), exp, tmp_path)
    assert problems == [], problems


def test_a_rewritten_historical_record_is_refused(tmp_path):
    # the pin is bytes, not JSON semantics: one flipped hash must be named
    real = ROOT / "experiments" / "gpu-sim-gj6k"
    decl = json.loads((real / "historical_record.json").read_text())
    assert V.validate_historical(decl, real, ROOT) == []
    doctored = json.loads(json.dumps(decl))
    first = sorted(doctored["record_sha256"])[0]
    doctored["record_sha256"][first] = "0" * 64
    problems = V.validate_historical(doctored, real, ROOT)
    assert any("may not be rewritten" in p for p in problems), problems
    assert any(first in p for p in problems), problems


def test_the_record_matches_the_committed_transcript():
    # metrics.json is a FUNCTION of output.log; make_metrics --check re-derives it
    r = subprocess.run([sys.executable, str(ART / "make_metrics.py"), "--check"],
                       capture_output=True, text=True, cwd=str(ROOT), timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
