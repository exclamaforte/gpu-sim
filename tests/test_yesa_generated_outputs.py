"""gpu-sim-yesa: the staleness stage is the check that a DECLARED generator-owned output is generated.

PI ruling 2026-12-02: `scripts/check_deletes_landed.py` skips a path only when the artifact DECLARES it
as a generated output (`experiments/<id>/measure.json`'s `outputs` list, default ["metrics.json"]),
and the licence for that skip is this stage -- so the stage has to be strong enough to carry it:

  * a HAND-EDITED record fails, naming the path (a token would have let it through; this refuses it);
  * a declared output the command does NOT produce fails, naming it (a declaration that claims a
    hand-written file is generated is itself a defect);
  * a real generator passes: every declared output is byte-compared with its committed bytes
    (and transcripts are required to come back, bytes free -- gpu-sim-nhsm);
  * a declaration that points outside the artifact, or that omits metrics.json, is refused.

Every arm asserts the checker's VERDICT (it runs as a program), never a helper's return value.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_metrics_staleness.py"

GEN_WRITES_METRICS = 'import pathlib\npathlib.Path("metrics.json").write_text(\'{\\n  "rows": 3\\n}\\n\')\n'
GEN_WRITES_BOTH = GEN_WRITES_METRICS + 'pathlib.Path("notes.md").write_text("generated notes\\n")\n'
RECORD = '{\n  "rows": 3\n}\n'


def _git(root, *args):
    out = subprocess.run(["git"] + list(args), cwd=str(root), capture_output=True, text=True)
    assert out.returncode == 0, (args, out.stdout, out.stderr)
    return out.stdout.strip()


def _artifact_repo(td, *, gen=GEN_WRITES_METRICS, record=RECORD, outputs=("metrics.json",)):
    root = Path(td) / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@e.com")
    _git(root, "config", "user.name", "t")
    art = root / "experiments" / "gpu-sim-x"
    art.mkdir(parents=True)
    (art / "gen.py").write_text(gen)
    (art / "metrics.json").write_text(record)
    if "notes.md" in outputs:
        (art / "notes.md").write_text("generated notes\n")
    (art / "measure.json").write_text(json.dumps({
        "command": ["python3", "gen.py"], "gpu": False, "wall_bound_s": 60,
        "outputs": list(outputs)}) + "\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "artifact")
    return root, art


def _check(root, art):
    return subprocess.run([sys.executable, str(CHECKER), "--root", str(root), str(art)],
                          cwd=str(root), capture_output=True, text=True)


def test_a_real_generator_passes():
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(td)
        r = _check(root, art)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        # the VERDICT, not one sentence of it: the report also mentions paths the run rewrote, and under
        # the gate the child python's own byte-code cache shows up among them (PYTHONPYCACHEPREFIX), so
        # asserting on the exact success sentence made this arm fail for a reason it is not about.
        assert "PASS: gpu-sim-x" in r.stdout, r.stdout


def test_a_hand_edited_record_fails_naming_the_path():
    """PI (c): the staleness stage, not a token, is what catches a hand-edited record."""
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(td, record='{\n  "rows": 999\n}\n')
        r = _check(root, art)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "gpu-sim-x: the COMMITTED metrics.json is not what this tree measures" in r.stdout, r.stdout


def test_a_declared_output_the_command_does_not_produce_fails_naming_it():
    """PI (d): a declaration that claims a hand-written file is generated is a defect."""
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(td, outputs=("metrics.json", "notes.md"))
        r = _check(root, art)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "declares metrics.json, notes.md as generated" in r.stdout, r.stdout
        assert "notes.md" in r.stdout, r.stdout


def test_declared_outputs_the_command_produces_pass():
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(td, gen=GEN_WRITES_BOTH,
                                   outputs=("metrics.json", "notes.md"))
        r = _check(root, art)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)


def test_an_out_of_tree_output_declaration_is_refused():
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(td, outputs=("metrics.json", "../elsewhere.json"))
        r = _check(root, art)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "outside the artifact directory" in r.stdout, r.stdout


def test_a_declaration_must_list_metrics_json():
    with tempfile.TemporaryDirectory() as td:
        root, art = _artifact_repo(td, outputs=("notes.md",))
        r = _check(root, art)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "must list metrics.json" in r.stdout, r.stdout


def test_the_guard_skips_exactly_what_the_declaration_covers():
    """Both declared outputs are skipped BY THE GUARD'S VERDICT, and it names the declaration.

    Reading the exemption from one place and checking it from another is how an exemption silently
    becomes a licence for a file nobody checks; this arm drives the guard as a program over a branch
    that deletes a landed line from each declared file.
    """
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "repo"
        root.mkdir()
        _git(root, "init", "-q", "-b", "main")
        _git(root, "config", "user.email", "t@e.com")
        _git(root, "config", "user.name", "t")
        art = root / "experiments" / "gpu-sim-x"
        art.mkdir(parents=True)
        (art / "gen.py").write_text(GEN_WRITES_BOTH)
        (art / "measure.json").write_text(json.dumps({
            "command": ["python3", "gen.py"], "gpu": False, "wall_bound_s": 60,
            "outputs": ["metrics.json", "notes.md"]}) + "\n")
        _git(root, "add", ".")
        _git(root, "commit", "-qm", "artifact")
        # a LAND adds a line to each declared output
        (art / "metrics.json").write_text('{\n  "rows": 3,\n  "landed": 1\n}\n')
        (art / "notes.md").write_text("generated notes\nlanded note\n")
        _git(root, "add", ".")
        _git(root, "commit", "-qm", "land adds a line to each output")
        # the branch regenerates them (deleting those landed lines)
        _git(root, "checkout", "-q", "-b", "lab/regen")
        (art / "metrics.json").write_text(RECORD)
        (art / "notes.md").write_text("generated notes\n")
        _git(root, "add", ".")
        _git(root, "commit", "-qm", "regenerate")
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_deletes_landed.py"),
                            "--strict", "--base", "main", "--branch", "lab/regen"],
                           cwd=str(root), capture_output=True, text=True)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "GENERATOR-OWNED experiments/gpu-sim-x/metrics.json" in r.stdout, r.stdout
        assert "GENERATOR-OWNED experiments/gpu-sim-x/notes.md" in r.stdout, r.stdout
        assert "experiments/gpu-sim-x/measure.json" in r.stdout, r.stdout
