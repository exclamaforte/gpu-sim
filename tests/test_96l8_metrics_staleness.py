"""gpu-sim-96l8: a stale metrics.json must FAIL a check that re-executes the MEASURING mode.

The gate's jeb.2 stage runs `bash run.sh` with no args and compares metrics.json before/after. Under the
--measure/--verify convention that default mode writes nothing, so the comparison is satisfied by
construction: yq4z committed "110 shards" against a 112-shard tree and the stage passed. These tests
drive scripts/check_metrics_staleness.py, which re-runs the artifact's declared measuring mode and
compares the COMMITTED bytes with what this tree produces.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_metrics_staleness.py"


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=120)


def _artifact(tmp_path, committed, measured, declare=True, bound=120):
    """A throwaway repo with one artifact whose measuring mode writes `measured` into metrics.json."""
    repo = tmp_path / "repo"
    exp = repo / "experiments" / "bead1"
    exp.mkdir(parents=True)
    body = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "if [ \"${1:-}\" = \"--measure\" ]; then\n"
        "  cat > metrics.json <<'JSON'\n"
        '{"shards": ' + str(measured) + "}\n"
        "JSON\n"
        "  exit 0\nfi\n"
        "echo 'default mode: verify only, writes nothing'\n")
    (exp / "run.sh").write_text(body)
    # the committed bytes are the MEASURING MODE's bytes: byte equality is only meaningful when one
    # writer produces the record, which is the convention this check enforces
    (exp / "metrics.json").write_text('{"shards": %d}\n' % committed)
    if declare:
        (exp / "measure.json").write_text(
            json.dumps({"command": ["bash", "run.sh", "--measure"], "gpu": False,
                        "wall_bound_s": bound}, indent=2) + "\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "scripts").mkdir(exist_ok=True)
    (repo / "scripts" / "resolve_trunk.py").write_text("print('main')\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "artifact")
    # make the artifact a BRANCH change, which is the stage's scope
    (exp / "notes.md").write_text("branch change\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "branch: touch the artifact")
    return repo, exp


def _check(repo, exp):
    return subprocess.run([sys.executable, str(CHECKER), "--root", str(repo), "--base", "main~1",
                           str(exp)], capture_output=True, text=True, timeout=600)


def test_a_stale_record_FAILS(tmp_path):
    """The defect: committed 110 shards, the tree measures 112."""
    repo, exp = _artifact(tmp_path, committed=110, measured=112)
    r = _check(repo, exp)
    assert r.returncode == 1, "a stale record passed the check:\n" + r.stdout + r.stderr
    assert "not what this tree measures" in r.stdout, r.stdout


def test_a_matching_record_PASSES(tmp_path):
    repo, exp = _artifact(tmp_path, committed=112, measured=112)
    r = _check(repo, exp)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "matches a fresh measurement" in r.stdout, r.stdout


def test_the_check_leaves_the_committed_bytes_in_place(tmp_path):
    """A failed check must not leave a regenerated file behind: that would be a dirty tree for the land."""
    repo, exp = _artifact(tmp_path, committed=110, measured=112)
    before = (exp / "metrics.json").read_bytes()
    _check(repo, exp)
    after = (exp / "metrics.json").read_bytes()
    assert after == before, "the check rewrote the tracked record; a refusal must not edit the tree"


def test_no_declared_measuring_mode_is_a_FAILURE_not_a_pass(tmp_path):
    """The vacuous case: nothing to re-run is exactly the hole this bead is about."""
    repo, exp = _artifact(tmp_path, committed=110, measured=112, declare=False)
    r = _check(repo, exp)
    assert r.returncode == 1, "an artifact with no measuring mode passed:\n" + r.stdout
    assert "declares no measuring mode" in r.stdout, r.stdout


def test_a_measuring_mode_that_fails_is_a_FAILURE(tmp_path):
    repo, exp = _artifact(tmp_path, committed=112, measured=112)
    (exp / "run.sh").write_text("#!/usr/bin/env bash\nexit 3\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "measuring mode breaks")
    r = _check(repo, exp)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "exited 3" in r.stdout, r.stdout
