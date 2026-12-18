"""gpu-sim-0yve: a record whose DECLARED shared derivation dependency changes must be re-measured.

The defect (found reviewing gpu-sim-yjzg): fl42 changed the shared contract
experiments/gpu-sim-8zqr/measure.py, qfgy's record went stale, and the gate's metrics-staleness
stage stayed green because it selected only artifacts whose OWN record paths changed.

These arms drive scripts/check_metrics_staleness.py as a program inside a DISPOSABLE copy of the
real qfgy dependency closure (never the real worktree): a branch edits the shared measure.py only,
and the checker must select qfgy, re-measure it in its copy, FAIL naming both the stale record and
the changed dependency, and leave the tree untouched.  The negative control (unchanged tree) passes;
a branch that edits the dependency AND commits the regenerated record also passes, so the stage
detects staleness rather than refusing every dependency edit.  Declaration mistakes fail closed.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_metrics_staleness.py"
SHARED_REL = "experiments/gpu-sim-8zqr/measure.py"
ART_REL = "experiments/gpu-sim-qfgy"


def _git(root, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid")
    out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, env=env)
    assert out.returncode == 0, (args, out.stdout, out.stderr)
    return out.stdout


def _checker_env(tmp_path):
    tmp = tmp_path / "scratch-tmp"
    tmp.mkdir(exist_ok=True)
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                TMPDIR=str(tmp), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")


def _run_checker(repo, tmp_path):
    return subprocess.run([sys.executable, str(CHECKER), "--root", str(repo), "--base", "main"],
                          capture_output=True, text=True, env=_checker_env(tmp_path), timeout=300)


def _copy_qfgy_repo(tmp_path):
    """A disposable git repo containing qfgy and the real files its generator reads."""
    repo = tmp_path / "repo"
    (repo / "experiments").mkdir(parents=True)
    (repo / "tests" / "fs2y_ledger.d").mkdir(parents=True)
    shutil.copytree(ROOT / "experiments" / "gpu-sim-qfgy", repo / "experiments" / "gpu-sim-qfgy")
    (repo / "experiments" / "gpu-sim-8zqr").mkdir()
    shutil.copy2(ROOT / SHARED_REL, repo / SHARED_REL)
    (repo / "experiments" / "gpu-sim-u5r4").mkdir()
    for name in ("measured_rows_v2.jsonl", "measured_rows_v2_sessionfloor.jsonl"):
        shutil.copy2(ROOT / "experiments" / "gpu-sim-u5r4" / name,
                     repo / "experiments" / "gpu-sim-u5r4" / name)
    shutil.copy2(ROOT / "tests" / "test_qfgy_session_floor.py",
                 repo / "tests" / "test_qfgy_session_floor.py")
    shutil.copy2(ROOT / "tests" / "fs2y_ledger.d" / "qfgy_session_floor.json",
                 repo / "tests" / "fs2y_ledger.d" / "qfgy_session_floor.json")
    shutil.copytree(ROOT / "epic_u2o", repo / "epic_u2o")
    (repo / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts" / "grid_limits.py", repo / "scripts" / "grid_limits.py")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base: qfgy record fresh against the shared measure.py")
    return repo


def _plant_shared_dependency_change(repo):
    """Branch commit editing ONLY the shared contract file; no qfgy file changes."""
    _git(repo, "checkout", "-q", "-b", "lab/shared-dependency-plant")
    shared = repo / SHARED_REL
    shared.write_text(shared.read_text() + "\n# gpu-sim-0yve plant: shared dependency changed\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "branch: edit the shared contract measure.py only")


def test_changed_shared_dependency_fails_naming_dependent_record(tmp_path):
    repo = _copy_qfgy_repo(tmp_path)
    metrics_path = repo / ART_REL / "metrics.json"
    metrics_before = metrics_path.read_bytes()
    _plant_shared_dependency_change(repo)

    r = _run_checker(repo, tmp_path)

    assert r.returncode == 1, "a stale record after a declared dependency change passed:\n" + r.stdout + r.stderr
    assert "dependency scope: gpu-sim-qfgy re-measured because declared dependency %s changed vs main" % SHARED_REL in r.stdout, r.stdout
    assert "FAIL: gpu-sim-qfgy: the COMMITTED metrics.json is not what this tree measures" in r.stdout, r.stdout
    assert "FAIL: gpu-sim-qfgy: the committed record is stale after declared derivation dependency %s changed vs main" % SHARED_REL in r.stdout, r.stdout
    assert "PASS: gpu-sim-qfgy" not in r.stdout, r.stdout
    # DETECTION, not repair: the committed record is untouched and no copy is left behind.
    assert metrics_path.read_bytes() == metrics_before, "the failing check rewrote the committed record"
    assert _git(repo, "status", "--porcelain", "--untracked-files=all").strip() == ""


def test_negative_control_unchanged_tree_passes(tmp_path):
    repo = _copy_qfgy_repo(tmp_path)
    r = _run_checker(repo, tmp_path)
    assert r.returncode == 0, "the unmodified tree did not pass:\n" + r.stdout + r.stderr
    assert "OK: no artifact is changed by this branch" in r.stdout, r.stdout
    assert "FAIL" not in r.stdout, r.stdout
    assert _git(repo, "status", "--porcelain", "--untracked-files=all").strip() == ""


def test_dependency_change_with_committed_regenerated_record_passes(tmp_path):
    repo = _copy_qfgy_repo(tmp_path)
    _plant_shared_dependency_change(repo)
    env = _checker_env(tmp_path)
    regen = subprocess.run(["bash", "run.sh", "--measure"], cwd=str(repo / ART_REL),
                           env=env, capture_output=True, text=True, timeout=180)
    assert regen.returncode == 0, regen.stdout + regen.stderr
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "branch: regenerate qfgy record against the changed shared dependency")

    r = _run_checker(repo, tmp_path)
    assert r.returncode == 0, "a fresh record after a declared dependency change failed:\n" + r.stdout + r.stderr
    assert "PASS: gpu-sim-qfgy: metrics.json matches a fresh measurement" in r.stdout, r.stdout
    assert "PASS: gpu-sim-qfgy: re-measured because declared dependency %s changed vs main" % SHARED_REL in r.stdout, r.stdout
    assert "OK: 1 artifact(s) checked, 0 stale" in r.stdout, r.stdout


def _tiny_artifact_repo(tmp_path, depends_on, extra_dependency=None):
    """A minimal repo whose one artifact declares the given depends_on value (possibly malformed)."""
    repo = tmp_path / "repo"
    art = repo / "experiments" / "gpu-sim-x"
    art.mkdir(parents=True)
    (art / "gen.py").write_text(
        'import pathlib\npathlib.Path("metrics.json").write_text(\'{"v": 1}\\n\')\n')
    (art / "metrics.json").write_text('{"v": 1}\n')
    decl = {"command": ["python3", "gen.py"], "gpu": False, "wall_bound_s": 60,
            "outputs": ["metrics.json"]}
    if depends_on is not None:
        decl["depends_on"] = depends_on
    (art / "measure.json").write_text(json.dumps(decl, indent=2) + "\n")
    if extra_dependency is not None:
        extra_dependency.parent.mkdir(parents=True, exist_ok=True)
        extra_dependency.write_text("VALUE = 1\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", "experiments/gpu-sim-x")
    _git(repo, "commit", "-qm", "one artifact with a dependency declaration")
    return repo


def _run_checker_head(repo, tmp_path):
    env = _checker_env(tmp_path)
    return subprocess.run([sys.executable, str(CHECKER), "--root", str(repo), "--base", "main"],
                          capture_output=True, text=True, env=env, timeout=300)


def test_missing_declared_dependency_fails_closed(tmp_path):
    repo = _tiny_artifact_repo(tmp_path, ["experiments/gpu-sim-nope/measure.py"])
    r = _run_checker_head(repo, tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "gpu-sim-x: measure.json 'depends_on' is unusable" in r.stdout, r.stdout
    assert "depends_on entry experiments/gpu-sim-nope/measure.py is missing from the tree" in r.stdout, r.stdout


def test_untracked_declared_dependency_fails_closed(tmp_path):
    repo = tmp_path / "repo"
    dep = repo / "experiments" / "gpu-sim-shared" / "measure.py"
    art = repo / "experiments" / "gpu-sim-x"
    art.mkdir(parents=True)
    dep.parent.mkdir(parents=True)
    dep.write_text("VALUE = 1\n")                  # exists on disk, deliberately NOT git-added
    (art / "gen.py").write_text(
        'import pathlib\npathlib.Path("metrics.json").write_text(\'{"v": 1}\\n\')\n')
    (art / "metrics.json").write_text('{"v": 1}\n')
    (art / "measure.json").write_text(json.dumps({
        "command": ["python3", "gen.py"], "gpu": False, "wall_bound_s": 60,
        "outputs": ["metrics.json"],
        "depends_on": ["experiments/gpu-sim-shared/measure.py"]}, indent=2) + "\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", "experiments/gpu-sim-x")
    _git(repo, "commit", "-qm", "artifact declares an untracked dependency")
    r = _run_checker_head(repo, tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "depends_on entry experiments/gpu-sim-shared/measure.py is not tracked in git" in r.stdout, r.stdout


def test_malformed_depends_on_entries_fail_closed(tmp_path):
    repo = _tiny_artifact_repo(tmp_path, ["../outside.py", "experiments//double.py"])
    r = _run_checker_head(repo, tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "not a normalized repo-root-relative path" in r.stdout, r.stdout
    assert r.stdout.count("gpu-sim-x: measure.json 'depends_on' is unusable") >= 2, r.stdout
