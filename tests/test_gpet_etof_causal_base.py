"""gpu-sim-gpet: etof's record check must stay green after its own land.

etof's gen_metrics.py --check used to require the causal arm's recorded pre-land
base_commit to be a prefix of merge-base(main, HEAD). On main after etof landed,
merge-base(main, HEAD) is HEAD (moving main), so the pre-land base could never
match again and main carried a self-refusing record check.

The fixed check uses the recorded causal base itself to rebuild the record and:
  * before the record lands (a branch with a distinct merge-base and no record
    at that merge-base), still requires the recorded base to EQUAL the branch's
    merge-base;
  * once the record is landed (on main, or on a later branch based on landed
    main), requires the recorded base to be an ANCESTOR of the resolved
    reference (HEAD when the branch IS main, else merge-base) and rebuilds the
    drift/causal record from that recorded base.

This fixture repo exercises both states and the negative plant: an unrelated
base_commit fails and names the offending base.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "experiments" / "gpu-sim-etof"
GEN = ART / "gen_metrics.py"
DOC = ROOT / "docs" / "training-parallelism-sim.md"
FACTS = ROOT / "docs" / "model_facts.json"
CAUSAL_REL = Path("experiments") / "gpu-sim-etof" / "causal.json"
METRICS_REL = Path("experiments") / "gpu-sim-etof" / "metrics.json"


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, timeout=120, check=True)


def _check(repo):
    return subprocess.run(
        [sys.executable, "experiments/gpu-sim-etof/gen_metrics.py", "--check"],
        cwd=str(repo), capture_output=True, text=True, timeout=120)


def _make_fixture(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "gpet@example.invalid")
    _git(repo, "config", "user.name", "gpet fixture")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "docs").mkdir()
    (repo / "docs" / "model_facts.json").write_text(
        json.dumps({"legacy_only": {"value": 1}}, indent=2) + "\n")
    shutil.copyfile(DOC, repo / "docs" / "training-parallelism-sim.md")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()

    _git(repo, "checkout", "-q", "-b", "lab/fixture")
    (repo / "docs" / "model_facts.json").write_bytes(FACTS.read_bytes())
    art = repo / "experiments" / "gpu-sim-etof"
    art.mkdir(parents=True)
    shutil.copyfile(GEN, art / "gen_metrics.py")
    causal = {
        "base_commit": base[:8],
        "reverted_fabrics": {},
        "change_attributed": "fixture",
        "compared_leaves": 0,
        "differences": 0,
        "numeric_differences": 0,
        "diff_paths": [],
        "verdict": "ok",
    }
    (art / "causal.json").write_text(json.dumps(causal, indent=2) + "\n")
    gen = subprocess.run(
        [sys.executable, "experiments/gpu-sim-etof/gen_metrics.py"],
        cwd=str(repo), capture_output=True, text=True, timeout=120)
    assert gen.returncode == 0, (gen.stdout, gen.stderr)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fixture record")
    return repo, base


def test_etof_causal_base_is_checked_against_merge_base_and_main_history(tmp_path):
    repo, _base = _make_fixture(tmp_path)
    causal_path = repo / CAUSAL_REL
    before = (repo / METRICS_REL).read_bytes()

    # 1. Pre-land branch / distinct merge-base: the recorded base must equal the
    #    branch's merge-base with main, and --check passes.
    r = _check(repo)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "OK: drift" in r.stdout, r.stdout
    assert (repo / METRICS_REL).read_bytes() == before

    # A branch with a distinct merge-base and a WRONG recorded base still fails.
    good_causal = causal_path.read_bytes()
    empty_tree = _git(repo, "hash-object", "-t", "tree", "-w",
                      "/dev/null").stdout.strip()
    unrelated = _git(repo, "commit-tree", empty_tree, "-m",
                     "unrelated root").stdout.strip()
    bad_causal = json.loads(good_causal)
    bad_causal["base_commit"] = unrelated
    causal_path.write_text(json.dumps(bad_causal, indent=2) + "\n")
    r = _check(repo)
    assert r.returncode != 0, r.stdout
    out = r.stdout + r.stderr
    assert unrelated in out, (r.stdout, r.stderr)
    assert "does not match merge-base" in out, (r.stdout, r.stderr)
    causal_path.write_bytes(good_causal)

    # 2. On main: merge-base(main, main) is HEAD. The recorded pre-land base is
    #    an ANCESTOR of HEAD, the record is rebuilt from it, and --check stays
    #    green instead of demanding merge-base == the old pre-land base.
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--ff-only", "lab/fixture")
    r = _check(repo)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "OK: drift" in r.stdout, r.stdout

    # 3. A subsequent land moves main further: the check stays green.
    (repo / "later.txt").write_text("a later land touches main\n")
    _git(repo, "add", "later.txt")
    _git(repo, "commit", "-qm", "later land")
    r = _check(repo)
    assert r.returncode == 0, (r.stdout, r.stderr)

    # 4. Negative plant on main: a base_commit that is NOT an ancestor of main
    #    still fails and names the offending base (polarity preserved).
    bad_causal["base_commit"] = unrelated
    causal_path.write_text(json.dumps(bad_causal, indent=2) + "\n")
    r = _check(repo)
    assert r.returncode != 0, r.stdout
    out = r.stdout + r.stderr
    assert unrelated in out, (r.stdout, r.stderr)
    assert "not an ancestor" in out, (r.stdout, r.stderr)


def test_etof_wrong_ancestor_base_is_named_and_landed_branch_rebuilds(tmp_path):
    """gpu-sim-fqz4: wrong-but-ancestor and branch-off-older-landed-main arms.

    1. WRONG-BUT-ANCESTOR: on landed main, causal.json names the landed record
       commit itself -- an ancestor of the resolved reference (HEAD) but NOT
       the recorded causal base. --check must fail closed naming that offending
       base sha (not only the generic metrics.* differs lines).
    2. BRANCH-OFF-OLDER-LANDED-MAIN: a branch based on landed main while main
       moves ahead has merge-base(main, HEAD) at the older landed main, where
       the record is present and the recorded causal base is an ancestor of
       that merge-base; --check must pass and rebuild from the recorded base.

    By design (gpu-sim-gpet FIX DIRECTION), regenerating metrics.json in
    non-check mode with a different ancestor base rewrites the record from that
    base and stays self-consistent; only the checked path rejects a stale
    committed record.
    """
    repo, base = _make_fixture(tmp_path)
    causal_path = repo / CAUSAL_REL
    good_causal = causal_path.read_bytes()
    before_metrics = (repo / METRICS_REL).read_bytes()

    # Land the fixture record onto main.
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--ff-only", "lab/fixture")
    landed = _git(repo, "rev-parse", "HEAD").stdout.strip()
    assert landed != base
    r = _check(repo)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "OK: drift" in r.stdout, r.stdout

    # 1. Wrong-but-ancestor base: landed is an ancestor of resolved ref (HEAD)
    #    but is NOT the causal base recorded in metrics.json.
    bad_causal = json.loads(good_causal)
    bad_causal["base_commit"] = landed
    causal_path.write_text(json.dumps(bad_causal, indent=2) + "\n")
    r = _check(repo)
    assert r.returncode != 0, r.stdout
    out = r.stdout + r.stderr
    assert f"causal base commit {landed}" in out, (r.stdout, r.stderr)
    assert "metrics.base_commit differs" not in out, (r.stdout, r.stderr)
    assert (repo / METRICS_REL).read_bytes() == before_metrics
    causal_path.write_bytes(good_causal)

    # 2. Branch off older landed main, then move main ahead: merge-base(main,
    #    HEAD) is the landed record commit, not branch HEAD. The record is
    #    present there and the recorded base is its ancestor; --check stays
    #    green and rebuilds from the recorded base.
    _git(repo, "checkout", "-q", "-b", "lab/off-landed-main", "main")
    (repo / "branch_only.txt").write_text("branch commit after landed main\n")
    _git(repo, "add", "branch_only.txt")
    _git(repo, "commit", "-qm", "branch off landed main")
    branch_head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", "main")
    (repo / "main_only.txt").write_text("main advances after branch fork\n")
    _git(repo, "add", "main_only.txt")
    _git(repo, "commit", "-qm", "main advances")
    _git(repo, "checkout", "-q", "lab/off-landed-main")
    assert _git(repo, "merge-base", "main", "HEAD").stdout.strip() == landed
    assert branch_head != landed
    r = _check(repo)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "OK: drift" in r.stdout, r.stdout
    assert (repo / METRICS_REL).read_bytes() == before_metrics
