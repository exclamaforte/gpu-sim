"""Append-only guard tests."""
import contextlib
import json
import shutil
import signal
import tempfile
import atexit
import unittest
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_append_only.py"

# gpu-sim-kk5b: a disposable worktree is checked out from HEAD, so an UNCOMMITTED
# change in ROOT is invisible inside it. That made mutation_plant rows unplantable
# whenever the bound test isolates itself in such a tree: the mutation applier
# edits ROOT, the test reads HEAD, the arm stays green, and the only alternatives
# (an 'n/a' row, a self-exemption) are refused. The better the isolation, the less
# plantable the row -- backwards, because isolation is what we want.
#
# Fix: SYNC ROOT's uncommitted state into the disposable tree before yielding it.
# Read-only with respect to ROOT (git status + reads only), so it cannot
# reintroduce the dirty-tree class this isolation exists to prevent.
_SYNC_EXCLUDES = (".lab", ".git")


def _dirty_manifest(root):
    """[(status, relpath)] for ROOT's uncommitted changes, .lab excluded.

    ``-z`` so a path with spaces or a newline cannot be split; ``--untracked-files=all``
    so a NEW directory's files arrive individually rather than as one ``dir/`` entry
    that a copytree would then have to filter anyway.
    """
    out = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "-z",
         "--untracked-files=all", "--", ".",
         *(":(exclude)%s" % e for e in _SYNC_EXCLUDES)],
        capture_output=True, text=True)
    if out.returncode != 0:
        raise AssertionError("git status failed in %s: %s"
                             % (root, (out.stderr or "").strip()[-200:]))
    entries = []
    fields = [f for f in (out.stdout or "").split("\0") if f]
    i = 0
    while i < len(fields):
        rec = fields[i]
        status, rel = rec[:2], rec[3:]
        if status[0] in "RC":          # rename/copy: the ORIGINAL path follows
            i += 1
        entries.append((status, rel))
        i += 1
    return entries


def sync_dirty_into(root, wt):
    """Make ROOT's uncommitted changes visible in the disposable tree ``wt``.

    Only paths git reports, and never anything under .lab/. Deletions are honoured
    as deletions: syncing a delete as "absent" is the difference between a plant
    that exercises a removal and one that leaves HEAD's copy in place.

    Untracked tests/fs2y_ledger.d/*.json is excluded (gpu-sim-w8sk): those are
    workspace scratch, not committed ledger rows.
    """
    root, wt = Path(root), Path(wt)
    applied = []
    for status, rel in _dirty_manifest(root):
        if any(rel == e or rel.startswith(e + "/") for e in _SYNC_EXCLUDES):
            continue
        # gpu-sim-w8sk: ROOT's untracked tests/fs2y_ledger.d/*.json is workspace
        # scratch, not a committed ledger row. Tests that resolve the ledger
        # enumerate what git tracks; copying a stray file into the disposable
        # worktree turned a green tree red with an opaque node-resolution
        # assertion. Plant shards are written INTO this tree after the sync.
        if (status == "??" and rel.startswith("tests/fs2y_ledger.d/")
                and rel.endswith(".json")):
            continue
        src, dst = root / rel, wt / rel
        if "D" in status:
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst, ignore_errors=True)
            else:
                dst.unlink(missing_ok=True)
            applied.append(("D", rel))
            continue
        if src.is_symlink():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(os.readlink(src))
        elif src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        else:                          # vanished between status and copy
            applied.append(("?", rel))
            continue
        applied.append((status.strip() or "M", rel))
    return applied


@contextlib.contextmanager
def _disposable_worktree(sync_dirty=True):
    tmp = tempfile.mkdtemp(prefix="appendonly-wt-")
    wt = str(Path(tmp) / "wt")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "appendonly_worktrees.py"),
                    "record", wt, "--pid", str(os.getpid())],
                   cwd=str(ROOT), check=True, capture_output=True)
    subprocess.run(["git", "worktree", "add", "--detach", wt, "HEAD"],
                   cwd=str(ROOT), check=True, capture_output=True)
    if sync_dirty:
        # kk5b: the caller's uncommitted change IS the thing under test
        sync_dirty_into(ROOT, wt)
    try:
        yield Path(wt)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", wt],
                       cwd=str(ROOT), capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "worktree", "prune"], cwd=str(ROOT), capture_output=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "appendonly_worktrees.py"),
                        "unrecord", wt], cwd=str(ROOT), capture_output=True)

# p4dw-style: track plant files created during tests so an interrupted run
# cleans them up via atexit / signal handlers instead of poisoning the next run.
_PLANT_FILES = []

# Clean up stale plant shards from interrupted runs (gpu-sim-kjzm).
import pathlib
for _stale in ("plant_class_qualified.json", "plant_nonexistent_func.json",
               "plant_nonexistent_file.json", "plant_self_ref.json",
               "plant_vacuous.json", "plant_mutation_plant_no_fn.json"):
    _p = pathlib.Path(__file__).resolve().parents[1] / "tests" / "fs2y_ledger.d" / _stale
    try:
        _p.unlink(missing_ok=True)
    except OSError:
        pass

def _cleanup_plants():
    for pf in list(_PLANT_FILES):
        try:
            pf.unlink(missing_ok=True)
        except OSError:
            pass
    _PLANT_FILES.clear()

atexit.register(_cleanup_plants)

import pytest

@pytest.fixture(autouse=True)
def _clean_stale_plant_shards():
    # Per-test cleanup so a shard left by an earlier test cannot poison a later one.
    for _stale in ("plant_class_qualified.json", "plant_nonexistent_func.json",
                   "plant_nonexistent_file.json", "plant_self_ref.json",
                   "plant_vacuous.json", "plant_mutation_plant_no_fn.json"):
        _p = ROOT / "tests" / "fs2y_ledger.d" / _stale
        try:
            _p.unlink(missing_ok=True)
        except OSError:
            pass
    yield
    _cleanup_plants()

def _plant_signal(signum, frame):
    _cleanup_plants()
    raise SystemExit(128 + signum)

for _sig in (signal.SIGTERM, signal.SIGINT):
    try:
        signal.signal(_sig, _plant_signal)
    except (ValueError, OSError):
        pass



# gpu-sim-mi5v: these tests assert the RETIREMENT logic. The ledger test-id
# replay (one pytest collect-only subprocess per ledger row, ~80 rows) is
# independent of it and cost ~196s per call -- 14 calls, ~46 of the suite's
# 66 minutes, and the 300s per-test budget was hit under load. Cheap mode skips
# ONLY the replay; the checker refuses --no-ledger-replay with --force, and
# tests/test_mi5v_cheap_mode.py pins cheap-vs-full verdict equivalence with a
# plant, so this cannot become "suite tests mode B, gate runs mode A".
CHEAP_TIMEOUT_S = 120     # below conftest's 300s per-test budget: no race
FULL_TIMEOUT_S = 290      # ditto, for the calls that still need the replay


def run_script(plant=None, env=None, cheap=True, rows=None, whole_ledger=False,
               resolve_node_ids=False):
    # gpu-sim-mi5v: the rule "bound the replay" must not depend on the next
    # author remembering it. An unbounded full walk costs ~196s per call and
    # was what turned this file into a 300s-budget failure under load, so the
    # unbounded form is now only reachable by an explicit, greppable opt-in.
    #
    # The opt-in carries a REASON, not just a flag: a bare `whole_ledger=True`
    # is another casual bypass, and the point of the guard is that the next
    # 196s walk is both greppable in the suite and justified in its log. So the
    # parameter is the justification string, printed where the walk is invoked.
    if whole_ledger and not (isinstance(whole_ledger, str) and whole_ledger.strip()):
        raise AssertionError(
            "run_script(whole_ledger=...) requires a recorded reason: pass "
            "whole_ledger='<why this walk cannot be bounded>', not True -- the "
            "unbounded walk is ~196s and its justification must be visible in "
            "the log and in the suite source")
    if not cheap and not rows and not resolve_node_ids and not whole_ledger:
        raise AssertionError(
            "run_script(cheap=False) without rows= is the unbounded 196s ledger "
            "walk; pass rows=<row>, resolve_node_ids=True, or "
            "whole_ledger='<reason>'")
    if env is None:
        env = dict(os.environ)
    else:
        env = dict(env)
    if whole_ledger:
        # the point of use: whoever reads the test output sees the justified walk
        print(f"run_script: unbounded ledger walk, whole_ledger reason: "
              f"{whole_ledger}", flush=True)
    args = ["--dirty-ok"]
    if resolve_node_ids:
        args.append("--resolve-node-ids")
    elif cheap:
        args.append("--no-ledger-replay")
    if rows:
        args += ["--rows", rows]
    timeout = CHEAP_TIMEOUT_S if (cheap or resolve_node_ids) else FULL_TIMEOUT_S
    with _disposable_worktree() as wt:
        if plant is not None:
            plant(wt)
        script = wt / "scripts" / "check_append_only.py"
        r = subprocess.run([sys.executable, str(script), *args], cwd=str(wt),
                           capture_output=True, text=True, env=env, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


class TestAppendOnly(unittest.TestCase):
    def test_unretired_deletion_fails_naming_key(self):
        def plant(wt):
            mf = wt / "docs" / "model_facts.json"
            d = json.loads(mf.read_text())
            assert "gpu_sim_8zqr" in d
            del d["gpu_sim_8zqr"]
            mf.write_text(json.dumps(d, indent=2) + "\n")
        rc, out = run_script(plant=plant)
        assert rc != 0, "expected failure on unretired deletion"
        assert "gpu_sim_8zqr" in out, out

    def test_retired_deletion_passes(self):
        def plant(wt):
            mf = wt / "docs" / "model_facts.json"
            d = json.loads(mf.read_text())
            assert "gpu_sim_8zqr" in d
            del d["gpu_sim_8zqr"]
            import subprocess as sp
            commit = sp.check_output(["git", "-C", str(wt), "rev-parse", "HEAD"],
                                     text=True).strip()
            d.setdefault("_retired_fact_blocks", [])
            d["_retired_fact_blocks"].append({
                "key": "gpu_sim_8zqr",
                "reason": "test retirement",
                "commit": commit,
            })
            mf.write_text(json.dumps(d, indent=2) + "\n")
        rc, out = run_script(plant=plant)
        assert rc == 0, out

    def test_ledger_unretired_deletion_fails_naming_entry(self):
        def plant(wt):
            shard = wt / "tests" / "fs2y_ledger.d" / "dhfo_memory_check.json"
            shard.unlink()
        rc, out = run_script(plant=plant)
        assert rc != 0, "expected failure on unretired deletion"
        assert "dhfo_memory_check" in out, out

    def test_ledger_retired_deletion_passes(self):
        def plant(wt):
            shard = wt / "tests" / "fs2y_ledger.d" / "dhfo_memory_check.json"
            meta = wt / "tests" / "fs2y_ledger_meta.json"
            import subprocess as sp
            commit = sp.check_output(["git", "-C", str(wt), "rev-parse", "HEAD"],
                                     text=True).strip()
            shard.unlink()
            meta_backup = meta.read_text()
            md = json.loads(meta_backup)
            md.setdefault("retired", [])
            md["retired"].append({
                "name": "dhfo_memory_check",
                "reason": "test retirement",
                "commit": commit,
            })
            meta.write_text(json.dumps(md, indent=2) + "\n")
        rc, out = run_script(plant=plant)
        assert rc == 0, out

    def test_retirement_missing_reason_fails(self):
        def plant(wt):
            mf = wt / "docs" / "model_facts.json"
            d = json.loads(mf.read_text())
            assert "gpu_sim_8zqr" in d
            del d["gpu_sim_8zqr"]
            import subprocess as sp
            commit = sp.check_output(["git", "-C", str(wt), "rev-parse", "HEAD"],
                                     text=True).strip()
            d.setdefault("_retired_fact_blocks", [])
            d["_retired_fact_blocks"].append({
                "key": "gpu_sim_8zqr",
                "commit": commit,
            })
            mf.write_text(json.dumps(d, indent=2) + "\n")
        rc, out = run_script(plant=plant)
        assert rc != 0, "expected failure on missing reason"



    def test_no_legacy_ledger_json_reappears(self):
        """Regression (gpu-sim-u6ih): the legacy single-file ledger must not reappear."""
        lf = ROOT / "tests" / "fs2y_ledger.json"
        assert not lf.exists(), (
            "tests/fs2y_ledger.json must not reappear (gpu-sim-u6ih): "
            "entries live in tests/fs2y_ledger.d/*.json now")

class TestLedgerNodeIds(unittest.TestCase):
    def test_ledger_node_ids_resolve(self):
        """Every ledger row's test node resolves and collects >=1 test."""
        # Resolution only: every row's node is resolved in ONE batched
        # collect-only, no mutation plant is replayed. Equivalence with the full
        # walk is pinned in tests/test_mi5v_cheap_mode.py.
        rc, out = run_script(resolve_node_ids=True)
        assert rc == 0, out

    def test_doc_only_row_is_a_valid_target(self):
        """'doc-only' is the harness sentinel for a row with no liveness test.

        gpu-sim-xm7v's ledger row is that shape. The product guard
        (tests/test_ledger_node_ids.py) already skips the sentinel; this pins
        the append-only resolver to the same rule, so the two guards cannot
        disagree and a doc-only bead can land.
        """
        def plant(wt):
            (wt / "tests" / "fs2y_ledger.d" / "plant_doc_only.json").write_text(
                json.dumps({
                    "name": "plant_doc_only",
                    "beads": ["gpu-sim-xm7v"],
                    "state": "passing",
                    "test": "doc-only",
                    "bound_calls": 1,
                    "mutation": "n/a",
                    "verification": "positive_only",
                    "exempt_reason": "plant: a row with no liveness test",
                }, indent=2) + "\n")
        rc, out = run_script(resolve_node_ids=True, plant=plant)
        assert rc == 0, out
    def test_doc_only_row_naming_a_mutation_is_refused(self):
        """A doc-only row cannot carry a plant (gpu-sim-xm7v rework).

        The sentinel is a SHAPE: test 'doc-only', mutation 'n/a' or 'doc-only',
        verification 'positive_only', and a non-empty exempt_reason. A row that
        names a registered mutation with mutation_plant would otherwise skip
        the 55sb rules and be accepted with no bound test -- the fail-open the
        reviewer planted. It must be refused.
        """
        def plant(wt):
            (wt / "tests" / "fs2y_ledger.d" / "plant_doc_only_bad.json").write_text(
                json.dumps({
                    "name": "plant_doc_only_bad",
                    "beads": ["gpu-sim-xm7v"],
                    "state": "passing",
                    "test": "doc-only",
                    "bound_calls": 1,
                    "mutation": "5uu9_power_arm",
                    "verification": "mutation_plant",
                    "exempt_reason": "plant: the bad shape",
                }, indent=2) + "\n")
        rc, out = run_script(resolve_node_ids=True, plant=plant)
        assert rc != 0, "a doc-only row with a registered mutation must be refused"
        assert "plant_doc_only_bad" in out
        assert "cannot carry a registered mutation" in out

    def test_plant_class_qualified_module_level_fails(self):
        """Plant (a): class-qualified node for a module-level test must fail."""
        def plant(wt):
            shard = wt / "tests" / "fs2y_ledger.d" / "plant_class_qualified.json"
            shard.write_text(json.dumps({
                "name": "plant_class_qualified",
                "beads": ["gpu-sim-u6ih"],
                "state": "passing",
                "test": "tests/test_no_pycache.py::NonexistentClass::test_lab_config_sets_pycache_suppression",
                "bound_calls": 1,
                "mutation": "append_only_guard",
            }, indent=2) + "\n")
        rc, out = run_script(cheap=False, rows="plant_class_qualified", plant=plant)
        assert rc != 0, "expected failure on class-qualified module-level node"
        assert "does not resolve" in out or "collects 0" in out, out

    def test_plant_nonexistent_function_fails(self):
        """Plant (b): node naming a function that does not exist must fail."""
        def plant(wt):
            shard = wt / "tests" / "fs2y_ledger.d" / "plant_nonexistent_func.json"
            shard.write_text(json.dumps({
                "name": "plant_nonexistent_func",
                "beads": ["gpu-sim-u6ih"],
                "state": "passing",
                "test": "tests/test_no_pycache.py::nonexistent_func_xyz",
                "bound_calls": 1,
                "mutation": "append_only_guard",
            }, indent=2) + "\n")
        rc, out = run_script(cheap=False, rows="plant_nonexistent_func", plant=plant)
        assert rc != 0, "expected failure on nonexistent function"
        assert "does not resolve" in out or "collects 0" in out, out

    def test_plant_nonexistent_file_fails(self):
        """Plant (c): node naming a file that does not exist must fail."""
        def plant(wt):
            shard = wt / "tests" / "fs2y_ledger.d" / "plant_nonexistent_file.json"
            shard.write_text(json.dumps({
                "name": "plant_nonexistent_file",
                "beads": ["gpu-sim-u6ih"],
                "state": "passing",
                "test": "tests/test_nonexistent_file_xyz.py::test_foo",
                "bound_calls": 1,
                "mutation": "append_only_guard",
            }, indent=2) + "\n")
        rc, out = run_script(cheap=False, rows="plant_nonexistent_file", plant=plant)
        assert rc != 0, "expected failure on nonexistent file"
        assert "does not resolve" in out or "collects 0" in out, out

    def test_plant_self_referential_fails(self):
        """A row naming a test in test_append_only (imports checker) must be refused."""
        def plant(wt):
            shard = wt / "tests" / "fs2y_ledger.d" / "plant_self_ref.json"
            shard.write_text(json.dumps({
                "name": "plant_self_ref",
                "beads": ["gpu-sim-u6ih"],
                "state": "passing",
                "test": "tests/test_append_only.py::TestAppendOnly::test_retired_deletion_passes",
                "bound_calls": 1,
                "mutation": "append_only_guard",
            }, indent=2) + "\n")
        rc, out = run_script(cheap=False, rows="plant_self_ref", plant=plant)
        assert rc != 0, "expected failure on self-referential row"
        assert "self-referential" in out, out

    def test_self_referential_row_allowed_when_the_mutation_edits_something_else(self):
        """gpu-sim-sxtg: the rule is about the MUTATION's target, not the test's reach.

        A test that RUNS the checker can still be a legitimate observer of a dependency
        (the bead's attempt 3: bind a test that execs the checker, mutate plant_verify.py).
        Before this fix the row was refused on the test alone, so no bead about the
        checker, its fixtures or its dependencies could ever have a row -- and land
        refuses to close a bead whose coverage is "pending (none)".
        """
        def plant(wt):
            (wt / "scripts" / "sxtg_dep.py").write_text("VALUE = 7\n")
            (wt / "tests" / "test_sxtg_self_ref.py").write_text(
                "import sys\n"
                "from pathlib import Path\n"
                "ROOT = Path(__file__).resolve().parents[1]\n"
                "# this module RUNS the checker (its filename is in a string), which is\n"
                "# what made it self-referential under the old rule\n"
                "SCRIPT = ROOT / 'scripts' / 'check_append_only.py'\n"
                "sys.path.insert(0, str(ROOT / 'scripts'))\n"
                "def test_the_dependency_the_checker_uses_is_intact():\n"
                "    assert SCRIPT.is_file()\n"
                "    import sxtg_dep\n"
                "    assert sxtg_dep.VALUE == 7\n")
            (wt / "scripts" / "fs2y_mutations.d" / "plant_sxtg_dep.py").write_text(
                'MUTATIONS = {"plant_sxtg_dep": "the checker dependency the bound test '
                'observes (sxtg fixture)"}\n'
                "def apply(root):\n"
                "    import os\n"
                "    path = os.path.join(root, 'scripts', 'sxtg_dep.py')\n"
                "    backup = open(path).read()\n"
                "    mutated = backup.replace('VALUE = 7', 'VALUE = 8', 1)\n"
                "    if mutated == backup:\n"
                "        raise RuntimeError('plant_sxtg_dep anchor not found')\n"
                "    open(path, 'w').write(mutated)\n"
                "    return backup, path\n")
            (wt / "scripts" / "fs2y_mutations.d" / "plant_sxtg_dep.json").write_text(
                json.dumps({"key": "plant_sxtg_dep",
                            "description": "the checker dependency the bound test observes"},
                           indent=2) + "\n")
            (wt / "tests" / "fs2y_ledger.d" / "plant_sxtg_dep.json").write_text(json.dumps({
                "name": "plant_sxtg_dep",
                "beads": ["gpu-sim-sxtg"],
                "state": "passing",
                "test": "tests/test_sxtg_self_ref.py::test_the_dependency_the_checker_uses_is_intact",
                "bound_calls": 1,
                "mutation": "plant_sxtg_dep",
                "verification": "mutation_plant",
            }, indent=2) + "\n")
        rc, out = run_script(cheap=False, rows="plant_sxtg_dep", plant=plant)
        assert rc == 0, out
        assert "plant plant_sxtg_dep (plant_sxtg_dep) bit" in out, out

    def test_self_referential_row_refused_when_the_mutation_edits_the_checker(self):
        """The refusal the rule exists for, still refused by name (gpu-sim-sxtg).

        A mutation that edits the checker while the bound test runs the checker makes the
        plant a property of the mutated program, not of the product.  kte9's mutation is a
        real one that edits scripts/check_append_only.py.
        """
        def plant(wt):
            shard = wt / "tests" / "fs2y_ledger.d" / "plant_self_ref_edits_checker.json"
            shard.write_text(json.dumps({
                "name": "plant_self_ref_edits_checker",
                "beads": ["gpu-sim-sxtg"],
                "state": "passing",
                "test": "tests/test_append_only.py::TestAppendOnly::test_retired_deletion_passes",
                "bound_calls": 1,
                "mutation": "kte9_spoof_marker_accepted",
                "verification": "mutation_plant",
            }, indent=2) + "\n")
        rc, out = run_script(cheap=False, rows="plant_self_ref_edits_checker", plant=plant)
        assert rc != 0, "expected the checker-targeting mutation to be refused: " + out
        assert "self-referential" in out, out
        assert "check_append_only.py itself" in out, out

    def test_plant_vacuous_fails(self):
        """A vacuous row (assert True) must fail the mutation check."""
        def plant(wt):
            plant_file = wt / "tests" / "test_vacuous_plant.py"
            plant_file.write_text("def test_vacuous():\n    assert True\n")
            shard = wt / "tests" / "fs2y_ledger.d" / "plant_vacuous.json"
            shard.write_text(json.dumps({
                "name": "plant_vacuous",
                "beads": ["gpu-sim-u6ih"],
                "state": "passing",
                "test": "tests/test_vacuous_plant.py::test_vacuous",
                "bound_calls": 1,
                "mutation": "ledger_node_ids_validated",
            }, indent=2) + "\n")
        # The vacuous row is detected by applying its registered mutation and
        # seeing rc=0, so the bound is exact: replay only the planted row.
        rc, out = run_script(cheap=False, rows="plant_vacuous", plant=plant)
        assert rc != 0, "expected failure on vacuous row"
        assert "did not fail" in out, out

    def test_spoofed_depth_marker_does_not_skip(self):
        """An ambient/spoofed OI4M_CHECKER_PID must not enable child/skip mode."""
        import os
        env = dict(os.environ)
        env["OI4M_CHECKER_PID"] = "99999"
        # Run inside a disposable worktree (7xo5/e2lf): the marker is rejected
        # for lack of a matching ancestor pid, not for tree identity, so the
        # property survives the move off the integration checkout.
        rc, out = run_script(cheap=False, rows="05b3_skip_allowlist_keys", env=env)
        # baseline ledger passes; rc must still be 0 (full run), proving the
        # spoofed marker did not turn the check into a no-op. The marker is
        # rejected because no ancestor matches.
        assert rc == 0, out
        assert "SKIPPED" not in out, out

    def test_t108_prose_only_mention_is_not_coverage(self):
        """gpu-sim-t108 negative control: a bound test that only NAMES the checker in
        prose must not count as coverage.

        The widened detector (the t108 fix) also matches the checker's name in prose,
        a documented latent false positive.  This arm pins the CONSEQUENCE: a
        prose-only module does not exercise the mutated fold, so the plant cannot
        bite, and the row is refused for what it is ("mutation ... did not fail")
        instead of being read as a plant certificate.  Without this arm the widened
        text rule could silently widen coverage.
        """
        def plant(wt):
            (wt / "tests" / "test_t108_prose_only.py").write_text(
                '"""This module mentions check_append_only.py in prose only; it never '
                'imports or runs it."""\n'
                "\n"
                "def test_prose_only_mention():\n"
                "    assert True\n")
            (wt / "tests" / "fs2y_ledger.d" / "plant_t108_prose_only.json").write_text(
                json.dumps({
                    "name": "plant_t108_prose_only",
                    "beads": ["gpu-sim-t108"],
                    "state": "passing",
                    "test": "tests/test_t108_prose_only.py::test_prose_only_mention",
                    "bound_calls": 1,
                    "mutation": "t108_string_assembly",
                    "verification": "mutation_plant",
                }, indent=2) + "\n")
        rc, out = run_script(cheap=False, rows="plant_t108_prose_only", plant=plant)
        assert rc != 0, "a prose-only bound test must not be accepted as coverage"
        assert "did not fail" in out, out


import json as _json


class TestWty2Repro(unittest.TestCase):
    """Plants for the wty2 reproducibility gate (must exit nonzero)."""

    def _corrupt(self, mutate):
        import tempfile
        committed = ROOT / "experiments" / "gpu-sim-wty2" / "metrics.json"
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        tmp.write(committed.read_text())
        tmp.close()
        d = _json.loads(open(tmp.name).read())
        mutate(d)
        open(tmp.name, "w").write(_json.dumps(d, indent=2) + "\n")
        run = ROOT / "experiments" / "gpu-sim-wty2" / "run.sh"
        env = dict(os.environ)
        env["WTY2_METRICS"] = tmp.name
        try:
            r = subprocess.run(["bash", str(run)], cwd=str(ROOT),
                               capture_output=True, text=True, timeout=300,
                               env=env)
            return r.returncode, r.stdout + r.stderr
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    def test_corrupted_scalar_fails(self):
        def mutate(d):
            d["ac1_reconstruction"]["per_family"]["strided_read"]["gbt_mae"] = 999.0
        rc, out = self._corrupt(mutate)
        self.assertNotEqual(rc, 0, "expected failure on corrupted scalar")
        self.assertIn("NOT reproducible", out, out)

    def test_reordered_list_fails(self):
        def mutate(d):
            fams = list(d["ac1_reconstruction"]["per_family"].keys())
            # move first key to end by rebuilding dict
            first = fams[0]
            val = d["ac1_reconstruction"]["per_family"].pop(first)
            d["ac1_reconstruction"]["per_family"][first] = val
        rc, out = self._corrupt(mutate)
        self.assertNotEqual(rc, 0, "expected failure on reordered list")
        self.assertIn("NOT reproducible", out, out)

    def test_flipped_verdict_fails(self):
        def mutate(d):
            d["verdict"] = "EXTRAPOLATION_DOMINATED"
        rc, out = self._corrupt(mutate)
        self.assertNotEqual(rc, 0, "expected failure on flipped verdict")
        self.assertIn("NOT reproducible", out, out)


class TestRaisingApplierLeavesNoResidue(unittest.TestCase):
    """A write-then-raise applier must not crash the restore or leave residue.

    apply_fn raising before it returns (the `make` timeout path at
    fs2y_mutations.py:320-323) leaves backup and mutated_path None. The restore
    block used to call os.remove(None), which raises TypeError and SKIPS the
    dirty-path restore -- leaking exactly the residue that block exists to
    clean. This drives the real function with an injected raising applier.
    """

    def test_write_then_raise_restores_and_does_not_crash(self):
        import subprocess, importlib.util, sys as _sys
        from unittest import mock
        spec = importlib.util.spec_from_file_location(
            "cao_probe", ROOT / "scripts" / "check_append_only.py")
        cao = importlib.util.module_from_spec(spec)
        _sys.modules["cao_probe"] = cao
        spec.loader.exec_module(cao)

        target = ROOT / "scripts" / "check_gate_citations.py"
        before = target.read_text()
        dirty_before = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "-uall"],
                                      capture_output=True, text=True).stdout.split()

        def _raising_applier(root):
            with open(target, "a") as f:
                f.write("\n# mutation residue\n")
            raise RuntimeError("simulated write-then-raise")

        row = {"name": "raise_after_write_probe", "state": "passing",
               "test": "tests/test_lint_prose_numbers.py::TestFiresOnHistory::test_6_6_1_worst_case_mdd",
               "mutation": "raise_after_write"}
        # Restore in a finally, not only on the success path: if the harness
        # under test leaks, this test must not be the thing that leaves residue.
        try:
         with mock.patch.object(cao, "_load_mutations",
                               lambda root: (({"raise_after_write": "probe"},
                                        {"raise_after_write": _raising_applier}), None)), \
             mock.patch.object(cao, "load_ledger_entries", lambda root: [row]):
            try:
                with self.assertRaises(RuntimeError):
                    cao.check_ledger_test_ids(ROOT)
            except TypeError as e:      # the defect being guarded
                self.fail(f"restore path crashed with TypeError: {e}")
        finally:
            if target.read_text() != before:
                target.write_text(before)

        self.assertEqual(target.read_text(), before,
                         "write-then-raise left residue behind")
        self.assertEqual(
            subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "-uall"],
                           capture_output=True, text=True).stdout.split(),
            dirty_before)

    def test_write_then_raise_that_creates_an_UNTRACKED_file_is_cleaned(self):
        """-uall: a file created inside an untracked directory must be restored.

        `git diff --name-only` cannot see untracked paths at all, so a raising
        applier that creates one left it behind while every dirty-set comparison
        still reported clean.
        """
        import subprocess, importlib.util, sys as _sys
        from unittest import mock
        spec = importlib.util.spec_from_file_location(
            "cao_probe2", ROOT / "scripts" / "check_append_only.py")
        cao = importlib.util.module_from_spec(spec)
        _sys.modules["cao_probe2"] = cao
        spec.loader.exec_module(cao)

        junk_dir = ROOT / "tests"          # tracked dir: -uall reports the file
        junk = junk_dir / "untracked_probe_residue.txt"
        before = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "-uall"],
                                capture_output=True, text=True).stdout.splitlines()

        def _raising_applier(root):
            junk_dir.mkdir(parents=True, exist_ok=True)
            junk.write_text("residue\n")
            raise RuntimeError("simulated write-then-raise (untracked)")

        row = {"name": "untracked_probe", "state": "passing",
               "test": "tests/test_lint_prose_numbers.py::TestFiresOnHistory::test_6_6_1_worst_case_mdd",
               "mutation": "raise_after_write_untracked"}
        try:
            with mock.patch.object(cao, "_load_mutations",
                                   lambda root: (({"raise_after_write_untracked": "probe"},
                                                  {"raise_after_write_untracked": _raising_applier}), None)), \
                 mock.patch.object(cao, "load_ledger_entries", lambda root: [row]):
                try:
                    with self.assertRaises(RuntimeError):
                        cao.check_ledger_test_ids(ROOT)
                except TypeError as e:
                    self.fail(f"restore path crashed: {e}")
            self.assertFalse(junk.exists(), "untracked residue was left behind")
            self.assertEqual(
                subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "-uall"],
                               capture_output=True, text=True).stdout.splitlines(),
                before, "untracked residue changed the tree")
        finally:
            if junk.exists():          # never leave residue if the harness fails
                junk.unlink()


class TestMutationRestoreSafety(unittest.TestCase):
    """p4dw: mutation restore safety net (signal handler + atexit)."""

    def test_dirty_check_tolerates_untracked(self):
        # untracked files (new shards/rows) are tolerated; the walk proceeds.
        # The probe is created INSIDE the disposable worktree so the condition
        # under test is present in the tree the checker actually inspects.
        probe = Path("experiments") / "gpu-sim-p4dw-dirty-probe.txt"

        def plant(wt):
            p = wt / probe
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")

        rc, out = run_script(plant=plant)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("REFUSE", out)

