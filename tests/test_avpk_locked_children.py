"""gpu-sim-avpk: every collect-only and initial-make child takes the per-tree lock.

gpu-sim-e6bf added a per-tree plant lock and routed the mutated, restored,
positive and collect test children through the `_run_pytest` wrapper, which
acquires `restore_guard.acquire_tree_lock` around `_run_pytest_body`.  Four
direct child sites in scripts/check_append_only.py still bypassed that wrapper:

  * `_collect_all_node_ids`: the initial `make` and the batch
    `pytest --collect-only` over every ledger module;
  * `check_ledger_test_ids`: the initial `make` and the per-row
    `pytest --collect-only` resolution run.

Each arm below drives one of those sites with `_run_pytest_body` replaced by a
recorder (no real child process) and asserts three things: the site issued its
command through `_run_pytest`, the per-tree lock was held when the body ran, and
no bare `subprocess.run`/`Popen` ran the command instead.  Reverting any site to
a direct `subprocess.run` trips the recorder's bypass list and the body call
list, so the bound test fails by assertion.
"""
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import append_only_restore as restore_guard  # noqa: E402
import check_append_only as cao  # noqa: E402


def _mini_tree(root, lib=True):
    (root / "tests" / "fs2y_ledger.d").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "test_probe.py").write_text(
        "def test_probe():\n    assert True\n")
    (root / "Makefile").write_text("all:\n\t@true\n")
    if lib:
        (root / "libfakegpu.so").write_bytes(b"")
    return root


def _reset_walk_state():
    cao._RESTORE_STATE["abort"] = None
    cao._BATCH_IDS.clear()
    restore_guard._HELD_LOCKS.clear()


def test_every_collect_only_and_initial_make_site_runs_through_the_tree_lock_wrapper(
        tmp_path):
    calls = []
    bypasses = []

    def fake_body(cmd, root, timeout, env):
        argv = list(cmd)
        key = os.path.realpath(str(root))
        calls.append({
            "cmd": argv,
            "root": str(root),
            "timeout": timeout,
            "env": env,
            "locked": key in restore_guard._HELD_LOCKS,
        })
        if argv == ["make"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(
            cmd, 0, "tests/test_probe.py::test_probe\n", "")

    def bypass_run(cmd, *a, **kw):
        argv = list(cmd) if isinstance(cmd, (list, tuple)) else cmd
        bypasses.append(("run", argv))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def bypass_popen(cmd, *a, **kw):
        argv = list(cmd) if isinstance(cmd, (list, tuple)) else cmd
        bypasses.append(("Popen", argv))
        raise AssertionError("a bypassed child used subprocess.Popen directly")

    _reset_walk_state()
    with mock.patch.object(cao, "_run_pytest_body", fake_body), \
            mock.patch.object(cao.subprocess, "run", bypass_run), \
            mock.patch.object(cao.subprocess, "Popen", bypass_popen), \
            mock.patch.object(cao, "_child_mode", lambda: False):

        # 1. _collect_all_node_ids batch collect-only (lib present: no make).
        root = _mini_tree(tmp_path / "batch_collect", lib=True)
        _reset_walk_state()
        calls.clear()
        ids = cao._collect_all_node_ids(
            str(root), [{"name": "probe",
                         "test": "tests/test_probe.py::test_probe"}])
        assert ids == {"tests/test_probe.py::test_probe"}, ids
        assert len(calls) == 1, calls
        assert calls[0]["cmd"][1:4] == ["-m", "pytest", "--collect-only"], calls[0]
        assert "tests/test_probe.py" in calls[0]["cmd"], calls[0]
        assert calls[0]["locked"] is True, calls[0]
        assert calls[0]["env"] is not None, calls[0]

        # 2. _collect_all_node_ids initial make (lib absent) + batch collect.
        root = _mini_tree(tmp_path / "batch_make", lib=False)
        _reset_walk_state()
        calls.clear()
        ids = cao._collect_all_node_ids(
            str(root), [{"name": "probe",
                         "test": "tests/test_probe.py::test_probe"}])
        assert ids == {"tests/test_probe.py::test_probe"}, ids
        assert len(calls) == 2, calls
        assert calls[0]["cmd"] == ["make"], calls[0]
        assert calls[0]["timeout"] == 300, calls[0]
        assert calls[0]["locked"] is True, calls[0]
        assert calls[1]["cmd"][1:4] == ["-m", "pytest", "--collect-only"], calls[1]
        assert calls[1]["locked"] is True, calls[1]

        # 3. check_ledger_test_ids initial make (lib absent, empty ledger).
        root = _mini_tree(tmp_path / "walk_make", lib=False)
        _reset_walk_state()
        calls.clear()
        with mock.patch.object(cao, "load_ledger_entries", lambda r: []), \
                mock.patch.object(cao, "_load_mutations",
                                  lambda r: (({}, {}), None)):
            errors = cao.check_ledger_test_ids(str(root))
        assert errors == [], errors
        assert len(calls) == 1, calls
        assert calls[0]["cmd"] == ["make"], calls[0]
        assert calls[0]["timeout"] == 300, calls[0]
        assert calls[0]["locked"] is True, calls[0]

        # 4. check_ledger_test_ids per-row collect-only (exempt row skips the
        #    plant block so the collect-only site is the only child command).
        root = _mini_tree(tmp_path / "row_collect", lib=True)
        _reset_walk_state()
        calls.clear()
        row = {
            "name": "avpk_probe",
            "beads": ["gpu-sim-avpk"],
            "state": "passing",
            "test": "tests/test_probe.py::test_probe",
            "bound_calls": 1,
            "mutation": "avpk_probe_mut",
            "verification": "mutation_plant",
        }
        mutations = (
            ({"avpk_probe_mut": "avpk probe"},
             {"avpk_probe_mut": lambda r: ("", "")}),
            None,
        )
        with mock.patch.object(cao, "load_ledger_entries", lambda r: [row]), \
                mock.patch.object(cao, "_load_mutations", lambda r: mutations), \
                mock.patch.dict(cao.EXEMPT_ROWS,
                                {"avpk_probe": "avpk collect-only probe"}):
            errors = cao.check_ledger_test_ids(str(root),
                                               only_rows={"avpk_probe"})
        assert errors == [], errors
        assert len(calls) == 1, calls
        assert calls[0]["cmd"][1:4] == ["-m", "pytest", "--collect-only"], calls[0]
        assert calls[0]["cmd"][-1] == "tests/test_probe.py::test_probe", calls[0]
        assert calls[0]["locked"] is True, calls[0]

    assert bypasses == [], bypasses
