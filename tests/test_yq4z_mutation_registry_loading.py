"""gpu-sim-yq4z: the mutation registry must never load EMPTY when it is exec'd without __file__.

The pre-submit's shard loader falls back to `exec(compile(scripts/fs2y_mutations.py), ns)` with a
BARE namespace. That module used to compute its shard directory from `__file__` on its first line,
so the fallback raised NameError, the loader logged one line and skipped, and the registry came back
empty -- every ledger row's mutation check vacuous in exactly the path a gate uses.

These tests drive that path directly: same exec, same bare namespace, no import machinery.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "scripts" / "fs2y_mutations.py"


def _exec_bare(cwd, env_extra=None):
    """Exactly what lab.py's fallback does: exec the file text in an empty namespace."""
    ns = {}
    env = dict(os.environ)
    env.pop("GPUSIM_FS2Y_MUTATIONS_DIR", None)
    env.update(env_extra or {})
    code = (
        "import os\n"
        "src = open(%r).read()\n"
        "ns = {}\n"
        "exec(compile(src, %r, 'exec'), ns)\n"
        "print(len(ns['MUTATIONS']))\n" % (str(MODULE), str(MODULE))
    )
    return subprocess.run([sys.executable, "-c", code], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=300)


def test_a_bare_exec_with_the_repo_as_cwd_loads_every_shard():
    """The fallback path that produced the empty registry must now load the real registry."""
    from scripts.fs2y_mutations import MUTATIONS as imported
    r = _exec_bare(ROOT)
    assert r.returncode == 0, r.stderr[-600:]
    assert int(r.stdout.strip()) == len(imported) > 0, (
        "bare exec loaded %r mutations, the imported module has %d; the pre-submit's fallback would "
        "check nothing" % (r.stdout.strip(), len(imported)))


def test_a_bare_exec_from_a_subdirectory_still_finds_the_shards():
    """cwd is not always the repo root -- walk up rather than guess."""
    r = _exec_bare(ROOT / "tests")
    assert r.returncode == 0, r.stderr[-600:]
    assert int(r.stdout.strip()) > 0


def test_a_bare_exec_that_cannot_find_the_shards_FAILS_loudly():
    """No shards resolvable must be an error naming the search, never an empty registry.

    The cwd is `/` on purpose: pytest's tmp dir lives INSIDE this repo (the /tmp quota rule), so a
    tmp cwd would still find the real shards by walking up -- the test would pass for the wrong
    reason and stop checking anything.
    """
    r = _exec_bare("/")
    assert r.returncode != 0, "an unresolvable shard directory produced a registry instead of an error"
    assert "Refusing to build an EMPTY registry" in r.stderr, r.stderr[-400:]
    assert "Searched:" in r.stderr, r.stderr[-400:]


def test_the_env_var_names_the_tree_explicitly(tmp_path):
    """A caller that knows the tree can say so, and the search is skipped."""
    r = _exec_bare(tmp_path, {"GPUSIM_FS2Y_MUTATIONS_DIR": str(ROOT / "scripts")})
    assert r.returncode == 0, r.stderr[-600:]
    assert int(r.stdout.strip()) > 0


def test_zero_shards_in_the_named_directory_is_an_error_not_a_pass(tmp_path):
    """The vacuity that matters: a directory that exists and holds no shard must not read as clean."""
    (tmp_path / "scripts" / "fs2y_mutations.d").mkdir(parents=True)
    r = _exec_bare(tmp_path)
    assert r.returncode != 0, "an empty shard directory produced a clean empty registry"
    assert "ZERO mutations" in r.stderr, r.stderr[-400:]
