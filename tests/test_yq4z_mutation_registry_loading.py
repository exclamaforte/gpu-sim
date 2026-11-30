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


def _count(proc):
    """The COUNT the child reported, or None when it refused/failed."""
    for line in proc.stdout.splitlines():
        if line.startswith("COUNT "):
            return int(line.split()[1])
    return None


def _exec_bare(cwd, env_extra=None):
    """Exactly what lab.py's fallback does: exec the file text in an empty namespace."""
    ns = {}
    env = dict(os.environ)
    env.pop("GPUSIM_FS2Y_MUTATIONS_DIR", None)
    env.update(env_extra or {})
    # The child reports a COUNT or the sentinel EXEC-FAILED, and carries the exception's own words
    # only when the module refused on purpose (its message says 'Refusing' / 'ZERO mutations'). A
    # bare traceback would leak the exception TYPE into this test's failure output, where a plant
    # would then be recorded as failing by EXCEPTION -- which certifies nothing (gpu-sim-d2jc).
    code = (
        "src = open(%r).read()\n"
        "ns = {}\n"
        "try:\n"
        "    exec(compile(src, %r, 'exec'), ns)\n"
        "    print('COUNT', len(ns['MUTATIONS']))\n"
        "except BaseException as e:\n"
        "    print('EXEC-FAILED')\n"
        "    m = str(e)\n"
        "    if 'Refusing' in m or 'ZERO mutations' in m:\n"
        "        print('WHY', m[:300].replace(chr(10), ' '))\n"
        % (str(MODULE), str(MODULE))
    )
    return subprocess.run([sys.executable, "-c", code], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=300)


def test_a_bare_exec_with_the_repo_as_cwd_loads_every_shard():
    """The fallback path that produced the empty registry must now load the real registry."""
    from scripts.fs2y_mutations import MUTATIONS as imported
    count = _count(_exec_bare(ROOT))
    assert count == len(imported) > 0, (
        "bare exec reported %r, the imported module has %d; the pre-submit's fallback would check "
        "nothing" % (count, len(imported)))


def test_a_bare_exec_from_a_subdirectory_still_finds_the_shards():
    """cwd is not always the repo root -- walk up rather than guess."""
    count = _count(_exec_bare(ROOT / "tests"))
    assert count is not None, "a subdirectory cwd did not load the module at all"
    assert count > 0, "a subdirectory cwd found no shards"


def test_a_bare_exec_that_cannot_find_the_shards_FAILS_loudly():
    """No shards resolvable must be an error naming the search, never an empty registry.

    The cwd is `/` on purpose: pytest's tmp dir lives INSIDE this repo (the /tmp quota rule), so a
    tmp cwd would still find the real shards by walking up -- the test would pass for the wrong
    reason and stop checking anything.
    """
    r = _exec_bare("/")
    assert _count(r) is None, "an unresolvable shard directory produced a registry instead of an error"
    assert "Refusing to build an EMPTY registry" in r.stdout, r.stdout[-400:]
    assert "Searched:" in r.stdout, r.stdout[-400:]


def test_the_env_var_names_the_tree_explicitly(tmp_path):
    """A caller that knows the tree can say so, and the search is skipped."""
    count = _count(_exec_bare(tmp_path, {"GPUSIM_FS2Y_MUTATIONS_DIR": str(ROOT / "scripts")}))
    assert count is not None, "the env-named tree did not load the module at all"
    assert count > 0, "the env-named tree loaded no shards"


def test_zero_shards_in_the_named_directory_is_an_error_not_a_pass(tmp_path):
    """The vacuity that matters: a directory that exists and holds no shard must not read as clean."""
    (tmp_path / "scripts" / "fs2y_mutations.d").mkdir(parents=True)
    r = _exec_bare(tmp_path)
    assert _count(r) is None, "an empty shard directory produced a clean empty registry"
    assert "ZERO mutations" in r.stdout, r.stdout[-400:]
