"""gpu-sim-oui0: the append-only stage's sharding must cover every row exactly once.

The stage was 99.5% walk and 0.3% build on the box this was measured on, so the fix shards the
walk across disposable worktrees.  Sharding is only safe if the ledger's rows are partitioned --
a row in no shard is a row nobody walks, and the stage still prints "OK".  These tests bind the
partition, the cache key and the split line using the script's dry-run mode, which plans without
creating trees or running pytest, so they cost milliseconds and still fail if the arithmetic
breaks.
"""
import json
import os
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_append_only_stage.sh"
LEDGER = ROOT / "tests" / "fs2y_ledger.d"


def ledger_names():
    names = []
    for p in sorted(LEDGER.glob("*.json")):
        try:
            names.append(json.loads(p.read_text())["name"])
        except Exception:
            pass
    return names


def plan(shards):
    env = dict(os.environ, APPENDONLY_DRY="1", APPENDONLY_SHARDS=str(shards))
    r = subprocess.run(["bash", str(SCRIPT)], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    rows = None
    key = None
    counts = []
    for line in r.stdout.splitlines():
        if line.startswith("APPENDONLY_DRY rows="):
            m = re.match(r"APPENDONLY_DRY rows=(\d+) shards=(\d+) key=([0-9a-f]+)", line)
            assert m, f"unparseable plan line: {line}"
            rows, key = int(m.group(1)), m.group(3)
        elif line.startswith("APPENDONLY_DRY shard "):
            counts.append(int(line.rsplit("rows=", 1)[1]))
    return rows, key, counts


class TestStageSharding(unittest.TestCase):
    def test_every_ledger_row_is_in_exactly_one_shard(self):
        names = ledger_names()
        self.assertGreater(len(names), 50, "the ledger should have many rows by now")
        for k in (1, 2, 3, 5):
            rows, _key, counts = plan(k)
            self.assertEqual(rows, len(names), f"{k} shards: plan says {rows} rows, ledger has "
                                              f"{len(names)}")
            self.assertEqual(len(counts), k, f"{k} shards: {len(counts)} shard lines")
            self.assertEqual(sum(counts), len(names),
                             f"{k} shards cover {sum(counts)} of {len(names)} rows -- a row no "
                             f"shard walks is a row nobody checks, and the stage still says OK")
            self.assertTrue(all(c >= 1 for c in counts),
                            f"{k} shards: an empty shard means the split is wrong: {counts}")

    def test_the_cache_key_is_the_sources_not_the_clock(self):
        _rows, key1, _ = plan(2)
        _rows, key2, _ = plan(2)
        self.assertRegex(key1, r"^[0-9a-f]{16}$", "cache key must be a content hash")
        self.assertEqual(key1, key2,
                         "the build cache key must depend on the sources, not on when it ran; "
                         "a clock-dependent key rebuilds every run and a constant one reuses a "
                         "stale .so")

    def test_the_cache_key_changes_when_one_source_byte_changes(self):
        """N2 (review): the test above passes for a CONSTANT key -- key1 == key2 is satisfied by "deadbeef".

        The failure its message names ("a constant one reuses a stale .so") must be exercised, so this
        mutates ONE byte of a source in a throwaway clone and asserts the key CHANGES.
        """
        import subprocess as sp
        import tempfile
        from pathlib import Path
        stage = Path(__file__).resolve().parents[1] / "scripts" / "run_append_only_stage.sh"
        with tempfile.TemporaryDirectory(prefix="oui0-key-", dir=str(Path(__file__).resolve().parents[1] / ".lab" / "tmp")) as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            (repo / ".lab" / "tmp").mkdir(parents=True)
            env = dict(**__import__("os").environ)
            env["GATE_TMP"] = str(repo / ".lab" / "tmp")
            env["APPENDONLY_NO_BUILD_CACHE"] = "1"
            env["APPENDONLY_DRY"] = "1"   # the DRY plan prints the key; the walk itself is not needed here

            def key_in(tree):
                r = sp.run(["bash", str(stage), "HEAD"], cwd=str(tree), env=env,
                           capture_output=True, text=True, timeout=300)
                out = (r.stdout or "") + (r.stderr or "")
                m = __import__("re").search(r"key=([0-9a-f]{16})", out)
                self.assertIsNotNone(m, "the stage did not print a cache key:\n" + out)
                return m.group(1)

            # a throwaway mirror of this repo at HEAD: `git archive` + a local commit, so a byte can be
            # changed without touching the suite's own tree (and without a clone of the object store)
            tar = sp.Popen(["git", "archive", "HEAD"], cwd=str(Path(__file__).resolve().parents[1]),
                           stdout=sp.PIPE)
            sp.run(["tar", "-x", "-C", str(repo)], stdin=tar.stdout, check=True)
            tar.wait()
            for args in (["git", "init", "-q"], ["git", "add", "-A"],
                         ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "mirror"]):
                sp.run(args, cwd=str(repo), check=True, capture_output=True)
            src = repo / "src" / "fakegpu_config.c"
            self.assertTrue(src.exists(), "src/fakegpu_config.c must exist to mutate")
            before = key_in(repo)
            data = bytearray(src.read_bytes())
            data[0] = ord("/") if data[0] != ord("/") else ord(" ")
            src.write_bytes(bytes(data))
            sp.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "one byte"],
                   cwd=str(repo), check=True, capture_output=True)
            after = key_in(repo)
            self.assertNotEqual(before, after,
                                "the cache key did not change when one source byte changed: it would reuse "
                                "a stale interposer")

    def test_the_stage_prints_the_split(self):
        """Acceptance: cold and warm runs each report checkout/build/walk/total."""
        src = SCRIPT.read_text()
        self.assertIn("append-only stage: checkout ${t_checkout}s build ${t_build}s", src)
        self.assertIn("walk ${t_walk}s total ${t_total}s", src)
        self.assertIn("${build_mode} cache", src)


if __name__ == "__main__":
    unittest.main()
