"""gpu-sim-96uk: the restore must invalidate the bytecode cache, and every mutation
must still change its target's byte length.

WHY. The plant loop is apply -> run (expect FAIL) -> restore -> run (expect PASS), all
inside milliseconds. CPython validates a cached .pyc against the source's
(mtime_second, size) ALONE, so a mutation whose replacement text has the SAME byte
length leaves the MUTATED .pyc looking valid for the RESTORED source: the restored run
imports mutated code and the row reports "restored target did not pass" on whichever
machine applies and restores inside one clock second -- an intermittent red in the
harness that decides whether other beads' plants are real.

TWO ARMS, because there are two claims:

* test_a_restore_invalidates_the_cached_bytecode -- THE FIX. A same-length apply and
  restore through the checker's OWN _restore_one, then a FRESH interpreter reads the
  module. The verdict is asserted as a program (the child's printed value), not as "a
  helper was called": delete the invalidation and the child prints the MUTATED number.
  The restored file's mtime is pinned to the mutated write's second so the cache is
  valid-because-matches rather than valid-by-luck -- without that, the arm would pass
  whenever the clock ticked between the two writes.

* test_every_mutation_changes_byte_length -- THE INVARIANT. Every registered mutation
  must change its target's byte length, so no future row depends on the invalidation
  alone. Runs in ONE reused copy of the tree (not ROOT): a killed run cannot leave
  mutated tracked files behind, the p4dw net is signal-only, and one mutation deletes a
  registry file outright. An unresolvable mutation is a FAILURE, not a skip -- an
  orphan is the one hole a guard like this cannot afford.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

# Not copied: version control, the issue database, scratch, caches. Nothing a mutation
# targets lives here, and .beads alone is ~900 MB.
_SKIP_DIRS = {".git", ".beads", ".lab", "__pycache__", ".pytest_cache"}
# Restoring a stray change needs the old BYTES; files above this are not carried in
# memory, so a mutation that damages one is reported instead of silently absorbed.
_SNAPSHOT_MAX = 512 * 1024


def _copy_tree(parent):
    dst = parent / "tree"

    def _ignore(directory, names):
        return [n for n in names if n in _SKIP_DIRS]

    shutil.copytree(ROOT, dst, ignore=_ignore, symlinks=True)
    return dst


def _manifest_and_snapshot(root):
    """({relpath: size}, {relpath: bytes}) over the directories a mutation can touch."""
    sizes, blobs = {}, {}
    for sub in ("scripts", "tests", "experiments"):
        base = root / sub
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
            for name in filenames:
                p = Path(dirpath) / name
                rel = str(p.relative_to(root))
                try:
                    st = p.stat()
                except OSError:
                    continue
                sizes[rel] = st.st_size
                if st.st_size <= _SNAPSHOT_MAX:
                    try:
                        blobs[rel] = p.read_bytes()
                    except OSError:
                        pass
    return sizes, blobs


def _load_registry(tree):
    """The fs2y registry AS THE COPY SEES IT (its __file__ resolves inside the copy).

    That matters: the invariant is about the registry the copy would replay, so a
    mutation planted in ROOT (or in the copy) is measured rather than remembered.
    """
    import importlib.util
    path = tree / "scripts" / "fs2y_mutations.py"
    spec = importlib.util.spec_from_file_location("fs2y_mutations_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fs2y_mutations_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _declared_data_only(tree):
    out = {}
    for p in sorted((tree / "scripts" / "fs2y_mutations.d").glob("*.json")):
        try:
            meta = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if meta.get("data_only") or ("function" in meta and meta.get("function") is None):
            out[p.stem] = meta.get("description", "")
    return out


class BytecodeInvalidationTest(unittest.TestCase):
    """THE FIX, asserted through the checker's own restore path."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="96uk-bytecode-",
                                                dir=str(ROOT / ".lab" / "tmp"))
        self.dir = Path(self._tmp.name)
        self.prefix = self.dir / "pyc"
        self.prefix.mkdir()
        self.mod = self.dir / "mod_96uk_probe.py"

    def tearDown(self):
        try:
            self._tmp.cleanup()
        except OSError:
            pass

    def _run_child(self):
        """A FRESH interpreter: prints the module's VALUE as it sees it right now."""
        env = dict(os.environ)
        env["PYTHONPYCACHEPREFIX"] = str(self.prefix)
        env["PYTHONDONTWRITEBYTECODE"] = ""
        env.pop("PYTHONDONTWRITEBYTECODE", None)
        env["PYTHONPATH"] = str(self.dir)
        proc = subprocess.run([sys.executable, "-c",
                               "import mod_96uk_probe as m; print(m.VALUE)"],
                              capture_output=True, text=True, timeout=120, env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        return proc.stdout.strip()

    def test_a_restore_invalidates_the_cached_bytecode(self):
        from check_append_only import _restore_one  # the function under test

        original = "VALUE = 1111\n"
        mutated = "VALUE = 2222\n"          # SAME byte length: the defect's precondition
        self.assertEqual(len(original), len(mutated))
        self.mod.write_text(original)
        self.assertEqual(self._run_child(), "1111")

        # Apply the mutation, import it (this compiles the MUTATED .pyc), then restore
        # and pin the restored mtime to the mutated write's second so the .pyc is
        # valid-because-matches -- the clock cannot rescue the run.
        self.mod.write_text(mutated)
        stamped = self.mod.stat().st_mtime_ns
        # Clear the cache first: the ORIGINAL .pyc is (mtime_second, size)-identical for
        # the mutated source, so without this the child would (correctly, per the defect)
        # still report the original. We want the mutated .pyc on disk, then a restore.
        shutil.rmtree(self.prefix)
        self.prefix.mkdir()
        self.assertEqual(self._run_child(), "2222")
        # The checker must know the prefix its children write to: that is the contract
        # (conftest sets it for the pytest children), so declare it here rather than
        # hoping the ambient environment happens to agree.
        saved = os.environ.get("PYTHONPYCACHEPREFIX")
        os.environ["PYTHONPYCACHEPREFIX"] = str(self.prefix)
        try:
            _restore_one(original, str(self.mod))
        finally:
            if saved is None:
                os.environ.pop("PYTHONPYCACHEPREFIX", None)
            else:
                os.environ["PYTHONPYCACHEPREFIX"] = saved
        os.utime(self.mod, ns=(stamped, stamped))

        # THE VERDICT: a fresh interpreter must see the RESTORED source.
        seen = self._run_child()
        self.assertEqual(seen, "1111",
                         "after a same-length restore the cached .pyc from the mutated "
                         "source was served (the child printed %r): _restore_one must "
                         "invalidate the bytecode cache (gpu-sim-96uk)" % seen)


class MutationLengthNoteTest(unittest.TestCase):
    """The row's byte-length line, measured in BYTES (reviewer's second blocking item).

    len(backup) counts CHARACTERS. A file with a microsecond sign or a box glyph can be the
    same number of characters and a different number of bytes on disk, and then a
    same-length mutation prints a non-zero delta and never warns -- the exact case the
    warning exists for.
    """

    def test_a_non_ascii_same_length_mutation_reports_delta_zero(self):
        import check_append_only as C
        import tempfile

        with tempfile.TemporaryDirectory(prefix="96uk-note-", dir=str(ROOT / ".lab" / "tmp")) as d:
            path = Path(d) / "mod.py"
            text = "VALUE = '\u00b5\u00b5\u00b5'\n"      # 3 chars of 2 bytes each
            path.write_text(text)
            original = "VALUE = '\u00b5\u00b5\u00b5'\n"
            mutated = "VALUE = '\u00b5\u00b5\u00b5'\n".replace("VALUE", "VALUF")  # same bytes
            path.write_text(mutated)
            note = C._mutation_length_note(original, str(path))
            self.assertIn("delta +0", note,
                          "a same-LENGTH mutation must report a zero delta: %r" % (note,))
            self.assertIn("SAME LENGTH", note,
                          "and it must carry the warning, or the defect is invisible: %r" % (note,))
            self.assertEqual(len(original), len(mutated))


class MutationByteLengthTest(unittest.TestCase):
    """THE INVARIANT: every registered mutation changes its target's byte length."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="96uk-invariant-",
                                               dir=str(ROOT / ".lab" / "tmp"))
        cls.tree = _copy_tree(Path(cls._tmp.name))
        cls.registry = _load_registry(cls.tree)
        cls.before, cls.blobs = _manifest_and_snapshot(cls.tree)

    @classmethod
    def tearDownClass(cls):
        try:
            cls._tmp.cleanup()
        except OSError:
            pass

    def test_every_mutation_changes_byte_length(self):
        functions = dict(getattr(self.registry, "MUTATION_FUNCTIONS", {}))
        declared = _declared_data_only(self.tree)
        same_length, unresolved, measured, residue = [], [], [], []

        for name in sorted(functions):
            try:
                backup, path = functions[name](self.tree)
            except Exception as exc:  # a mutation that cannot apply is an orphan
                unresolved.append("%s: %s" % (name, exc))
                continue
            if path is None:
                unresolved.append("%s: returns no path" % name)
                continue
            target = Path(path)
            try:
                rel = str(target.relative_to(self.tree))
            except ValueError:
                unresolved.append("%s: target %s is outside the tree" % (name, path))
                continue
            # BYTES, not characters: files here carry microsecond signs, so len(backup)
            # can be 2 short of the file on disk (3v6d3 measures 64623 chars / 64625
            # bytes). The manifest taken before any mutation is the authority.
            orig_len = self.before.get(rel, len(backup.encode("utf-8")) if backup else 0)
            new_len = target.stat().st_size if target.exists() else 0
            if new_len == orig_len:
                same_length.append("%s (%s: %d bytes either way, delta 0 -- it works only "
                                   "because the restore invalidates the cache)"
                                   % (name, target.name, orig_len))
            measured.append((name, target.name, orig_len, new_len))

            # Restore exactly as the checker's _restore_one does (a None backup means the
            # applier CREATED the path, so the restore is a deletion), then prove the
            # restored file is the original length -- strictly more evidence than
            # discarding the copy would give.
            if backup is None:
                if target.exists():
                    target.unlink()
            else:
                target.write_text(backup)
            self.assertEqual(target.stat().st_size if target.exists() else 0, orig_len,
                             "%s did not restore cleanly" % name)

            # A mutation that also changes a file it does not declare is residue that
            # every later row inherits. Name it, restore it from the snapshot, carry on.
            for other in self._drifted():
                if other == rel:
                    continue
                residue.append("%s also changed %s" % (name, other))
                self._restore_path(other)

        print("\nmutations measured: %d, declared data-only (no apply): %d, "
              "same-length: %d, unresolved: %d"
              % (len(measured), len(declared), len(same_length), len(unresolved)))
        for name, target, a, b in measured:
            print("  %-34s %-28s %7d -> %-7d (%+d)" % (name, target, a, b, b - a))
        if declared:
            print("declared data-only, excluded by their own record: %s"
                  % ", ".join(sorted(declared)))

        self.assertEqual(residue, [], "mutations changed files they do not declare: %s"
                         % residue[:10])
        self.assertEqual(unresolved, [],
                         "unresolved mutations (an orphan is the one hole a guard like "
                         "this cannot afford): %s" % unresolved)
        self.assertEqual(same_length, [],
                         "same-length mutation(s): %s -- lengthen the mutation text so the "
                         "restored run cannot be served the mutated bytecode" % same_length)

    # -- residue helpers -------------------------------------------------------
    def _drifted(self):
        sizes, _ = _manifest_and_snapshot(self.tree)
        return sorted(k for k in set(sizes) | set(self.before)
                      if self.before.get(k) != sizes.get(k))

    def _restore_path(self, rel):
        blob = self.blobs.get(rel)
        if blob is None:
            return  # too large to keep in memory; the residue list reports it
        p = self.tree / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)


if __name__ == "__main__":
    unittest.main()
