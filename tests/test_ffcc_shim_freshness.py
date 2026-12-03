"""gpu-sim-ffcc -- FIVE biting arms for the shim freshness guard.

The defect: `all: $(LIB) libfakecuda.so libfakenccl.so` ships THREE preload shims while
scripts/check_libfakegpu_fresh.py named only the first, so the other two could be stale and pass
every check. Measured cost of that hole: a stale libfakenccl.so created /dev/shm segments under the
old naming while fg_fab_unlink() recomputed the new one, leaking 604 MB per sample until /dev/shm
filled and the next NCCL call SIGBUSed -- and the first investigation went after the FABRIC, which
was innocent (gpu-sim-ga1b, gpu-sim-d47g).

Two things this file proves, both of which a hardcoded list would fail:

  * ENUMERATION comes from the build description. The "new shim" arm adds a target this file never
    names to `all:` and leaves it unbuilt: the guard must FAIL and name it. A checker with the three
    known filenames in a list would pass that arm.
  * STALENESS is caught for EVERY shim, not just libfakegpu.so: one arm per preload library, each
    built from a source set whose hash does not match the library's embedded marker.

The arms run against a SYNTHETIC tree (a Makefile, one source, three fake libraries carrying the
marker the real build embeds) so they are deterministic and do not need a compiler. The last arm
checks the real repository's `all:` line, so a shim added to the real build also shows up here.
"""
import hashlib
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECKER = REPO / "scripts" / "check_libfakegpu_fresh.py"
MARKER = b"GPUSIM_SRCS_SHA="


def _srcs_sha(files):
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()


def _fake_so(path, sha=None):
    """A library carrying (or deliberately NOT carrying) the embedded source-set marker."""
    blob = b"\x7fELF fake"
    if sha is not None:
        blob += MARKER + sha.encode()
    path.write_bytes(blob)


def _tree(root, *, shim_names, extra_all=(), marker_for=None, src_text="int a;\n"):
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.c").write_text(src_text)
    sha = _srcs_sha([root / "src" / "a.c"])
    all_line = " ".join(list(shim_names) + list(extra_all))
    rules = ["SRCS = src/a.c", "", "all: " + all_line, ""]
    for so in shim_names:
        rules += ["%s:" % so, "\t@true", ""]
    for so in extra_all:
        rules += ["%s:" % so, "\t@true", ""]
    (root / "Makefile").write_text("\n".join(rules))
    for so in shim_names:
        _fake_so(root / so, (marker_for or {}).get(so, sha))
    return sha


def _run(root):
    return subprocess.run([sys.executable, str(CHECKER), "--makefile", "Makefile"],
                          cwd=str(root), capture_output=True, text=True, timeout=120)


class ShimFreshnessGuardTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        scratch = REPO / ".lab" / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(dir=str(scratch)))
        self.names = ("libfakegpu.so", "libfakecuda.so", "libfakenccl.so")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fully_fresh_passes(self):
        _tree(self.tmp, shim_names=self.names)
        out = _run(self.tmp)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        for so in self.names:
            self.assertIn("PASS " + so, out.stdout)

    def _stale_run(self, victim):
        """Build the tree and return the guard's result for one deliberately stale shim."""
        _tree(self.tmp, shim_names=self.names)
        _fake_so(self.tmp / victim, "0" * 64)          # built from a DIFFERENT source set
        return _run(self.tmp)

    def test_stale_fakegpu_fails(self):
        """The gpu-sim-en2g arm must keep working: the original library is still covered."""
        out = self._stale_run("libfakegpu.so")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("FAIL libfakegpu.so", out.stdout)
        self.assertIn("DIFFERENT source set", out.stdout)
        self.assertIn("PASS libfakenccl.so", out.stdout)

    def test_stale_cuda_fails(self):
        out = self._stale_run("libfakecuda.so")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("FAIL libfakecuda.so", out.stdout)
        self.assertIn("DIFFERENT source set", out.stdout)
        self.assertIn("PASS libfakegpu.so", out.stdout)

    def test_stale_nccl_fails(self):
        out = self._stale_run("libfakenccl.so")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("FAIL libfakenccl.so", out.stdout)
        self.assertIn("DIFFERENT source set", out.stdout)
        self.assertIn("PASS libfakegpu.so", out.stdout)

    def test_target_only_source_newer_than_its_shim_fails(self):
        """libfakecuda.so compiles src/fakecuda.c, which is NOT in SRCS: the hash cannot see it."""
        _tree(self.tmp, shim_names=self.names)
        only = self.tmp / "src" / "only_cuda.c"
        only.write_text("int only;\n")
        with open(self.tmp / "Makefile", "a") as f:
            f.write("libfakecuda.so: src/only_cuda.o\n")
        import os
        os.utime(only, (0, 0))                       # provably older than the fake .so
        out = _run(self.tmp)                          # older -> still fresh
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        future = (self.tmp / "libfakecuda.so").stat().st_mtime + 60
        os.utime(only, (future, future))              # newer than the shim
        out = _run(self.tmp)
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("FAIL libfakecuda.so", out.stdout)
        self.assertIn("only_cuda.c", out.stdout)

    def test_new_shim_in_all_with_no_build_fails(self):
        """ENUMERATION, not a list: a target this file never names is still checked."""
        _tree(self.tmp, shim_names=self.names, extra_all=("libnewshim.so",))
        out = _run(self.tmp)
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("libnewshim.so", out.stdout)
        self.assertIn("FAIL libnewshim.so", out.stdout)

    def test_real_repository_enumerates_every_shim(self):
        """The real build description is what the guard reads: three shims, all of them listed."""
        out = subprocess.run([sys.executable, str(CHECKER)], cwd=str(REPO),
                             capture_output=True, text=True, timeout=300)
        text = (REPO / "Makefile").read_text()
        lib = re.search(r"^LIB\s*=\s*(\S+)", text, re.MULTILINE).group(1)
        all_line = [l for l in text.splitlines() if l.startswith("all:")][0]
        named = [t.replace("$(LIB)", lib) for t in all_line.split(":", 1)[1].split()]
        named = [t for t in named if t.endswith(".so")]
        self.assertGreaterEqual(len(named), 3, all_line)
        for so in named:
            self.assertIn(so, out.stdout)
        self.assertIn("shims from `make all`", out.stdout)


if __name__ == "__main__":
    unittest.main()
