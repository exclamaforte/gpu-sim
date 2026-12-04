#!/usr/bin/env python3
"""gpu-sim-tbc7: the vdev template must not ship libcudart.so.13 by default.

The alias is a recursion trap for any binary that LINKS against libcudart instead of dlopen()ing it by name:
with the template first on LD_LIBRARY_PATH the DT_NEEDED is satisfied by the symlink, so the shim becomes its
own RTLD_NEXT and cudaSetDevice calls itself until the stack dies (measured on the validated 7q3w.5 arm, on
main, job 20261203t235920-2837744d).

These arms exercise the decision, not the compiler: subprocess is stubbed so no toolchain is needed.
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("probe_vdev", REPO / "experiments" / "gpu-sim-7q3w.4" / "probe_vdev.py")
pv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pv)


class CudartAliasTest(unittest.TestCase):
    def _build(self, tmp, **kw):
        with mock.patch.object(pv, "BUILD", Path(tmp)), mock.patch.object(pv.subprocess, "run"):
            return pv.build(**kw)

    def test_the_default_build_ships_no_cudart_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._build(tmp)
            # is_symlink(), NOT exists(): the alias points at libcudart-vdev.so.1, which a stubbed build
            # never produces, so the link DANGLES and Path.exists() follows it and reports False -- an arm
            # that could never see the very file it is about (measured: the mutation left it green).
            self.assertFalse((Path(tmp) / "libcudart.so.13").is_symlink(),
                             "the default template shipped the libcudart.so.13 alias, which makes a "
                             "DT_NEEDED consumer recurse in cudaSetDevice")

    def test_the_alias_is_available_when_a_dlopen_consumer_asks_for_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._build(tmp, cudart_alias=True)
            alias = Path(tmp) / "libcudart.so.13"
            self.assertTrue(alias.is_symlink())
            self.assertEqual(Path(alias.readlink()).name, "libcudart-vdev.so.1")

    def test_a_stale_alias_from_an_earlier_build_is_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "libcudart.so.13").symlink_to(Path(tmp) / "libcudart-vdev.so.1")
            self._build(tmp)
            self.assertFalse((Path(tmp) / "libcudart.so.13").is_symlink(),
                             "an old alias survived a default build")

    def test_the_source_guards_the_symlink(self):
        """Reintroduction guard: the symlink statement must sit inside `if cudart_alias:`."""
        text = (REPO / "experiments" / "gpu-sim-7q3w.4" / "probe_vdev.py").read_text()
        self.assertIn("def build(cudart_alias: bool = False):", text)
        tail = text.split("if cudart_alias:", 1)
        self.assertEqual(len(tail), 2, "the alias is no longer guarded by the cudart_alias flag")
        self.assertIn("symlink_to", tail[1].split("return BUILD", 1)[0])


if __name__ == "__main__":
    unittest.main()


class SelfIdentityGuardTest(unittest.TestCase):
    """tbc7: the shim must never resolve RTLD_NEXT to itself, whatever the installer did.

    The alias is harmless for a shim that REPLACES the runtime (libfakegpu implements the entry points) and
    fatal for one that FORWARDS (the vdev cudart shim loads the real runtime and proxies to it): under the
    alias the forwarder's dlopen returns the forwarder. So the guard lives in the code, not only in the
    installer.
    """

    def test_the_forwarding_shim_carries_a_self_identity_guard(self):
        src = (REPO / "experiments/gpu-sim-7q3w.4/shim/cudart.c").read_text()
        self.assertIn("dladdr", src, "the shim no longer checks what the 'real' handle resolved to")
        self.assertIn("REFUSING to resolve RTLD_NEXT to itself", src,
                      "the guard must SAY what happened: the original failure was a silent stack exhaustion")
        self.assertIn("abort();", src, "a guard that keeps going is not a guard")

    def test_A_REPLACING_shim_may_keep_the_alias(self):
        """libfakegpu implements the runtime, so installing it AS libcudart.so.13 cannot recurse."""
        src = (REPO / "experiments/gpu-sim-7q3w.2/arm_2rank.sh").read_text()
        self.assertIn("libfakegpu.so", src)
        self.assertFalse("dlopen(\"libcudart" in src)

    def test_the_vdev_template_does_not_install_the_forwarder_under_the_aliased_name(self):
        src = (REPO / "experiments/gpu-sim-7q3w.4/probe_vdev.py").read_text()
        tail = src.split("if cudart_alias:", 1)[1].split("return BUILD", 1)[0]
        self.assertIn("symlink_to", tail)
        self.assertNotIn("if True", src.split("cu13 = BUILD")[1].split("return BUILD")[0].replace(
            "if cudart_alias", ""), "the alias is unconditional again")
