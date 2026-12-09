"""gpu-sim-t108: the ledger self-reference rule must see an ASSEMBLED checker path.

Measured 2026-11-20 at 199db391: tests/test_94pp_read_only_integration.py builds the
checker's filename at runtime --

    importlib.util.spec_from_file_location(
        "cao_94pp", HERE / "scripts" / ("check_append" + "_only.py"))

-- and `_module_references_checker()` returned False, because the detector looked for the
FILENAME as a literal plus Import nodes plus a fixed set of exec calls. No literal, no
Import node, and importlib is not in that call list, so two shipped rows evaded the rule
the convention rests on.

Fix: `_fold_str()` resolves constant string expressions (concatenation, constant
f-strings, str.join / os.path.join / format over constants), and both detectors read the
folded values instead of raw literals.

Fixtures are written to a temp tree OUTSIDE every repository (the daemon exports a TMPDIR
that lives inside one); nothing here imports or runs the checker, it calls the two
detectors on source text.
"""
import importlib.util
import os
import pathlib
import shutil
import tempfile
import textwrap
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_append_only.py"


def _load_checker():
    spec = importlib.util.spec_from_file_location("cao_t108", str(CHECKER))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CAO = _load_checker()


class AssemblyTest(unittest.TestCase):
    def setUp(self):
        base = pathlib.Path(os.path.expanduser("~/.cache"))
        base.mkdir(parents=True, exist_ok=True)
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="t108-", dir=str(base)))
        self.addCleanup(shutil.rmtree, str(self.root), True)
        (self.root / "tests").mkdir()
        (self.root / "scripts").mkdir()

    def _module(self, name, body):
        p = self.root / "tests" / name
        p.write_text(textwrap.dedent(body))
        return "tests/" + name

    def test_concatenation_inside_importlib_is_a_reference(self):
        # THE MEASURED EVASION (94pp/yy6o shape), verbatim modulo the path.
        rel = self._module("test_94pp_shape.py", '''
            import importlib.util
            from pathlib import Path
            HERE = Path(__file__).resolve().parent
            def load():
                spec = importlib.util.spec_from_file_location(
                    "cao_94pp", HERE / "scripts" / ("check_append" + "_only.py"))
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
        ''')
        self.assertTrue(CAO._module_references_checker(str(self.root), rel),
                        "an assembled checker filename is still a reference")
        # ... and it is an IMPORT, not an execution: in-process loading stays bindable
        # (the sxtg ruling this rule was narrowed to).
        self.assertFalse(CAO._module_execs_checker(str(self.root), rel),
                         "spec_from_file_location + exec_module is a load, not a run")

    def test_concatenation_in_a_command_is_an_execution(self):
        rel = self._module("test_exec_shape.py", '''
            import os, subprocess, sys
            def go():
                cmd = [sys.executable,
                       os.path.join("scripts", "check_append" + "_only.py")]
                return subprocess.run(cmd, capture_output=True)
        ''')
        self.assertTrue(CAO._module_execs_checker(str(self.root), rel),
                        "an assembled command that runs the checker is an execution")
        self.assertTrue(CAO._module_references_checker(str(self.root), rel))

    def test_fstring_and_join_assembly_are_seen(self):
        rel = self._module("test_fstring_shape.py", '''
            def h():
                return f"scripts/check_append_only.py"
        ''')
        self.assertTrue(CAO._module_references_checker(str(self.root), rel),
                        "a constant f-string folds to its value")
        rel2 = self._module("test_join_shape.py", '''
            def h():
                return "/".join(["scripts", "check_append" + "_only.py"])
        ''')
        self.assertTrue(CAO._module_references_checker(str(self.root), rel2),
                        "str.join over constants folds")

    def test_docstring_prose_is_still_not_an_execution(self):
        rel = self._module("test_doc_only.py", '''
            """This module documents check_append_only.py without running it."""
            def f():
                return 1
        ''')
        self.assertFalse(CAO._module_execs_checker(str(self.root), rel),
                         "docstrings are prose, not commands")

    def test_a_plain_literal_is_still_caught(self):
        # the control: the pre-existing rule must not regress while being widened
        rel = self._module("test_literal.py", '''
            import subprocess
            def go():
                return subprocess.run(["scripts/check_append_only.py"])
        ''')
        self.assertTrue(CAO._module_execs_checker(str(self.root), rel))
        self.assertTrue(CAO._module_references_checker(str(self.root), rel))

    def test_substitution_makes_the_string_unfoldable_and_that_is_the_limit(self):
        # Honest limit, recorded rather than claimed: an f-string with a SUBSTITUTION is
        # not constant, so the folder cannot resolve it. Widening further would mean
        # running the module, which the rule must not do.
        rel = self._module("test_dynamic.py", '''
            SUFFIX = "_only.py"
            def h():
                return f"scripts/check_append{SUFFIX}"
        ''')
        self.assertFalse(CAO._module_references_checker(str(self.root), rel))


if __name__ == "__main__":
    unittest.main()
