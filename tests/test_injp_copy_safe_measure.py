"""gpu-sim-injp: a declared measuring mode must survive being run in a COPY.

The staleness stage (gpu-sim-yesa, made copy-based by gpu-sim-c55k) does not run
`--measure` in the tree. It copies the artifact to
<root>/experiments/.c55k-<id>-<pid>/, deletes the declared outputs THERE, and
runs the declared command with cwd = the copy. A run script that opens with

    cd "$(git rev-parse --show-toplevel)"
    EXP="$PWD/experiments/<id>"

writes the REAL record while the copy's declared output is never produced, and
the stage refuses with "declares metrics.json as generated, but the declared
command does not produce metrics.json" (measured on gpu-sim-so38 at the pre-fix
base main 0a235add, 2026-12-16).

Two arms, one static and one dynamic:

* NOTHING measure-reachable asks git where the tree is, and no reachable script
  or declared inline command builds the artifact dir from the root. This is the
  drift guard over the whole corpus (every artifact that declares a measure.json):
  the fix is only durable if a NEW artifact cannot reintroduce the shape. It
  inspects the declared command strings themselves, including shell bodies passed
  inline via `bash -lc`/`bash -c`, and follows .sh AND .py/script files reachable
  from the declaration (so a Python-direct measuring mode is scanned too).
* The dynamic arm reproduces the stage's own procedure on one artifact (copy at
  the same depth, declared outputs deleted, the declared command run with cwd =
  the copy) and requires the record to be PRODUCED IN THE COPY while a DIRECT
  byte comparison of the real artifact stays identical. Its negative control
  feeds the harness the old shape and requires it to fail -- a harness that
  cannot see the defect proves nothing about the fixed corpus.
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
# The measured example, small and CPU-only: --measure re-derives metrics.json
# from the committed output.log, so the copy run is self-contained.
EXAMPLE = "gpu-sim-so38"
SCRIPT_SUFFIXES = (".sh", ".bash", ".py", ".pl", ".rb", ".js", ".ts")
SHELLS = {"bash", "sh", "dash", "zsh", "ksh"}


def measure_artifacts():
    for mp in sorted(EXPERIMENTS.glob("*/measure.json")):
        if mp.parent.name.startswith("."):
            # scratch (the stage's copy shape), not an artifact: pathlib's glob matches
            # a leading dot, so a leaked copy would otherwise be audited as a record.
            continue
        try:
            decl = json.loads(mp.read_text())
        except Exception:
            decl = {}
        yield mp.parent, decl


def strip_comment(line):
    """The CODE of a shell line, with a trailing comment removed.

    c55k's run.sh DOCUMENTS the defect it removes ("`git rev-parse --show-toplevel`
    from there resolves to the REAL tree"), and a comment cannot escape a copy.
    Matching comments made this guard fire on the explanation of the rule it
    enforces; matching code only is the same lesson as the ox7m rework.
    """
    out, quote = [], None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            break
        out.append(ch)
    return "".join(out)


def shell_words(code):
    """The shell WORDS of a code line, not filename substrings of prose.

    A diagnostic such as `fail "verify_copy_checker.sh failed (see ...)"` is one
    quoted word, not a call to verify_copy_checker.sh; matching the bare filename
    inside it made the guard follow a script that is not on the measure path.
    """
    try:
        return shlex.split(code, comments=False, posix=True)
    except ValueError:
        return code.split()


def declared_command(decl):
    cmd = decl.get("command") or decl.get("commands") or []
    if isinstance(cmd, str):
        return cmd
    if cmd and isinstance(cmd[0], list):
        return cmd[0]
    return cmd


def _argv_and_inline(decl):
    """(argv tokens, inline shell bodies) of a declared command.

    `bash -lc '<body>'` / `bash -c '<body>'` put the command in an ARGUMENT, not
    in a script file; the old scanner only looked at .sh files on disk, so such a
    body (gpu-sim-ntf6's pre-fix declaration) was invisible to it.
    """
    cmd = (decl or {}).get("command") or (decl or {}).get("commands") or []
    if isinstance(cmd, str):
        return [cmd], [cmd]
    if cmd and isinstance(cmd[0], list):
        argv = [str(x) for c in cmd for x in c]
    else:
        argv = [str(x) for x in cmd]
    bodies, i = [], 0
    while i < len(argv):
        base = os.path.basename(argv[i])
        if (base in SHELLS and i + 1 < len(argv)
                and re.match(r"^-[A-Za-z]*c[A-Za-z]*$", argv[i + 1])):
            if i + 2 < len(argv):
                bodies.append(argv[i + 2])
            i += 3
            continue
        i += 1
    return argv, bodies


def _expand_token(tok, exp):
    """Resolve the copy/root path variables a declared shell body may use."""
    for key in ("${ROOT}", "$ROOT", "${root}", "$root"):
        tok = tok.replace(key, str(ROOT))
    for key in ("${PWD}", "$PWD", "${here}", "$here", "${EXP}", "$EXP"):
        tok = tok.replace(key, str(exp))
    return tok


def _is_script(path):
    if path.suffix in SCRIPT_SUFFIXES:
        return True
    try:
        with open(path, "rb") as fh:
            return fh.read(2) == b"#!"
    except OSError:
        return False


def _resolve_scripts(exp, tok, bases, expand_sh=True, expand_py=True, allowed=None):
    """Existing script files a shell word names, relative to the given bases.

    Declared command/inline-body words expand $PWD/$here/$ROOT. Words found
    INSIDE a shell file follow only literal .sh paths (not `$EXP/helper.sh`,
    which would pull in c55k's deliberate old-shape verifier that its --measure
    mode never executes), but `.py`/other script tokens ARE followed (so
    Python-direct generators called by a shell script are scanned). Discovered
    tokens are restricted to `experiments/` so shared infrastructure
    (`scripts/gate_tmpdir.py`, tests, conftest) is not mistaken for an
    artifact's measuring script.
    """
    raw_tok = str(tok).strip("()&|;<>'\"")
    if not raw_tok or raw_tok.startswith("-") or "=" in raw_tok:
        return []
    is_sh = raw_tok.endswith((".sh", ".bash"))
    if is_sh and not expand_sh and "$" in raw_tok:
        return []
    if not is_sh and not expand_py and "$" in raw_tok:
        return []
    tok = _expand_token(raw_tok, exp)
    if "$" in tok:
        return []
    raw = Path(tok)
    cands = [raw] if raw.is_absolute() else [base / tok for base in bases]
    out = []
    for cand in cands:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if not (resolved.is_file() and _is_script(resolved)):
            continue
        if allowed is not None and not any(
                resolved == root.resolve() or root.resolve() in resolved.parents
                for root in allowed):
            continue
        out.append(resolved)
    return out


def _rel(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _scan(exp, decl):
    """Every line a declared mode can execute: reachable files AND inline bodies.

    Starts at the declared argv plus any inline shell body, then follows script
    tokens across .sh and .py/other script files (comments stripped). Guards the
    walk with a file cap so a malformed declaration cannot scan a whole tree.
    """
    argv, bodies = _argv_and_inline(decl)
    files, seen = [], set()

    def add_paths(tokens, bases, **kw):
        for tok in tokens:
            for path in _resolve_scripts(exp, tok, bases, **kw):
                if path not in seen:
                    seen.add(path)
                    files.append(path)

    # Declared argv and inline bodies are the authoritative commands: expand
    # their path variables and follow any script they name.
    add_paths(argv, (exp, ROOT))
    for body in bodies:
        for raw in (body.splitlines() or [body]):
            add_paths(shell_words(strip_comment(raw)), (exp, ROOT))

    units, idx = [], 0
    discovered_allowed = (ROOT / "experiments",)
    while idx < len(files) and idx < 80:
        path = files[idx]
        idx += 1
        try:
            lines = path.read_text(errors="replace").splitlines()
        except OSError:
            continue
        is_shell = path.suffix in (".sh", ".bash")
        for lineno, raw in enumerate(lines, 1):
            code = strip_comment(raw)
            units.append((_rel(path), lineno, raw, code))
            if not is_shell:
                continue
            for tok in shell_words(code):
                add_paths([tok], (path.parent, exp, ROOT),
                          expand_sh=False, expand_py=True,
                          allowed=discovered_allowed)
    inline = []
    for body in bodies:
        for lineno, raw in enumerate((body.splitlines() or [body]), 1):
            inline.append((_rel(exp / "measure.json") + " [declared command]",
                           lineno, raw, strip_comment(raw)))
    return units + inline, files


def measure_reachable(exp, decl):
    """The script files the DECLARED command can run, one call hop at a time.

    Scope matters: gpu-sim-c55k/verify_copy_checker.sh reproduces the OLD shape on
    purpose (that is the point of a copy checker's own verifier) and is not on the
    measure path, so a corpus-wide textual ban would hide the evidence that the
    defect can be seen. What must hold is that the declared mode is copy-safe.
    """
    return _scan(exp, decl)[1]


def _units(exp, decl):
    return _scan(exp, decl)[0]


class NothingAsksGitWhereTheTreeIs(unittest.TestCase):
    """The static half: the artifact dir and the tree both come from the command."""

    def test_no_artifact_script_asks_git_for_the_tree(self):
        offenders = []
        for exp, decl in measure_artifacts():
            for label, i, line, code in _units(exp, decl):
                if "rev-parse" in code and "show-toplevel" in code:
                    offenders.append("%s:%d: %s" % (label, i, line.strip()))
        # An inline bash -lc body must be inspected, not just files on disk.
        synthetic = {"command": [
            "bash", "-lc",
            'cd "$(git rev-parse --show-toplevel)" && bash experiments/gpu-sim-ntf6/run.sh']}
        synthetic_units = _units(EXPERIMENTS / "gpu-sim-ntf6", synthetic)
        self.assertTrue(
            any("rev-parse" in code and "show-toplevel" in code
                for _label, _i, _line, code in synthetic_units),
            "the static scanner did not inspect an inline bash -lc declaration body")
        # The real ntf6 declaration and its invoked script must be reachable.
        ntf6 = EXPERIMENTS / "gpu-sim-ntf6"
        ntf6_decl = json.loads((ntf6 / "measure.json").read_text())
        ntf6_units = _units(ntf6, ntf6_decl)
        self.assertTrue(any(label.endswith("[declared command]")
                            for label, _i, _line, _code in ntf6_units),
                        "gpu-sim-ntf6's inline declaration was not scanned")
        reachable = measure_reachable(ntf6, ntf6_decl)
        self.assertIn((ntf6 / "run.sh").resolve(), reachable,
                      "gpu-sim-ntf6's declared command did not reach run.sh")
        # Python-direct declarations must be followed too, not only .sh files.
        qseq = EXPERIMENTS / "gpu-sim-qseq"
        qseq_decl = json.loads((qseq / "measure.json").read_text())
        self.assertIn((qseq / "plants.py").resolve(),
                      measure_reachable(qseq, qseq_decl),
                      "the scanner did not follow a Python-direct command's script")
        n7tp = EXPERIMENTS / "gpu-sim-n7tp"
        n7tp_decl = json.loads((n7tp / "measure.json").read_text())
        self.assertIn((n7tp / "gen_metrics.py").resolve(),
                      measure_reachable(n7tp, n7tp_decl),
                      "the scanner did not follow a Python generator command's script")
        self.assertEqual(
            offenders, [],
            "a measuring mode resolves the tree through git; from the copy the staleness "
            "stage runs in, that yields the REAL tree and the copy's declared output is "
            "never produced (gpu-sim-injp). Derive it from the script instead: "
            'ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)". Offenders:\n'
            + "\n".join(offenders))

    def test_the_artifact_dir_is_not_built_from_the_root(self):
        # "$ROOT/experiments/<id>" and a bare relative "experiments/<id>" are the two
        # shapes that wrote the real record from a copy: the first resolves through the
        # real tree, the second through whatever cwd the caller had.
        from_root = re.compile(r'^\s*(EXP|art|ART)=["\']?\$(?:\{)?(?:ROOT|PWD|root)\b')
        relative = re.compile(r'^\s*(EXP|art|ART)=["\']?experiments/')
        offenders = []
        for exp, decl in measure_artifacts():
            for label, i, line, code in _units(exp, decl):
                if from_root.search(code) or relative.search(code):
                    offenders.append("%s:%d: %s" % (label, i, line.strip()))
        synthetic = {"command": ["bash", "-lc", 'EXP="$PWD/experiments/gpu-sim-so38"; true']}
        self.assertTrue(
            any(from_root.search(code) or relative.search(code)
                for _label, _i, _line, code in _units(EXPERIMENTS / "gpu-sim-ntf6", synthetic)),
            "the static scanner did not inspect an inline bash -lc declaration body")
        self.assertEqual(offenders, [], "\n".join(offenders))


class TheMeasuringModeSurvivesACopy(unittest.TestCase):
    """The dynamic half: the stage's own procedure, run for real, on one example."""

    def _run_in_copy(self, exp, mutate=None):
        """Copy exp INTO THIS TREE at the stage's depth and run its declared command.

        The copy must live under <root>/experiments/ (dot-prefixed, so no glob sees
        it), because that is the only place where the old shape's
        `git rev-parse --show-toplevel` and `EXP="$PWD/experiments/<id>"` resolve the
        way they did when the defect was measured -- and ../.. still reaches src/,
        exactly as the c55k copy does.
        """
        decl = json.loads((exp / "measure.json").read_text())
        outputs = decl.get("outputs") or []
        copy = EXPERIMENTS / (".injp-%d-%s" % (os.getpid(), exp.name))
        shutil.rmtree(copy, ignore_errors=True)
        try:
            shutil.copytree(exp, copy, symlinks=True)
            if mutate is not None:
                (copy / "run.sh").write_text(mutate((copy / "run.sh").read_text()))
            for out in outputs:                        # the declaration must be TRUE
                (copy / out).unlink(missing_ok=True)
        except Exception:
            shutil.rmtree(copy, ignore_errors=True)    # a leaked copy is a pile (c3hd)
            raise
        env = dict(os.environ, GPU_SIM_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES="")
        try:
            done = subprocess.run(declared_command(decl), cwd=str(copy), env=env,
                                  capture_output=True, text=True,
                                  timeout=float(decl.get("wall_bound_s") or 120) + 30)
        except subprocess.TimeoutExpired as exc:
            done = exc
        produced = {o: (copy / o).exists() for o in outputs}
        return done, produced, outputs, copy

    def test_the_declared_outputs_are_produced_IN_THE_COPY(self):
        exp = EXPERIMENTS / EXAMPLE
        before = {f.name: f.read_bytes() for f in exp.iterdir() if f.is_file()}
        done, produced, outputs, copy = self._run_in_copy(exp)
        try:
            self.assertTrue(outputs, "the example declares no outputs")
            self.assertEqual(
                produced, {o: True for o in outputs},
                "the declared command did not produce %s in the copy (rc=%r)\n%s\n%s"
                % ([o for o, ok in produced.items() if not ok],
                   getattr(done, "returncode", "timeout"),
                   (getattr(done, "stdout", "") or "")[-2000:],
                   (getattr(done, "stderr", "") or "")[-2000:]))
            after = {f.name: f.read_bytes() for f in exp.iterdir() if f.is_file()}
            self.assertEqual(
                {k: v for k, v in after.items() if before.get(k) != v}, {},
                "the copy run REWROTE the real artifact: the measuring mode resolved "
                "the real tree from inside the copy")
        finally:
            shutil.rmtree(copy, ignore_errors=True)

    def _old_shape(self, body):
        start = body.index('EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"')
        end = body.index('MODE="${1:-run}"')
        old = ('cd "$(git rev-parse --show-toplevel)"\n'
               'EXP="$PWD/experiments/%s"\n'
               'ARM="$PWD/experiments/gpu-sim-7q3w.3/gpu_arm.sh"\n'
               'B="$PWD/.lab/tmp/so38"\n' % EXAMPLE)
        return body[:start] + old + body[end:]

    def test_the_old_shape_is_CAUGHT_by_the_same_harness(self):
        # NEGATIVE CONTROL: the pre-fix header. The harness must report the declared
        # output MISSING in the copy. This is the exact procedure that refused
        # gpu-sim-so38 at the pre-fix base (measured in a disposable worktree at 0a235add).
        exp = EXPERIMENTS / EXAMPLE
        real = exp / "metrics.json"
        snapshot = real.read_bytes()
        try:
            done, produced, outputs, copy = self._run_in_copy(exp, mutate=self._old_shape)
            try:
                self.assertTrue(outputs)
                self.assertFalse(
                    all(produced.values()),
                    "the harness PASSED the old shape: it cannot see the defect the bead "
                    "measured, so its PASS on the corpus would be worth nothing\n%s"
                    % (getattr(done, "stdout", "") or "")[-1500:])
            finally:
                shutil.rmtree(copy, ignore_errors=True)
        finally:
            # the old shape writes the REAL record; put the committed bytes back and
            # assert the restore, so this control cannot leave the record rewritten.
            real.write_bytes(snapshot)
            self.assertEqual(real.read_bytes(), snapshot)


if __name__ == "__main__":
    unittest.main()
