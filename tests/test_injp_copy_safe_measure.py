"""gpu-sim-injp: a declared measuring mode must survive being run in a COPY.

The staleness stage (gpu-sim-yesa, made copy-based by gpu-sim-c55k) does not run
`--measure` in the tree. It copies the artifact to
<root>/experiments/.c55k-<id>-<pid>/, deletes the declared outputs THERE, and
runs the declared command with cwd = the copy. A run script that opens with

    cd "$(git rev-parse --show-toplevel)"
    EXP="$PWD/experiments/<id>"

writes the REAL record while the copy's declared output is never produced, and
the stage refuses with "declares metrics.json as generated, but the declared
command does not produce metrics.json" (measured on gpu-sim-so38 at the c55k
tip e5c66bcc, 2026-12-12).

Two arms, one static and one dynamic:

* NOTHING in an artifact asks git where the tree is, and no artifact's own
  directory is built from the root. This is the drift guard over the whole
  corpus (54 artifacts, 191 scripts): the fix is only durable if a NEW artifact
  cannot reintroduce the shape.
* The dynamic arm reproduces the stage's own procedure on one artifact (copy at
  the same depth, declared outputs deleted, the declared command run with cwd =
  the copy) and requires the record to be PRODUCED IN THE COPY while the real
  artifact's bytes stay identical. Its negative control feeds the harness the
  old shape and requires it to fail -- a harness that cannot see the defect
  proves nothing about the fixed corpus.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
# The measured example, small and CPU-only: --measure re-derives metrics.json
# from the committed output.log, so the copy run is self-contained.
EXAMPLE = "gpu-sim-so38"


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


def shell_scripts(exp):
    return [p for p in sorted(exp.rglob("*.sh")) if p.is_file()]


def code_lines(path):
    for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        yield i, line, strip_comment(line)


SH_TOKEN = re.compile(r"[A-Za-z0-9_./$\{\}-]+\.sh\b")


def measure_reachable(exp, decl):
    """The .sh files the DECLARED command can run, one call graph hop at a time.

    Scope matters: gpu-sim-c55k/verify_copy_checker.sh reproduces the OLD shape on
    purpose (that is the point of a copy checker's own verifier) and is not on the
    measure path, so a corpus-wide textual scan would ban the very evidence that
    the defect can be seen. What must hold is that the declared mode is copy-safe.
    """
    cmd = declared_command(decl)
    tokens = cmd if isinstance(cmd, list) else []
    seen, queue = [], [exp / t for t in tokens if str(t).endswith(".sh")]
    while queue and len(seen) < 40:
        p = queue.pop(0).resolve()
        if not p.is_file() or p in seen:
            continue
        seen.append(p)
        for _i, _raw, code in code_lines(p):
            for tok in SH_TOKEN.findall(code):
                for base in (p.parent, exp):
                    cand = (base / tok).resolve()
                    if cand.is_file() and cand.suffix == ".sh" and cand not in seen:
                        queue.append(cand)
    return seen


def declared_command(decl):
    cmd = decl.get("command") or decl.get("commands") or []
    if isinstance(cmd, str):
        return cmd
    if cmd and isinstance(cmd[0], list):
        return cmd[0]
    return cmd


class NothingAsksGitWhereTheTreeIs(unittest.TestCase):
    """The static half: the artifact dir and the tree both come from the script."""

    def test_no_artifact_script_asks_git_for_the_tree(self):
        offenders = []
        for exp, decl in measure_artifacts():
            for p in measure_reachable(exp, decl):
                for i, line, code in code_lines(p):
                    if "rev-parse" in code and "show-toplevel" in code:
                        offenders.append("%s:%d: %s"
                                         % (p.relative_to(ROOT), i, line.strip()))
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
        from_root = re.compile(r'^\s*(EXP|art|ART)="?\$(?:\{)?(?:ROOT|PWD|root)')
        relative = re.compile(r'^\s*(EXP|art|ART)=["\']?experiments/')
        offenders = []
        for exp, decl in measure_artifacts():
            for p in measure_reachable(exp, decl):
                for i, line, code in code_lines(p):
                    if from_root.search(code) or relative.search(code):
                        offenders.append("%s:%d: %s"
                                         % (p.relative_to(ROOT), i, line.strip()))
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
        # gpu-sim-so38 at the c55k tip (measured in a disposable worktree at e5c66bcc).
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
