#!/usr/bin/env python3
"""gpu-sim-y1e0: produce this bead's transcript -- and prove it can fail.

The record is the transcript on stdout. It carries ONLY facts that are a
function of the code in this branch: no clock, no absolute path, no host value.
Three reproduction runs exercise the measured deleter's shape
(`tests/test_w4odr_tmpdir_preflight.py:204` -> `rmtree(Path(suite_tmpdir).parent)`);
one mutant run applies the SAFE shape the harness port adopted (remove the
mkdtemp child, not its parent) and must NOT reproduce. A transcript in which
the mutant also reproduced would be measuring nothing.

Scratch lives in this worktree's `.lab/tmp/` (gitignored), never /tmp: the
throwaway roots and watcher logs are per-run directories, so the transcript
normalizes by not printing them at all.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPRO = HERE / "reproduce_foreign_land.py"
WATCHER = HERE / "watch_lab_gate.py"
README = HERE / "README.md"
MUTATION = REPO / "scripts" / "fs2y_mutations.d" / "y1e0_safe_cleanup.py"
SCRATCH = REPO / ".lab" / "tmp" / "y1e0-record"
RUNS = 3


def fail(msg):
    print("GEN-RECORD FAIL: %s" % msg, file=sys.stderr)
    raise SystemExit(1)


def parse_facts(out):
    start = out.find("{")
    if start < 0:
        return None
    end = out.find("}", start)
    if end < 0:
        return None
    try:
        return json.loads(out[start:end + 1])
    except ValueError:
        return None


def run_repro(root, timeout=120):
    proc = subprocess.run([sys.executable, str(REPRO), "--root", str(root)],
                          capture_output=True, text=True, timeout=timeout)
    return proc.returncode, parse_facts(proc.stdout + proc.stderr)


def main():
    if not REPRO.is_file() or not WATCHER.is_file():
        fail("the reproducer or its watcher is gone")

    shutil.rmtree(str(SCRATCH), ignore_errors=True)
    SCRATCH.mkdir(parents=True)

    print("Y1E0 RECORD: a cleanup that removes the configured gate scratch ROOT "
          "deletes a live gate's sandbox")
    print("SHAPE: deleter line `shutil.rmtree(str(Path(suite_tmpdir).parent)` in "
          "reproduce_foreign_land.py: %s"
          % ("present" if "shutil.rmtree(str(Path(suite_tmpdir).parent)"
                           in REPRO.read_text() else "MISSING"))
    print("SHAPE: README cites test_w4odr_tmpdir_preflight.py:204: %s"
          % ("present" if "test_w4odr_tmpdir_preflight.py:204"
                           in README.read_text() else "MISSING"))
    spec = {}
    exec(compile(MUTATION.read_text(), str(MUTATION), "exec"), spec)
    old_line, new_line = spec["OLD"], spec["NEW"]
    print("SHAPE: mutation applies to the reproducer: %s"
          % ("yes" if old_line in REPRO.read_text() else "NO"))
    if old_line not in REPRO.read_text():
        fail("the y1e0_safe_cleanup mutation no longer applies (the reproducer moved)")
    if "shutil.rmtree(str(Path(suite_tmpdir).parent)" not in REPRO.read_text():
        fail("the reproducer no longer carries the measured deleter")

    reproduced = 0
    for index in range(1, RUNS + 1):
        rc, facts = run_repro(SCRATCH / ("run%d" % index))
        stable = None
        if facts is not None:
            stable = {k: facts[k] for k in (
                "root_saw_identity_change", "live_gate_sentinel_is_gone",
                "root_is_gone", "root_and_live_were_real_dirs_before")}
        print("RUN %d: exit=%d facts=%s"
              % (index, rc, json.dumps(stable, sort_keys=True) if stable else "NONE"))
        if (rc == 0 and stable is not None and all(stable.values())
                and facts.get("watcher_rc") == 0):
            reproduced += 1

    # The mutant: the SAFE cleanup shape must NOT reproduce (it is the fix's
    # shape). It leaves the root alive, so its watcher times out by design.
    mutdir = SCRATCH / "mutant"
    mutdir.mkdir()
    shutil.copy(str(REPRO), str(mutdir / "reproduce_foreign_land.py"))
    shutil.copy(str(WATCHER), str(mutdir / "watch_lab_gate.py"))
    src = (mutdir / "reproduce_foreign_land.py").read_text()
    (mutdir / "reproduce_foreign_land.py").write_text(src.replace(old_line, new_line, 1))
    mut_proc = subprocess.run(
        [sys.executable, str(mutdir / "reproduce_foreign_land.py"),
         "--root", str(SCRATCH / "mutant-root")],
        capture_output=True, text=True, timeout=150)
    mut_facts = parse_facts(mut_proc.stdout + mut_proc.stderr)
    mut_reproduced = bool(mut_facts) and mut_facts.get("watcher_rc") == 0 and all(
        v for k, v in mut_facts.items() if k != "watcher_rc")
    print("MUTANT: exit=%d reproduced=%s"
          % (mut_proc.returncode, "True" if mut_reproduced else "False"))

    print("SUMMARY: reproduced=%d/%d mutant_killed=%d/1"
          % (reproduced, RUNS, 1 if (mut_proc.returncode != 0 and not mut_reproduced) else 0))
    shutil.rmtree(str(SCRATCH), ignore_errors=True)
    if reproduced != RUNS:
        fail("the reproduction did not reproduce on every run")
    if mut_proc.returncode == 0 or mut_reproduced:
        fail("the safe-shape mutant reproduced too: the record is measuring nothing")


if __name__ == "__main__":
    main()
