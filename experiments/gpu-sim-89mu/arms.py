#!/usr/bin/env python3
"""gpu-sim-89mu: the TMPDIR isolation rule, MEASURED in both directions.

The subject is the branch's own code: scripts/gate_tmpdir.py (the gate's scratch dir, chosen
OUTSIDE every work tree and proven so) and conftest.py (the suite refuses to RUN a test under
an in-repo TMPDIR, while --collect-only -- which executes nothing -- is allowed to collect).

ARMS: the three committed tests in tests/test_89mu_tmpdir_isolation.py, each run on its own
so a failure names WHICH arm died:
  1. scratch_outside_work_tree     the gate's scratch dir is outside every work tree, and it says so
  2. borrow_control                the negative control: a copy INSIDE the repo borrows the real
                                   refs (`git -C <dir> show main:` reads the LAB's main); outside
                                   the same command fails
  3. refuses_run_allows_collect    RUNNING under an in-repo TMPDIR is refused, with the reason and
                                   the remedy; --collect-only is allowed (the pre-submit collects a
                                   branch's new test file with the daemon's inherited TMPDIR)

PLANT: the ledger row's mutation, 89mu_scratch_inside_repo, applied to a THROWAWAY copy of this
tree that is its own git repository. The bound arm must go RED BY AN ASSERTION, and the same arm
must be GREEN on the restored copy. A plant that cannot bite would make the row hollow, so a
mutant that dies for another reason (import error, missing file) is reported as a MISMATCH.

CPU-ONLY: pytest subprocesses and file copies, no device and no queue. output.log is written by
run.sh in the declared --measure mode; metrics.json is written HERE from the counts, and the
only environment-shaped tokens in it are the counts themselves (scratch paths are reported as
<scratch>/<copy>).
"""
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

EXP = pathlib.Path(__file__).resolve().parent
REPO = EXP.parents[1]

MODULE = "tests/test_89mu_tmpdir_isolation.py"
BOUND_ARM = "test_the_gate_scratch_dir_is_outside_every_work_tree_and_says_so"
ARMS = (
    ("scratch_outside_work_tree", BOUND_ARM),
    ("borrow_control",
     "test_a_copy_inside_the_repo_borrows_the_real_refs_and_outside_it_cannot"),
    ("refuses_run_allows_collect",
     "test_the_suite_refuses_to_run_when_tmpdir_is_inside_the_repo"),
)
MUTATION = "89mu_scratch_inside_repo"
COPIED = ("conftest.py", "Makefile", "scripts", "src", "include", "shim", "tests")
SHIMS = ("libfakegpu.so", "libfakecuda.so", "libfakenccl.so")
ELAPSED = re.compile(r"\bin \d+(?:\.\d+)?s\b")


def scratch_root():
    """The gate's own chooser, so THIS record is measured under the isolation it reports."""
    r = subprocess.run([sys.executable, "scripts/gate_tmpdir.py"], cwd=str(REPO),
                       capture_output=True, text=True, timeout=120)
    d = pathlib.Path((r.stdout or "").strip() or "/nonexistent")
    if r.returncode != 0 or not d.is_dir():
        sys.exit("REPRODUCE REFUSED: no scratch directory outside every work tree: %s"
                 % (((r.stdout or "") + (r.stderr or "")).strip()[-800:] or "(no output)"))
    return d


def env_for(tmpdir):
    """TMPDIR for a child: a dir that EXISTS, or tempfile silently falls back to /tmp."""
    tmpdir.mkdir(parents=True, exist_ok=True)
    return dict(os.environ, TMPDIR=str(tmpdir), TEMP=str(tmpdir), TMP=str(tmpdir),
                CUDA_VISIBLE_DEVICES="")


def pytest_run(cwd, tmpdir, node, timeout=240):
    r = subprocess.run([sys.executable, "-m", "pytest", node, "-q", "--no-header",
                        "-p", "no:cacheprovider"],
                       cwd=str(cwd), env=env_for(tmpdir), capture_output=True, text=True,
                       timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    return r.returncode, ELAPSED.sub("in <elapsed>s", out)


def clean(text, scratch, copy):
    return (text or "").replace(str(copy), "<copy>").replace(str(scratch), "<scratch>")


def report(label, ok, output, scratch, copy, limit=20):
    print("%-34s %s" % (label, "OK" if ok else "MISMATCH"))
    if not ok:
        tail = clean(output, scratch, copy).strip().splitlines()[-limit:]
        for line in tail:
            print("    | " + line)


def copy_tree(dest):
    """A THROWAWAY copy of the tree under test, with its OWN git repository.

    Own repo on purpose: the defect is `git -C <subdir>` resolving to the repo that CONTAINS
    the subdir, so the plant needs a work tree around it or the mutant cannot bite (measured:
    a copy without .git makes the mutant scratch dir resolve to nothing, i.e. it passes).
    The real tree is never written; only this copy is.
    """
    dest.mkdir()
    for name in COPIED:
        src = REPO / name
        if src.is_dir():
            shutil.copytree(src, dest / name, symlinks=True,
                            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        else:
            shutil.copy2(src, dest / name)
    for so in SHIMS:
        if (REPO / so).is_file():
            shutil.copy2(REPO / so, dest / so)
    r = subprocess.run(["git", "init", "-q", str(dest)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("git init failed in the copy: %s"
                           % ((r.stderr or "") + (r.stdout or "")).strip()[-400:])
    (dest / ".git" / "info").mkdir(parents=True, exist_ok=True)
    (dest / ".git" / "info" / "exclude").write_text(".lab/\n__pycache__/\n")


def load_mutation():
    path = REPO / "scripts" / "fs2y_mutations.d" / (MUTATION + ".py")
    spec = importlib.util.spec_from_file_location(MUTATION, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the mutation shard at %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv):
    measure = "--measure" in argv
    gate_tmpdir = REPO / "scripts" / "gate_tmpdir.py"
    original = gate_tmpdir.read_bytes()
    scratch = scratch_root()
    cases, mismatches = [], 0
    try:
        print("SUBJECT: scripts/gate_tmpdir.py + conftest.py + %s" % MODULE)
        print("SCRATCH: <scratch> (chosen and proven by scripts/gate_tmpdir.py, outside "
              "every work tree)")

        for key, node in ARMS:
            rc, out = pytest_run(REPO, scratch / ("arm-" + key), "%s::%s" % (MODULE, node))
            ok = rc == 0 and "1 passed" in out
            mismatches += 0 if ok else 1
            report("ARM %-26s exit=%d" % (key, rc), ok, out, scratch, scratch)
            cases.append({"case": key, "exit_code": rc, "ok": ok})

        # ---- PLANT: apply the ledger row's mutation to the copy, never to this tree ----
        copy = scratch / "copy"
        copy_tree(copy)
        mod = load_mutation()
        backup, path = mod.apply(str(copy))
        mutated = pathlib.Path(path).read_bytes()
        mutation_applied = mutated != backup.encode()
        print("PLANT %-24s applied_to_copy=%s" % (MUTATION, "yes" if mutation_applied else "NO"))
        if not mutation_applied:
            mismatches += 1

        rc_m, out_m = pytest_run(copy, scratch / "mutant-tmp", "%s::%s" % (MODULE, BOUND_ARM))
        red_by_assertion = "AssertionError" in out_m
        mutant_ok = rc_m != 0 and red_by_assertion
        mismatches += 0 if mutant_ok else 1
        report("PLANT mutant exit=%d red-by-assertion=%s" % (rc_m, "yes" if red_by_assertion
                                                            else "NO"),
               mutant_ok, out_m, scratch, copy)

        pathlib.Path(path).write_text(backup)
        restored = pathlib.Path(path).read_bytes() == backup.encode()
        tree_untouched = gate_tmpdir.read_bytes() == original
        print("PLANT %-24s restored_byte_identical=%s real_tree_untouched=%s"
              % (MUTATION, "yes" if restored else "NO", "yes" if tree_untouched else "NO"))
        if not (restored and tree_untouched):
            mismatches += 1

        rc_c, out_c = pytest_run(copy, scratch / "clean-tmp", "%s::%s" % (MODULE, BOUND_ARM))
        clean_green = rc_c == 0 and "1 passed" in out_c
        mismatches += 0 if clean_green else 1
        report("PLANT clean exit=%d green=%s" % (rc_c, "yes" if clean_green else "NO"),
               clean_green, out_c, scratch, copy)

        print()
        print("RESULT: %s (%d mismatch(es))" % ("PASS" if mismatches == 0 else "FAIL",
                                                mismatches))
        if measure:
            metrics = {
                "bead": "gpu-sim-89mu",
                "cpu_only": True,
                "gpu_used": False,
                # DECLARED, not claimed (gpu-sim-ptr5's convention): a gate-infrastructure fix
                # has no gate run of its own to cite, and a record that named one it did not
                # have would be the defect this bead exists to remove, one level over.
                "gate": "none -- gate-infrastructure fix; no gate run is claimed by this "
                        "record (the pre-submit gate is requested separately)",
                "arms_run": len(cases),
                "arms_passed": sum(1 for c in cases if c["ok"]),
                "cases": cases,
                "plant": {
                    "mutation": MUTATION,
                    "applied_to_copy": mutation_applied,
                    "mutant_exit_code": rc_m,
                    "mutant_red_by_assertion": red_by_assertion,
                    "restored_byte_identical": restored,
                    "real_tree_untouched": tree_untouched,
                    "clean_exit_code": rc_c,
                    "clean_green": clean_green,
                },
                "mismatches": mismatches,
            }
            (EXP / "metrics.json").write_text(
                json.dumps(metrics, indent=2, sort_keys=True) + "\n")
            print("wrote metrics.json")
        return 0 if mismatches == 0 else 1
    finally:
        if gate_tmpdir.read_bytes() != original:
            gate_tmpdir.write_bytes(original)
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
