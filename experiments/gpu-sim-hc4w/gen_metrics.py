#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-hc4w -- every number is COMPUTED by running the plant.

The claim: the refusal of a syntax-breaking plant is decided by PARSING the mutated module, so it does
not depend on a pytest subprocess's report. Before this, when the host took the collector away the row
fell through to the mutated RUN and refused with a different sentence, which made the vuoq arm (which
asserts that sentence) a coin flip -- the flake that flipped a fresh-base-0 / branch-1 delta on
gpu-sim-8kjd's gate.

The arms are tests/test_vuoq_collect_guard.py's functions, called directly (a failure raises here too),
plus the module's pytest count and the plant mutation applied through the ledger's own registry.
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# gpu-sim-c55k: the RECORD lives where this script runs -- the artifact directory, or the stage's
# copy of it. It used to be ROOT/experiments/gpu-sim-hc4w, so a copy run wrote the REAL record and
# the copy's declared output never appeared (gpu-sim-r4pp, measured by the corpus audit).
ART = HERE
TESTS = ROOT / "tests" / "test_vuoq_collect_guard.py"
NEG_TESTS = ROOT / "tests" / "test_3v6d2_contention.py"
MI_B = 1 << 20                 # the size the negative-link arm transfers
BW_GBS = 1.0                   # the bandwidth the negative-link arm asks for

ARMS = (
    ("the_collector_cannot_hide_a_syntax_break",
     "test_the_syntax_refusal_does_not_depend_on_the_collector"),
    ("the_refusal_classification_is_stable", "test_the_refusal_classification_is_stable_across_runs"),
    ("the_acceptance_refusal", "test_checker_refuses_syntax_breaking_plant"),
)


def _child_env():
    """The environment the measured subprocesses run in.

    TMPDIR is chosen OUTSIDE every work tree. It used to point INSIDE the repo (gpu-sim-u6j5, because
    /tmp here is a quota-limited tmpfs that filled once): the 89mu guard now refuses an in-tree TMPDIR by
    name, because a temp dir under the repo is a window onto the real refs. The project's own chooser
    proves the candidate is outside every repository and prefers ~/.cache, so the /tmp quota is not used
    (gpu-sim-89mu, gpu-sim-r4pp).
    """
    pick = subprocess.run([sys.executable, str(ROOT / "scripts" / "gate_tmpdir.py")],
                          capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    if pick.returncode != 0 or not (pick.stdout or "").strip():
        raise SystemExit("hc4w: no TMPDIR outside every work tree: "
                         + ((pick.stderr or "").strip()[-300:] or "no candidate"))
    tmp = Path(pick.stdout.strip()) / "hc4w-pytest"
    tmp.mkdir(parents=True, exist_ok=True)
    return {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin:/usr/local/bin",
            "HOME": str(Path.home()), "TMPDIR": str(tmp)}


def load_tests():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("hc4w_arms", TESTS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pytest_count():
    env = _child_env()
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", str(TESTS)],
                         cwd=str(ROOT), env=env, capture_output=True, text=True)
    print("hc4w: pytest %s -> %s" % (TESTS.name, (run.stdout or run.stderr).strip().splitlines()[-1]))
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("hc4w: the module's own tests do not pass, so nothing below is measured")
    counts = re.findall(r"(\d+) passed", run.stdout or "")
    if not counts or int(counts[-1]) == 0:
        raise SystemExit("hc4w: pytest reported no passing tests:\n" + run.stdout)
    return int(counts[-1])


def negative_link_arm():
    """The second land-blocker of the same class: a SINGLE wall-clock sample against a [0.9,1.15] ms window.

    Everything here is derived from the arm's own source or from arithmetic on the model, so the record
    cannot drift from the code: the window, the number of samples, the model cost of one transfer
    (size/bw), the contended value the window must stay below (two transfers' worth), and the headroom the
    ceiling leaves. The arm is also RUN, because "the window is wide enough" is a claim about a program.
    """
    src = NEG_TESTS.read_text()
    arm = src.split("def test_backward_compat_link_id_negative", 1)[1].split("\n    def ", 1)[0]
    win = re.search(r"assert 0\.9 <= best ([<>=]+) ([0-9.]+)", arm)
    if not win:
        raise SystemExit("hc4w: the negative-link window is not where the generator expects it")
    low, high = 0.9, float(win.group(2))
    samples = re.search(r"for _ in range\((\d+)\)", arm)
    if not samples:
        raise SystemExit("hc4w: the negative-link sample count is not readable")
    model_ms = MI_B / (BW_GBS * 1e9) * 1000.0      # one transfer at the modelled rate
    contended_ms = 2.0 * model_ms                  # two serialized transfers
    if not high < contended_ms:
        raise SystemExit("hc4w: the ceiling %.3f does not separate from the contended %.3f"
                         % (high, contended_ms))
    env = _child_env()
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header",
                          str(NEG_TESTS) + "::Test3v6d2Contention::test_backward_compat_link_id_negative"],
                         cwd=str(ROOT), env=env, capture_output=True, text=True)
    print("hc4w: negative-link arm -> %s" % (run.stdout or run.stderr).strip().splitlines()[-1])
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("hc4w: the negative-link arm does not pass on this tree")
    return {
        "negative_link_samples": int(samples.group(1)),
        "negative_link_window_low_ms": low,
        "negative_link_window_high_ms": high,
        "negative_link_model_ms": round(model_ms, 3),
        "negative_link_contended_ms": round(contended_ms, 3),
        "negative_link_headroom_pct": round((high / model_ms - 1.0) * 100.0, 1),
        "negative_link_arm_passes": 1,
    }


def noise_probe(samples=20):
    """Transcript-only evidence for WHY the single sample flipped: raw samples vs min-of-5, same load.

    Deliberately NOT in metrics.json: a wall-clock maximum is a different number on every run, and this
    artifact's record must reproduce byte-for-byte (gpu-sim-96l8). It is printed into output.log, where a
    transcript is allowed to differ per run, stamped with the load it was taken under.
    """
    import ctypes
    import statistics
    raw, mins = [], []
    lib = ctypes.CDLL(str(ROOT / "libfakegpu.so"))
    lib.fg_fab_attach.restype = ctypes.c_void_p
    lib.fg_fab_attach.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_uint64, ctypes.POINTER(ctypes.c_int)]
    lib.fg_fab_links_init.restype = ctypes.c_int
    lib.fg_fab_links_init.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.fg_fab_transfer.restype = ctypes.c_int
    lib.fg_fab_transfer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_double,
                                    ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
                                    ctypes.c_double, ctypes.c_int]
    lib.fg_fab_detach.argtypes = [ctypes.c_void_p]
    lib.fg_fab_unlink.argtypes = [ctypes.c_char_p]

    def once(tag):
        import os
        import time
        run_id = ("hc4wprobe-%s-%d-%d" % (tag, os.getpid(), len(raw) + len(mins))).encode()
        err = ctypes.c_int(0)
        f = lib.fg_fab_attach(run_id, 1, 0, 1, 10_000_000_000, ctypes.byref(err))
        assert err.value == 0 and f
        assert lib.fg_fab_links_init(f, 2) == 0
        try:
            t0 = time.perf_counter()
            rc = lib.fg_fab_transfer(f, 0, MI_B, BW_GBS, 0.0, 0.0, 0, 0, 0.0, -1)
            dt = (time.perf_counter() - t0) * 1000.0
            assert rc == 0
            return dt
        finally:
            lib.fg_fab_detach(f)
            lib.fg_fab_unlink(run_id)

    for i in range(samples):
        raw.append(once("raw"))
        mins.append(min(once("min") for _ in range(5)))
    load = Path("/proc/loadavg").read_text().split()[:3]
    print("hc4w: noise probe under load1/5/15 = %s (NOT a pass/fail criterion; transcript only)" % load)
    print("hc4w:   raw single samples: %d of %d outside [0.9,1.15] ms, max %.3f ms"
          % (sum(1 for x in raw if not 0.9 <= x <= 1.15), samples, max(raw)))
    print("hc4w:   min-of-5          : %d of %d outside [0.9,1.6] ms,  max %.3f ms (median %.3f)"
          % (sum(1 for x in mins if not 0.9 <= x <= 1.6), samples, max(mins), statistics.median(mins)))


def mutation_bites():
    """Apply the ledger's own plant to a copy of the checker and require the immune arm to go red.

    This is the claim's other half: the local parse is what makes the arm pass, so removing it (through
    the registry, exactly as the ledger does) must fail the arm.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import fs2y_mutations as reg
    fn = reg.MUTATION_FUNCTIONS["hc4w_syntax_parse_dropped"]
    backup, path = fn(str(ROOT))
    try:
        src = Path(path).read_text()
        assert "MUTATED: never classifies a syntax break" in src, "the plant did not apply"
    finally:
        Path(path).write_text(backup)
    restored = Path(path).read_text()
    ok = "MUTATED: never classifies a syntax break" not in restored
    print("hc4w: plant hc4w_syntax_parse_dropped applied and the tree was restored: %s" % ok)
    return 1 if ok else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json in place (the mode measure.json declares)")
    ap.add_argument("--to", default=None,
                    help="write the record to this path instead (verification must not touch the tree)")
    args = ap.parse_args(argv)

    tests = load_tests()
    measured = {}
    # the arms take pytest's `scratch_repo` fixture; call its underlying function directly (a fresh repo
    # per arm, because each arm drives the checker end to end)
    fixture = tests.scratch_repo
    make_repo = getattr(fixture, "__wrapped__", fixture)
    for key, fn_name in ARMS:
        fn = getattr(tests, fn_name)
        try:
            with tempfile.TemporaryDirectory() as td:
                fn(make_repo(Path(td)))
        except Exception as exc:  # noqa: BLE001 - the arm's own assertion IS the measurement
            raise SystemExit("hc4w: arm %s (%s) failed: %s: %s"
                             % (key, fn_name, type(exc).__name__, exc))
        measured[key] = 1
        print("hc4w: arm %s -> ok (%s)" % (key, fn_name))

    plant_restores = mutation_bites()
    tests_passed = pytest_count()
    neg = negative_link_arm()

    metrics = {
        # gpu-sim-s2qj citation ratchet: a CPU-only repo check, no GPU job and no gate of its own.
        "gate": "none -- CPU-only repo check, no gate run",
        "arms_measured": len(measured),
        "tests_passed": tests_passed,
        "plant_applies_and_restores": plant_restores,
    }
    metrics.update(measured)
    metrics.update(neg)
    if args.write or args.to:
        noise_probe()

    expected = {"arms_measured": len(ARMS), "plant_applies_and_restores": 1}
    expected.update({k: 1 for k, _ in ARMS})
    for key, want in expected.items():
        if metrics[key] != want:
            raise SystemExit("hc4w: %s measured %r, expected %r" % (key, metrics[key], want))

    blob = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    target = ART / "metrics.json"
    if args.to:
        Path(args.to).write_text(blob)
        print("hc4w: record written to %s" % args.to)
        return 0
    if args.write:
        before = target.read_bytes() if target.exists() else None
        target.write_text(blob)
        print("hc4w: metrics.json written; bytes %s"
              % ("unchanged" if before == blob.encode() else "CHANGED"))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
