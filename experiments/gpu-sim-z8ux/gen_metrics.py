#!/usr/bin/env python3
"""Evidence metrics for gpu-sim-z8ux -- computed by running the classifier on the gate shapes.

The claim: the gate scratch that fills btrfs metadata lives OUTSIDE the repo (~/.cache/<bead>-
gate-tmp, <bead>-gate), so the .lab/tmp reaper could not see it: five such trees held 79 GB /
~293k files while the headroom stage refused every gate at 839 MiB free, and reclaiming them
moved free metadata to 1.34 GiB.  The reclaim is reap_scratch_labs.py's classifier, now wired
into the gate's preflight over the cache root, and these arms pin that it classifies the gate
shapes correctly -- in particular that a LIVE process's scratch is never deleted.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ART = Path(__file__).resolve().parent
ROOT = ART.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import reap_scratch_labs as reaper                      # noqa: E402

TESTS = ROOT / "tests" / "test_z8ux_gate_cache_reclaim.py"
REAPER_TESTS = ROOT / "tests" / "test_c3hd_scratch_reaper.py"
FLOOR = 4
REAPER_FLOOR = 1
OLD = 72 * 3600.0
PATTERNS = ("*-gate-tmp", "*-gate")


def pytest_count(paths, floor, label):
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin:/usr/local/bin",
           "HOME": str(Path.home()), "TMPDIR": os.environ.get("TMPDIR", "/tmp")}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header",
                          "-p", "no:cacheprovider", *[str(p) for p in paths]],
                         cwd=str(ROOT), env=env, capture_output=True, text=True)
    tail = (run.stdout or run.stderr).strip().splitlines()[-1] if (run.stdout or run.stderr) else ""
    print("z8ux: pytest %s -> %s" % (label, tail))
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr)
        raise SystemExit("z8ux: %s does not pass, so nothing below is measured" % label)
    counts = re.findall(r"(\d+) passed", run.stdout or "")
    if not counts or int(counts[-1]) < floor:
        raise SystemExit("z8ux: %s ran %s passing tests, below the committed floor of %d"
                         % (label, counts[-1] if counts else "no", floor))


def classify():
    """The four gate shapes, in a throwaway cache root -- asked, not modelled."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for name in ("old-gate-tmp", "old-gate", "young-gate-tmp", "live-gate-tmp", "plain-dir"):
            (root / name).mkdir()
        # only the shapes that are BOTH old and unowned may be candidates
        t = time.time() - OLD
        for name in ("old-gate-tmp", "old-gate", "live-gate-tmp", "plain-dir"):
            os.utime(root / name, (t, t))
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                 cwd=str(root / "live-gate-tmp"),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            time.sleep(0.4)                     # let the child take its cwd
            candidates, kept = reaper.plan(root, PATTERNS, older_than_hours=12)
        finally:
            child.kill()
            child.wait(timeout=10)
        names = sorted(p.name for p, _ in candidates)
        kept_names = sorted(p.name for p, _ in kept)
    print("z8ux: candidates=%s kept=%s" % (names, kept_names))
    return names, kept_names


def wiring():
    """Is the reclaim actually wired where a gate will run it?  Text, but the text IS the fix."""
    gate = (ROOT / "scripts" / "gate.sh").read_text()
    headroom = (ROOT / "scripts" / "check_fs_headroom.py").read_text()
    wired = ("--pattern '*-gate-tmp'" in gate and "--root \"$GATE_CACHE\"" in gate
             and "reap_scratch_labs.py --root" in headroom)
    print("z8ux: gate preflight + headroom remedy name the cache root: %s" % wired)
    return wired


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write metrics.json in place (the mode measure.json declares)")
    args = ap.parse_args(argv)

    pytest_count([TESTS], FLOOR, "the gate-shape arms")
    pytest_count([REAPER_TESTS], REAPER_FLOOR, "the reaper's own arms")
    names, kept = classify()
    if names != ["old-gate", "old-gate-tmp"]:
        raise SystemExit("z8ux: the classifier did not pick exactly the old unowned shapes: %r" % names)
    if "young-gate-tmp" not in kept or "live-gate-tmp" not in kept:
        raise SystemExit("z8ux: a young or live-owned shape was not kept: %r" % kept)
    if any("plain-dir" in n for n in names):
        raise SystemExit("z8ux: a name outside the gate patterns was classified: %r" % names)
    wired = wiring()

    metrics = {
        "bead": "gpu-sim-z8ux",
        # gpu-sim-s2qj citation ratchet: a CPU-only repo check, no GPU job and no gate of its own.
        "gate": "none -- CPU-only repo check, no gate run",
        "arms_measured": 4,
        # gpu-sim-uei5 shape: committed floors, live counts in the transcript.
        "z8ux_tests_passed_floor": FLOOR,
        "z8ux_tests_passed_floor_met": 1,
        "reaper_tests_passed_floor": REAPER_FLOOR,
        "reaper_tests_passed_floor_met": 1,
        "gate_shapes_classified": 1,
        "young_gate_scratch_kept": 1,
        "live_owner_scratch_kept_arm": 1,
        "unmatched_name_untouched": 1,
        "gate_preflight_wired": 1 if wired else 0,
        "headroom_remedy_names_the_cache_root": 1 if wired else 0,
    }
    blob = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    target = ART / "metrics.json"
    if args.write:
        before = target.read_bytes() if target.exists() else None
        target.write_text(blob)
        print("z8ux: metrics.json written; bytes %s"
              % ("unchanged" if before == blob.encode() else "CHANGED"))
    else:
        print(blob, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
