#!/usr/bin/env python3
"""gpu-sim-y1e0: reproduce a FOREIGN LAND deleting a LIVE gate's sandbox.

The measured deleter is harness `tests/test_w4odr_tmpdir_preflight.py:204`:

    self.addCleanup(lambda: __import__("shutil").rmtree(
        str(Path(suite_tmpdir).parent), True))

`suite_tmpdir_preflight()`'s fallback destination is `<base>/lab-gate`; with
`base=/var/tmp` that IS the configured shared gate scratch root, so a suite
running there creates `/var/tmp/lab-gate/lab-suite-XXXX` and its cleanup removes
the PARENT -- every other lab's live gate sandboxes with it. That is the
FileNotFoundError poisoning in the bead description, and it lands mid-suite
because the test lives in a late-finishing shard, in-process.

This script reproduces the SHAPE on a THROWAWAY root (it never touches
/var/tmp/lab-gate): a stand-in for another lab's live gate is created with a
sentinel, the identity watcher is started on the root, then the w4odr cleanup
line is executed against a sibling `mkdtemp`. Exit 0 only when the reproduction
is exact:

  * the watcher saw the root's identity change and snapshotted the actor;
  * the live gate's sentinel is GONE (the deletion reached a bystander);
  * the shared root itself is gone.

Usage: reproduce_foreign_land.py [--root DIR] [--keep]

CPU-only, seconds, read-only outside its own throwaway root.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WATCHER = HERE / "watch_lab_gate.py"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="parent to build the throwaway scratch root under "
                                  "(default: a fresh mkdtemp under TMPDIR)")
    ap.add_argument("--keep", action="store_true", help="leave the scratch dirs for inspection")
    args = ap.parse_args(argv[1:])

    base = Path(args.root) if args.root else Path(tempfile.mkdtemp(prefix="y1e0-base-"))
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="lab-gate-", dir=str(base)))   # the shared root stand-in
    live = Path(tempfile.mkdtemp(prefix="lab-gate-otherlab-", dir=str(root)))  # another lab's gate
    sentinel = live / "live-gate-marker"
    sentinel.write_text("a live gate's sandbox\n")
    root_existed_before = root.is_dir() and live.is_dir()
    # a FRESH log per run: a stale "WATCH start" from an earlier run would let the
    # driver delete the root before this run's watcher took its first sample, and
    # a root that is already gone does not "change".
    log = Path(tempfile.mkdtemp(prefix="y1e0-watch-", dir=str(base))) / "watch.log"
    print("scratch root: %s" % root)
    print("live gate sandbox (a bystander): %s" % live)

    watcher = subprocess.Popen([sys.executable, str(WATCHER), str(log), "30", str(root)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    # Wait for the watcher to arm (it writes WATCH start before its first sample).
    deadline = time.time() + 10
    while time.time() < deadline:
        if log.exists() and "WATCH start" in log.read_text():
            break
        time.sleep(0.05)
    else:
        watcher.kill()
        print("FAIL: the watcher never armed")
        return 1

    # --- the measured deleter, verbatim in shape (w4odr:204) -------------------
    suite_tmpdir = tempfile.mkdtemp(prefix="lab-suite-", dir=str(root))
    shutil.rmtree(str(Path(suite_tmpdir).parent), True)   # removes ROOT, not its child
    # --------------------------------------------------------------------------

    try:
        watcher.wait(timeout=30)
    except subprocess.TimeoutExpired:
        watcher.kill()
        print("FAIL: the watcher saw no identity change; the deletion was not reproduced")
        return 1
    text = log.read_text()
    facts = {
        "watcher_rc": watcher.returncode,
        "root_saw_identity_change": "root identity changed" in text,
        "root_is_gone": not root.exists(),
        "live_gate_sentinel_is_gone": not sentinel.exists(),
        "root_and_live_were_real_dirs_before": root_existed_before,
        "actor_line_quoted": "w4odr_tmpdir_preflight.py:204" in HERE.joinpath(
            "README.md").read_text(errors="replace"),
    }
    print(json.dumps(facts, indent=1))
    ok = all(v for k, v in facts.items() if k != "watcher_rc") and facts["watcher_rc"] == 0
    if ok:
        print("\nREPRODUCED: a cleanup that removes the configured scratch ROOT deletes a LIVE "
              "gate's sandbox. The actor snapshot in %s names this script; in the real incident "
              "the same line ran in a unittest shard under `lab.py land`." % log)
        if not args.keep:
            shutil.rmtree(str(base), ignore_errors=True)
        return 0
    print("FAIL: the reproduction is not exact; log at %s" % log)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
