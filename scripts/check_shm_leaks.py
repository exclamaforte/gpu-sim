#!/usr/bin/env python3
"""Find -- and optionally reap -- the /dev/shm segments a dead run left behind (gpu-sim-64tp).

`fg_fab_attach()` creates `/dev/shm/gpusim-<run_id>` (75,505,664 B) and the only reclamation is an
`shm_unlink()` from atexit and from SIGTERM/SIGINT handlers. A process killed by SIGKILL or SIGSEGV
cannot run either, so it leaks 72 MiB, and 170 of those filled a 16 GiB tmpfs to 80% -- after which
the next attach died in its `memset` with SIGBUS, which read as "host memory pressure" for a day.

The reuse rule this tool implements is the one the fabric applies at init:

  * a segment is a LEAK when the pid its name ends in is provably GONE (`kill(pid, 0)` -> ESRCH);
  * a live owner's segment is NEVER reported as a leak and NEVER reaped -- that is the difference
    between this and a glob delete;
  * a name without a trailing pid is not ours to judge: reported as unknown, never reaped;
  * reaping additionally requires the segment to be at least --older-than seconds old (default 300),
    so a run that is merely between fork and attach is not mistaken for a dead one.

Usage:
    python3 scripts/check_shm_leaks.py                       # report only, always exit 0
    python3 scripts/check_shm_leaks.py --strict              # exit 1 when a dead owner's segment exists
    python3 scripts/check_shm_leaks.py --reap                # unlink what qualifies, then report
    python3 scripts/check_shm_leaks.py --reap --older-than 0 --dir /dev/shm
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ONE name parser for the whole tree (gpu-sim-a8mb): this module, shm_preflight.py and reap_devshm.py all read
# owners through here, so a shape cannot be understood three ways (see scripts/shm_names.py and gpu-sim-a51h).
from shm_names import pid_alive, trailing_owner  # noqa: E402,F401  (re-exported: callers import it from here)

PREFIX = "gpusim-"
DEFAULT_DIR = "/dev/shm"
DEFAULT_OLDER_THAN = 300


def parse_owner(name):
    """The owner pid is the trailing '-<digits>' of the segment name; None if there is none."""
    if not name.startswith(PREFIX):
        return None
    return trailing_owner(name)


def scan(directory=DEFAULT_DIR, now=None, prefix=""):
    """Every gpusim-* segment (optionally only names containing `prefix`), with owner liveness."""
    now = time.time() if now is None else now
    out = []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return out
    for name in names:
        if not name.startswith(PREFIX):
            continue
        if prefix and prefix not in name:
            continue
        path = os.path.join(directory, name)
        pid = parse_owner(name)
        try:
            age = now - os.path.getmtime(path)
            size = os.path.getsize(path)
        except OSError:
            continue
        out.append({
            "name": name,
            "path": path,
            "pid": pid,
            "alive": pid_alive(pid) if pid else None,
            "age_s": round(age, 3),
            "bytes": size,
        })
    return out


def leaks(entries):
    """Dead owners only: a live owner's segment is somebody's running job, not a leak."""
    return [e for e in entries if e["pid"] is not None and not e["alive"]]


def reap(entries, older_than=DEFAULT_OLDER_THAN):
    """Unlink dead owners' segments that are old enough; return the reaped names."""
    reaped = []
    for e in leaks(entries):
        if e["age_s"] < older_than:
            continue
        try:
            os.unlink(e["path"])
            reaped.append(e["name"])
        except FileNotFoundError:
            pass
        except OSError:
            pass
    return reaped


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.environ.get("GPUSIM_SHM_DIR") or DEFAULT_DIR)
    ap.add_argument("--older-than", type=float, default=DEFAULT_OLDER_THAN,
                    help="seconds a dead owner's segment must age before it is reaped")
    ap.add_argument("--reap", action="store_true", help="unlink what qualifies")
    ap.add_argument("--strict", action="store_true", help="exit 1 when a dead owner's segment exists")
    ap.add_argument("--prefix", default="",
                    help="only names containing this substring (e.g. a bead's own test namespace)")
    args = ap.parse_args(argv)
    entries = scan(args.dir, prefix=args.prefix)
    if args.reap:
        for name in reap(entries, args.older_than):
            print("reaped %s" % name)
        entries = scan(args.dir, prefix=args.prefix)
    dead = leaks(entries)
    unknown = [e for e in entries if e["pid"] is None]
    live = [e for e in entries if e["pid"] is not None and e["alive"]]
    for e in dead:
        print("LEAK %s  pid=%d (gone)  %d bytes  age=%.1fs" % (e["name"], e["pid"], e["bytes"], e["age_s"]))
    print("segments=%d live=%d dead=%d unknown=%d"
          % (len(entries), len(live), len(dead), len(unknown)))
    if args.strict and dead:
        print("FAILED: %d segment(s) belong to processes that are gone; the fabric reaps them at "
              "the next attach, but they are holding /dev/shm until then (gpu-sim-64tp)" % len(dead),
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
