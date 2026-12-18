#!/usr/bin/env python3
"""gpu-sim-a8mb: reclaim ORPHANED gpu-sim /dev/shm segments, never a live one.

/dev/shm is a 16 GiB tmpfs shared by every run on this box, and a crashed or killed run leaves its segments
behind: measured 2026-11-30, 19 segments of `gpusim-hqxw-*` (1.8 GB) outlived their processes by 11.7 hours and
/dev/shm sat at 51%. The failure mode that follows is not disk pressure, it is SIGBUS in an UNRELATED test:
`check_append_only.py` records 170 zero-owner `gpusim-*` segments (12.84 GB = 11.95 GiB, 80% full) as the cause of every
SIGBUS this repo has had.

WHY A BLANKET `rm` IS THE WRONG MECHANISM, in the words of the bead that asked for this: "this bead's
acceptance should be an owner check (fuser/shm-owner or a run-id -> pid map) so a live run's segment is never
unlinked underneath it". A live run whose segment disappears does not fail cleanly -- it gets SIGBUS on the next
touch, which looks like a shim bug and wastes a debugging session.

THE OWNER CHECK, two independent signals:
  1. a process that has the segment MAPPED (scan <proc>/<pid>/maps for the path) -- the general case;
  2. a pid EMBEDDED IN THE NAME (gpusim-corpus-<pid>-<n>-<hash>) whose /proc/<pid> still exists -- the corpus
     class names its owner, so a dead pid is decisive even if the maps scan missed a process that is wedged.
A segment is REMOVED only when BOTH say nobody owns it, and only if it is older than --older-than-min (a
just-started run can take a moment to map what it created).

SCOPE. Only names this repo creates are candidates; anything else in /dev/shm is somebody's (a desktop's) and is
never touched. Dry run is the default: --apply is the only way to unlink.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ONE name parser for the whole tree (gpu-sim-a8mb): check_shm_leaks.py and shm_preflight.py read owners through
# the same module, so the sweep cannot disagree with the fabric about who owns a segment.
# Owner LIVENESS is decided against the proc dir this run is handed (tests point it at a fake /proc), not by
# shm_names.pid_alive; only the name -> pid mapping is shared.
from shm_names import is_repo_name, owners_in_name  # noqa: E402

SHM = Path("/dev/shm")
PROC = Path("/proc")


def is_candidate(name: str) -> bool:
    """A class this repo creates; anything else in /dev/shm is somebody's and is NEVER a candidate."""
    return is_repo_name(name)


def embedded_pids(name: str) -> list[int]:
    """Pids the NAME claims to belong to (corpus field or trailing pid; see scripts/shm_names.py)."""
    return owners_in_name(name)


def mapped_by(path: Path, proc: Path) -> list[int]:
    """Processes whose maps mention this segment. The maps line is the segment path, possibly with ' (deleted)'."""
    needle = str(path)
    owners = []
    try:
        pids = [p for p in proc.iterdir() if p.name.isdigit()]
    except OSError:
        return owners
    for p in pids:
        try:
            text = (p / "maps").read_text(errors="replace")
        except (OSError, UnicodeDecodeError):
            continue
        if needle in text:
            owners.append(int(p.name))
    return owners


def scan(shm: Path, proc: Path, older_than_min: float, now: float | None = None) -> dict:
    now = now if now is not None else time.time()
    out = {"candidates": [], "kept": [], "ignored": [], "stale_bytes": 0}
    try:
        entries = sorted(shm.iterdir())
    except OSError as e:
        out["error"] = str(e)
        return out
    for p in entries:
        try:
            st = p.stat()
        except OSError:
            continue
        if not p.is_file():
            continue
        if not is_candidate(p.name):
            out["ignored"].append({"name": p.name, "bytes": st.st_size})
            continue
        age_min = (now - st.st_mtime) / 60.0
        mapped = mapped_by(p, proc)
        named = [q for q in embedded_pids(p.name) if (proc / str(q)).exists()]
        rec = {"name": p.name, "bytes": st.st_size, "age_min": round(age_min, 1),
               "mapped_by": mapped, "named_live": named}
        if mapped:
            rec["reason"] = "mapped by pid(s) %s" % ",".join(map(str, mapped))
            out["kept"].append(rec)
        elif named:
            rec["reason"] = "name claims live pid(s) %s" % ",".join(map(str, named))
            out["kept"].append(rec)
        elif age_min < older_than_min:
            rec["reason"] = "younger than %.0f min; a starting run may not have mapped it yet" % older_than_min
            out["kept"].append(rec)
        else:
            rec["reason"] = "no owner"
            out["candidates"].append(rec)
            out["stale_bytes"] += st.st_size
    out["stale_bytes_gib"] = round(out["stale_bytes"] / (1024 ** 3), 2)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="reclaim orphaned gpu-sim /dev/shm segments (dry run by default)")
    ap.add_argument("--shm-dir", default=str(SHM))
    ap.add_argument("--proc-dir", default=str(PROC))
    ap.add_argument("--older-than-min", type=float, default=15.0)
    ap.add_argument("--apply", action="store_true", help="actually unlink the orphans (default: report only)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    shm, proc = Path(a.shm_dir), Path(a.proc_dir)
    res = scan(shm, proc, a.older_than_min)
    removed = []
    if a.apply:
        for rec in res["candidates"]:
            try:
                (shm / rec["name"]).unlink()
                removed.append(rec["name"])
            except OSError as e:
                rec["unlink_error"] = str(e)
    res["removed"] = removed
    res["applied"] = bool(a.apply)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print("/dev/shm reap: %d candidate(s), %.2f GiB stale, %d live/young kept, %d ignored"
              % (len(res["candidates"]), res["stale_bytes_gib"], len(res["kept"]), len(res["ignored"])))
        for rec in res["candidates"]:
            print("  %sORPHAN %s (%.2f GiB)"
                  % ("rm " if a.apply else "would rm ", rec["name"], rec["bytes"] / (1024 ** 3)))
        for rec in res["kept"][:10]:
            print("  keep   %s -- %s" % (rec["name"], rec["reason"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
