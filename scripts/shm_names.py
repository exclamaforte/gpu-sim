#!/usr/bin/env python3
"""gpu-sim-a8mb: the /dev/shm NAMES this repo writes, and which pid (if any) each name claims.

Three tools in this tree answer "whose segment is this?": scripts/check_shm_leaks.py (the fabric's own
`gpusim-<run_id>` segments, gpu-sim-64tp), scripts/shm_preflight.py (the measured corpus form, gpu-sim-e5w2) and
scripts/reap_devshm.py (the general orphan sweep, gpu-sim-a8mb). Each one used to carry its OWN regex, which is
how one name shape came to be read three ways -- and how gpu-sim-a51h (a hex run id whose tail happens to parse
as a number being mistaken for an owner pid) could exist in the first place. There is now one parser:

  trailing form   gpusim-<run_id>-<pid>, gpusim-3v6d2-<pid>       the LAST '-' field is the owner
  corpus form     gpusim-corpus-<pid>-<N>-<uuid8>                 the field after 'corpus' is the owner
  no owner        gpusim-hqxw-4mib, gpusim-t1048576, fgcoll_*     the name claims nothing; only a maps scan can
                                                                  show that somebody is using it

For the TRAILING form a number is only an owner claim if it can BE a pid (<= /proc/sys/kernel/pid_max); that
bound is what keeps a hex run id from naming a live, unrelated process (gpu-sim-a51h). The corpus form needs no
bound -- its grammar says the field is a pid, and the uuid8 comes last.
"""
from __future__ import annotations

import os
import re

# Name classes this repo creates. A name outside these is somebody else's and is never a sweep candidate,
# however stale it looks (/dev/shm is shared with the desktop).
REPO_PREFIXES = ("gpusim-", "gpu-sim-", "fg_fab_", "fgcoll_")

# The corpus producer's documented form: gpusim-corpus-<pid>-<N>-<uuid8> (tests/test_3v6d3_nccl_enforce.py:86).
CORPUS_RE = re.compile(r"^gpusim-corpus-(\d+)-")
# The trailing form. Anchored at the end on purpose: a run id may itself contain digits.
TRAILING_RE = re.compile(r"-(\d+)$")
# The kernel's own ceiling for a real pid. Not 0x7FFFFFFF: no pid can exceed this, and a hex tail usually can.
PID_MAX_FALLBACK = 4194304


def pid_max() -> int:
    try:
        with open("/proc/sys/kernel/pid_max") as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return PID_MAX_FALLBACK


def is_repo_name(name: str) -> bool:
    """Does this name belong to a class this repo creates?"""
    return any(name.startswith(p) for p in REPO_PREFIXES)


def trailing_owner(name: str) -> int | None:
    """The pid a trailing-form name ends in, or None (the reuse rule the fabric itself applies)."""
    m = TRAILING_RE.search(name)
    if not m:
        return None
    pid = int(m.group(1))
    return pid if 0 < pid <= pid_max() else None


def corpus_owner(name: str) -> int | None:
    """The pid a corpus-form name puts after 'corpus', or None. Not pid_max-bounded: the corpus grammar SAYS this
    field is a pid (the uuid is last), so there is no ambiguous hex tail to guard against here."""
    m = CORPUS_RE.match(name)
    if not m:
        return None
    pid = int(m.group(1))
    return pid if pid > 0 else None


def owners_in_name(name: str) -> list[int]:
    """Every pid this name claims. The measured shapes claim at most one; the corpus field wins over a tail."""
    owner = corpus_owner(name)
    if owner is not None:
        return [owner]
    owner = trailing_owner(name)
    return [owner] if owner is not None else []


def pid_alive(pid: int) -> bool:
    """Is this pid running? EPERM means it exists and is somebody else's -- ALIVE, never dead."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
