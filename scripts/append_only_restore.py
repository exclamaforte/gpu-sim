"""Restore integrity audit and per-tree plant locking for the append-only walk.

gpu-sim-e6bf.  Measured 2026-12-10 during gpu-sim-har3's fast probe: the walk
reported

    FAIL: ledger row '6f9q_collect_ignore': restored target did not pass (rc=1)

on a row that passed standalone, and the shard log's line just before that
failure was a plant against another file (yq4z_bare_exec_registry editing
scripts/fs2y_mutations.py).  Two facts were unobservable in that log:

  * the walk never recorded a SHA-256 of the planted file before the plant or
    after the restore, so "restored target did not pass" could not distinguish
    "the restore was byte-identical and the bound test failed" from "the
    restore leaked/corrupted bytes and the test was red because the tree was
    still mutated";
  * a row that runs a whole-tree subprocess (a bare `pytest --collect-only`)
    shared the tree with any outstanding plant and there was no per-row shard
    ownership record to say which row had a plant active.

This module owns the pure, individually testable half of the fix:

  * sha256 of the planted file's pre-plant content (the applier's backup) and
    of the bytes found after restore, compared byte-for-byte;
  * a per-tree advisory lock (`fcntl.flock` in <root>/.lab/tmp) held while a
    mutation plant is outstanding and while a pytest child runs, so a row
    running a whole-tree subprocess cannot overlap another row's plant even if
    two walkers ever share one checkout;
  * a small state file naming the active row, shard, mutation, file and both
    hashes while a plant is outstanding -- the record the stage log lacked.
    A state file left active after a restore failure (or a killed process) is
    refused as a leftover plant before an unrelated row is run.
"""
import fcntl
import hashlib
import json
import os
import sys
import time

LOCK_NAME = "appendonly-plant.lock"
STATE_NAME = "appendonly-plant-state.json"
DEFAULT_LOCK_TIMEOUT_S = 900.0
_HELD_LOCKS = {}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def backup_sha256(backup):
    """SHA-256 of the pre-plant bytes a mutation applier returned as its backup."""
    if backup is None:
        return None
    if isinstance(backup, bytes):
        return sha256_bytes(backup)
    return sha256_bytes(backup.encode("utf-8"))


def _file_digest(path):
    """(present, sha256-or-None) for `path`; unreadable-but-present is (True, None)."""
    if not path:
        return False, None
    if not os.path.exists(path):
        return False, None
    try:
        with open(path, "rb") as f:
            return True, sha256_bytes(f.read())
    except OSError:
        return True, None


def sha256_file(path):
    present, digest = _file_digest(path)
    return digest if present else None


def verify_restore(path, before_sha256, before_present):
    """Compare what is on disk after restore with the pre-plant state.

    A missing pre-plant file (backup is None) expects the restored path to be
    absent; every other file expects byte-identical content.  The returned
    dict is serialisable so it can be embedded in logs and assertions.
    """
    if not path:
        return {
            "ok": True,
            "byte_identical": True,
            "before_present": bool(before_present),
            "before_sha256": before_sha256,
            "after_present": False,
            "after_sha256": None,
        }
    after_present, after_sha256 = _file_digest(path)
    byte_identical = bool(after_present and after_sha256 == before_sha256) if before_present else not after_present
    return {
        "ok": byte_identical,
        "byte_identical": byte_identical,
        "before_present": bool(before_present),
        "before_sha256": before_sha256,
        "after_present": after_present,
        "after_sha256": after_sha256,
    }


def _paths(root):
    base = os.path.join(str(root), ".lab", "tmp")
    return base, os.path.join(base, LOCK_NAME), os.path.join(base, STATE_NAME)


def is_audit_path(root, rel):
    """True when `rel` is this checker's own lock/state file (never plant residue)."""
    norm = os.path.normpath(str(rel))
    tmp = os.path.normpath(os.path.join(".lab", "tmp"))
    lock_rel = os.path.normpath(os.path.join(tmp, LOCK_NAME))
    state_rel = os.path.normpath(os.path.join(tmp, STATE_NAME))
    return norm == lock_rel or norm == state_rel or norm.startswith(state_rel + ".tmp.")


def _rel(root, path):
    try:
        return os.path.relpath(os.path.abspath(str(path)), os.path.abspath(str(root)))
    except (TypeError, ValueError):
        return str(path)


def _read_state(root):
    _, _, state_path = _paths(root)
    try:
        with open(state_path) as f:
            state = json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        return {"active": True, "row": "<unreadable-state>", "malformed": str(exc),
                "state_file": state_path}
    if not isinstance(state, dict):
        return {"active": True, "row": "<unreadable-state>",
                "malformed": "state file is not a JSON object",
                "state_file": state_path}
    return state


def _write_state(root, state):
    base, _, state_path = _paths(root)
    try:
        os.makedirs(base, exist_ok=True)
        tmp = "%s.tmp.%d" % (state_path, os.getpid())
        with open(tmp, "w") as f:
            json.dump(state, f, sort_keys=True)
            f.write("\n")
        os.replace(tmp, state_path)
    except OSError as exc:
        print("  plant state not recorded (%s): %s" % (state_path, exc),
              file=sys.stderr, flush=True)


def state_summary(state):
    if not isinstance(state, dict):
        return "no state"
    parts = []
    for key in ("row", "shard", "phase", "mutation", "file",
                "before_sha256", "mutated_sha256", "after_sha256"):
        if state.get(key) is not None:
            parts.append("%s=%r" % (key, state.get(key)))
    if state.get("restore_failed"):
        parts.append("restore_failed=True")
    if state.get("malformed"):
        parts.append("malformed=%r" % state.get("malformed"))
    return " ".join(parts) or "empty state"


def _lock_timeout(timeout):
    if timeout is not None:
        return float(timeout)
    raw = os.environ.get("APPENDONLY_PLANT_LOCK_TIMEOUT_S")
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return DEFAULT_LOCK_TIMEOUT_S


def acquire_tree_lock(root, row="", shard="", timeout=None):
    """Acquire the per-tree plant/test lock (re-entrant within this process).

    Returns a token for release_tree_lock().  A second process holding the
    lock makes this wait (bounded by APPENDONLY_PLANT_LOCK_TIMEOUT_S), and a
    timeout names the active plant row/file/hashes from the state file.
    """
    key = os.path.realpath(str(root))
    held = _HELD_LOCKS.get(key)
    if held is not None:
        held["depth"] += 1
        return key
    base, lock_path, _ = _paths(root)
    os.makedirs(base, exist_ok=True)
    timeout_s = _lock_timeout(timeout)
    deadline = time.monotonic() + timeout_s
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    announced = False
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if not announced:
                    announced = True
                    state = _read_state(root)
                    if state.get("active"):
                        print("  waiting for append-only plant lock: %s"
                              % state_summary(state), flush=True)
                if time.monotonic() >= deadline:
                    state = _read_state(root)
                    detail = state_summary(state) if state.get("active") else "no active plant state"
                    raise RuntimeError(
                        "append-only plant lock timed out after %.1fs for row %r "
                        "(shard %r): %s" % (timeout_s, row, shard, detail))
                time.sleep(0.05)
    except BaseException:
        os.close(fd)
        raise
    _HELD_LOCKS[key] = {"fd": fd, "depth": 1, "row": row, "shard": shard}
    return key


def release_tree_lock(token):
    key = token if isinstance(token, str) else os.path.realpath(str(token))
    held = _HELD_LOCKS.get(key)
    if held is None:
        return
    held["depth"] -= 1
    if held["depth"] > 0:
        return
    _HELD_LOCKS.pop(key, None)
    fd = held["fd"]
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def mark_applying(root, row, shard, mutation):
    """Record that this row is about to plant (before apply_fn runs)."""
    state = {
        "active": True,
        "phase": "applying",
        "pid": os.getpid(),
        "row": row,
        "shard": shard,
        "mutation": mutation,
    }
    _write_state(root, state)
    return state


def record_plant(root, row, shard, mutation, backup, mutated_path):
    """Record the pre-plant SHA-256 and the mutated SHA-256 for this planted file."""
    before_present = backup is not None
    before_sha = backup_sha256(backup)
    mutated_present, mutated_sha = _file_digest(mutated_path)
    rel = _rel(root, mutated_path) if mutated_path else None
    record = {
        "active": True,
        "phase": "planted",
        "pid": os.getpid(),
        "row": row,
        "shard": shard,
        "mutation": mutation,
        "file": rel,
        "path": os.path.abspath(str(mutated_path)) if mutated_path else None,
        "before_present": before_present,
        "before_sha256": before_sha,
        "mutated_present": mutated_present,
        "mutated_sha256": mutated_sha,
        "mutated_bytes": (os.path.getsize(mutated_path)
                          if mutated_path and mutated_present else None),
    }
    if mutated_path:
        print("  row %s [shard %s]: plant active on %s sha256 before=%s mutated=%s"
              % (row, shard or "?", rel,
                 before_sha if before_present else "<absent>",
                 mutated_sha if mutated_present else "<absent>"),
              flush=True)
    _write_state(root, record)
    return record


def finish_restore(root, row, shard, mutation, mutated_path, restore_result, record=None):
    """Verify/log a restore and classify it separately from a bound-test failure."""
    if mutated_path is None:
        state = _read_state(root)
        if state.get("active") and state.get("row") == row and state.get("phase") == "applying":
            _write_state(root, {"active": False, "phase": "cleared", "row": row,
                                "shard": shard, "mutation": mutation})
        return None
    rel = _rel(root, mutated_path)
    if restore_result is None:
        restore_result = {
            "ok": False,
            "byte_identical": False,
            "before_present": (record or {}).get("before_present", True),
            "before_sha256": (record or {}).get("before_sha256"),
            "after_present": os.path.exists(mutated_path),
            "after_sha256": sha256_file(mutated_path),
        }
    ok = bool(restore_result.get("ok"))
    before_present = bool(restore_result.get("before_present", True))
    before_sha = restore_result.get("before_sha256")
    after_present = bool(restore_result.get("after_present"))
    after_sha = restore_result.get("after_sha256")
    fmt_before = before_sha if before_present and before_sha else "<absent>"
    fmt_after = after_sha if after_present and after_sha else (
        "<absent>" if not after_present else "<unreadable>")
    summary = ("file=%s sha256 before=%s %s after=%s byte_identical=%s"
               % (rel, fmt_before, "==" if ok else "!=", fmt_after,
                  "True" if ok else "False"))
    if ok:
        print("  row %s [shard %s]: restore byte-identical %s"
              % (row, shard or "?", summary), flush=True)
        _write_state(root, {
            "active": False,
            "phase": "restored",
            "pid": os.getpid(),
            "row": row,
            "shard": shard,
            "mutation": mutation,
            "file": rel,
            "path": os.path.abspath(str(mutated_path)),
            "mutated_sha256": (record or {}).get("mutated_sha256"),
            "before_present": before_present,
            "before_sha256": before_sha,
            "after_present": after_present,
            "after_sha256": after_sha,
        })
        return {"ok": True, "summary": summary, "message": None}
    message = (
        "ledger row %r: restore integrity failure: %s was not restored "
        "byte-identically (%s, mutation=%r). This is a RESTORE failure, not a "
        "bound-test verdict; the post-restore test was not run (gpu-sim-e6bf)."
        % (row, rel, summary, mutation))
    _write_state(root, {
        "active": True,
        "phase": "restore_failed",
        "restore_failed": True,
        "pid": os.getpid(),
        "row": row,
        "shard": shard,
        "mutation": mutation,
        "file": rel,
        "path": os.path.abspath(str(mutated_path)),
        "mutated_sha256": (record or {}).get("mutated_sha256"),
        "before_present": before_present,
        "before_sha256": before_sha,
        "after_present": after_present,
        "after_sha256": after_sha,
    })
    return {"ok": False, "summary": summary, "message": message}


def outstanding_plant(root):
    """Return the active plant record if a leftover plant still mutates this tree.

    Waits for a live lock holder to finish first; then reads the persisted
    state.  A stale record whose file already matches its pre-plant bytes is
    cleared, unless the record says restore_failed (that is never silently
    forgotten).  Called once per row before any row work starts.
    """
    token = acquire_tree_lock(root, row="<leftover-check>", shard="")
    try:
        state = _read_state(root)
        if not state.get("active"):
            return None
        if state.get("phase") == "applying" and not state.get("file"):
            return state
        if state.get("restore_failed") or state.get("malformed"):
            return state
        path = state.get("path")
        if not path and state.get("file"):
            path = os.path.join(str(root), state["file"])
        before_present = state.get("before_present", state.get("before_sha256") is not None)
        before_sha = state.get("before_sha256")
        present, digest = _file_digest(path)
        if present == bool(before_present) and (
                not before_present or digest == before_sha):
            _write_state(root, {"active": False, "phase": "cleared_stale",
                                "row": state.get("row")})
            return None
        return state
    finally:
        release_tree_lock(token)
