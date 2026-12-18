#!/usr/bin/env python3
"""Append-only guard for accumulating records.

Compares HEAD against the merge-base with the integration branch (main) for two record files:
  - docs/model_facts.json: top-level fact-block keys
  - tests/fs2y_ledger.json: entry 'name' ids
Any key/entry present at the base but absent at HEAD fails unless it is named
in an explicit retirement list inside the same file, where each retirement
entry must carry a 'reason' (str) and 'commit' (str).

Also validates every ledger row's test node (gpu-sim-oi4m): resolves to a real
pytest node, collects >=1 test, executes successfully, and (when a mutation
function is registered) fails when its mutation is applied and passes when
restored. No externally settable opt-out; recursion is broken structurally.
"""
import json, subprocess, sys, os, argparse, ast, signal, atexit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plant_verify import (collection_failure, non_assertion_failure, syntax_error,
                          mutation_diff)  # gpu-sim-vuoq
from shm_names import pid_alive, trailing_owner  # gpu-sim-a51h: ONE name parser (a8mb)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- p4dw: mutation restore safety net ------------------------------
_APPLIED_MUTATIONS = []  # list of (backup_text, mutated_path)
_LAST_RESTORE = None
_RESTORE_STATE = {"abort": None}  # gpu-sim-e6bf: row whose restore failed in this walk

# gpu-sim-p3cu: signals that mean "the machine took the child away", never "the test said no".
# SIGBUS/SIGKILL/SIGTERM/SIGXCPU are the OS, the OOM killer and the cgroup; SIGSEGV and SIGABRT are
# deliberately NOT here -- a segfault is a real defect and must stay a row failure.
INFRA_SIGNALS = {7, 9, 15, 24}
_SIGNAL_NAMES = {7: "SIGBUS", 9: "SIGKILL", 11: "SIGSEGV", 15: "SIGTERM", 24: "SIGXCPU",
                 6: "SIGABRT"}
DEFERRED_ROWS = []  # rows whose run was taken away by the machine (reported, never as a pass)

# gpu-sim-p3cu B1: a deferral must not blame the host without measuring it. On 2026-11-30 the real
# cause of every SIGBUS was this repo's own /dev/shm leak (gpu-sim-64tp): 170 segments named
# gpusim-*, 12.84 GB (11.95 GiB), ZERO live owners, /dev/shm at 80%. So before deferring, measure:
#   * how much of /dev/shm is in use,
#   * how many gpusim-* segments exist, their bytes, and whether their owner pid is alive.
# If dead-owner gpusim-* segments are holding the space, that is a REPO defect and the row FAILS
# with the leak named and a cleanup command -- it is never written up as "host memory".
SHM_DIR = "/dev/shm"
# gpu-sim-a51h: the land gate reads owners through the tree's ONE name parser (scripts/shm_names.py,
# gpu-sim-a8mb) instead of carrying a fourth regex.  The parser bounds a trailing number by
# /proc/sys/kernel/pid_max, so a hex run id whose tail merely LOOKS numeric is not an owner
# claim: such a segment stays "unknown" and is never reported as stale.


def _shm_state(directory=None):
    """Return {'total','avail','segments':[...],'stale':[...],'stale_bytes'} for /dev/shm."""
    directory = directory or SHM_DIR
    state = {"total": None, "avail": None, "segments": [], "stale": [], "stale_bytes": 0}
    try:
        st = os.statvfs(directory)
        state["total"] = st.f_blocks * st.f_frsize
        state["avail"] = st.f_bavail * st.f_frsize
    except OSError:
        pass
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        names = []
    for name in names:
        if not name.startswith("gpusim-"):
            continue
        path = os.path.join(directory, name)
        try:
            size = os.path.getsize(path)
        except OSError:
            continue
        pid = trailing_owner(name)
        alive = pid_alive(pid) if pid is not None else None
        entry = {"name": name, "bytes": size, "pid": pid, "alive": alive}
        state["segments"].append(entry)
        if pid is not None and alive is False:
            state["stale"].append(entry)
            state["stale_bytes"] += size
    return state


def _shm_summary(state):
    """One line a reader can check, not a mood: what was measured, in numbers."""
    parts = []
    if state["total"]:
        parts.append("/dev/shm %.1f GiB free of %.1f GiB"
                     % (state["avail"] / 1e9, state["total"] / 1e9))
    else:
        parts.append("/dev/shm unreadable")
    live = [e for e in state["segments"] if e["alive"] is not False]
    parts.append("%d gpusim-* segment(s): %d live, %d with a DEAD owner (%d bytes)"
                 % (len(state["segments"]), len(live), len(state["stale"]),
                    state["stale_bytes"]))
    if state["stale"]:
        parts.append("stale: " + ", ".join("%s/%d B" % (e["name"], e["bytes"])
                                           for e in state["stale"][:5]))
    return "; ".join(parts)



def _repo_leak_deferral_error(name, sig, state):
    """The FAIL message for a row killed twice by a signal while dead-owner segments pin /dev/shm.

    gpu-sim-yewd: the message used to carry a literal '%s' where the clause naming the stale
    segments belongs (an f-string leftover).  The clause and the measured summary are now a pure
    function of the measured state so a test can pin both the wording and the numbers.
    """
    return (f"ledger row {name!r}: killed by {signal_name(sig)} twice AND this repo's own "
            f"leaked segments are holding /dev/shm (gpu-sim-64tp) -- those segments belong to "
            f"processes that are GONE, which is THIS REPO'S LEAK (gpu-sim-64tp), not a host "
            f"condition. Clean up with: python3 scripts/check_shm_leaks.py --reap (or remove "
            f"only segments whose pid is dead). Measured: {_shm_summary(state)}")


def _retry_outcome(first_sig, retry_rc):
    """Decide what a serial retry MEANS (gpu-sim-p3cu B2).

    "deferred"  -- the retry was killed by a signal too: the row was never judged;
    "pass"      -- the retry PASSED: the row is judged on the retry (this was the dead branch);
    "fail"      -- the retry produced a real verdict; the caller uses it.
    Kept as a pure function because the bug this replaces was a branch nothing could reach: the
    old code only assigned `rrest = rretry` when the retry was NONZERO, so a passing retry left
    the row reported as the killed run.
    """
    retry_sig = -retry_rc if retry_rc < 0 else 0
    if retry_sig in INFRA_SIGNALS:
        return "deferred"
    if retry_rc == 0:
        return "pass"
    return "fail"


def signal_name(sig):
    return _SIGNAL_NAMES.get(sig, f"signal {sig}")
_ACTIVE_PGROUPS = set()


def _mutation_length_note(backup, path):
    """The row's byte-length line: '<path> N -> M bytes (delta +K)'.

    Returns None when there is nothing measurable (the applier created or removed a
    file, so 'length' is not the interesting number). gpu-sim-96uk: the delta is the
    evidence a reader needs, because delta 0 is exactly the case whose .pyc can survive
    a restore inside one clock second.
    """
    if not path or backup is None:
        return None
    try:
        new_len = os.path.getsize(path)
    except OSError:
        return None
    # BYTES, not characters: a non-ASCII mutation (a microsecond sign, a box glyph) can be
    # the same length in characters and a different length on disk, and then a same-length
    # mutation would print a delta and never warn (reviewer, 96uk blocking item).
    old_len = len(backup.encode("utf-8"))
    delta = new_len - old_len
    tail = "SAME LENGTH -- invalidate the bytecode cache or lengthen the mutation (gpu-sim-96uk)"
    return "%s %d -> %d bytes (delta %+d)%s" % (
        os.path.basename(str(path)), old_len, new_len, delta,
        "; " + tail if delta == 0 else "")


def _restore_one(backup, path):
    global _LAST_RESTORE
    _LAST_RESTORE = None
    before_present = backup is not None
    before_sha = restore_guard.backup_sha256(backup)
    if path is None:
        return
    bytecode_cache._invalidate_bytecode(path)
    try:
        if backup is None:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        else:
            with open(path, "w") as f:
                f.write(backup)
    except (OSError, IOError) as e:
        print(f"RESTORE FAILED: {path}: {e}", file=sys.stderr)
    _LAST_RESTORE = restore_guard.verify_restore(path, before_sha, before_present)
    if not _LAST_RESTORE.get("ok"):
        print("RESTORE FAILED: %s: sha256 before=%s after=%s (not byte-identical)"
              % (path, before_sha if before_present else "<absent>",
                 _LAST_RESTORE.get("after_sha256") or "<absent>"),
              file=sys.stderr)
    return _LAST_RESTORE


def _kill_active_children():
    for pg in list(_ACTIVE_PGROUPS):
        try:
            os.killpg(pg, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
    _ACTIVE_PGROUPS.clear()


def _restore_all_mutations():
    _kill_active_children()
    for backup, path in list(_APPLIED_MUTATIONS):
        _restore_one(backup, path)
    _APPLIED_MUTATIONS.clear()


atexit.register(_restore_all_mutations)


def _signal_handler(signum, frame):
    _kill_active_children()
    _restore_all_mutations()
    sys.exit(128 + signum)


for _sig in (signal.SIGTERM, signal.SIGINT):
    try:
        signal.signal(_sig, _signal_handler)
    except (ValueError, OSError):
        pass
# -------------------------------------------------------------------

CHECKER_NAME = "check_append_only.py"
DEPTH_ENV = "OI4M_CHECKER_PID"

# Heavy rows whose replay re-runs an experiment (stageD/fabric-band). Exempt from
# execution per PI 11-03 ruling (option b): artifact is byte-verified by the
# append-only half. Committed list, not an env var. Checker prints the skip.
EXEMPT_ROWS = {
    "8zqr_generalization": "replays stageD experiment (~74s); artifact byte-verified by append-only half",
    "bch9_fabric_band": "replays fabric-band measurement (~55s); artifact byte-verified by append-only half",
    "lcnu_spawn_fix": "fork->spawn context change; plant cannot reproduce full-suite flakiness in isolation",
}

# Self-reference refusals waived for rows whose BOUND NODE is an in-process test OF the
# checker while the MODULE-level execution detector -- which cannot see which node runs --
# flags the module anyway (gpu-sim-t108's auditable door).  sxtg's ruling admits an
# in-process load that calls the checker's functions, and a mutation that edits the
# checker there is the ordinary mutation-testing pattern.  The detector walks the whole
# module, so a SIBLING test that spawns the checker (p4dw) or a helper that assembles its
# path (zw79/6vc1's _checker_path) makes the bound node look like an execution.  The
# exception is recorded HERE, with the reason and the bead, instead of re-spelling the
# path -- so the next author is told which door to use rather than inventing a third
# spelling trick.  Only the refusal is waived: the plant still runs, and the row still
# has to fail by assertion.  Adding a name is a PI decision, like EXEMPT_ROWS.
SELF_REFERENCE_EXEMPT = {
    "p4dw_mutation_safety": (
        "gpu-sim-p4dw: bound node test_signal_restore has a driver import the checker "
        "in-process; the exec flag comes from SIBLING dirty-check tests that spawn it"),
    "zw79_self_service": (
        "gpu-sim-zw79: bound node test_selfservice_refused loads the checker in-process "
        "via _checker_path()/_load(); the exec flag is that helper plus the clone's git "
        "subprocesses"),
    "6vc1_integration_tree": (
        "gpu-sim-6vc1: binds the same in-process node as zw79, with a second mutation "
        "anchor in check_grandfather_self_service"),
}

# Positive-only rows, grandfathered (gpu-sim-55sb). A row that cannot fail is not
# evidence: it records that something was checked when nothing was. These six rows
# landed before the rule existed and bind REAL product tests with mutation 'n/a'.
# They are listed here -- visibly, with the bead that owns the debt -- rather than
# left to pass silently. The checker prints the count on every clean run, so the
# debt cannot be forgotten. Adding a name is a PI decision and requires a bead to
# re-mutate the row; deleting a name requires giving the row a real mutation.
POSITIVE_ONLY_GRANDFATHERED = {
    "1q34_lab_clean": "gpu-sim-1q34: binds a product test, no mutation recorded",
    "4j4u_close_audit_skip": "gpu-sim-4j4u: binds a product test, no mutation recorded",
    "cju4_manifest_dedup": "gpu-sim-cju4: binds a product test, no mutation recorded",
    "u6ih_ledger_dir": "gpu-sim-u6ih: binds a product test, no mutation recorded",
    "xv3c_close_audit_unchanged": "gpu-sim-xv3c: binds a product test, no mutation recorded",
    "zsd3_janitor": "gpu-sim-zsd3: binds a product test, no mutation recorded",
    "no_pycache_under_experiments": "gpu-sim-ypdk: binds a product test, no mutation recorded",
    "fs2y_mutations_tracked": "gpu-sim-ypdk: binds a product test, no mutation recorded",
    "effective_cpu_capacity": "gpu-sim-ypdk: binds a product test, no mutation recorded",
    "dhfo_memory_check": "gpu-sim-ypdk: binds a product test, no mutation recorded",
    "bk9_gate_flop_aware": "gpu-sim-ypdk: binds a product test, no mutation recorded",
    # Landed at da718394 BEFORE this rule could see it (55sb landed a2bf123e);
    # interim grandfather so main's walk stays green. Real fix: a mutation applier
    # that inverts the ranking and drives test_top_row red.
    "wknt_error_budget_bounded": "gpu-sim-wknt: binds a product test, mutation n/a shipped one land after the rule",
    "no_unconditional_skips": "gpu-sim-1486: binds a product test, no mutation recorded",
    "u5q0_stale_self_tests": "gpu-sim-u5q0: binds a product test, no mutation recorded",
}


def _binds_only_docs(root, target):
    """True when the path a row binds is documentation.

    Derived from the target path itself, never from a field the author asserts --
    'doc-only' is a claim about WHAT the row binds, so the checker reads the path
    (gpu-sim-55sb). A row claiming doc-only while binding a .py test is refused.
    """
    module = target.split("::")[0]
    path = os.path.normpath(os.path.join(str(root), module))
    if path.endswith((".md", ".txt", ".rst")):
        return True
    return os.sep + "docs" + os.sep in path

# Per-row timeout overrides (seconds). Baseline 120s scaled by measured cost.
ROW_TIMEOUTS = {
    "wty2_structure_dominated": 300,
    "wknt_error_budget_bounded": 300,
    # gpu-sim-s2vc/m3q6: this row resolves EVERY ledger row, so its cost grows with the ledger
    # and with the box.  Measured on this machine at load average 26.7 (sixty-odd worktrees,
    # other lab sessions): the real pytest target takes 205.6s against the 180s default and
    # timed out the --fast gate twice in a row, on a row that is not the branch's content.  A
    # timeout says "slow box", not "broken node", so the bound stays -- at the same 300s the
    # other known-slow rows already carry.
    "ledger_node_ids_validated": 300,
    # gpu-sim-hqxw/gpu-sim-qlac: this row's bound test is an END-TO-END 2-rank collective that now
    # goes through scripts/gpu_run.sh, i.e. through gpqueue -- a submission, a wait, the job, the
    # log copy, and then the same again with the plant applied. Measured on this box: the pair
    # exceeded 180s while the queue held other labs' work. The bound is still bounded, and the
    # timeout path still names itself rather than reading as a broken node.
    "hqxw_link_table": 600,
}

# gpu-sim-94pp: collect-only resolution runs a real pytest subprocess per ledger row. Under a
# fully loaded box (suite + a gate) 120s was observed to expire, which turned a slow machine into
# a red ledger row. Bounded, but generous, and the timeout path names itself (see the
# TimeoutExpired handler below) so "slow box" and "broken node" cannot read as the same failure.
COLLECT_ONLY_TIMEOUT = 180


def git_show(ref, path):
    r = subprocess.run(["git", "-C", ROOT, "show", f"{ref}:{path}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return r.stdout


def merge_base():
    import sys, os
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from resolve_trunk import resolve_trunk
    trunk = resolve_trunk(ROOT) or "main"
    r = subprocess.run(["git", "-C", ROOT, "merge-base", "HEAD", trunk],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return r.stdout.strip()


def retired_set_model_facts(d):
    out = set()
    for r in d.get("_retired_fact_blocks", []) or []:
        if isinstance(r, dict) and "key" in r:
            if not isinstance(r.get("reason"), str) or not r.get("reason"):
                raise ValueError(f"retirement entry for {r['key']} missing reason")
            if not isinstance(r.get("commit"), str) or not r.get("commit"):
                raise ValueError(f"retirement entry for {r['key']} missing commit")
            out.add(r["key"])
    return out


def retired_set_ledger(d):
    out = set()
    for r in d.get("retired", []) or []:
        if isinstance(r, dict) and "name" in r:
            if not isinstance(r.get("reason"), str) or not r.get("reason"):
                raise ValueError(f"retirement entry for {r['name']} missing reason")
            if not isinstance(r.get("commit"), str) or not r.get("commit"):
                raise ValueError(f"retirement entry for {r['name']} missing commit")
            out.add(r["name"])
    return out


def check_model_facts(base_ref):
    base_text = git_show(base_ref, "docs/model_facts.json")
    if base_text is None:
        return []
    base = json.loads(base_text)
    head = json.load(open(os.path.join(ROOT, "docs", "model_facts.json")))
    base_keys = set(base.keys()) - {"_retired_fact_blocks"}
    head_keys = set(head.keys()) - {"_retired_fact_blocks"}
    retired = retired_set_model_facts(head)
    lost = base_keys - head_keys - retired
    return sorted(lost)


sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ledger_rows  # noqa: E402  (gpu-sim-m3q6: the one definition of "what the ledger contains")
import bytecode_cache  # noqa: E402  (gpu-sim-96uk: cache helpers in their own module, so a plant
#                                       can target THEM while the bound arm observes this
#                                       file's restore path -- the dependency boundary)
import append_only_restore as restore_guard  # noqa: E402  (gpu-sim-e6bf: per-row SHA-256 restore audit + plant lock)

LEDGER_DIR = os.path.join(ROOT, "tests", "fs2y_ledger.d")
LEDGER_JSON = os.path.join(ROOT, "tests", "fs2y_ledger.json")

def ledger_shard_rows(d):
    """The rows one ledger shard declares; None when the file is metadata.

    gpu-sim-89l8: xggi stopped the LOADER parsing metadata shards as rows, but two
    directory readers (tests/test_ledger_dir.py, tests/test_ypdk_verification_field.py)
    still glob tests/fs2y_ledger.d/*.json and treat every file as a roster, so
    tombstones.json made their bound rows unpassable the moment the walk reached them
    (7xo5_ypdk_verification, and the two MAIN RED ids the xggi gate reported). One
    predicate for the loader AND the readers, so a third reader cannot re-open the class:
      - a dict with "name"     -> the bare row itself
      - {"entries": [...]}     -> its entries (a bundle shard)
      - any other dict         -> None (metadata: tombstones.json and friends)
      - a non-dict             -> returned as-is so the caller still reports it
    """
    if isinstance(d, dict):
        if "name" in d:
            return [d]
        if isinstance(d.get("entries"), list):
            return [e for e in d["entries"] if isinstance(e, dict)]
        return None
    return [d]


def load_ledger_entries(root=None):
    """Load ledger entries from tests/fs2y_ledger.d/*.json (preferred) or the json file."""
    r = root or ROOT
    ddir = os.path.join(r, "tests", "fs2y_ledger.d")
    if os.path.isdir(ddir):
        entries = []
        for fn in sorted(os.listdir(ddir)):
            if fn.endswith(".json"):
                try:
                    d = json.load(open(os.path.join(ddir, fn)))
                except (json.JSONDecodeError, OSError):
                    continue
                # A shard is a bare row or an {"entries": [...]} bundle. Anything
                # else is metadata (e.g. tombstones.json, keyed by bead id); parsing
                # it as a row made every replay fail with "ledger row '?': missing
                # 'test' field" once 936e7134 added the br1l tombstone here.
                # gpu-sim-89l8: the predicate is shared with the directory readers.
                rows = ledger_shard_rows(d)
                if rows is not None:
                    entries.extend(rows)
        return entries
    lpath = os.path.join(r, "tests", "fs2y_ledger.json")
    if os.path.exists(lpath):
        return json.load(open(lpath)).get("entries", [])
    return []

def load_ledger_meta(root=None):
    r = root or ROOT
    # u6ih: retired list migrated to tests/fs2y_ledger_meta.json (shards layout).
    mpath = os.path.join(r, "tests", "fs2y_ledger_meta.json")
    if os.path.exists(mpath):
        try:
            return json.load(open(mpath))
        except (json.JSONDecodeError, OSError):
            pass
    lpath = os.path.join(r, "tests", "fs2y_ledger.json")
    if os.path.exists(lpath):
        return json.load(open(lpath))
    return {}

def _ledger_shard_paths(root=None):
    """The paths that ARE ledger rows: tests/fs2y_ledger.d/<name>.json, one level.

    gpu-sim-m3q6: this is the single definition of "what the ledger contains", and
    load_ledger_entries() below is the other half of the same contract. The two used to
    disagree -- the head side listed the directory with os.listdir (FLAT), the base side
    asked git for ls-tree -r (RECURSIVE) -- so a row archived one directory down, as
    gpu-sim-cvr5 step 3 archived als2_fixture_shape under retired/, was invisible to the
    head side and visible to the base side, and the walk reported it as LOST. A row
    either is a ledger row or it is not; it must not depend on which function asks.
    """
    r = root or ROOT
    return os.path.join(r, "tests", "fs2y_ledger.d")


def _is_ledger_row_path(path):
    """True for 'tests/fs2y_ledger.d/<name>.json' and nothing deeper.

    The rule itself lives in scripts/ledger_rows.py, next to the enumerators that must obey
    it, so the checker and any other reader share ONE definition (gpu-sim-m3q6) and the rule
    can be tested without importing this file.
    """
    return ledger_rows.is_row_path(path)


def _base_ledger_ids(base_ref, root=None):
    """Row names in the ledger AT base_ref, enumerated EXACTLY as the head side does.

    u6ih moved the ledger to tests/fs2y_ledger.d/ shards and deleted
    tests/fs2y_ledger.json. The base side of this check kept reading only the
    legacy file, so once u6ih landed the base set was EMPTY and this guard
    could not see a deleted row again -- silently vacuous, which is exactly
    what its own test (test_ledger_unretired_deletion_fails_naming_entry)
    caught. Read the shards at the base ref, and keep the legacy read for
    bases that predate the migration.

    gpu-sim-m3q6: and read only the paths the loader reads. `git ls-tree -r` is
    recursive because the sharded layout is a directory, but the ledger is FLAT
    inside it (plus the retired/ subtree, which holds retirement evidence and is
    not a row set). Filtering through _is_ledger_row_path() is the parity fix.
    """
    r = root or ROOT
    ids = set()
    out = subprocess.run(["git", "-C", r, "ls-tree", "-r", "--name-only", base_ref,
                          "--", "tests/fs2y_ledger.d/"], capture_output=True, text=True)
    for path in (out.stdout or "").split():
        if not _is_ledger_row_path(path):
            continue
        txt = _git_show_root(r, base_ref, path)
        if not txt:
            continue
        try:
            d = json.loads(txt)
        except (ValueError, TypeError):
            continue
        rows = d.get("entries") if isinstance(d, dict) and isinstance(d.get("entries"), list) else [d]
        for e in rows:
            if isinstance(e, dict) and e.get("name"):
                ids.add(e["name"])
    legacy = _git_show_root(r, base_ref, "tests/fs2y_ledger.json")
    if legacy:
        try:
            d = json.loads(legacy)
            ids |= {e.get("name") for e in d.get("entries", []) if e.get("name")}
        except (ValueError, TypeError):
            pass
    return ids


def _git_show_root(root, ref, path):
    out = subprocess.run(["git", "-C", str(root), "show", f"{ref}:{path}"],
                         capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None



def _grandfather_keys_from_src(src):
    i = src.find("POSITIVE_ONLY_GRANDFATHERED = {")
    if i < 0:
        return set()
    depth = 0
    j = i
    while j < len(src):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    try:
        import ast as _ast
        node = _ast.parse(src[i:j + 1] + "\n").body[0]
        return {k.value for k in node.value.keys if isinstance(k, _ast.Constant)}
    except Exception:
        return set()


def check_grandfather_self_service():
    """Refuse a branch that adds a name to POSITIVE_ONLY_GRANDFATHERED while
    a ledger row of that name exists (added or pre-existing)."""
    errors = []
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from resolve_trunk import resolve_trunk as _resolve_trunk
    trunk = _resolve_trunk(ROOT)
    if not trunk:
        return ["grandfather self-service check: cannot resolve trunk (tried main, master); refusing to judge citations"]
    r = subprocess.run(["git", "-C", ROOT, "show", f"{trunk}:scripts/check_append_only.py"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return ["grandfather self-service check: cannot read trunk's checker "
                f"({trunk}:scripts/check_append_only.py): refusing"]
    trunk_keys = _grandfather_keys_from_src(r.stdout)
    cur_keys = _grandfather_keys_from_src(open(os.path.join(ROOT, "scripts", "check_append_only.py")).read())
    added = cur_keys - trunk_keys
    if not added:
        return errors
    # trunk rows (pre-existing)
    trunk_rows = set()
    try:
        rr = subprocess.run(["git", "-C", ROOT, "ls-tree", "-r", "--name-only", trunk, "--", "tests/fs2y_ledger.d/"],
                            capture_output=True, text=True)
        for line in rr.stdout.splitlines():
            trunk_rows.add(os.path.basename(line.strip()).replace(".json", ""))
    except Exception:
        trunk_rows = set()
    # current rows
    existing_rows = set()
    import glob as _g
    for fp in _g.glob(os.path.join(ROOT, "tests", "fs2y_ledger.d", "*.json")):
        existing_rows.add(os.path.basename(fp).replace(".json", ""))
    # rows added or modified on the branch
    r3 = subprocess.run(["git", "-C", ROOT, "diff", "--name-only",
                         f"{trunk}...HEAD", "--", "tests/fs2y_ledger.d/"],
                        capture_output=True, text=True)
    added_rows = set()
    for line in r3.stdout.splitlines():
        added_rows.add(os.path.basename(line.strip()).replace(".json", ""))
    for name in sorted(added):
        # refuse if the grandfathered name has ANY row (pre-existing, added, or
        # converted) -- widened to catch existing-row conversion (item 4).
        if name in existing_rows or name in added_rows or name in trunk_rows:
            errors.append(
                f"ledger row {name!r}: self-service grandfathering refused "
                f"(gpu-sim-zw79) -- the name was added to POSITIVE_ONLY_GRANDFATHERED "
                f"while a ledger row of the same name exists. Discharging "
                f"grandfathered debt requires a real mutation_plant row, not an "
                f"edit to the exemption list. This branch adds the ledger row AND "
                f"the exemption that lets it pass; grandfathering is for debt that "
                f"predates the branch.")
    return errors


def _lost_ledger_message(name, base_ref):
    """Name the directory that was enumerated, the retirement list, and the row.

    gpu-sim-m3q6: the old message said "tests/fs2y_ledger.json lost ledger entry 'x'
    (not retired)" -- a file that has not existed since u6ih migrated the ledger to
    shards, and a claim about retirement that named neither the list it consulted nor
    the id that went missing. The remedy has to be derivable from the output.
    """
    return (f"{LEDGER_DIR} lost ledger entry '{name}' (base {str(base_ref)[:8]}): "
            f"row files are enumerated flat as tests/fs2y_ledger.d/*.json on BOTH "
            f"sides, and retirements come from tests/fs2y_ledger_meta.json, which "
            f"does not list '{name}'")


def check_ledger(base_ref, root=None):
    r = root or ROOT
    base_ids = _base_ledger_ids(base_ref, root=r)
    head_entries = load_ledger_entries(root=r)
    head_ids = {e.get("name") for e in head_entries if e.get("name")}
    retired = retired_set_ledger(load_ledger_meta(root=r))
    lost = base_ids - head_ids - retired
    return sorted(lost)


# ---------- recursion / child-mode handling ----------

def _ancestor_is_checker(pid):
    """Verify via /proc that an ancestor process (pid) is the checker."""
    cur = os.getppid()
    seen = set()
    while cur not in seen:
        seen.add(cur)
        try:
            cmdline = open(f"/proc/{cur}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", "replace")
        except OSError:
            return False
        if cur == pid and CHECKER_NAME in cmdline:
            return True
        try:
            status = open(f"/proc/{cur}/status").read()
        except OSError:
            return False
        ppid = None
        for line in status.splitlines():
            if line.startswith("PPid:"):
                try:
                    ppid = int(line.split()[1])
                except (ValueError, IndexError):
                    ppid = None
        if ppid is None or ppid == cur or ppid <= 1:
            return False
        cur = ppid
    return False


def _child_mode():
    """Enter reduced (collect-only) mode only if a real checker ancestor exists."""
    val = os.environ.get(DEPTH_ENV)
    if not val:
        return False
    try:
        pid = int(val)
    except ValueError:
        return False
    return _ancestor_is_checker(pid)


def _is_checker_file(path, root):
    """Is `path` the append-only checker itself (gpu-sim-sxtg)?

    The mutation's TARGET is the question the self-reference rule can answer: a mutation
    that edits the checker makes a checker-executing test's plant vacuous, while a
    mutation that edits something else leaves that test a legitimate observer.
    """
    if not path:
        return False
    try:
        return os.path.realpath(str(path)) == os.path.realpath(
            os.path.join(str(root), "scripts", CHECKER_NAME))
    except OSError:
        return False


def _module_references_checker(root, rel_path):
    """Does this module MENTION or import the checker (broad, no policy)?"""
    full = os.path.join(root, rel_path)
    if not os.path.exists(full):
        return False
    try:
        src = open(full).read()
    except OSError:
        return False
    if CHECKER_NAME in src or "check_append_only" in src:
        return True
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    # gpu-sim-t108: the FILENAME need not appear as a literal. Two shipped rows build it
    # at runtime -- ("check_append" + "_only.py"), inside os.path.join(...) -- and the
    # text rule above cannot see that, so the module looked clean while it loaded the
    # checker by path. _fold_str() resolves concatenation, constant f-strings and
    # join/format over constants, so assembly is no longer invisible.
    for value in (_fold_str(node) for node in ast.walk(tree)):
        if value is not None and "check_append_only" in value:
            return True
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                if node.module:
                    names.append(node.module)
                names += [a.name for a in node.names]
            for n in names:
                if n and "check_append_only" in n:
                    return True
    return False


def _fold_str(node):
    """Fold a string expression to its value, or None when it is not constant.

    gpu-sim-t108: the self-reference rule used to look for the checker's FILENAME as a
    literal, so `("check_append" + "_only.py")` -- measured in
    tests/test_94pp_read_only_integration.py and load-bearing for two shipped rows --
    assembled the name at runtime and the module looked clean. Concatenation, constant
    f-strings, str.join over constants and os.path.join over constants are all folded
    here, so assembly is not a spelling the rule cannot see.
    """
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _fold_str(node.left), _fold_str(node.right)
        if left is None or right is None:
            return None
        return left + right
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            else:
                return None            # an f-string with a substitution is not constant
        return "".join(parts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "join" and node.args:
            seq = node.args[0]
            if isinstance(seq, (ast.List, ast.Tuple)):
                items = [_fold_str(e) for e in seq.elts]
                if items and all(i is not None for i in items):
                    return str(node.func.value.value if isinstance(node.func.value, ast.Constant)
                               else "").join(items)
        if node.func.attr == "join":       # os.path.join("a", "b")
            items = [_fold_str(a) for a in node.args]
            if items and all(i is not None for i in items):
                return os.path.join(*items)
        if node.func.attr == "format" and isinstance(node.func.value, ast.Constant) \
                and isinstance(node.func.value.value, str) and not node.args \
                and not node.keywords:
            return node.func.value.value
    return None


def _module_execs_checker(root, rel_path):
    """Does this module RUN the checker as a program (gpu-sim-sxtg)?

    The self-reference rule keys on EXECUTION, not on a mention or an import.  A test
    that runs the checker builds a path or a command for it, so the checker's FILENAME
    appears in a string; mutating the checker then makes the test's verdict a property of
    the mutated program rather than of the product.  A test that IMPORTS the checker and
    calls a function in-process is a unit test OF the checker -- tests/test_yy6o_guard is
    exactly that shape (it loads the module by path and asserts _is_integration_tree()),
    and mutating the checker there is the ordinary mutation-testing pattern.  Refusing on
    a mere mention made the bindable set for any bead about the checker, its fixtures or
    its dependencies EMPTY by construction, which is what this bead fixes.

    The distinction is made on the AST, not on a spelling: loading the module object
    (importlib.spec_from_file_location + exec_module) is an IMPORT even when the path is
    written out; handing the path to a subprocess/exec call is an EXECUTION.  A filename
    literal that no in-process load explains is treated as EXECUTION when the module can
    spawn a process at all (the command's argument is often a variable, so the literal
    cannot be tied to the call directly), and as a fixture/assertion when it cannot.
    Docstrings are prose, not commands.  Every remaining ambiguity is settled by refusing
    and naming the rule in the refusal.
    """
    full = os.path.join(root, rel_path)
    if not os.path.exists(full):
        return False
    try:
        src = open(full).read()
    except OSError:
        return False
    try:
        tree = ast.parse(src)
    except SyntaxError:
        # Unparseable: fall back to the conservative text rule.
        return CHECKER_NAME in src

    # A DOCSTRING is prose, not a command: the module that documents this rule names
    # the checker in its own docstring, and so do several tests.
    doc_ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) \
                    and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                doc_ids.add(id(body[0].value))
    folded = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and id(node) in doc_ids:
            continue
        value = _fold_str(node)
        if value is not None:
            folded.add(value)
    file_consts = {v for v in folded if CHECKER_NAME in v}
    loaded, loaded_names, exec_seen, spawns = set(), set(), False, False
    # t108: fold through SIMPLE module-level bindings. tests/test_yy6o_integration_guard.py
    # writes `SCRIPT = ROOT / "scripts" / ("check_append" + "_only.py")` and passes SCRIPT
    # to spec_from_file_location, so the load's argument is a NAME and the folded path
    # would otherwise look like an unexplained filename (i.e. an execution) the moment the
    # concatenation became visible. One level of constant propagation keeps the
    # import-vs-execute distinction on the AST instead of on a spelling.
    # t108: which NAMES denote the checker. `SCRIPT = ROOT / "scripts" / ("check_append"
    # + "_only.py")` cannot be folded (ROOT is not constant) but it unmistakably denotes
    # the checker, and yy6o hands that name to spec_from_file_location -- an in-process
    # load. Tracking names keeps the import-vs-execute distinction on the AST instead of
    # on a spelling, which is what this rule has always promised.
    def _mentions_checker(node):
        for sub in ast.walk(node):
            value = _fold_str(sub)
            if value is not None and "check_append_only" in value:
                return True
        return False
    bound, bound_frags = set(), {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = getattr(node, "value", None)
            if value is None or not _mentions_checker(value):
                continue
            frags = {v for sub in ast.walk(value) for v in [_fold_str(sub)]
                     if v is not None and "check_append_only" in v}
            for t in targets:
                if isinstance(t, ast.Name):
                    bound.add(t.id)
                    bound_frags.setdefault(t.id, set()).update(frags)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        fname = ""
        if isinstance(func, ast.Name):
            fname = func.id
        elif isinstance(func, ast.Attribute):
            fname = func.attr
        args = node.args + [kw.value for kw in node.keywords]
        pieces = [value for arg in args for sub in ast.walk(arg)
                  for value in [_fold_str(sub)]
                  if value is not None and "check_append_only" in value]
        names = {arg.id for arg in args if isinstance(arg, ast.Name)} & bound
        inner = pieces
        if fname == "spec_from_file_location":
            # Loading the MODULE OBJECT by path: an import, even with the path written
            # out (tests/test_yy6o_integration_guard.py and the probes in
            # tests/test_append_only.py do exactly this).
            loaded.update(inner)
            # a NAME bound to a checker expression that is handed to the loader is a
            # load, so the fragments inside its definition are explained, not evidence
            loaded_names.update(names)
            for n in names:
                loaded.update(bound_frags.get(n, ()))
        elif fname in ("exec", "eval", "compile", "system", "run", "Popen",
                       "check_call", "check_output") and (inner or names):
            exec_seen = True
        if fname in ("run", "Popen", "check_call", "check_output", "system", "call",
                     "spawnl", "spawnv", "execv", "execvp", "execl"):
            spawns = True
    if exec_seen:
        return True
    # A FILENAME literal that no in-process load explains AND a process-spawning call
    # somewhere in the module is a command for the checker: fail closed and treat it as
    # execution (the call's argument is often a variable, so the literal cannot be tied
    # to the call directly -- tests/test_append_only.py is that shape).  A module with no
    # process API at all cannot run the checker, so a path literal there is an assertion
    # or a fixture (tests/test_sxtg_self_reference_rule.py is that shape).
    # A checker fragment the AST cannot attribute to an in-process load, in a module that
    # can spawn a process: fail closed (the command's argument is often a variable).
    unloaded_names = bound - loaded_names
    return bool((file_consts - loaded) or unloaded_names) and spawns
    loads_in_process = False

    def _names_checker(node):
        for arg in node.args + [kw.value for kw in node.keywords]:
            for sub in ast.walk(arg):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) \
                        and "check_append_only" in sub.value:
                    return True
        return False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        fname = ""
        if isinstance(func, ast.Name):
            fname = func.id
        elif isinstance(func, ast.Attribute):
            fname = func.attr
        if fname in ("exec", "eval", "compile", "system", "run", "Popen",
                     "check_call", "check_output") and _names_checker(node):
            return True
        if fname == "spec_from_file_location" and _names_checker(node):
            loads_in_process = True
    if loads_in_process:
        return False
    return CHECKER_NAME in src


# ---------- ledger node id normalization ----------

def _normalize_ledger_node(node):
    node = node.strip()
    if "::" in node:
        return node, None
    parts = node.split(".")
    if len(parts) < 2 or len(parts) > 3:
        return None, f"unparseable node id {node!r}"
    module = parts[0]
    path = f"tests/{module}.py"
    if len(parts) == 2:
        method = parts[1]
        return f"{path}::{method}", None
    cls = parts[1]
    method = parts[2]
    return f"{path}::{cls}::{method}", None


def _load_mutations(root):
    reg_path = os.path.join(root, "scripts", "fs2y_mutations.py")
    if not os.path.exists(reg_path):
        return None, "scripts/fs2y_mutations.py: MISSING (registry required for ledger validation)"
    try:
        import importlib.util as _ils
        _spec = _ils.spec_from_file_location("fs2y_mutations_check", reg_path)
        _mod = _ils.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _mutations = getattr(_mod, "MUTATIONS", None)
        if not isinstance(_mutations, dict):
            return None, "scripts/fs2y_mutations.py: MUTATIONS missing or not a dict"
        _mfns = getattr(_mod, "MUTATION_FUNCTIONS", {}) or {}
        return (_mutations, _mfns), None
    except Exception as e:
        return None, f"scripts/fs2y_mutations.py: import failed: {e}"


def _dirty_paths(root) -> set:
    """Every path `git status` reports (tracked-modified AND untracked).

    -uall so a file created inside an untracked DIRECTORY still appears -- a
    write-then-raise applier can create one, and `git diff --name-only` cannot
    see it at all. Status columns are stripped here: the caller feeds these paths
    to `git checkout --`, which needs a path, not a porcelain line.
    """
    r = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "-uall"],
                       capture_output=True, text=True)
    out = set()
    for ln in r.stdout.splitlines():
        if not ln.strip():
            continue
        path = ln[3:]
        if " -> " in path:            # renames: "R  old -> new"
            path = path.split(" -> ", 1)[1]
        out.add(path.strip().strip('"'))
    return out


_BATCH_IDS = {}
def _collect_all_node_ids(root, entries):
    """One `pytest --collect-only` for every module the ledger names.

    Returns the set of fully-qualified node ids pytest collected, or None when
    the batch run cannot answer (collect error), in which case the caller does
    the per-row form and keeps the per-row error message.
    """
    key = root
    if key in _BATCH_IDS:
        return _BATCH_IDS[key]
    files = []
    for e in entries:
        node = e.get("test") or ""
        if not node:
            continue
        # Rows come in two spellings: path form (tests/x.py::C::t) and the old
        # dotted form (test_x.C.t). Normalize exactly as the per-row walk does,
        # or the batch silently resolves only the newer half of the ledger
        # (measured: 18 of 80 rows before this).
        target, err = _normalize_ledger_node(node)
        if err:
            continue
        f = target.split("::")[0]
        if f and os.path.exists(os.path.join(root, f)) and f not in files:
            files.append(f)
    ids = None
    if files and not os.path.exists(os.path.join(root, "libfakegpu.so")):
        # conftest's freshness guard refuses ANY pytest run in a tree without the
        # built lib (rc=3, measured), and resolve-only mode skips the mutation
        # block whose restore step is what used to build it. Build once, on the
        # same pattern, instead of failing every row with an infrastructure error.
        # gpu-sim-avpk: the build writes the tree, so it takes the per-tree lock
        # wrapper (e6bf) like every other child command, not a bare subprocess.run.
        _make = _run_pytest(["make"], root, 300, None)
        if _make.returncode == 124:
            raise subprocess.TimeoutExpired(["make"], 300)
    if files:
        # gpu-sim-avpk: batch collect-only is a whole-tree pytest subprocess; it
        # runs through the per-tree lock wrapper (e6bf), never a bare subprocess.run.
        r = _run_pytest(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", *files],
            root, max(COLLECT_ONLY_TIMEOUT, 120), _child_env())
        if r is not None and r.returncode == 0:
            ids = set()
            for line in ((r.stdout or "") + (r.stderr or "")).splitlines():
                line = line.strip()
                if "::" in line and not line.startswith("="):
                    # gpu-sim-mi5v: take the WHOLE line. `pytest --collect-only
                    # -q` prints one node id per line, and a parametrized id can
                    # contain a space: 'tests/test_ok.py::test_p[a b]'. Splitting
                    # on ' ' truncated it to '...::test_p[a', which resolve-only
                    # mode then reported as unresolvable while the per-row walk
                    # (which passes the node id as an argv element, spaces
                    # intact) resolved it fine. That made the cheap mode a
                    # DIFFERENT check, which is the 0fr1/nfxi disease this file
                    # exists to prevent. The batch result is only trusted for a
                    # successful collect, so the fallback cannot mask this.
                    ids.add(line)
    _BATCH_IDS[key] = ids
    return ids


def verification_tally(entries, exempt_rows) -> str:
    """Compute the declared-verification census line (gpu-sim-3qu3 / vkbf).

    entries: list of ledger row dicts. exempt_rows: a set/mapping of row names
    that are in EXEMPT_ROWS. Returns the exact line. This is a census of each
    row's DECLARED `verification` field, NOT a count of plants that ran or were
    verified to bite (gpu-sim-vkbf): wording that cannot be read as a pass rate.
    """
    exempt_names = set(exempt_rows)
    n_plant = sum(1 for e in entries if e.get("verification") == "mutation_plant")
    n_pos = sum(1 for e in entries if e.get("verification") == "positive_only")
    n_collect = sum(1 for e in entries if e.get("verification") == "collect_only")
    n_exempt = sum(1 for e in entries if e.get("name") in exempt_names)
    return (f"verification declared: mutation_plant {n_plant}/{len(entries)}, "
            f"positive_only {n_pos}, collect_only {n_collect}, exempt {n_exempt}")


def check_ledger_test_ids(root, only_rows=None, resolve_only=False):




    """Resolve every ledger row's test node; fail closed on resolution errors,
    missing registry, unregistered mutation, self-reference, or vacuous test."""
    # gpu-sim-e6bf: this walk owns its abort flag. A prior walk in the same
    # interpreter (another test, or a retry after a restore failure) must never
    # suppress validation of a fresh tree -- the rows below still have to fail
    # closed on their own.
    _RESTORE_STATE["abort"] = None
    ddir = os.path.join(root, "tests", "fs2y_ledger.d")
    ledger_path = os.path.join(root, "tests", "fs2y_ledger.json")
    if not os.path.isdir(ddir) and not os.path.exists(ledger_path):
        return []
    entries = load_ledger_entries(root)

    reg, reg_err = _load_mutations(root)
    if reg_err:
        return [reg_err]
    mutations, mfns = reg

    # gpu-sim-mi5v: `replay=False` skips ONLY the mutation apply/run/restore
    # block below (one pytest run per ledger row, twice: mutated + restored).
    # Every registry, verification-strength, node-resolution and
    # self-reference assertion still runs, so a plant that names a nonexistent
    # node is still caught. The gate runs the default (replay=True).
    # gpu-sim-mi5v: `only_rows` restricts the EXPENSIVE per-row work (collect-only,
    # positive run, mutation apply/run/restore) to the named rows. Every cheap
    # validation -- registry membership, verification strength, doc-only/positive-
    # only rules -- still runs for every row, so a plant cannot hide behind the
    # filter. tests/test_append_only.py uses it with the row it just planted.
    child = _child_mode()
    if not child and not os.path.exists(os.path.join(root, "libfakegpu.so")):
        # A tree with no built lib fails EVERY pytest run at conftest's freshness
        # guard (rc=3). Measured: in a fresh worktree the mutated run then looked
        # like it had "bitten" and the restored run passed, so a VACUOUS plant
        # came out green. Build once, before the walk, and the walk sees tests.
        # gpu-sim-avpk: the initial build takes the per-tree lock wrapper (e6bf).
        _make = _run_pytest(["make"], root, 300, None)
        if _make.returncode == 124:
            raise subprocess.TimeoutExpired(["make"], 300)
    _batch_ids = None
    errors = []
    seen = set()
    for entry in entries:
        if _RESTORE_STATE["abort"]:
            break
        _leftover = restore_guard.outstanding_plant(root)
        if _leftover is not None:
            errors.append(
                f"ledger row {entry.get('name', '?')!r}: leftover plant from row "
                f"{_leftover.get('row')!r} is still outstanding -- refusing to run an "
                f"unrelated row on a mutated tree ({restore_guard.state_summary(_leftover)}); "
                f"repair that row's restore integrity before walking on (gpu-sim-e6bf)")
            _RESTORE_STATE["abort"] = _leftover.get("row") or "<unknown>"
            break
        name = entry.get("name", "?")
        node = entry.get("test")
        state = entry.get("state", "passing")
        mutation = entry.get("mutation")

        # registry check for non-pending rows
        if state != "pending" and mutation and mutation not in ("n/a", "doc-only"):
            if mutation not in mutations:
                errors.append(f"ledger row {name!r}: mutation {mutation!r} not in registry")
                continue

        # ypdk: verification strength validation
        verification = entry.get("verification", "positive_only")
        if verification not in ("mutation_plant", "positive_only", "collect_only"):
            errors.append(f"ledger row {name!r}: invalid verification strength {verification!r}")
            continue
        if verification == "mutation_plant":
            if not (mutation and mutation in mfns):
                errors.append(f"ledger row {name!r}: claims mutation_plant but has no registered mutation function")
                continue

        if not node:
            errors.append(f"ledger row {name!r}: missing 'test' field")
            continue
        if only_rows is not None and name not in only_rows:
            continue
        if node == "doc-only":
            # gpu-sim-xm7v: the harness's sanctioned no-test row (scripts/fs2y_ledger.py:
            # "doc-only beads (no liveness test) use the sentinel 'doc-only' and skip
            # module resolution entirely"), and the product guard
            # tests/test_ledger_node_ids.py already skips this same sentinel. Without
            # this skip the two ledger guards disagree -- the product guard passes the
            # row and this resolver fails it as "unparseable node id 'doc-only'" -- so a
            # doc-only bead can never land.
            #
            # The sentinel is a SHAPE, not an escape hatch (gpu-sim-xm7v rework): a
            # row with no bound test cannot carry a plant, and a row naming a
            # registered mutation would otherwise skip the 55sb rules below. Enforce
            # the shape BEFORE skipping, so the bad shape is refused rather than
            # fail-opened.
            if mutation not in ("n/a", "doc-only"):
                errors.append(
                    f"ledger row {name!r}: test 'doc-only' but mutation {mutation!r}; "
                    f"a row with no bound test cannot carry a registered mutation")
                continue
            if verification != "positive_only":
                errors.append(
                    f"ledger row {name!r}: test 'doc-only' requires verification "
                    f"'positive_only' (got {verification!r}); there is no plant "
                    f"to run")
                continue
            if not str(entry.get("exempt_reason") or "").strip():
                errors.append(
                    f"ledger row {name!r}: test 'doc-only' requires a non-empty "
                    f"exempt_reason saying why no liveness test exists")
                continue
            continue
        target, err = _normalize_ledger_node(node)
        if err:
            errors.append(f"ledger row {name!r}: {err}")
            continue

        # self-reference refusal: a MUTATION may not edit the file whose behaviour the
        # bound test is observing.  The question is what the MUTATION touches, not what
        # the TEST touches (gpu-sim-sxtg): every test that can observe a change to the
        # checker must either run it or import it, so refusing on the test alone made the
        # set of bindable tests EMPTY by construction for any bead about the checker, its
        # fixtures, or its dependencies -- and such a bead could then never be closed by
        # land ("pending (none)").  When the mutation has a registered apply function the
        # mutated path is known at plant time, so the refusal is made THERE; without one
        # there is nothing to inspect and the refusal stays here (fail closed).
        # Only EXECUTION counts (see _module_execs_checker): an in-process import that
        # calls the checker's functions is a unit test OF the checker, and mutating the
        # checker there is the ordinary mutation-testing pattern.
        module_file = target.split("::")[0]
        _references_checker = _module_execs_checker(root, module_file)
        _mutation_has_fn = bool(mutation and mutation in mfns)
        if _references_checker and not _mutation_has_fn:
            errors.append(
                f"ledger row {name!r}: target {target!r} is self-referential "
                f"(imports or execs {CHECKER_NAME}) and its mutation {mutation!r} has no "
                f"registered function, so the mutated path cannot be inspected; a ledger "
                f"row must name a PRODUCT test whose mutation edits something else "
                f"(gpu-sim-sxtg)")
            continue

        if resolve_only:
            # gpu-sim-mi5v: resolution is a property of the WHOLE ledger, but
            # paying one pytest process per row (80 rows) is what made this
            # walk cost minutes. Collect every target module once, up front,
            # then answer each row by membership. The verdicts are the same
            # because both forms ask pytest the same question -- and if the
            # batch collect fails (a plant pointing at a broken module) we
            # fall back to the per-row form so the error stays per-row.
            if _batch_ids is None:
                _batch_ids = _collect_all_node_ids(root, entries)
            if _batch_ids is not None:
                if target not in _batch_ids:
                    errors.append(f"ledger row {name!r}: node {target!r} does not resolve")
                continue
        positive_done = False
        exempt = name in EXEMPT_ROWS
        # gpu-sim-55sb: an assertion that cannot fail is not evidence.
        #   - mutation 'n/a' is refused outright for non-doc rows; 'doc-only' is the
        #     only sanctioned no-mutation value and is derived from the bound path
        #   - verification 'positive_only' is refused for a row binding real code
        # Rows that landed before this rule are named in POSITIVE_ONLY_GRANDFATHERED.
        grandfathered = name in POSITIVE_ONLY_GRANDFATHERED
        if mutation == "doc-only" and not _binds_only_docs(root, target):
            errors.append(
                f"ledger row {name!r}: mutation 'doc-only' but the row binds {target!r}, "
                f"which is not documentation; 'doc-only' is derived from the bound path, "
                f"not declared (gpu-sim-55sb)")
            continue
        if mutation == "n/a" and not exempt and not grandfathered:
            errors.append(
                f"ledger row {name!r}: mutation 'n/a' is refused (gpu-sim-55sb) -- a row that "
                f"cannot fail is not evidence. Give it a registry mutation, use 'doc-only' if it "
                f"binds only documentation, or record an exempt_reason. An existing positive-only "
                f"row is grandfathered only by naming it in POSITIVE_ONLY_GRANDFATHERED with the "
                f"bead that owns the debt.")
            continue
        if (entry.get("verification") == "positive_only" and not exempt
                and not grandfathered and mutation != "doc-only"):
            errors.append(
                f"ledger row {name!r}: verification 'positive_only' is refused for a row binding "
                f"non-doc code (gpu-sim-55sb) -- record the mutation that makes the bound test "
                f"fail and set verification 'mutation_plant', or explain why the row cannot fail")
            continue
        # mutation-derived plant: apply mutation, run target (expect fail),
        # restore, run target (expect pass). Only when a function exists.
        if (not child and not resolve_only and not exempt and mutation
                and mutation not in ("n/a", "doc-only") and mutation in mfns):
            apply_fn = mfns[mutation]
            # Snapshot what was ALREADY dirty so the restore below can never
            # discard real work; an applier may write a file and only then
            # raise, or mutate more than the single path it returns, and either
            # way a leaked change poisons every later row (gpu-sim-3v6d.3).
            pre_dirty = _dirty_paths(root)
            _plant_lock = restore_guard.acquire_tree_lock(
                root, row=name, shard=os.environ.get("APPENDONLY_SHARD", "?"))
            _plant_record = None
            _restore_result = None
            _restore_note = ""
            _restore_failed = False
            restore_guard.mark_applying(
                root, name, os.environ.get("APPENDONLY_SHARD", "?"), mutation)
            backup = mutated_path = None
            try:
                backup, mutated_path = apply_fn(root)
                _APPLIED_MUTATIONS.append((backup, mutated_path))
                _plant_record = restore_guard.record_plant(
                    root, name, os.environ.get("APPENDONLY_SHARD", "?"), mutation,
                    backup, mutated_path)
                # gpu-sim-96uk: say the mutation's byte length OUT LOUD. A same-length
                # mutation is the one shape whose stale .pyc can serve MUTATED code to the
                # restored run, so it must be visible in the row output rather than lucky.
                _len_note = _mutation_length_note(backup, mutated_path)
                if _len_note:
                    print("row %s: %s" % (name, _len_note), flush=True)
                # gpu-sim-sxtg: the self-reference rule is about what the MUTATION
                # edits.  A bound test that observes the checker is legitimate when the
                # mutation edits something else (the checker's dependency, say): the
                # failure then arrives as the test's own assertion.  Editing the checker
                # itself is the vacuous case the rule exists for, and it is refused HERE,
                # where the mutated path is known.
                if (name in SELF_REFERENCE_EXEMPT and _references_checker
                        and _is_checker_file(mutated_path, root)):
                    # t108's auditable door: only the structural refusal is waived, the
                    # plant below still runs and still has to fail by assertion.
                    print(f"row {name}: self-reference refusal waived "
                          f"(gpu-sim-t108 auditable door): "
                          f"{SELF_REFERENCE_EXEMPT[name]}", flush=True)
                    _references_checker = False  # keep the refusal block below intact
                if _references_checker and _is_checker_file(mutated_path, root):
                    errors.append(
                        f"ledger row {name!r}: target {target!r} is self-referential: the "
                        f"mutation {mutation!r} edits {CHECKER_NAME} itself, the file whose "
                        f"behaviour the bound test observes. A mutation may not edit the "
                        f"file it is testing -- it makes the plant vacuous (gpu-sim-sxtg). "
                        f"The mutation span was:\n{mutation_diff(backup, mutated_path)}")
                    continue
                # gpu-sim-vuoq (requirement 1): require the mutated target to be
                # COLLECTED before reading anything into a failing run.  A
                # syntax-breaking mutation "fails" every test it never loads.
                mdiff = mutation_diff(backup, mutated_path)
                # gpu-sim-hc4w: answer the SYNTAX question locally first. The pytest collection below
                # is still the net for import-time errors, but it can be taken away by the host (SIGBUS,
                # timeout) and then reports nothing -- the row fell through to the mutated RUN and the
                # refusal arrived as a different sentence, which made the vuoq arm a coin flip.
                unparseable = syntax_error(mutated_path)
                if not unparseable:
                    rcol = _run_pytest(
                        [sys.executable, "-m", "pytest", "--collect-only", "-q", target],
                        root, ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT),
                        _child_env(no_bytecode=True))
                    unparseable = collection_failure(rcol)
                if unparseable:
                    errors.append(
                        f"ledger row {name!r}: mutation left the test module unparseable: "
                        f"{unparseable} (mutation {mutation!r}, bound target {target!r}) -- a "
                        f"plant must fail as a TEST OUTCOME, not as a collection/import error, "
                        f"so this row says NOTHING about the rule it was meant to blind "
                        f"(gpu-sim-vuoq). The mutation span was:\n{mdiff}")
                    continue
                rmut = _run_pytest(
                    [sys.executable, "-m", "pytest", "-q", target],
                    root, ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT), _child_env(no_bytecode=True))
                # gpu-sim-p3cu B3: the MUTATION run's negative rc used to fall through to
                # non_assertion_failure(), which does not know signals -- so a run killed by SIGBUS
                # printed "plant ... bit", a coverage certificate produced by a run that never
                # executed the test. Classify it the same way as the post-restore run: one serial
                # retry, then DEFER (or FAIL when the pressure is this repo's own leak).
                msig = -rmut.returncode if rmut.returncode < 0 else 0
                if msig in INFRA_SIGNALS:
                    rmut2 = _run_pytest(
                        [sys.executable, "-m", "pytest", "-q", target],
                        root, ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT),
                        _child_env(no_bytecode=True))
                    msig2 = -rmut2.returncode if rmut2.returncode < 0 else 0
                    if msig2 in INFRA_SIGNALS:
                        st = _shm_state()
                        if st["stale"]:
                            errors.append(
                                f"ledger row {name!r}: the MUTATION run was killed by "
                                f"{signal_name(msig2)} twice AND this repo's own leaked segments "
                                f"are holding /dev/shm (gpu-sim-64tp) -- the plant says NOTHING "
                                f"about {mutation!r}. Clean up with: python3 "
                                f"scripts/check_shm_leaks.py --reap. Measured: {_shm_summary(st)}")
                            continue
                        DEFERRED_ROWS.append(
                            f"{name} (mutation run {signal_name(msig2)} twice)")
                        print(f"  DEFERRED row {name}: the MUTATION run was killed by "
                              f"{signal_name(msig2)} twice -- the plant never executed, so it is "
                              f"not coverage (gpu-sim-p3cu B3). Measured: {_shm_summary(st)}",
                              flush=True)
                        continue
                    rmut = rmut2
                if rmut.returncode == 124:
                    errors.append(
                        f"ledger row {name!r}: TIMEOUT (infrastructure, not a ledger defect) -- "
                        f"mutation run for {target!r} exceeded "
                        f"{ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT)}s; this row says NOTHING "
                        f"about whether the plant bites")
                    continue
                if rmut.returncode == 3:
                    errors.append(
                        f"ledger row {name!r}: mutation run ended in a pytest INTERNALERROR "
                        f"(rc=3); that is infrastructure, not a plant that bit -- the row "
                        f"says NOTHING about {mutation!r}")
                    continue
                if rmut.returncode == 0:
                    errors.append(f"ledger row {name!r}: mutation {mutation!r} did not fail (rc=0)")
                    continue
                wrong_kind = non_assertion_failure(rmut)
                if wrong_kind:
                    errors.append(
                        f"ledger row {name!r}: mutation {mutation!r} failed as {wrong_kind}, "
                        f"not as a test outcome for {target!r}; that certifies nothing about the "
                        f"rule it was meant to blind (gpu-sim-vuoq). The mutation span was:\n{mdiff}")
                    continue
            except subprocess.TimeoutExpired:
                _restore_one(backup, mutated_path)
                _APPLIED_MUTATIONS[:] = [m for m in _APPLIED_MUTATIONS if m[1] != mutated_path]
                errors.append(f"ledger row {name!r}: mutation {mutation!r} timed out")
                continue
            finally:
                _restore_one(backup, mutated_path)
                _restore_result = _LAST_RESTORE
                _finish_restore = restore_guard.finish_restore(
                    root, name, os.environ.get("APPENDONLY_SHARD", "?"), mutation,
                    mutated_path, _restore_result, _plant_record)
                if _finish_restore is not None:
                    _restore_note = _finish_restore.get("summary") or ""
                    if not _finish_restore.get("ok"):
                        errors.append(_finish_restore.get("message") or
                                      f"ledger row {name!r}: restore integrity failure")
                        _RESTORE_STATE["abort"] = name
                        _restore_failed = True
                _APPLIED_MUTATIONS[:] = [m for m in _APPLIED_MUTATIONS if m[1] != mutated_path]
                # Anything ELSE this row made dirty is residue: restore it.
                # Only paths clean before the row are touched, so pre-existing
                # uncommitted work is never destroyed.
                for _p in sorted(_dirty_paths(root) - pre_dirty):
                    if restore_guard.is_audit_path(root, _p):
                        continue
                    rc_ = subprocess.run(["git", "-C", str(root), "checkout", "--", _p],
                                         capture_output=True, text=True)
                    if rc_.returncode != 0:
                        # untracked path (a raising applier can create one): no
                        # HEAD version exists, so removing it IS the restore
                        _fp = os.path.join(str(root), _p)
                        if os.path.exists(_fp):
                            try:
                                os.remove(_fp)
                            except OSError:
                                pass
                _residue = sorted(
                    _p for _p in (_dirty_paths(root) - pre_dirty)
                    if not restore_guard.is_audit_path(root, _p))
                if _residue:
                    errors.append(
                        f"ledger row {name!r}: restore integrity failure: residue "
                        f"left after restore: {_residue} (gpu-sim-e6bf)")
                    _RESTORE_STATE["abort"] = name
                    _restore_failed = True
                # rebuild if a compiled source was restored (C-source mutations)
                # gpu-sim-avpk: already inside _plant_lock (acquired above), so
                # this rebuild needs no second wrapper acquisition.
                subprocess.run(["make"], cwd=root, capture_output=True, text=True, timeout=300)
                restore_guard.release_tree_lock(_plant_lock)
            if _restore_failed:
                continue
            rrest = _run_pytest(
                [sys.executable, "-m", "pytest", "-q", target],
                root, ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT), _child_env())
            if rrest.returncode == 124:
                errors.append(
                    f"ledger row {name!r}: TIMEOUT (infrastructure, not a ledger defect) -- "
                    f"post-restore run for {target!r} exceeded "
                    f"{ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT)}s; the restore itself still ran")
                continue
            # gpu-sim-p3cu: a NEGATIVE rc is not a verdict about the branch -- it means the child
            # was killed by a signal.  Measured on 2026-11-30: every ledger row's post-restore run
            # reported "restored target did not pass (rc=-7)" while the box sat at 18 GiB of 30 GiB
            # used, and the same tip's real measurement jobs had just finished exit 0.  Reporting
            # that as a row failure turns memory pressure into a branch defect, which is the class
            # of error this repo keeps paying for.
            sig = -rrest.returncode if rrest.returncode < 0 else 0
            if sig in INFRA_SIGNALS:
                # One serial retry: a transient page-cache/OOM kill usually clears immediately.
                rretry = _run_pytest(
                    [sys.executable, "-m", "pytest", "-q", target],
                    root, ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT), _child_env())
                sig2 = -rretry.returncode if rretry.returncode < 0 else 0
                if _retry_outcome(sig, rretry.returncode) == "deferred":
                    # B1: MEASURE before blaming. This repo's own leaked segments are a repo
                    # defect, so they FAIL the row and are named; only a box state this repo does
                    # not own is deferrable.
                    st = _shm_state()
                    if st["stale"]:
                        # gpu-sim-64tp: this repo's own dead-owner leak, named by the helper.
                        errors.append(_repo_leak_deferral_error(name, sig, st))
                        continue
                    DEFERRED_ROWS.append(f"{name} ({signal_name(sig2)} twice)")
                    print(f"  DEFERRED row {name}: killed by {signal_name(sig2)} on both the "
                          f"post-restore run and the serial retry -- NOT judged (gpu-sim-p3cu). "
                          f"Measured at deferral time: {_shm_summary(st)}", flush=True)
                    continue
                # B2: the retry's SUCCESS path was dead code -- a retry that PASSED left rrest
                # pointing at the killed run, so the row was still reported
                # 'restored target did not pass (rc=-7)'. The verdict now comes from
                # _retry_outcome(), which is unit-tested for all three cases, and rrest is always
                # the run whose verdict is being used.
                if _retry_outcome(sig, rretry.returncode) == "pass":
                    print(f"  note: row {name} was killed by {signal_name(sig)} on the first "
                          f"post-restore run; the serial retry PASSED -- the row is judged on the "
                          f"retry (gpu-sim-p3cu B2)", flush=True)
                else:
                    print(f"  note: row {name} was killed by {signal_name(sig)} on the first "
                          f"post-restore run; the serial retry returned {rretry.returncode} -- the "
                          f"retry's verdict is used", flush=True)
                rrest = rretry
            if rrest.returncode != 0:
                errors.append(
                    f"ledger row {name!r}: restored target did not pass (rc={rrest.returncode}); "
                    f"restore was byte-identical ({_restore_note})")
                continue
            if mdiff:
                print(f"  plant {name} ({mutation}) bit; replaced span:\n{mdiff}", flush=True)
            positive_done = True

        if target in seen:
            continue
        seen.add(target)

        # collect-only resolution
        # gpu-sim-94pp: a load timeout here used to surface as a bare Command repr inside the
        # generic "ledger test-id resolution: {e}" handler, so "the plant was refused" and "the
        # machine was slow" arrived as the same sentence.
        # gpu-sim-avpk: per-row collect-only is a whole-tree pytest subprocess;
        # route it through the per-tree lock wrapper (e6bf) instead of a bare
        # subprocess.run, so a concurrent plant cannot be observed by it.
        r = _run_pytest(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", target],
            root, ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT), _child_env())
        if r.returncode == 124:
            errors.append(
                f"ledger row {name!r}: TIMEOUT (infrastructure, not a ledger defect) -- "
                f"collect-only for {target!r} exceeded {ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT)}s")
            continue
        out = (r.stdout or "") + (r.stderr or "")
        collected = 0
        for line in out.splitlines():
            if "test" in line.lower() and "::" in line:
                collected += 1
        if collected == 0:
            import re
            m = re.search(r"(\d+)\s+test", out)
            if m:
                collected = int(m.group(1))
        if r.returncode != 0:
            errors.append(f"ledger row {name!r}: node {target!r} does not resolve (rc={r.returncode})")
            continue
        if collected < 1:
            errors.append(f"ledger row {name!r}: node {target!r} collects 0 tests")
            continue

        if (not child and exempt):
            print(f"replay skipped (exempt): {name} -- {EXEMPT_ROWS[name]}")
        # positive execution (top-level only; children skip to avoid recursion)
        if (not child and not resolve_only and not positive_done and not exempt):
            rrun = _run_pytest(
                [sys.executable, "-m", "pytest", "-q", target],
                root, ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT), _child_env())
            if rrun.returncode == 124:
                errors.append(
                    f"ledger row {name!r}: TIMEOUT (infrastructure, not a ledger defect) -- "
                    f"positive run for {target!r} exceeded "
                    f"{ROW_TIMEOUTS.get(name, COLLECT_ONLY_TIMEOUT)}s")
                continue
            if rrun.returncode != 0:
                errors.append(f"ledger row {name!r}: positive {target!r} did not pass (rc={rrun.returncode})")
                continue
    # ypdk: print the declared-verification census so the coverage gap is visible on
    # every run (gpu-sim-vkbf: declared fields, not a verified-plant pass rate).
    if not child:
        print(verification_tally(entries, EXEMPT_ROWS))
    # Loud on every clean run: the grandfathered positive-only rows are debt, and a
    # silent pass would be the very defect this bead exists to remove.
    if not child and not errors and POSITIVE_ONLY_GRANDFATHERED:
        print(f"note: {len(POSITIVE_ONLY_GRANDFATHERED)} positive-only ledger rows "
              f"grandfathered (gpu-sim-55sb) -- they bind product tests with no mutation:")
        for _k, _v in sorted(POSITIVE_ONLY_GRANDFATHERED.items()):
            print(f"  - {_k}: {_v}")
    return errors


def _child_env(no_bytecode=False):
    """Env for subprocess: propagate depth marker with this process's pid.

    When no_bytecode=True, set PYTHONDONTWRITEBYTECODE=1 to prevent stale
    .pyc from masking source mutations (rn6b).  Used only for the mutated
    run; restore/positive runs must NOT set it so that
    no_pycache_under_experiments can assert bytecode is written (kqjs).
    """
    env = dict(os.environ)
    env[DEPTH_ENV] = str(os.getpid())
    if no_bytecode:
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    else:
        env.pop("PYTHONDONTWRITEBYTECODE", None)
    # Bytecode tension: no_pycache_under_experiments requires bytecode to be
    # written (positive path, no_bytecode=False); every mutation row requires
    # it NOT to be written (mutated path, no_bytecode=True) so stale .pyc
    # cannot mask a same-second same-size rewrite (rn6b).
    return env


def _is_integration_tree():
    """True when ROOT is the integration tree (main's tip, not a worktree)."""
    try:
        head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        main_tip = subprocess.run(["git", "-C", ROOT, "rev-parse", "main"],
                                  capture_output=True, text=True).stdout.strip()
        if not head or not main_tip:
            main_tip = subprocess.run(["git", "-C", ROOT, "rev-parse", "master"],
                                      capture_output=True, text=True).stdout.strip()
        if head and main_tip and head == main_tip:
            # Also check we're not in a worktree (--git-dir is the discriminator; a
            # --show-toplevel call used to sit above this and its result was never read,
            # pyflakes' "local variable 'toplevel' is assigned to but never used").
            gitdir = subprocess.run(["git", "-C", ROOT, "rev-parse", "--git-dir"],
                                    capture_output=True, text=True).stdout.strip()
            # In a worktree, git-dir points to .git/worktrees/<name>
            if "worktrees" not in gitdir:
                return True
        return False
    except Exception:
        return False


def _startup_dirty_check(dirty_ok=False):
    # p4dw: refuse to run when the working tree has uncommitted TRACKED changes,
    # so a leftover mutated artifact is caught immediately. Untracked files (new
    # shards, ledger rows) are tolerated -- they are the normal implementer
    # flow. No externally-settable opt-out: the backstop must not be bypassable.
    if _child_mode():
        return
    if dirty_ok:
        return
    try:
        r = subprocess.run(["git", "-C", ROOT, "status", "--porcelain"],
                           capture_output=True, text=True, timeout=30)
    except Exception as e:
        print(f"REFUSE: git status failed ({e}); cannot verify clean tree", file=sys.stderr)
        sys.exit(2)
    if r.returncode != 0:
        print(f"REFUSE: git status exited {r.returncode}: {r.stderr.strip()}", file=sys.stderr)
        sys.exit(2)
    tracked_dirty = [ln for ln in r.stdout.splitlines() if not ln.startswith("??")]
    if tracked_dirty:
        print("REFUSE: working tree is dirty; restore before running:", file=sys.stderr)
        print("\n".join(tracked_dirty), file=sys.stderr)
        sys.exit(2)






def _run_pytest(cmd, root, timeout, env):
    """Run a row's pytest child in its own process group so the walk can
    terminate the whole group on SIGTERM/timeout (p4dw blocker 3)."""
    proc = subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            start_new_session=True, env=env)
    _ACTIVE_PGROUPS.add(proc.pid)
    out = ""  # nfxi: must exist before the try -- the timeout path returns it
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass
            proc.wait()
        # gpu-sim-nfxi: do NOT re-raise.  The exception used to escape into the generic
        # "ledger test-id resolution: Command '[...]'" handler, so a slow machine arrived as a
        # ledger defect; worse, a bare rc!=0 is exactly what a SUCCESSFUL plant looks like, so a
        # timeout could be recorded as a plant that bit.  rc=124 is the shell's "timed out", and
        # both call sites test for it explicitly before reading anything into the result.
        return subprocess.CompletedProcess(
            cmd, 124, (out or "")
            + f"\nROW TIMEOUT: killed after {timeout}s (infrastructure, not a ledger defect)\n", "")
    finally:
        _ACTIVE_PGROUPS.discard(proc.pid)
    return subprocess.CompletedProcess(cmd, proc.returncode, out, "")


_run_pytest_body = _run_pytest


def _run_pytest(cmd, root, timeout, env):
    """Serialise every test child (including whole-tree subprocess rows) against plants.

    gpu-sim-e6bf: the mutated run already executes while the row's plant lock is held;
    this wrapper makes positive/post-restore/collect runs acquire that same per-tree
    lock too, so a row running a whole-tree `pytest --collect-only` can never observe
    another row's outstanding plant even if two walkers share a checkout.
    """
    _token = restore_guard.acquire_tree_lock(
        root, row="<test-run>", shard=os.environ.get("APPENDONLY_SHARD", "?"))
    try:
        return _run_pytest_body(cmd, root, timeout, env)
    finally:
        restore_guard.release_tree_lock(_token)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None, help="base ref (default: merge-base HEAD <trunk>)")
    ap.add_argument("--force", action="store_true", help="allow running in the integration tree (dangerous)")
    ap.add_argument("--dirty-ok", action="store_true", help="tolerate a dirty tracked tree (tests only)")
    ap.add_argument("--check-dirty-only", action="store_true", help="run only the dirty-tree backstop and exit")
    # gpu-sim-mi5v: the ledger test-id replay (a pytest collect-only subprocess per
    # ledger row, ~80 rows) is the entire cost of this check and is INDEPENDENT of
    # the retirement logic the append-only tests assert.  Cheap mode skips ONLY that
    # replay; every retirement verdict is unchanged.  It is refused together with
    # --force so it can never become an escape hatch from the gate, which runs the
    # full mode.  tests/test_mi5v_cheap_mode.py pins the equivalence with a plant.
    ap.add_argument("--rows", default=None,
                    help="comma-separated ledger row names to replay (default: all); "
                         "cheap validations still run for every row")
    ap.add_argument("--resolve-node-ids", action="store_true",
                    help="resolve EVERY ledger row's test node without replaying "
                         "mutation plants (batched collect-only); verdicts match "
                         "the full walk (gpu-sim-mi5v)")
    ap.add_argument("--no-ledger-replay", action="store_true",
                    help="skip the per-row ledger test-id replay (cheap mode; "
                         "retirement verdicts unchanged; not allowed with --force)")
    args = ap.parse_args()
    # gpu-sim-94pp: this refusal exists because the script MUTATES tracked files, and a mutation
    # in the integration tree poisons any gate that snapshots it.  --check-dirty-only mutates
    # nothing (it reads `git status` and exits), so refusing it made the guard's own sentence --
    # "mutates tracked files" -- false for that mode, and left the read-only path untestable from
    # the very tree it protects.  Every mutating path below still refuses.
    if args.resolve_node_ids and args.no_ledger_replay:
        print("REFUSE: --resolve-node-ids and --no-ledger-replay are different "
              "modes; pick one.")
        return 2
    if args.no_ledger_replay and args.force:
        print("REFUSE: --no-ledger-replay cannot be combined with --force; "
              "the gate must run the full ledger replay.")
        return 2
    read_only = args.check_dirty_only or args.no_ledger_replay or args.resolve_node_ids
    if _is_integration_tree() and not args.force and not read_only:
        print("REFUSE: check_append_only mutates tracked files; run it in a bead worktree, not the integration tree.")
        print("Usage: cd .lab/wt/<bead> && python3 scripts/check_append_only.py")
        return 2
    _startup_dirty_check(dirty_ok=args.dirty_ok)
    if args.check_dirty_only:
        print("OK: tree clean")
        return 0
    only_rows = None
    if args.rows:
        only_rows = {n.strip() for n in args.rows.split(",") if n.strip()}
    base_ref = args.base if args.base else merge_base()
    if base_ref is None:
        print("FAIL: cannot determine merge-base with trunk")
        return 1
    errors = []
    try:
        lost = check_model_facts(base_ref)
        for k in lost:
            errors.append(f"docs/model_facts.json lost fact block '{k}' (not retired)")
    except Exception as e:
        errors.append(f"docs/model_facts.json: {e}")
    try:
        lost = check_ledger(base_ref)
        for k in lost:
            errors.append(_lost_ledger_message(k, base_ref))
    except Exception as e:
        errors.append(f"tests/fs2y_ledger.d/: {e}")
    if args.no_ledger_replay:
        # Cheap mode skips the ledger replay wholesale: the per-row mutation
        # apply/run/restore AND the per-row pytest collect-only that resolves
        # each row's node (80 subprocesses). The retirement logic above --
        # which is what the append-only tests assert -- is untouched, and the
        # NOTE line makes the skipped half visible in every cheap run.
        print("NOTE: ledger replay skipped (--no-ledger-replay, cheap mode): "
              "no mutation plant is applied and no row's test node is resolved")
    else:
        try:
            if args.resolve_node_ids:
                print("NOTE: --resolve-node-ids: every row's node is resolved, "
                      "but no mutation plant is applied (no replay)")
            for e in check_ledger_test_ids(ROOT, only_rows=only_rows,
                                           resolve_only=args.resolve_node_ids):
                errors.append(e)
        except Exception as e:
            errors.append(f"ledger test-id resolution: {e}")
    try:
        for e in check_grandfather_self_service():
            errors.append(e)
    except Exception as e:
        errors.append(f"grandfather self-service check: {e}")
    if DEFERRED_ROWS:
        # gpu-sim-p3cu: these rows were never judged -- the machine took the child away twice.
        # Printed as their OWN outcome so nobody reads them as coverage, and so a reader knows the
        # gate red below is the box rather than the branch.
        # The headline starts with the EXACT marker the harness classifies as environmental
        # ("DEFERRED (host memory)"), so a memory-starved box reads as an inconclusive HOST result
        # rather than as a branch defect -- the same treatment GATE-DEFERRED already gets.
        print(f"DEFERRED (host memory): {len(DEFERRED_ROWS)} ledger row(s) killed by a signal on the "
              f"post-restore run AND on the serial retry -- NOT judged: {', '.join(DEFERRED_ROWS)}")
        # B1: the marker above is the harness's, and it is kept verbatim because the deferred-
        # submission policy classifies on it. What it must NOT do is assert a cause nobody measured,
        # so the measurement goes on the next line -- and the wording names the two things a SIGBUS
        # on a tmpfs-backed mmap can actually mean.
        print(f"          measured: {_shm_summary(_shm_state())}")
        print("          (a SIGBUS on a tmpfs-backed mmap means /dev/shm exhaustion or host memory "
              "pressure; this repo's own leaked segments are FAILED above rather than deferred, see "
              "gpu-sim-64tp. A deferred row is NOT coverage and NOT a branch defect.)")
    if errors:
        for e in errors:
            print(f"FAIL: {e}")
        return 1
    if DEFERRED_ROWS:
        # No row was refused, but some were never judged.  Exit 3 so the stage cannot be mistaken
        # for a pass: 'deferred' is its own outcome, never a green.
        return 3
    print("OK: append-only check passed (no unretired losses)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
