"""What the fs2y ledger CONTAINS -- one definition, used by every reader.

gpu-sim-m3q6, MEASURED: the head side of the ledger loss check listed
tests/fs2y_ledger.d/ with os.listdir (FLAT) while the base side asked git for
`ls-tree -r` (RECURSIVE).  A row archived one directory down -- gpu-sim-cvr5 step 3 archived
als2_fixture_shape under retired/ because a row whose test imports the checker can never be a
product row (gpu-sim-sxtg / gpu-sim-4lhu) -- was therefore invisible to the head side and
visible to the base side, and the walk reported it LOST.  It reported exactly the same thing for
main against itself, which made it a land blocker for the whole repository.

THE RULE: a ledger row is `tests/fs2y_ledger.d/<name>.json` and nothing deeper.
`tests/fs2y_ledger.d/retired/<name>/<name>.json` is retirement EVIDENCE, kept so the decision
can be re-read; `tests/fs2y_ledger_meta.json` is what removes a row from the live set.

This module exists so the rule is stated once and can be tested WITHOUT importing the checker
that enforces it: a ledger row must name a product test, and a test that calls the thing it is
meant to blind can agree with itself (see check_append_only.py's _module_references_checker).
"""
import json
import os
import subprocess

LEDGER_DIR_REL = "tests/fs2y_ledger.d"
META_REL = "tests/fs2y_ledger_meta.json"
LEGACY_REL = "tests/fs2y_ledger.json"


def is_row_path(path):
    """True for 'tests/fs2y_ledger.d/<name>.json' and nothing deeper."""
    parts = path.split("/")
    return (len(parts) == 3 and parts[0] == "tests" and parts[1] == "fs2y_ledger.d"
            and parts[2].endswith(".json"))


def tracked_row_paths(root):
    """Tracked ledger json paths under tests/fs2y_ledger.d, flat per is_row_path.

    gpu-sim-w8sk: tests that enumerate the ledger ask git (`git ls-files`) for
    tracked files instead of listing the directory. An untracked scratch file
    dropped in tests/fs2y_ledger.d/ is not a committed row; globbing loaded it,
    and a stray row-shaped file turned a green tree red with an opaque
    node-resolution assertion. The production loader is unchanged; this helper
    is for the test-side enumerations.
    """
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--", LEDGER_DIR_REL],
        capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(
            "git ls-files failed for %s in %s: %s"
            % (LEDGER_DIR_REL, root, (out.stderr or "").strip()))
    return sorted(p for p in out.stdout.split("\0") if p and is_row_path(p))


def live_row_ids(root):
    """Row names in the working tree, enumerated FLAT -- what the loader sees."""
    ddir = os.path.join(root, LEDGER_DIR_REL)
    ids = set()
    if not os.path.isdir(ddir):
        return ids
    for fn in sorted(os.listdir(ddir)):
        if not fn.endswith(".json"):
            continue
        try:
            with open(os.path.join(ddir, fn)) as f:
                d = json.load(f)
        except (ValueError, OSError):
            continue
        rows = d.get("entries") if isinstance(d, dict) and isinstance(d.get("entries"), list) else [d]
        for e in rows:
            if isinstance(e, dict) and e.get("name"):
                ids.add(e["name"])
    return ids


def row_ids_at_ref(root, ref):
    """Row names at a git ref, enumerated with the SAME rule the loader uses."""
    ids = set()

    def show(path):
        r = subprocess.run(["git", "-C", str(root), "show", f"{ref}:{path}"],
                           capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None

    out = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "--name-only", ref,
                          "--", LEDGER_DIR_REL + "/"], capture_output=True, text=True)
    for path in (out.stdout or "").split():
        if not is_row_path(path):
            continue
        txt = show(path)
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
    legacy = show(LEGACY_REL)
    if legacy:
        try:
            d = json.loads(legacy)
            ids |= {e.get("name") for e in d.get("entries", []) if e.get("name")}
        except (ValueError, TypeError):
            pass
    return ids
