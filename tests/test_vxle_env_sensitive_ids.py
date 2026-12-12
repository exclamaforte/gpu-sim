"""gpu-sim-vxle: the reviewed environment-sensitive list is honest and current.

tests/environment_sensitive_ids.txt is read by the GATE (from MAIN's copy) to
decide that an id's failure is a property of the HOST, not of the branch: an id
listed there is not a candidate, so it never forces a paired base-side suite and
never refuses a correct branch for it.

The list is only as good as its entries:
  * an id that does not resolve is a typo the gate can never match, so the
    exemption silently excludes nothing (the exact failure mode the gate's own
    docstring warns about);
  * an entry that stays after the defect is fixed keeps hiding a real failure
    (the list is the durable record: an id leaves when it is FIXED).

These tests pin both directions for the one entry this bead added -- the test
that reads the DEVELOPER'S checkout -- and the shape of every other line.
"""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LIST_PATH = REPO / "tests" / "environment_sensitive_ids.txt"
WORKSPACE_TEST = REPO / "tests" / "test_94pp_read_only_integration.py"
WORKSPACE_ID = ("test_94pp_read_only_integration."
                "test_read_only_mode_is_not_refused_in_the_integration_tree")
WORKSPACE_HARDCODE = 'INTEGRATION = Path("/home/gabe/Documents/gpu-sim")'

KINDS = {"location-dependent", "flake"}
WINDOW_RE = re.compile(r"\((\d{4}-\d{2}-\d{2})\)")


def _entries():
    """[(id, kind, window, line)] for every non-comment line, plus problems."""
    entries, problems = [], []
    for raw in LIST_PATH.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            problems.append("no kind on line: %r" % line[:100])
            continue
        ident, kind = parts[0], parts[1]
        if kind not in KINDS:
            problems.append("unknown kind %r on line: %r" % (kind, line[:100]))
        windows = WINDOW_RE.findall(line)
        if not windows:
            problems.append("no (YYYY-MM-DD) window on line: %r" % line[:100])
        if "--" not in line:
            problems.append("no '-- reason' on line: %r" % line[:100])
        entries.append((ident, kind, windows[-1] if windows else None, line))
    return entries, problems


def _resolve(ident):
    """The test file an id names, or None when the id cannot be a suite id."""
    if "::" in ident:
        path = ident.split("::", 1)[0]
    elif "/" in ident:
        path = ident
    else:
        path = "tests/" + ident.split(".", 1)[0] + ".py"
    p = REPO / path
    return p if p.is_file() else None


def test_the_reviewed_list_parses_and_every_id_resolves():
    assert LIST_PATH.is_file(), (
        "tests/environment_sensitive_ids.txt is MISSING: the gate then holds the strict "
        "default (every new id is a failure) and a workspace-dependent test forces a "
        "paired base-side suite on every gate")
    entries, problems = _entries()
    assert not problems, "malformed entries:\n  " + "\n  ".join(problems)
    assert entries, "the list has no entries"
    unresolved = [ident for ident, _kind, _win, _line in entries if _resolve(ident) is None]
    assert not unresolved, (
        "ids that resolve to no test file (the gate can never match them, so the "
        "exemption excludes nothing): %r" % unresolved)
    # The reason must name its own measurement and the entry must carry a date:
    # the gate prints the window, and an undated entry cannot be reviewed.
    for ident, _kind, window, line in entries:
        assert window and window >= "2026-01-01", "%s has no usable window: %r" % (ident, line)


def test_the_94pp_workspace_test_is_declared_with_its_measured_reason():
    entries, _ = _entries()
    by_id = {ident: (kind, window, line) for ident, kind, window, line in entries}
    assert WORKSPACE_ID in by_id, (
        "%s reads the DEVELOPER'S checkout; without this entry the gate treats it as a "
        "candidate and a single tracked edit in that checkout fails BOTH sides "
        "(gpu-sim-vxle)" % WORKSPACE_ID)
    kind, window, line = by_id[WORKSPACE_ID]
    assert kind == "location-dependent", kind
    assert window == "2026-12-12", window
    # The reason must name the mechanism, not just the symptom: the entry is
    # about the dirty backstop reading the developer's tree.
    assert "DEVELOPER'S checkout" in line and "TRACKED modification" in line, line


def test_the_declaration_goes_stale_when_the_test_stops_reading_the_workspace():
    """An exemption that outlives its defect hides a real failure.

    The test is workspace-sensitive ONLY because it hardcodes the developer's
    path. If that line goes (e.g. it is rewritten to use a disposable worktree),
    the entry must go with it.
    """
    hardcoded = WORKSPACE_HARDCODE in WORKSPACE_TEST.read_text()
    entries, _ = _entries()
    listed = any(ident == WORKSPACE_ID for ident, _k, _w, _l in entries)
    if not hardcoded:
        assert not listed, (
            "%s no longer hardcodes %s, so it is no longer workspace-sensitive: remove "
            "its entry from tests/environment_sensitive_ids.txt (the list is the durable "
            "record; an id leaves when the defect is fixed)" % (WORKSPACE_TEST.name,
                                                               WORKSPACE_HARDCODE))
