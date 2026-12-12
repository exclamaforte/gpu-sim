"""gpu-sim-ox7m: the per-node vdev view is wired wherever a record asserts it.

`s2vc` (9acafbe5) made the per-node view OPT-IN: `shim/vdev.c`'s
`vdev_view_count` returns 8 when `VDEV_VIEW_NODE` is set and 64 otherwise ("the
earlier behaviour").  `probe_vdev.py` (A1) set only `VDEV_NODE`, so on main its
child enumerated all 64 devices and five checks failed -- measured at this
branch's base, before the fix:

    device_count_is_N, cudart_count_is_N, nvml_count_is_N,
    nvml_private_count_is_N, nvml_uuids_distinct

These tests are the guard.  They fail against the old form (no wiring line, a
run.sh that sets VDEV_NODE and cannot present its own devices).

THE ALLOWLIST IS A MEASURED CITATION, NOT PROSE (reviewer rework, 2026-12-12):
the first version keyed each exemption on a REASON STRING and matched
`VDEV_VIEW_NODE=` anywhere in the file, so a reviewer probe exempted a future
arm with one line of prose, and a COMMENT (`# VDEV_VIEW_NODE=0`) counted as
wiring. Both are now impossible:

  * an entry is a dict naming WHAT is read, WHAT is asserted, and a CITE
    (path, first line, last line); the test reads those lines and requires the
    described read to be present in them;
  * `_sets` strips comments before matching, so a commented-out assignment is
    not wiring;
  * the criterion's own negatives are tested: void reasons, uncited entries, a
    cite whose lines do not carry the read, and a comment-only view all fail.

The run.sh exceptions are the two arms whose per-rank assertions do not read
the per-node view; both still read `cudaGetDeviceCount` for a `>= 1` sanity
check and then use ordinal 0 only:

  * gpu-sim-7q3w.5: nccl_numerics.c (CHECK(ndev >= 1)), assertions on numerics;
  * gpu-sim-9pa0: nccl_allreduce_bw.c (prints ndev), assertions on busbw
    numbers and the spec model, not device identity.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP4 = ROOT / "experiments" / "gpu-sim-7q3w.4"

ALLOW = {
    "experiments/gpu-sim-7q3w.5/run.sh": {
        "reads": "cudaGetDeviceCount",
        "asserts": "numerics bytes (allreduce sum), not device count/name/uuid",
        "cite": ("experiments/gpu-sim-7q3w.5/nccl_numerics.c", 122, 126),
        "why": ("CHECK(ndev >= 1) is a sanity check; the arm uses ordinal 0 and its per-rank "
                "assertions are numerics, so the whole-cluster view cannot change its verdict"),
    },
    "experiments/gpu-sim-9pa0/run.sh": {
        "reads": "cudaGetDeviceCount",
        "asserts": "busbw numbers against the spec model, not device identity",
        "cite": ("experiments/gpu-sim-9pa0/nccl_allreduce_bw.c", 85, 86),
        "why": ("the count is PRINTED (printf ndev) and the arm uses ordinal 0; no count, bus, "
                "name or uuid assertion depends on the view size"),
    },
}


def _code(text):
    """The ENV ASSIGNMENTS of a script: every line with its comment tail removed.

    A commented-out assignment must not stand in for wiring (reviewer probe:
    `# VDEV_VIEW_NODE=0` passed the old whole-text regex).
    """
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def _sets(text, var):
    """True when `var` is assigned in CODE (not in a comment), as a whole name."""
    return re.search(r"(?<![\w.])%s=" % re.escape(var), _code(text)) is not None


def _cited_lines(root, cite):
    path = root / cite[0]
    if not path.is_file():
        raise AssertionError("cited file does not exist: %s" % cite[0])
    lines = path.read_text(errors="replace").splitlines()
    first, last = int(cite[1]), int(cite[2])
    if not (1 <= first <= last <= len(lines)):
        raise AssertionError("cite %s:%d-%d is outside the file (%d lines)"
                             % (cite[0], first, last, len(lines)))
    return "\n".join(lines[first - 1:last])


def _validate_allow(allow, root):
    """Every problem with an allowlist entry, as text. Empty list means PASS.

    An entry must be a STRUCTURED measured citation: what it reads, what it
    asserts, where that read can be seen, and why the exception holds. A void
    reason, a bare string, or a cite whose lines do not carry the read is a
    problem -- the reviewer's probe exempted a future arm with one word.
    """
    problems = []
    for rel, entry in sorted(allow.items()):
        if not isinstance(entry, dict):
            problems.append("%s: entry is not a measured citation (%r)" % (rel, entry))
            continue
        missing = {"reads", "asserts", "cite", "why"} - set(entry)
        if missing:
            problems.append("%s: entry is missing %s" % (rel, sorted(missing)))
            continue
        for key in ("reads", "asserts", "why"):
            if not str(entry[key]).strip():
                problems.append("%s: %s is empty (a void reason is not an exemption)" % (rel, key))
        cite = entry["cite"]
        if not (isinstance(cite, (list, tuple)) and len(cite) == 3):
            problems.append("%s: cite is not (path, first, last): %r" % (rel, cite))
            continue
        try:
            text = _cited_lines(root, cite)
        except AssertionError as exc:
            problems.append("%s: %s" % (rel, exc))
            continue
        read = str(entry["reads"]).strip()
        if read and read not in text:
            problems.append("%s: the cited lines %s:%d-%d do not carry the declared read %r"
                            % (rel, cite[0], cite[1], cite[2], read))
    return problems


def test_probe_vdev_wires_the_view_to_its_own_node():
    text = (EXP4 / "probe_vdev.py").read_text()
    assert 'env["VDEV_NODE"] = str(args.node)' in text, (
        "probe_vdev.py no longer sets VDEV_NODE")
    assert 'env["VDEV_VIEW_NODE"] = str(args.node)' in text, (
        "probe_vdev.py does not set VDEV_VIEW_NODE: s2vc made the per-node view opt-in, so the "
        "child enumerates all 64 devices and the A1 counts/uuids fail (gpu-sim-ox7m)")


def test_every_run_sh_that_sets_vdev_node_sets_the_view_or_is_measured():
    problems = []
    for run_sh in sorted((ROOT / "experiments").glob("*/run.sh")):
        text = run_sh.read_text()
        if _sets(text, "VDEV_NODE") and not _sets(text, "VDEV_VIEW_NODE"):
            rel = run_sh.relative_to(ROOT).as_posix()
            if rel not in ALLOW:
                problems.append("%s: sets VDEV_NODE without VDEV_VIEW_NODE and is not on the "
                                "measured allowlist" % rel)
    assert problems == [], "\n".join(problems)


def test_the_allowlist_is_live_and_still_the_measured_shape():
    for rel, entry in ALLOW.items():
        text = (ROOT / rel).read_text()
        assert _sets(text, "VDEV_NODE"), (
            "%s no longer sets VDEV_NODE: the allowlist entry is stale" % rel)
        assert not _sets(text, "VDEV_VIEW_NODE"), (
            "%s now sets VDEV_VIEW_NODE: remove it from the allowlist instead of leaving a stale "
            "exemption" % rel)
    problems = _validate_allow(ALLOW, ROOT)
    assert problems == [], "\n".join(problems)


def test_a_void_reason_or_an_uncited_entry_is_rejected():
    """The criterion's own negative: prose and bare strings must NOT exempt."""
    void = {"experiments/gpu-sim-zvoid/run.sh": {
        "reads": "", "asserts": "", "cite": ("experiments/gpu-sim-7q3w.5/nccl_numerics.c", 1, 1),
        "why": ""}}
    assert _validate_allow(void, ROOT), "a void entry was accepted as an exemption"
    bare = {"experiments/gpu-sim-zvoid/run.sh": "ok"}
    assert _validate_allow(bare, ROOT), "a bare string was accepted as an exemption"
    wrong_cite = {"experiments/gpu-sim-zvoid/run.sh": {
        "reads": "cudaGetDeviceCount", "asserts": "x", "why": "y",
        "cite": ("experiments/gpu-sim-7q3w.5/nccl_numerics.c", 1, 1)}}
    problems = _validate_allow(wrong_cite, ROOT)
    assert problems and "do not carry the declared read" in problems[0], (
        "a cite whose lines do not carry the declared read was accepted: %r" % problems)
    # The live list is the counter-example: it MUST pass the same criterion.
    assert _validate_allow(ALLOW, ROOT) == []


def test_a_comment_only_view_is_not_wiring():
    """The reviewer's probe: `# VDEV_VIEW_NODE=0` must not count as a wired view."""
    assert not _sets("# VDEV_VIEW_NODE=0\nVDEV_NODE=1\n", "VDEV_VIEW_NODE")
    assert not _sets("VDEV_NODE=1   # VDEV_VIEW_NODE=1\n", "VDEV_VIEW_NODE")
    assert not _sets("X_VDEV_VIEW_NODE=1\n", "VDEV_VIEW_NODE")
    assert _sets("VDEV_NODE=1\nexport VDEV_VIEW_NODE=3\n", "VDEV_VIEW_NODE")
