#!/usr/bin/env python3
"""Check that gate citations in experiments/*/metrics.json name a real tip.

A gate citation that cannot be tied to the artifact it claims is worse than no
citation. Fail-closed rules:
  * a 'gate' string that contains no tip hash -> FAIL
  * a cited tip that does not exist in this repo -> FAIL
  * if a run handle is cited and its run.log exists and carries a GATE TIP
    line, the cited tip must equal that GATE TIP -> else FAIL
  * if the cited tip is an ancestor of (or equal to) HEAD, the diff between
    the cited tip and HEAD must be confined to experiments/*/metrics.json,
    otherwise a real code change landed after the gate ran -> FAIL
  * a cited tip on an unrelated branch (not an ancestor of HEAD) is reported
    as UNVERIFIABLE rather than failed.
"""
from __future__ import annotations
import json, os, re, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TIP_RE = re.compile(r"\btip\s+([0-9a-f]{7,40})\b", re.I)
# a run id is an id-like token containing a digit; this keeps prose such as
# "run predates rebase" from parsing "predates" as a handle (same class as
# the "handle for this run" fix).
RUN_RE = re.compile(r"\brun\s+(?:handle\s+)?([A-Za-z0-9_-]*\d[A-Za-z0-9_-]*)", re.I)
METRICS_ONLY = re.compile(r"^experiments/[^/]+/metrics\.json$")
# a handle token is an id-like token or the literal "none"; the length floor
# keeps prose such as "no GATE TIP handle for this run" from parsing "for"
# as a handle (reviewer, b8c23fb).
HANDLE_TOKEN_RE = re.compile(r"\bhandle\s+(none|[A-Za-z0-9_-]+)\b\s*(?=[,;)]|$)",
                            re.I | re.M)
DELTA_RE = re.compile(r"\bdelta\b\s*[:=]?\s*(\S.*)$", re.I | re.M)
# A run that predates GATE TIP output cannot be tied to any tip. Naming that
# explicitly is a delta claim the checker can VERIFY (the run.log must really
# lack GATE TIP), unlike an unqualified "unknown", which would be a loophole.
LEGACY_DELTA = "delta unavailable: predates gate tip output"
RETRY_ATTEMPTS = 3
RETRY_DELAY_S = 0.2


import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from resolve_trunk import resolve_trunk

def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args],
                         capture_output=True, text=True)


def is_ancestor(a, b):
    r = git("merge-base", "--is-ancestor", a, b)
    return r.returncode == 0


def diff_names(a, b):
    r = git("diff", "--name-only", f"{a}..{b}")
    if r.returncode != 0:
        return None
    return [x for x in r.stdout.split() if x.strip()]


# ---------------------------------------------------------------------------
# the DELTA CLAIM (gpu-sim-qseq)
#
# A declared citation is verified for its TOKEN (a handle, a run.log, a delta
# listing exists) but the delta PROSE was never compared with git. On
# gpu-sim-7q3w.4 a record said 'delta metrics.json only (gate citation and A1
# map are the only changes after the gate)' while git diff --stat tip..HEAD was
# seven files / 1146 insertions: the sentence was TRUE when written and became
# false with the next commit, and no stage could see it. The claim is now
# machine-checked wherever it can be: a delta that names paths must name paths
# that really changed after the cited tip, a delta that says 'only'/'none' must
# match the whole diff (minus the artifact's own metrics/job files), and a
# stated file COUNT must equal the files it counts. A claim whose tip is not an
# ancestor is reported as not machine-checkable rather than passed or failed:
# a rebase genuinely makes 'the delta after that tip' uncomputable here.
DELTA_CLAUSE_RE = re.compile(r"\bdelta\b\s*[:=]?\s*([^;]*)", re.I)
DELTA_COUNT_RE = re.compile(r"\b(\d+)\s+files?\b", re.I)
DELTA_NONE_RE = re.compile(r"^(none|zero)\b|\bdelta\s*[:=]?\s*(none|zero)\b", re.I)
DELTA_ONLY_RE = re.compile(r"\bonly\b|\bexactly\b", re.I)
# a token is treated as a PATH only when it resolves to a tracked file in THIS
# tree. 'run.log', 'gate.sh' in prose, an 'ef974a1' short hash and words like
# 'files' therefore stay prose instead of becoming invented path claims; the
# alternative (accept anything with a dot) fails records for saying 'run.log'.
PATHISH_RE = re.compile(r"[`'\"(]?([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.[A-Za-z0-9]+)[`'\")]?")

def _tracked_path(rel):
    """True if rel names a file this tree knows about (HEAD or working tree)."""
    if (REPO / rel).is_file():
        return True
    return git("cat-file", "-e", f"HEAD:{rel}").returncode == 0


def _resolve_declared(tok, artifact_rel):
    """Resolve a delta-named token the way an author means it: bare names
    ('metrics.json', 'job.json', 'findings.md') belong to the artifact's own
    directory, and a repo-relative path is taken as written."""
    tok = tok.strip().strip('`')
    if tok.startswith("./"):
        tok = tok[2:]
    if not tok or not PATHISH_RE.fullmatch(tok):
        return None
    for c in (str(Path(artifact_rel).parent / tok), tok):
        if _tracked_path(c):
            return c
    return None


def delta_claim(gate, tip, head, artifact_rel):
    """Return (checked, problems, note) for a citation's delta prose.

    checked  -- the claim named something a machine can count or look up
    problems -- claims contradicted by `git diff --name-only tip..HEAD`
    note     -- a claim that exists but cannot be checked on this tree
    """
    m = DELTA_CLAUSE_RE.search(gate)
    if not m:
        return False, [], None
    clause = m.group(1).strip().lstrip(":").strip()
    if LEGACY_DELTA in gate.lower() or re.search(r"\bunavailable\b", clause, re.I):
        # 'delta unavailable: predates GATE TIP output' is a claim with its own
        # dedicated check above (the run.log must really lack GATE TIP).
        return False, [], None
    none_claim = bool(DELTA_NONE_RE.search(clause)) or bool(
        re.match(r"none\b", clause, re.I))
    declared = []
    for tok in PATHISH_RE.findall(clause):
        rel = _resolve_declared(tok, artifact_rel)
        if rel and rel not in declared:
            declared.append(rel)
    count = None
    cm = DELTA_COUNT_RE.search(clause)
    if cm:
        count = int(cm.group(1))
    if not declared and not none_claim and count is None:
        return False, [], None
    if not (tip == head or is_ancestor(tip, head)):
        return True, [], ("delta claim not machine-checkable: cited tip %s is not an ancestor of HEAD" % tip)
    actual = set(diff_names(tip, head) or [])
    # the artifact's own record files are always allowed to be in the diff
    # without being announced: the citation lives in one of them.
    allowed = {artifact_rel, str(Path(artifact_rel).parent / "job.json")}
    equality = none_claim or bool(DELTA_ONLY_RE.search(clause))
    problems = []
    if none_claim:
        declared = []
    extra = sorted([p for p in declared if p not in actual])
    if extra:
        problems.append("delta names path(s) that did not change after cited tip: " + ", ".join(extra))
    if equality:
        unclaimed = sorted((actual - allowed) - set(declared))
        if unclaimed:
            problems.append("delta claims only %s but the diff also changed: %s" % (
                ", ".join(declared) or "nothing", ", ".join(unclaimed)))
    if count is not None:
        if declared:
            if count != len(declared):
                problems.append("delta says %d file(s) and lists %d: %s" % (
                    count, len(declared), ", ".join(declared)))
        else:
            real = len(actual - allowed)
            if count != real:
                problems.append("delta says %d file(s); %d changed after cited tip (excluding the record's own files)" % (
                    count, real))
    return True, problems, None

def _wait_for_path(path, attempts=RETRY_ATTEMPTS):
    """.lab/runs is intermittently unreadable (observed: a listed, greppable
    handle then 12/12 consecutive -d false with no live process), so a single
    failed stat must not be read as evidence loss. Retry briefly; a persistent
    absence is real."""
    for i in range(attempts):
        if path.exists():
            return path
        if i + 1 < attempts:
            time.sleep(RETRY_DELAY_S)
    return None


def _run_log_path(handle):
    candidates = [REPO / ".lab" / "runs" / handle / "run.log"]
    s = str(REPO)
    if ".lab/wt/" in s.replace(os.sep, "/"):
        main_root = REPO
        while main_root.name and main_root != main_root.parent:
            if main_root.parent.name == "wt" and main_root.parent.parent.name == ".lab":
                main_root = main_root.parent.parent.parent
                break
            main_root = main_root.parent
        candidates.append(main_root / ".lab" / "runs" / handle / "run.log")
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def _resolve_run_log(handle, attempts=RETRY_ATTEMPTS):
    """Resolve run.log with a bounded retry over EVERY candidate.

    Two measured reasons not to poll one fixed path: (a) `.lab/runs` is
    intermittently unreadable -- a listed, greppable handle then 12/12
    consecutive -d false with no live process -- so one failed stat must not be
    read as evidence loss; (b) in a worktree the worktree-local `.lab/runs` is
    NOT the directory the gate wrote to, so a fixed candidates[0] retries the
    wrong tree entirely. Re-resolving each attempt covers both.
    """
    for i in range(attempts):
        path = _run_log_path(handle)
        if path.exists():
            return path
        if i + 1 < attempts:
            time.sleep(RETRY_DELAY_S)
    return None


def _tip_from_path(log):
    try:
        text = log.read_text(errors="replace")
    except Exception:
        return None
    m = re.search(r"GATE TIP:\s*([0-9a-f]{7,40})", text)
    return m.group(1) if m else None


def _has_end_from_path(log):
    try:
        return "GATE DIRTY-AT-END:" in log.read_text(errors="replace")
    except Exception:
        return None


def run_log_gate_tip(handle):
    log = _run_log_path(handle)
    if not log.exists():
        return None
    try:
        text = log.read_text(errors="replace")
    except Exception:
        return None
    m = re.search(r"GATE TIP:\s*([0-9a-f]{7,40})", text)
    return m.group(1) if m else None


def run_log_has_dirty_end(handle):
    log = _run_log_path(handle)
    if not log.exists():
        return None
    try:
        text = log.read_text(errors="replace")
    except Exception:
        return None
    return "GATE DIRTY-AT-END:" in text


def _apply_delta(gate, tip, head, rel, metrics, bad, unverifiable, counters, modified):
    """Run the delta claim and file the result in the caller's lists.

    BRANCH-SCOPED ON PURPOSE: only a record this branch modifies is judged. A
    landed record's tip is far behind HEAD by construction, so re-judging it
    would fail every old citation for the crime of having landed -- and would
    make main red forever. The gate asks about the branch it is gating.
    """
    if rel not in modified:
        counters[3] += 1
        return
    checked, problems, note = delta_claim(gate, tip, head, rel)
    if not checked:
        return
    if problems:
        counters[0] += 1
        for pr in problems:
            bad.append((metrics, pr))
        return
    if note:
        counters[1] += 1
        unverifiable.append((metrics, note))
        return
    counters[2] += 1


def main() -> int:
    head = git("rev-parse", "HEAD").stdout.strip()
    bad = []
    unverifiable = []
    # [contradicted, not checkable (rebase/unrelated tip), checked and true,
    #  landed records this branch did not touch (not re-judged)]
    delta_counters = [0, 0, 0, 0]
    # grandfathered set: metrics.json paths that lacked a 'gate' key at the
    # time this bead landed. They are exempt UNLESS modified in this branch.
    grand_path = REPO / "scripts" / "gate_citations_grandfathered.txt"
    grandfathered = set()
    if grand_path.exists():
        for ln in grand_path.read_text().splitlines():
            ln = ln.strip()
            if ln:
                grandfathered.add(ln)
    # files modified in the current branch vs its merge base with master/main
    modified = set()
    # gpu-sim-89mu/qnz9: resolve the trunk of the repository this run JUDGES (REPO, which
    # `judge` points at the fixture), never of the file's own path: that path is a
    # repo-less copy in a clean run, and borrowing the ambient repo is what made this
    # arm green only when TMPDIR happened to be inside the repository.
    trunk = resolve_trunk(str(REPO))
    if trunk is None:
        print("FAIL: cannot resolve trunk (tried main, master); refusing to judge citations")
        return 1
    base = git("merge-base", "HEAD", trunk).stdout.strip()
    if not base:
        base = git("merge-base", "HEAD", "main").stdout.strip()
    if base:
        for n in (diff_names(base, head) or []):
            modified.add(n)
    # also treat uncommitted (working-tree / staged) changes as modified
    for r in (git("diff", "--name-only"), git("diff", "--cached", "--name-only")):
        for n in (r.stdout or "").split():
            if n.strip():
                modified.add(n.strip())
    for metrics in sorted((REPO / "experiments").glob("*/metrics.json")):
        rel = str(metrics.relative_to(REPO))
        try:
            data = json.loads(metrics.read_text())
        except Exception:
            continue
        bead_id = metrics.parent.name
        # resolve bypass record: tracked (docs/gate-bypass/) first, then .lab fallback
        bypass_candidates = [REPO / "docs" / "gate-bypass" / f"{bead_id}.json"]
        main_root = REPO
        while main_root.name and main_root != main_root.parent:
            if main_root.parent.name == "wt" and main_root.parent.parent.name == ".lab":
                main_root = main_root.parent.parent.parent
                break
            main_root = main_root.parent
        bypass_candidates.append(main_root / "docs" / "gate-bypass" / f"{bead_id}.json")
        bypass_candidates.append(REPO / ".lab" / "gate-bypass" / f"{bead_id}.json")
        bypass_candidates.append(main_root / ".lab" / "gate-bypass" / f"{bead_id}.json")
        bypass_path = None
        for c in bypass_candidates:
            if c.exists():
                bypass_path = c
                break
        # divergence check: if both tracked and .lab twins exist, they must match
        tracked_p = REPO / "docs" / "gate-bypass" / f"{bead_id}.json"
        lab_p = REPO / ".lab" / "gate-bypass" / f"{bead_id}.json"
        if tracked_p.exists() and lab_p.exists():
            if tracked_p.read_text() != lab_p.read_text():
                bad.append((metrics, "bypass record divergence: tracked vs .lab mismatch"))
                continue
        if bypass_path is not None:
            # bypassed land: audited, not failed
            try:
                bp = json.loads(bypass_path.read_text())
                role = bp.get("role")
                tip = bp.get("tip")
                reason = bp.get("reason", "bypassed")
                retroactive = bool(bp.get("retroactive", False))
                # guard: record must name BOTH role and tip
                if not role or not tip:
                    bad.append((metrics, "bypass record missing role or tip"))
                    continue
                r = git("cat-file", "-e", tip)
                if r.returncode != 0:
                    bad.append((metrics, f"bypass record tip {tip} does not exist"))
                    continue
                # retroactive guard: a retroactive record is accepted only for
                # beads whose land predates 2026-11-03 (the day bypass records
                # became standard). A new bypass must carry at=<land date> on
                # the same day, otherwise it is rejected as retroactive-out-of-
                # window. This stops a retroactive record from becoming a
                # loophole for new bypasses.
                RETROACTIVE_CUTOFF = 1793664000  # 2026-11-03 00:00:00 UTC
                if retroactive:
                    at = bp.get("at", 0)
                    if not isinstance(at, (int, float)) or at >= RETROACTIVE_CUTOFF:
                        bad.append((metrics, "retroactive bypass record out of window (land must predate 2026-11-03)"))
                        continue
                    print(f"BYPASSED (retroactive): {bead_id} role={role} tip={tip[:12]} reason={reason}")
                else:
                    print(f"BYPASSED (audited): {bead_id} role={role} tip={tip[:12]} reason={reason}")
            except Exception:
                bad.append((metrics, "bypass record unreadable"))
                continue
            continue

        gate = data.get("gate")
        if not isinstance(gate, str):
            # missing gate key, no bypass record
            if rel in grandfathered and rel not in modified:
                continue
            bad.append((metrics, "missing 'gate' citation"))
            continue
        # declared-none form: 'gate: none -- <reason>' (reported, not failed)
        gl = gate.lower()
        if "none" in gl and ("--" in gate or "reason" in gl or ":" in gate):
            if "gate.sh" not in gl and "PASS" not in gl.upper() and "TIP" not in gl.upper():
                unverifiable.append((metrics, "declared none: " + gate))
                continue
        if "gate.sh" not in gate and "PASS" not in gate.upper() and "TIP" not in gate.upper():
            continue
        # only gate-run citations are in scope; other 'gate' fields (e.g.
        # entry-gate status strings) are not verifiable citations
        if "gate.sh" not in gate and "PASS" not in gate.upper() and "TIP" not in gate.upper():
            continue
        m = TIP_RE.search(gate)
        declared = "UNVERIFIABLE FOR THIS TIP" in gate.upper()
        if not m:
            # no tip hash: allowed only as a declared citation (parts checked
            # below), otherwise it is a silent evidence-free pass -> FAIL
            if declared and (HANDLE_TOKEN_RE.search(gate) or RUN_RE.search(gate)) and (
                    DELTA_RE.search(gate) or LEGACY_DELTA in gate.lower()):
                if LEGACY_DELTA in gate.lower():
                    hm0 = HANDLE_TOKEN_RE.search(gate) or RUN_RE.search(gate)
                    if hm0 and hm0.group(1).lower() != "none" and \
                            _tip_from_path(_run_log_path(hm0.group(1))) is not None:
                        bad.append((metrics, "claims 'predates GATE TIP' but the named run.log carries one"))
                        continue
                unverifiable.append((metrics, "no tip hash cited (declared unverifiable)"))
                continue
            missing = []
            if declared:
                if not HANDLE_TOKEN_RE.search(gate) and not RUN_RE.search(gate):
                    missing.append("handle token")
                if not DELTA_RE.search(gate):
                    missing.append("delta listing")
            bad.append((metrics, "no tip hash cited" + (
                " (declared unverifiable but missing " + "; ".join(missing) + ")"
                if missing else "")))
            continue
        tip = m.group(1)
        # Form C (declared unverifiable) is a positive claim with three
        # machine-checkable parts: the marker, a handle token (an id or
        # 'none'), and a delta listing. Ancestry is deliberately NOT required:
        # a rebase rewrites the tip, which is the very reason C exists.
        if declared:
            parts = []
            if not HANDLE_TOKEN_RE.search(gate) and not RUN_RE.search(gate):
                parts.append("handle token ('handle <id>' or 'handle none')")
            legacy_claim = LEGACY_DELTA in gate.lower()
            if not DELTA_RE.search(gate) and not legacy_claim:
                parts.append("delta listing")
            if parts:
                bad.append((metrics, "declared unverifiable but missing " + "; ".join(parts)))
                continue
            if legacy_claim:
                # the claim must be true of the run record it names
                hm = HANDLE_TOKEN_RE.search(gate) or RUN_RE.search(gate)
                if hm and _tip_from_path(_run_log_path(hm.group(1))) is not None:
                    bad.append((metrics, "claims 'run predates GATE TIP' but the run.log carries one"))
                    continue
        # existence
        r = git("cat-file", "-e", tip)
        if r.returncode != 0:
            bad.append((metrics, f"tip {tip} does not exist in this repo"))
            continue
        # the DELTA claim is checked HERE, before the run-log contract: that
        # block's continues (a missing run.log, 'handle none') are precisely the
        # paths that used to carry unchecked delta prose, and gpu-sim-qseq's
        # false sentence sat behind one of them.
        _apply_delta(gate, tip, head, rel, metrics, bad, unverifiable, delta_counters, modified)
        # run.log comparison if a handle is cited: accept BOTH the
        # 'handle <id>' token form and the legacy 'run <id>' form, and treat
        # 'handle none' as no record at all rather than a handle named "none"
        hm = HANDLE_TOKEN_RE.search(gate) or RUN_RE.search(gate)
        if hm and hm.group(1).lower() == "none":
            hm = None
        if hm:
            handle = hm.group(1)
            # missing run record -> retry briefly, then FAIL unless the
            # citation declares itself unverifiable (absent evidence must be
            # acknowledged, never silently passed)
            log_path = _resolve_run_log(handle)
            if log_path is None:
                if declared:
                    unverifiable.append((metrics, f"handle {handle}, run.log missing (declared unverifiable)"))
                else:
                    bad.append((metrics, f"handle {handle}, run.log missing at {_run_log_path(handle)}"))
                continue
            # re-read AFTER the wait: a pre-retry read can miss on the same
            # transient that the retry was added to absorb
            rl_tip = _tip_from_path(log_path)
            if rl_tip is not None and not (rl_tip.startswith(tip) or tip.startswith(rl_tip)):
                bad.append((metrics, f"run {handle} GATE TIP {rl_tip} != cited {tip}"))
                continue
            # dirty-at-end presence: a truncated/killed new-format log must fail;
            # legacy logs (no GATE TIP line) are unverifiable, not failed
            has_end = _has_end_from_path(log_path)
            if has_end is False:
                if rl_tip is None:
                    unverifiable.append((metrics, f"handle {handle}, legacy run.log (no GATE TIP/DIRTY-AT-END)"))
                    continue
                bad.append((metrics, f"run {handle} log lacks GATE DIRTY-AT-END (truncated/killed)"))
                continue
        else:
            # a tip with no handle skips the whole run-log contract; that is a
            # failure unless the citation declares itself unverifiable
            if declared:
                unverifiable.append((metrics, f"no run handle cited for tip {tip} (declared unverifiable)"))
            else:
                bad.append((metrics, f"no run handle cited for tip {tip}"))
            continue
        # ancestor / diff rule; declared-unverifiable form is reported, not failed
        if declared:
            unverifiable.append((metrics, f"tip {tip} (declared unverifiable)"))
            continue
        if tip == head:
            pass
        elif is_ancestor(tip, head):
            names = diff_names(tip, head)
            if names is None:
                bad.append((metrics, f"cannot diff {tip}..HEAD"))
                continue
            offenders = [n for n in names if not METRICS_ONLY.match(n)]
            if offenders:
                bad.append((metrics, f"real code change after cited tip: {offenders}"))
                continue
        else:
            # unrelated branch tip
            if is_ancestor(head, tip):
                bad.append((metrics, f"cited tip {tip} is ahead of HEAD {head}"))
                continue
            # Neither form A (tip match), B (ancestor, metrics-only delta) nor
            # C (declared) holds. An unrelated tip with no declaration is a
            # citation that cannot be tied to this branch at all -> FAIL.
            bad.append((metrics, f"cited tip {tip} is on an unrelated branch and not declared unverifiable"))
            continue

    for m, msg in bad:
        print(f"INVALID: {m.relative_to(REPO)}: {msg}")
    for m, t in unverifiable:
        if isinstance(t, str) and t.startswith(("tip ", "handle ", "no ")):
            print(f"UNVERIFIABLE: {m.relative_to(REPO)}: {t}")
        else:
            print(f"UNVERIFIABLE: {m.relative_to(REPO)}: tip {t} is on an unrelated branch (no run record?)")
    if bad:
        return 1
    # the count is printed so a pass over zero delta claims cannot read like a
    # pass over every delta claim in the tree
    print("check_gate_citations: OK")
    # the count is printed so a pass over zero delta claims cannot read like a
    # pass over every delta claim in the tree
    print("  delta claims: %d checked and true in this branch, %d contradicted, "
          "%d not checkable on this tree, %d in landed records not re-judged"
          % (delta_counters[2], delta_counters[0], delta_counters[1], delta_counters[3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
