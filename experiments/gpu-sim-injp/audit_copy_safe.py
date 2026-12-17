#!/usr/bin/env python3
"""gpu-sim-injp: which declared measuring modes survive being run in a COPY?

WHY: the staleness stage (gpu-sim-yesa, made copy-based by gpu-sim-c55k) does not
run `bash experiments/<id>/run.sh --measure` in the tree. It copies the artifact
to <root>/experiments/.c55k-<id>-<pid>/, deletes the declared outputs THERE, and
runs the declared command with cwd = the copy. A run.sh that opens by changing
to the git worktree top (split here so this Python docstring itself does not
trip the measure-reachable static guard) and then building EXP under
"$PWD/experiments/<id>" therefore writes the REAL record while the copy's declared output is never
produced, and the stage refuses:

    measure.json declares metrics.json as generated, but the declared command
    does not produce metrics.json

That is latent, not loud: the stage is scoped to artifacts whose RECORD changes
on the branch, so a landed artifact with this shape fails only when some future
branch touches its record (measured on gpu-sim-so38 while gating gpu-sim-c55k).
This audit turns the latent class into one audit table: every artifact with a
measure.json gets one row: PASS measured in a copy, a named refusal, or a
gpu:true SKIP (static-guard-verified, NOT a measured pass).

It runs THE GATE'S OWN CHECKER (`scripts/check_metrics_staleness.py`, the
copy-based one) per artifact, so a PASS here means the stage will pass when that
record next changes -- nothing is re-implemented here and no bound is re-guessed.

Evidence boundaries: the audit snapshots `git status` of the REAL tree before and
after each checker run. That catches VISIBLE tracked/untracked STATUS changes (a
copy run leaving the real tree dirty), not an identical-byte rewrite: `git
status` cannot see equal bytes, and the checker restores tracked outside side
effects before the after-snapshot. The audit therefore does not claim to detect
equal-byte rewrites or prove "writes none of the real record" from that status
diff. Direct byte comparison of the real example is done by the guard's dynamic
arm in tests/test_injp_copy_safe_measure.py; the checker's own PASS/FAIL messages
are preserved in the row details.

GPU-declared artifacts are SKIPPED with the reason, not silently: the box's GPU
is reached only through the queue (scripts/gpu_run.sh), and a CPU-only audit
must not dispatch device work. The static guard verifies the declaration and its
invoked scripts are copy-safe, but a SKIP is NOT a measured pass.

Rows carry no wall-clock timings and sanitize the random copy-path suffix plus
amend-dependent git_head/srcs_sha/code_sha values: the transcript is
deterministic, so a fresh `bash run.sh` on an unchanged clean tree leaves
output.log and metrics.json byte-identical (the gate's pre-submit run executes it
before its suite).

Usage:
    python3 experiments/gpu-sim-injp/audit_copy_safe.py            # all of them
    python3 experiments/gpu-sim-injp/audit_copy_safe.py --only gpu-sim-so38,gpu-sim-7q3w.4
    python3 experiments/gpu-sim-injp/audit_copy_safe.py --json /path/rows.json
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DEFAULT_CHECKER = "scripts/check_metrics_staleness.py"

# ---------------------------------------------------------------------------
# THE EXCLUSIONS: every artifact this audit cannot PASS, with the reason and the
# MEASURED signature that must be present in its row. An exclusion is checked, not
# granted: if the artifact starts failing in a DIFFERENT way, the signature does not
# match and the row is a FAIL. That is the difference between "listed with a measured
# reason it cannot" (the bead's acceptance) and an allowlist that hides regressions.
#
# A signature is a tuple of accepted variants; each variant is a tuple of substrings
# that must ALL appear in the sanitized observed checker text. The six generic
# "not what this tree measures" exclusions are tightened to the FRESH FIELD NAME they
# actually reported, not just the generic mismatch phrase. Hashes in git_head/srcs_sha
# are normalized to <sha> by clean_observed (they change with every amend); field names
# and diff text stay. None of these is the copy-safety defect this bead removes: all
# reached the copy and failed for a reason of their own, filed not fixed here.
# ---------------------------------------------------------------------------
EXCLUSIONS = {
    "gpu-sim-9hvm": (
        "stale git_head/srcs_sha record on a clean tree",
        (("the COMMITTED metrics.json is not what this tree measures",
          '"git_head":', '"srcs_sha":'),
         ("the tree is dirty",)),
        "its provenance gate refuses a dirty tree; on a clean tree its record embeds the tree's git_head/srcs_sha, so the copy measures a stale record",
        "gpu-sim-uei5"),
    "gpu-sim-o4ke": (
        "host preflight refusal or stale git_head record on a clean tree",
        (("measuring mode exited 1: id: gpu_run", "refusing to start"),
         ("the COMMITTED metrics.json is not what this tree measures", '"git_head":'),
         ("the tree is dirty",)),
        "it refuses a dirty tree; on a clean tree the fixed-wrapper call-site arm is refused by the host preflight when the btrfs metadata headroom is in the refusal band (no headroom in ..), and when headroom passes its record embeds the tree's git_head so it reports a stale record",
        "gpu-sim-uei5"),
    "gpu-sim-y9or": (
        "stale git_head record",
        (("First lines only in the fresh measurement", '"git_head":'),),
        "its record carries git_head of the tree it was measured on", "gpu-sim-uei5"),
    "gpu-sim-qf7c": (
        "stale guard_tests_passed count",
        (("First lines only in the fresh measurement", '"guard_tests_passed":'),),
        "its record counts the project's TESTS (guard_tests_passed), so any branch that adds a test moves it", "gpu-sim-uei5"),
    "gpu-sim-yesa": (
        "stale tests_guard_passed count",
        (("First lines only in the fresh measurement", '"tests_guard_passed":'),),
        "its record counts the project's TESTS (tests_guard_passed), so any branch that adds a test moves it", "gpu-sim-uei5"),
    "gpu-sim-yq4z": (
        "stale shards_on_disk count",
        (("First lines only in the fresh measurement", '"shards_on_disk":'),),
        "its record counts shards on disk in the tree", "gpu-sim-uei5"),
    "gpu-sim-21no": (
        "stale called-module value",
        (("First lines only in the fresh measurement",
          '"source": "called: experiments/gpu-sim-8zqr/measure.py'),),
        "its record cites a value CALLED from another artifact's module, which the tree has since changed", "gpu-sim-uei5"),
    "gpu-sim-a71c": (
        "stale per-arm rc",
        (("First lines only in the fresh measurement", '"rc": 2'),),
        "its record embeds the checker's per-arm rc, and the arms' verdicts changed after it landed", "gpu-sim-uei5"),
    "gpu-sim-kk5b": (
        "stale registry counts on a clean tree",
        (("the COMMITTED metrics.json is not what this tree measures",
          '"registry_total_mutations":', '"row_files_scanned":'),
         ("MEASUREMENT FAILED for replay_plant_bit",)),
        "its measuring mode replays a plant and asserts the restored-clean bit; on a clean tree the record's registry counts have moved with other lands (see the observed fresh registry_total_mutations / row_files_scanned)",
        "gpu-sim-uei5"),
}


def clean_observed(text):
    """A concise, deterministic rendering of checker output.

    - drops the checker's `(Measured in a COPY at ...)` suffix, which carries the
      random mkdtemp copy name;
    - normalizes any embedded `.c55k-<id>-<random>` copy directory to `.c55k-<copy>`;
    - replaces amend-dependent committed hashes in `git_head`/`srcs_sha`/`code_sha`
      with `<sha>`, while KEEPING the field names and surrounding diff text that the
      exclusion signatures match.
    """
    s = re.sub(r"\s*\(Measured in a COPY at .*$", "", text)
    s = re.sub(r"experiments/\.c55k-[^/\s'\"),;\]]+", "experiments/.c55k-<copy>", s)
    s = re.sub(r'("(?:git_head|srcs_sha|code_sha)":\s*)"[0-9a-fA-F]{7,64}"',
               r'\1"<sha>"', s)
    return s.strip()


def exclusion_matches(variants, observed):
    """True when one accepted variant has ALL its substrings in the observed line."""
    if isinstance(variants, str):
        variants = ((variants,),)
    for variant in variants:
        if isinstance(variant, str):
            if variant in observed:
                return True
        elif all(needle in observed for needle in variant):
            return True
    return False


def artifacts(root):
    out = []
    for mp in sorted((root / "experiments").glob("*/measure.json")):
        if mp.parent.name.startswith("."):
            # a dot-prefixed dir is scratch (the staleness stage's own copy has exactly
            # this shape), not an artifact with a record: never audit a scratch copy.
            continue
        try:
            decl = json.loads(mp.read_text())
        except Exception as exc:                       # a malformed declaration is a finding
            out.append((mp.parent, None, "measure.json does not parse (%s)" % exc))
            continue
        out.append((mp.parent, decl, None))
    return out


def declared_command(decl):
    cmd = (decl or {}).get("command") or (decl or {}).get("commands") or []
    if isinstance(cmd, str):
        return cmd
    if cmd and isinstance(cmd[0], list):
        return " && ".join(" ".join(map(str, c)) for c in cmd)
    return " ".join(map(str, cmd))


def tree_state(root):
    """Changed/untracked STATUS paths git reports for the REAL tree (not bytes)."""
    r = subprocess.run(["git", "-C", str(root), "status", "--porcelain",
                        "--untracked-files=normal"], capture_output=True, text=True)
    return {ln for ln in (r.stdout or "").splitlines() if ln.strip()}


def run_one(root, checker, exp, decl, bound_scale):
    """(verdict, row detail, sanitized full checker text) for one artifact."""
    if decl is None:
        return "FAIL", "measure.json does not parse", "measure.json does not parse"
    if decl.get("gpu"):
        msg = ("declared gpu:true; this CPU-only audit cannot dispatch the GPU "
               "queue, so the copy run is NOT executed and this SKIP is NOT a measured "
               "pass -- the static guard (tests/test_injp_copy_safe_measure.py) "
               "proved the declared command and its invoked scripts are copy-safe")
        return "SKIP", msg, msg
    bound = decl.get("wall_bound_s") or 0
    args = [sys.executable, str(checker), "--root", str(root), str(exp)]
    before = tree_state(root)
    try:
        r = subprocess.run(args, capture_output=True, text=True,
                           timeout=max(30.0, float(bound) * bound_scale + 30.0))
    except subprocess.TimeoutExpired:
        msg = ("the checker did not finish within %.0fs (declared bound %ss)"
               % (max(30.0, float(bound) * bound_scale + 30.0), bound))
        return "FAIL", msg, msg
    # VISIBLE STATUS-CHANGE SIGNAL ONLY: `git status --porcelain` before/after sees
    # tracked/untracked STATUS changes in the real tree; it cannot see an identical-byte
    # rewrite of a tracked file, and the checker restores tracked outside side effects
    # before this after-snapshot. The direct byte comparison of the real example lives
    # in the guard's dynamic arm (tests/test_injp_copy_safe_measure.py), not in this
    # diff. The verdict below comes from the checker's own message, preserved in the row.
    after = tree_state(root)
    if after != before:
        wrote = sorted(p.split()[-1] for p in (after - before)) or ["(see git status)"]
        msg = ("the copy run left a visible git status change in the REAL tree: %s -- "
               "a measuring mode resolved the tree through git/root from inside the copy "
               "(gpu-sim-injp)" % ", ".join(wrote[:6]))
        return "COPY-UNSAFE", msg, msg
    lines = [ln for ln in (r.stdout or "").splitlines() if ln.strip()]
    fails = [ln for ln in lines if ln.startswith("FAIL")]
    if r.returncode != 0 or fails:
        raw = fails[0] if fails else (lines[-1] if lines else "rc=%d" % r.returncode)
        detail = clean_observed(raw)
        haystack = clean_observed(r.stdout or raw)
        # TWO different failures wear the same word. COPY-UNSAFE is this bead's defect
        # (the copy never got the declared output). STALE RECORD is a different bead's:
        # the copy produced a record, and it disagrees with the committed one -- a
        # measurement question, not a path question. They are counted separately so
        # this audit cannot report a path defect fixed while hiding a stale one.
        if "does not produce" in detail:
            return "COPY-UNSAFE", detail, haystack
        if "not what this tree measures" in detail or "does not match" in detail:
            return "STALE", detail, haystack
        return "FAIL", detail, haystack
    pass_lines = [clean_observed(ln) for ln in lines if ln.startswith("PASS:")]
    pass_detail = (" ; ".join(pass_lines) if pass_lines
                   else "checker exit 0 (no PASS line on stdout)")
    row = "%s | checker: %s" % (declared_command(decl) or "(no command)", pass_detail)
    return "PASS", row, row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--checker", default=DEFAULT_CHECKER,
                    help="the gate's copy-based checker, relative to --root")
    ap.add_argument("--only", default=None, help="comma-separated artifact ids")
    ap.add_argument("--json", default=None, help="write the rows here")
    ap.add_argument("--bound-scale", type=float, default=1.0,
                    help="multiply each declared wall bound (slow hosts only)")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    checker = Path(a.checker)
    if not checker.is_absolute():
        checker = root / checker
    if not checker.exists():
        print("REFUSE: no checker at %s (the copy-based checker lands with gpu-sim-c55k)"
              % checker)
        return 2
    only = {s.strip() for s in a.only.split(",")} if a.only else None

    rows = []
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "STALE": 0, "COPY-UNSAFE": 0,
              "EXCLUDED": 0}
    for exp, decl, err in artifacts(root):
        if only and exp.name not in only:
            continue
        verdict, detail, haystack = run_one(root, checker, exp, decl, a.bound_scale)
        if exp.name in EXCLUSIONS and verdict not in ("PASS", "SKIP"):
            label, variants, reason, followup = EXCLUSIONS[exp.name]
            if exclusion_matches(variants, haystack):
                observed = detail
                verdict = "EXCLUDED"
                detail = ("%s [%s; followed up as %s] [observed: %s]"
                          % (reason, label, followup, observed))
            else:
                detail = ("the exclusion for this artifact names %r, but the observed "
                          "failure is different: %s" % (label, detail))
        counts[verdict] = counts.get(verdict, 0) + 1
        rows.append({"id": exp.name, "verdict": verdict, "detail": detail})
        print("%-8s %-24s %s" % (verdict, exp.name, detail), flush=True)

    print()
    print("AUDITED %d artifact(s) with a measure.json: %d PASS, %d FAIL, %d SKIP, "
          "%d STALE, %d COPY-UNSAFE, %d EXCLUDED"
          % (len(rows), counts["PASS"], counts["FAIL"], counts["SKIP"],
             counts["STALE"], counts["COPY-UNSAFE"], counts["EXCLUDED"]))
    if a.json:
        Path(a.json).write_text(json.dumps(
            {"root": str(root), "checker": str(checker), "rows": rows,
             "counts": counts}, indent=1) + "\n")
        print("rows: %s" % a.json)
    # a COPY-UNSAFE row is this bead's defect; a STALE row is a finding to report, not a
    # failure of the path work (the conversation belongs to that artifact's own record).
    # STALE/EXCLUDED are LISTED, not exempted silently: every one carries an observed
    # checker failure line, an artifact-specific accepted signature and a follow-up id,
    # and a new/different failure shape in any of them becomes a FAIL.
    return 0 if counts["FAIL"] == 0 and counts["COPY-UNSAFE"] == 0 and rows else 1


if __name__ == "__main__":
    sys.exit(main())
