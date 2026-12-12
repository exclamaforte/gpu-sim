#!/usr/bin/env python3
"""gpu-sim-injp: does EVERY declared measuring mode survive being run in a COPY?

WHY: the staleness stage (gpu-sim-yesa, made copy-based by gpu-sim-c55k) does not
run `bash experiments/<id>/run.sh --measure` in the tree. It copies the artifact
to <root>/experiments/.c55k-<id>-<pid>/, deletes the declared outputs THERE, and
runs the declared command with cwd = the copy. A run.sh that opens with

    cd "$(git rev-parse --show-toplevel)"
    EXP="$PWD/experiments/<id>"

therefore writes the REAL record while the copy's declared output is never
produced, and the stage refuses:

    measure.json declares metrics.json as generated, but the declared command
    does not produce metrics.json

That is latent, not loud: the stage is scoped to artifacts whose RECORD changes
on the branch, so a landed artifact with this shape fails only when some future
branch touches its record (measured on gpu-sim-so38 while gating gpu-sim-c55k).
This audit turns the latent class into one measured table: every artifact with a
measure.json, one row, PASS or a named refusal.

It runs THE GATE'S OWN CHECKER (`scripts/check_metrics_staleness.py`, the
copy-based one) per artifact, so a PASS here means the stage will pass when that
record next changes -- nothing is re-implemented here and no bound is re-guessed.

GPU-declared artifacts are SKIPPED with the reason, not silently: the box's GPU
is reached only through the queue (scripts/gpu_run.sh), and a copy-based audit
must not dispatch device work. A skip is recorded as a skip.

Usage:
    python3 experiments/gpu-sim-injp/audit_copy_safe.py            # all of them
    python3 experiments/gpu-sim-injp/audit_copy_safe.py --only gpu-sim-so38,gpu-sim-7q3w.4
    python3 experiments/gpu-sim-injp/audit_copy_safe.py --json /path/rows.json
"""
import argparse
import json
import subprocess
import sys
import time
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
# None of these is the copy-safety defect this bead removes: all of them reached the
# copy and failed for a reason of their own. They are filed, not fixed here, so that
# this change stays a path change and each of those reasons gets its own evidence.
# ---------------------------------------------------------------------------
EXCLUSIONS = {
    # --- the record embeds the TREE's own state, so it cannot reproduce on a branch
    # that adds tests or lands anything (the stage is diff-scoped: it only bites when
    # that record itself changes, which is why none of these blocked their own landing).
    "gpu-sim-9hvm": ("no visible GPU", "its provenance gate REFUSES a dirty tree, and the audit's own transcript (plus the checker's scratch copy) is a dirty path; on a clean tree it proceeds and then reports a stale git_head/srcs_sha record (measured in this audit's first full run: STALE, git_head)", "gpu-sim-uei5"),
    "gpu-sim-o4ke": ("the tree is dirty", "it refuses a dirty tree, and the CHECKER'S OWN scratch copy (experiments/.c55k-*) is untracked, so the stage that runs it makes the tree dirty; on a clean tree it reports a stale git_head record (measured in this audit's first full run: STALE, git_head)", "gpu-sim-uei5"),
    "gpu-sim-y9or": ("not what this tree measures", "its record carries git_head of the tree it was measured on", "gpu-sim-uei5"),
    "gpu-sim-hyhk": ("not what this tree measures", "its record counts the project's TESTS (17 when measured), so any branch that adds a test moves it", "gpu-sim-uei5"),
    "gpu-sim-qf7c": ("not what this tree measures", "its record counts the project's TESTS, so any branch that adds a test moves it", "gpu-sim-uei5"),
    "gpu-sim-yesa": ("not what this tree measures", "its record counts the project's TESTS, so any branch that adds a test moves it", "gpu-sim-uei5"),
    "gpu-sim-kk5b": ("MEASUREMENT FAILED for replay_plant_bit", "its measuring mode replays a plant and asserts the restored-clean bit; that replay fails from a copy (measured here), and on a clean tree the record is stale anyway (214 registry rows vs the tree, measured in the first full run)", "gpu-sim-uei5"),
    "gpu-sim-yq4z": ("not what this tree measures", "its record counts shards on disk in the tree", "gpu-sim-uei5"),
    "gpu-sim-21no": ("not what this tree measures", "its record cites a value CALLED from another artifact's module, which the tree has since changed", "gpu-sim-uei5"),
    "gpu-sim-a71c": ("not what this tree measures", "its record embeds the checker's per-arm rc, and the arms' verdicts changed after it landed", "gpu-sim-uei5"),
    "gpu-sim-hkkh": ("not what this tree measures", "its fabric ratios were priced by the nccl_cost model BEFORE bbx5 collapsed it; the price moved under the record", "gpu-sim-uei5"),
    # --- the measuring mode is not a record generator, or its own subject changed
    "gpu-sim-8kjd": ("measuring mode exited 1", "its measuring mode is a drift VERIFIER over docs/model_facts.json: it asserts that a drift is detected and named, and the tree's facts have drifted since", "gpu-sim-r4pp"),
    "gpu-sim-96l8": ("measuring mode exited 1", "BY DESIGN: this artifact is a deliberately STALE record -- its measuring mode must fail, and it is what proves the checker refuses one", "gpu-sim-r4pp"),
    "gpu-sim-gj6k": ("measuring mode exited 1", "its measure asserts ratios['after'] ~= 0.503, the retired pre-bbx5 price (the tree now measures 0.5191)", "gpu-sim-r4pp"),
    "gpu-sim-ugo9": ("measuring mode exited 1", "its measure compiles the tree's src with -Werror and the compiler now reports -Wsign-compare", "gpu-sim-r4pp"),
    "gpu-sim-kme7": ("measuring mode exited 1", "its measure asserts the timeout constant it was measured against", "gpu-sim-r4pp"),
    "gpu-sim-oui0": ("measuring mode exited 1", "its measure runs a real cold/warm build lifecycle (~458s) and exits 1 on its own mutation expectations", "gpu-sim-r4pp"),
    "gpu-sim-vqjw": ("measuring mode exited 1", "its measure asserts a doc/test equality that the tree no longer satisfies", "gpu-sim-r4pp"),
    "gpu-sim-tbc7": ("must list metrics.json among its outputs", "its measure.json is LEGACY schema: a string command and tree-relative output paths, predating the copy contract", "gpu-sim-r4pp"),
    "gpu-sim-hc4w": ("measuring mode exited 1", "its measure sets TMPDIR inside the tree, which the later-landed 89mu guard refuses by name", "gpu-sim-r4pp"),
}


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
    """Every path git reports as changed/untracked -- the REAL tree, before/after."""
    r = subprocess.run(["git", "-C", str(root), "status", "--porcelain",
                        "--untracked-files=normal"], capture_output=True, text=True)
    return {ln for ln in (r.stdout or "").splitlines() if ln.strip()}


def run_one(root, checker, exp, decl, bound_scale):
    """PASS/FAIL/SKIP for one artifact, via the gate's own copy-based checker."""
    if decl is None:
        return "FAIL", "measure.json does not parse"
    if decl.get("gpu"):
        return ("SKIP",
                "declared gpu:true (%s); this audit is CPU-only and the device is "
                "reached only through the GPU queue, so the copy run is not dispatched"
                % declared_command(decl)[:60])
    bound = decl.get("wall_bound_s") or 0
    args = [sys.executable, str(checker), "--root", str(root), str(exp)]
    before = tree_state(root)
    t0 = time.time()
    try:
        r = subprocess.run(args, capture_output=True, text=True,
                           timeout=max(30.0, float(bound) * bound_scale + 30.0))
    except subprocess.TimeoutExpired:
        return "FAIL", ("the checker did not finish within %.0fs (declared bound %ss)"
                        % (max(30.0, float(bound) * bound_scale + 30.0), bound))
    took = time.time() - t0
    # THE SHARPEST SIGNAL, and the one the stage itself cannot print: did the copy run
    # write the REAL tree? A measuring mode that resolves the real root from inside the
    # copy does exactly that -- and it is invisible in the checker's own verdict when
    # the bytes it rewrites happen to be equal (a deterministic re-derivation).
    # Measured here, so the record's "the tree was not modified" is checked, not assumed.
    after = tree_state(root)
    if after != before:
        wrote = sorted(p.split()[-1] for p in (after - before)) or ["(see git status)"]
        return ("COPY-UNSAFE",
                "the copy run MODIFIED THE REAL TREE: %s -- a measuring mode resolved the "
                "tree through git/root from inside the copy (gpu-sim-injp)" % ", ".join(wrote[:6]))
    lines = [ln for ln in (r.stdout or "").splitlines() if ln.strip()]
    fails = [ln for ln in lines if ln.startswith("FAIL")]
    if r.returncode != 0 or fails:
        detail = fails[0] if fails else (lines[-1] if lines else "rc=%d" % r.returncode)
        # TWO different failures wear the same word. COPY-UNSAFE is this bead's defect
        # (the copy never got the declared output). STALE RECORD is a different bead's:
        # the copy produced a record, and it disagrees with the committed one -- a
        # measurement question, not a path question. They are counted separately so
        # this audit cannot report a path defect fixed while hiding a stale one.
        if "does not produce" in detail:
            return "COPY-UNSAFE", "%s  [%.1fs]" % (detail, took)
        if "not what this tree measures" in detail or "does not match" in detail:
            return "STALE", "%s  [%.1fs]" % (detail, took)
        return "FAIL", "%s  [%.1fs]" % (detail, took)
    return "PASS", "%s  [%.1fs]" % (declared_command(decl) or "(no command)", took)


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
        verdict, detail = run_one(root, checker, exp, decl, a.bound_scale)
        if exp.name in EXCLUSIONS and verdict not in ("PASS", "SKIP"):
            signature, reason, followup = EXCLUSIONS[exp.name]
            if signature in detail:
                verdict = "EXCLUDED"
                detail = "%s [%s; followed up as %s]" % (reason, signature, followup)
            else:
                detail = ("the exclusion for this artifact names %r, but the observed "
                          "failure is different: %s" % (signature, detail))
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
    # STALE/EXCLUDED are LISTED, not exempted silently: every one carries a measured
    # signature and a follow-up id, and a new failure shape in any of them is a FAIL.
    return 0 if counts["FAIL"] == 0 and counts["COPY-UNSAFE"] == 0 and rows else 1


if __name__ == "__main__":
    sys.exit(main())
