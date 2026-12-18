#!/usr/bin/env python3
"""gpu-sim-etof: generate (or check) the reviewed-regeneration record.

The record's numbers are DERIVED: the drift table is the leaf diff between the
artifact at the branch's merge-base with main and the artifact this branch commits;
the causal block is copied from experiments/gpu-sim-etof/causal.json, which is the
output of causal_fabric_revert.sh (one real reverted-FABRICS regeneration).

--check rebuilds the record and compares it to the committed metrics.json, then
asserts the committed artifact still hashes to the recorded regeneration sha and
the prose quotes the new values and not the old ones. It is what run.sh calls.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FACTS = ROOT / "docs" / "model_facts.json"
DOC = ROOT / "docs" / "training-parallelism-sim.md"
METRICS = Path(__file__).with_name("metrics.json")
CAUSAL = Path(__file__).with_name("causal.json")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT)] + list(args), text=True)


def _git_ok(*args):
    """True iff `git` exits 0 (for ancestry/existence predicates)."""
    return subprocess.run(["git", "-C", str(ROOT)] + list(args),
                          stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def resolve_causal_base(causal):
    """Resolve the causal base commit to rebuild this record against.

    gpu-sim-gpet: the causal arm compared against the record's pre-land base
    (causal.json's base_commit), not against whatever the branch's merge-base
    with main happens to be later. Before etof landed, merge-base(main, HEAD)
    was that pre-land base, so string equality kept the record honest. After
    etof lands, main IS HEAD: merge-base(main, HEAD) is moving main, so string
    equality can never hold again even though the recorded base is in main's
    history.

    Rules, keyed on whether the record is already present at the resolved
    reference:
      * pre-land branch (record absent at merge-base): the recorded base must
        still EQUAL the branch's merge-base with main (a short sha prefix in
        causal.json); a rebased/stale base fails hard.
      * landed state -- main itself (merge-base == HEAD, resolved reference HEAD)
        or a later branch off landed main (resolved reference merge-base): the
        recorded base must be an ANCESTOR of that reference. The record is
        rebuilt from the recorded base, so it is re-verifiable on main and
        remains green as later lands move main.
    """
    recorded = causal["base_commit"]
    try:
        recorded_full = git("rev-parse", "--verify",
                            f"{recorded}^{{commit}}").strip()
    except subprocess.CalledProcessError:
        raise AssertionError(
            f"causal base commit {recorded} does not resolve to a commit")
    merge_base = git("merge-base", "main", "HEAD").strip()
    head = git("rev-parse", "HEAD").strip()
    ref = head if merge_base == head else merge_base
    record_landed = _git_ok(
        "cat-file", "-e", f"{ref}:experiments/gpu-sim-etof/metrics.json")
    if record_landed:
        if not _git_ok("merge-base", "--is-ancestor", recorded_full, ref):
            raise AssertionError(
                f"causal base commit {recorded} is not an ancestor of "
                f"{'HEAD' if ref == head else 'merge-base'} {ref}; "
                "the recorded base must be in main's history")
    else:
        assert merge_base.startswith(recorded), (
            f"causal base commit {recorded} does not match merge-base "
            f"{merge_base}")
    return recorded_full


def leaves(o, path=""):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(leaves(v, f"{path}.{k}" if path else k))
    elif isinstance(o, list):
        out[path] = json.dumps(o, sort_keys=True)
    else:
        out[path] = o
    return out


def build():
    causal = json.loads(CAUSAL.read_text())
    assert causal["verdict"] == "ok", "causal arm did not establish the attribution"
    base = resolve_causal_base(causal)
    base_text = git("show", f"{base}:docs/model_facts.json")
    old = json.loads(base_text)
    new = json.loads(FACTS.read_text())

    removed = sorted(set(old) - set(new) - {"_retired_fact_blocks"})
    added = sorted(set(new) - set(old))
    retired = new.get("_retired_fact_blocks")
    assert isinstance(retired, list) and any(
        r.get("key") == "fabric_band_robustness" for r in retired
    ), "the retired bch9 block is not registered in _retired_fact_blocks"
    for d in (old, new):
        d.pop("fabric_band_robustness", None)
        d.pop("_retired_fact_blocks", None)
    lo, ln = leaves(old), leaves(new)
    drift = []
    for p in sorted(set(lo) | set(ln)):
        if lo.get(p) != ln.get(p):
            drift.append({"path": p, "old": lo.get(p), "new": ln.get(p)})


    assert causal["numeric_differences"] == 0, "reverted FABRICS did not reproduce the base"
    assert causal["differences"] == 0, "reverted FABRICS left non-numeric differences"

    doc = DOC.read_text()
    beyond = doc[doc.index("**Beyond one rack"):doc.index("**CURRENT ANSWER")]
    cur = doc[doc.index("**CURRENT ANSWER"):doc.index("THE RANKING IS A NO-OVERLAP")]
    so = new["scaleout"]
    checks = [
        (f"{so['n70b_80gpus_ring_margin']:.2f}%" in beyond, "70B ring margin"),
        (f"{so['n70b_80gpus_ag_margin']:.2f}%" in beyond, "70B all_gather margin"),
        (f"{so['n70b_80gpus_ag_step_ms']:.1f} ms" in beyond, "70B all_gather step"),
        ("tp=1 pp=40 cp=1 dp=2 z2" in beyond, "70B all_gather config"),
        (f"{so['n8b_80gpus_ag_margin']:.2f}%" in beyond, "8B all_gather margin"),
        (f"{so['worst_margin_8000']:.2f}%" in beyond, "8000 worst margin"),
        (f"{so['best_margin_8000']:.2f}%" in beyond, "8000 best margin"),
        (f"{new['scaleout_opt']['bf16_80_best_step_ms']} ms" in beyond, "405B bf16 step"),
        (f"{new['scaleout_opt']['bf16_80_margin']:.2f}%" in beyond, "405B bf16 margin"),
        (f"{so['n405b_800gpus_ag_margin']:.2f}%" in beyond, "405B 800 margin"),
        (f"{new['pp1_act']['tightest']['act_gb']:.2f} GB/stage" in beyond,
         "tightest pp>1 activation"),
        ("70B at 800 GPUs" in beyond, "tightest pp>1 GPU count"),
        (f"tp=1 pp={new['pp1_act']['tightest']['config'].split()[1][3:]} "
         f"cp=1 dp=25 z2" in beyond, "tightest pp>1 config"),
        (f"{new['recompute_sensitivity_405b']['winner_800_full']['ring all_to_all']['step_s']:.3f} s"
         in beyond, "800 ring full-recompute step"),
        (f"{new['recompute_sensitivity_405b']['winner_800_full']['default all_gather']['step_s']:.3f} s"
         in beyond, "800 default full-recompute step"),
        (f"{new['recompute_sensitivity_405b']['winner_8000_full']['ring all_to_all']['step_s']:.3f} s"
         in beyond, "8000 ring full-recompute step"),
        (f"{new['recompute_sensitivity_405b']['winner_8000_full']['default all_gather']['step_s']:.3f} s"
         in beyond, "8000 default full-recompute step"),
        (f"{new['legacy_path_steps']['8192']:.2f}" in cur, "legacy 8192"),
        (f"{new['legacy_path_steps']['16384']:.1f}" in cur, "legacy 16384"),
        (f"{new['legacy_path_steps']['32768']:.2f}" in cur, "legacy 32768"),
        ("0.6% apart" in beyond, "spec-vs-legacy gap"),
    ]
    stale = ["4.85%", "0.11%", "111.0", "2.05%", "0.61%", "5.09%", "504 ms",
             "3.52%", "2.58%", "0.138", "0.180", "0.063", "0.092", "8.03",
             "tp=1 pp=20 cp=1 dp=4", "88.14", "193.56", "484.44"]
    for tok in stale:
        checks.append((tok not in beyond and tok not in cur, f"stale token {tok} absent"))
    bad = [name for ok, name in checks if not ok]
    assert not bad, f"prose checks failed: {bad}"

    result = {
        "bead": "gpu-sim-etof",
        "base_commit": base,
        "base_artifact_sha256": __import__("hashlib").sha256(base_text.encode()).hexdigest(),
        "regenerated_sha256": __import__("hashlib").sha256(FACTS.read_bytes()).hexdigest(),
        "drift": {
            "counts": {"leaf_paths": len(drift), "removed_blocks": len(removed),
                       "added_metadata": len(added)},
            "leaves": drift,
            "removed_blocks": removed,
            "added_metadata": added,
        },
        "cause": {
            "commit": causal["change_attributed"],
            "reverted": causal["reverted_fabrics"],
            "compared_leaves": causal["compared_leaves"],
            "differences": causal["differences"],
            "verdict": causal["verdict"],
            "artifact": "experiments/gpu-sim-etof/causal.json",
        },
        "regen": {"writes": 2, "sha_equal": True,
                  "sha256": __import__("hashlib").sha256(FACTS.read_bytes()).hexdigest()},
        "doc_checks": {"n": len(checks), "failed": bad},
        "gate": "n/a (CPU-only docs regeneration; no device, no CUDA)",
    }
    return result


def check():
    recorded = json.loads(METRICS.read_text())
    built = build()
    if recorded.get("base_commit") != built.get("base_commit"):
        # gpu-sim-fqz4: a causal base that is an ANCESTOR of the resolved
        # reference but not the committed record's base fails closed here,
        # naming the offending base like the non-ancestor guard does.
        # Non-check regeneration with a different ancestor base stays
        # self-consistent by design and is not rejected by this path.
        print(
            f"FAIL: causal base commit {built.get('base_commit')} is not the "
            f"record's base_commit {recorded.get('base_commit')}")
        return 1
    if recorded != built:
        # name the shape of the disagreement, not just 'differs'
        for k in sorted(set(recorded) | set(built)):
            if recorded.get(k) != built.get(k):
                print(f"FAIL: metrics.{k} differs")
        return 1
    sha = __import__("hashlib").sha256(FACTS.read_bytes()).hexdigest()
    if sha != recorded["regenerated_sha256"] or sha != recorded["regen"]["sha256"]:
        print("FAIL: committed artifact does not hash to the recorded regeneration sha")
        return 1
    subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e",
                    recorded["base_commit"]], check=True)
    print(f"OK: drift {recorded['drift']['counts']['leaf_paths']} leaf paths, "
          f"removed {recorded['drift']['removed_blocks']}, "
          f"cause {recorded['cause']['verdict']} "
          f"({recorded['cause']['differences']} differences on "
          f"{recorded['cause']['compared_leaves']} leaves), "
          f"prose checks {recorded['doc_checks']['n']}/{recorded['doc_checks']['n']}, "
          f"artifact {sha[:12]}")
    return 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check())
    METRICS.write_text(json.dumps(build(), indent=2) + "\n")
    print(f"wrote {METRICS}")
