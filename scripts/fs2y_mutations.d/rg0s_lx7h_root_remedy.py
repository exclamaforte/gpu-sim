"""rg0s: revert the lx7h README's user-space remedy wording to the stale claims.

Bound test: tests/test_rg0s_followups.py::test_lx7h_readme_remedy_is_user_space_first
fails by assertion when the README says "the fix needs root", cites the missing
z8ux README, drops the steps 1-4 user-space rule, or loses the fixture-setup
clarifications.

The replacement changes the target's byte length (gpu-sim-96uk).
"""
import os

MUTATIONS = {
    "rg0s_lx7h_root_remedy":
        "rg0s: lx7h README reverts the user-space remedy steps to 'fix needs root'",
}


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-lx7h", "README.md")
    backup = open(path).read()
    old_citation = (
        "Cross-bead citations: experiments/gpu-sim-z8ux/README.md")
    new_citation = (
        "Cross-bead citations: experiments/gpu-sim-z8ux/metrics.json "
        "(gpu-sim-z8ux gate-scratch reclaim); "
        "scripts/check_fs_headroom.py (REMEDY steps 1-5).")
    old_rc = (
        "  * a checker that cannot RUN (rc not 0/1) is a separate refusal, with both\n"
        "    lines printed and neither quantity claimed tripped (the o4ke lesson);\n")
    new_rc = (
        "  * unreadable btrfs metadata under the GPU preflight's opt-in is refused as the\n"
        "    unreadable METADATA case (exit 3, `gpu-sim-ebmg`); a checker that cannot RUN\n"
        "    for any other reason (rc other than 0/1/3) is a separate refusal, with both\n"
        "    lines printed and neither quantity claimed tripped (the o4ke lesson);\n")
    old_remedy = (
        'The remedies differ and the message says so: data means "use a project-local dir,\n'
        'not /tmp"; metadata means user-space reclaim is measurably insufficient\n'
        "(gpu-sim-z8ux) and the fix needs root.\n")
    new_remedy = (
        'The remedies differ and the message says so: data means "use a project-local dir,\n'
        "not /tmp\"; metadata means run the checker's printed remedy list (its full output\n"
        "is printed as `metadata detail :` lines, not just the summary): steps 1-4 are\n"
        "user-space reclamation (`reap_scratch_labs.py --root ...`,\n"
        "`reap_appendonly_worktrees.py`, `git worktree prune`, `rm -rf\n"
        ".lab/tmp/implementer/lab-suite-*`), and only step 5 (`sudo btrfs balance\n"
        "start -musage=50 /home`) requires root. `gpu-sim-z8ux` measured user-space\n"
        "reclaiming five stale gate-scratch trees (79 GB, ~293k files) moving free\n"
        "metadata 839 MiB -> 1.34 GiB. Under the opt-in, a non-positive metadata total or\n"
        "a failed `stat -f` (unknown filesystem type) also fails closed as unreadable\n"
        "metadata (`gpu-sim-rg0s`); the gate's default note semantics are unchanged.\n")
    old_healthy = (
        "  * healthy 1.5 GiB **loopback btrfs image** (mkfs.btrfs, mounted directly as\n"
        "    root or through udisksctl as a user): real `df` >= 1 GiB and real checker rc\n"
        "    0 -> rc 0, both numbers printed (negative control);\n")
    new_healthy = (
        "  * healthy 1.5 GiB **loopback btrfs image** (mkfs.btrfs; mounting this test\n"
        "    fixture needs root or udisksctl, which is fixture setup, not a metadata\n"
        "    remedy): real `df` >= 1 GiB and real checker rc 0 -> rc 0, both numbers\n"
        "    printed (negative control);\n")
    old_nonroot = (
        "A non-root host without `udisksctl` has no loopback btrfs mount path; that one\n"
        "conditional skip is registered in `tests/skip_allowlist.json`, and `gen_metrics.py`\n"
        'requires exactly "9 passed" (a skipped arm prints "8 passed, 1 skipped" and\n'
        "cannot produce metrics.json). On this box the loopback arms ran.\n")
    new_nonroot = (
        "A non-root host without `udisksctl` has no loopback btrfs mount path for this\n"
        "test fixture (that mount privilege is fixture setup, separate from the\n"
        "user-space metadata remedies above); that one conditional skip is registered in\n"
        "`tests/skip_allowlist.json`, and `gen_metrics.py` requires exactly \"9 passed\" (a\n"
        "skipped arm prints \"8 passed, 1 skipped\" and cannot produce metrics.json). On\n"
        "this box the loopback arms ran.\n")
    pairs = (
        (new_citation, old_citation),
        (new_rc, old_rc),
        (new_remedy, old_remedy),
        (new_healthy, old_healthy),
        (new_nonroot, old_nonroot),
    )
    mutated = backup
    for good, bad in pairs:
        if mutated.count(good) != 1:
            raise RuntimeError(
                "rg0s_lx7h_root_remedy: corrected README block not found: %r" % good[:60])
        mutated = mutated.replace(good, bad, 1)
    if mutated == backup or len(mutated.encode()) == len(backup.encode()):
        raise RuntimeError("rg0s_lx7h_root_remedy: mutation changed nothing")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
