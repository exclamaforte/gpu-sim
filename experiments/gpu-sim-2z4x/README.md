# gpu-sim-2z4x — the repo-local git identity is residue ('plant'), not the lab's

## Measured

```
$ git -C /home/gabe/Documents/gpu-sim config --local --get user.name
plant
$ git -C /home/gabe/Documents/gpu-sim config --local --get user.email
plant@lab
```

Residue of the trunk-corruption incident (gpu-sim-qnz9): the plant script ran inside the
real repository and set its identity there; restoring main with
`git update-ref refs/heads/main 417a7df2 5c147020` + `git checkout -f main` restored the
REFS, not the CONFIG. `git commit --amend --reset-author` in that tree re-signs a commit as
the identity that force-moved real main and deleted 6126 files of it for the duration.

**Two facts that change the shape of the risk, both measured:**

1. **Role commits do not read this config.** The harness exports
   `GIT_AUTHOR_NAME`/`GIT_COMMITTER_NAME`, and env beats `-c` and config: commits in
   `.lab/wt/*` carry `gpu-sim-implementer` while the config says `plant`. So the config is a
   **fallback** that takes effect exactly in the shells that forgot to pin — a human
   debugging, `git commit --amend --reset-author`, a bare `git commit`.
2. **The land refuses authors by prefix** (`gpu-sim-`). A fallback identity that is neither
   banned nor prefixed turns a slip into a gate refusal *after* the work is done
   (gpu-sim-89mu was refused after a green gate and a validated verdict).

## Fix

* the repo-local identity is set deliberately to `gpu-sim-agent <gpu-sim-agent@lab.invalid>`
  — a `gpu-sim-` identity, so an unpinned commit is not refused by the land, and deliberately
  NOT `gpu-sim-pi`/`gpu-sim-implementer`, because a default that claims a ROLE misattributes
  authority (a careless worker commit must not read as the PI's);
* `scripts/check_repo_identity.py` makes the property checkable and re-checkable:
  `FAIL` on `plant`/`plant@lab` (naming the incident), `FAIL` on any identity without the
  repo's `gpu-sim-` prefix (naming the land rule), `OK` with a NOTE when no repo-local
  identity exists, and `UNKNOWN`/rc=2 when git cannot answer. `--require-local` turns the
  NOTE into a FAILURE so a **restore procedure** can assert the config came back with the
  refs.

## Arms (`tests/test_2z4x_repo_identity.py`, 9 measured)

1. `plant`/`plant@lab` → FAIL, message names the trunk-corruption residue; CLI exit 1.
2. `gpu-sim-agent` name but `plant@lab` email → FAIL (the email alone is the tell).
3. `gpu-sim-agent` → OK, CLI exit 0.
4. `Gabriel Ferns` → FAIL, message names the land's prefix rule.
5. absent local identity → OK with a NOTE; `--require-local` → FAIL ("a restore must bring
   the CONFIG back").
6. a non-repository → UNKNOWN, CLI exit 2 (uncertainty is not a verdict).
7. a REAL linked worktree (built with `git worktree add`) with the lab identity → OK: the
   expected prefix comes from the git COMMON DIR's parent, not the worktree's own basename.
8. the same real worktree with a WRONG identity → FAIL (the other direction of arm 7).
9. behavioural: a commit with **no explicit identity** is authored `gpu-sim-agent`, not
   `plant`.

Fixtures are real repositories outside every enclosing repo, with `HOME` and
`GIT_CONFIG_GLOBAL` pointed at the fixture so a global gitconfig cannot make an arm pass for
the wrong reason, and each asserts it is its own repository before any ref operation.

## What is NOT here

The qnz9 restore is not yet a SCRIPT on main -- it was done by hand, and the script is filed
in the harness as pi-research-lab-rkv1i (compare-and-swap update-ref, checkout, verify the
embedded Dolt, then this checker with --require-local). qseq's own experiment directory IS on
main (it landed), but that is the plant for a different bead, not the restore procedure, so the
`--require-local` hook cannot be wired into a restore from this branch. The flag exists and is
tested (arms 5 and 7-8); wiring it into the restore belongs with rkv1i.
