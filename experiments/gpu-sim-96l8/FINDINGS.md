# gpu-sim-96l8: the gate compared the record to itself

## The hole, measured on gpu-sim-yq4z at `7c05acfb`

The pre-submit's jeb.2 stage runs `bash experiments/<id>/run.sh` with **no arguments** and compares
`metrics.json` before and after. Under this repo's `--measure`/`--verify` convention the default mode only
re-derives from the *committed* `output.log` and writes nothing — so `before == after` **by construction**,
and the stage prints `PASS: metrics.json bytes match fresh run.sh re-execution` no matter what the numbers
say. yq4z committed **110 shards** against a **112-shard** tree, and no commit of that branch ever had 110.
`run.sh --measure` rewrote both files. The stage still passed.

`pt0n`, `en2g` and `64tp` use the same convention, so this was a harness-shaped hole rather than one bead's
slip — and it is the third "compares the record to itself" defect in one evening (qlac's `guard_clean`
grep, yq4z's `--verify`, this stage). A check that cannot fail is why a stale number passes everything.

## What this branch adds, in the gate the pre-submit actually runs

`scripts/check_metrics_staleness.py`, as a hard stage in `scripts/gate.sh`:

* it **re-executes the artifact's own measuring mode**, declared by the artifact in
  `experiments/<id>/measure.json`:
  `{"command": ["bash", "run.sh", "--measure"], "gpu": false, "wall_bound_s": 300}`
* it compares `metrics.json` against the **committed bytes** and **FAILS when they differ**;
* it **restores** the committed bytes afterwards, so a refusal never leaves a dirty tree for the land;
* **no declaration is not a pass**: an artifact changed by a branch without `measure.json` fails with the
  remedy, because "there is nothing to re-run" is the vacuous case;
* the scope is the branch's own artifacts (`git diff base...HEAD`), not the whole tree — re-measuring
  everything is exactly the device cost the queue exists to bound, and a branch's artifact is what it is
  claiming about.

## Measurement (`output.log`, derived into `metrics.json`)

    A  a DELIBERATELY STALE artifact (committed 110, measures 112)
         checker exit                                            1
         names the record as not this tree's                     1
         tree left dirty by the refusal                          0   <- a refusal edits nothing
    B  a MATCHING artifact (committed 112, measures 112)         exit 0
    C  an artifact that declares NO measuring mode               exit 1, "declares no measuring mode"
    D  the stage is in scripts/gate.sh                           1
    E  tests/test_96l8_metrics_staleness.py                      5 passed

The acceptance the bead names is A, not "the gate still passes on good artifacts": **the gate fails on a
deliberately stale artifact**, which is the property that was missing.

## The plant

`96l8_metrics_staleness` restores the self-comparison (`after = committed`), i.e. today's gate behaviour.
With it, `test_a_stale_record_FAILS` fails **by assertion** — the stale record is reported as matching —
which is the defect stated in the shape of a test. `check_append_only`: plant bit, no unretired losses.

## Consequences for artifacts in flight (deliberate)

Once this lands, a branch that changes an artifact **must** declare its measuring mode. That is the point:
the next artifact to land cannot pass this stage by writing nothing. The branches I have open (`ueel`,
`d2jc`, `8kjd`, `yq4z`) each add a one-line `measure.json` when they rebase onto it.
