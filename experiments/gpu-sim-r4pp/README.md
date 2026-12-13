# gpu-sim-r4pp -- nine declarations that could not produce what they declared

gpu-sim-injp's corpus audit (2026-12-12) ran the gate's copy-based staleness stage once per
artifact and EXCLUDED twenty rows. Nine of them were not path defects: the declaration
claimed a `measure.json` contract its artifact could not honour. This bead fixes the nine at
the declaration (or, where the record is correct as history, declares it historical), and
leaves a measured record of each verdict.

## The fix shape (per artifact, decided by measurement)

| artifact | kind | what was wrong | fix |
|---|---|---|---|
| tbc7 | generator | LEGACY schema: string command, repo-root-relative output path | schema migrated: `["python3", "gen_metrics.py"]` (artifact-relative), `gpu:false`, `outputs:["metrics.json"]`, and the generator now emits the whole committed record (its citation fields are constants) |
| hc4w | generator | `TMPDIR` inside the tree (89mu refuses it by name); writer targeted the REAL artifact from a copy | child env asks `scripts/gate_tmpdir.py` for a scratch outside every work tree; `ART` is the directory the script runs in |
| 96l8 | generator | negative fixture whose mode exited 1: explicit paths resolved against `--root` (f2wn), `TMPDIR` inside the tree, and the vacuous-case fixture predated the j27s pin | paths are relative to `--root`, scratch outside the tree, and the no-declaration fixture now EDITS the record so the pin cannot exempt it |
| kme7 | generator | the fast suite lane DESELECTED the slow-marked walk the budget claim is about; `TMPDIR` inside the tree; `rows_on_disk` was a RECORDED count and the corpus grew under it (114 -> 221 while this bead ran) | `GPUSIM_FULL_SUITE=1` for the walk, scratch outside the tree, and the record keeps the row FLOOR (100) with `rows_on_disk_floor_met` instead of the count -- the count stays in the transcript, because a record that moves with a land stops reproducing (gpu-sim-uei5) |
| vqjw | generator | already reproduced in place, but its writer targeted the REAL artifact from a copy | `ART` is the artifact directory it runs in; the record reproduces byte-for-byte |
| 8kjd | historical | a drift VERIFIER over `docs/model_facts.json`, and the tree's facts drifted further | `historical_record.json` pinned at the artifact's land |
| gj6k | historical | asserts the pre-bbx5 price 0.503; the tree measures 0.5191 and the tracked mutation no longer moves the contrast at all | `historical_record.json` pinned at the artifact's land |
| ugo9 | historical | the `-Werror` compile that produced the record now reports `-Wsign-compare` | `historical_record.json` pinned at the artifact's land |
| oui0 | historical | the cold/warm build lifecycle exits 1 on its own mutation expectations | `historical_record.json` pinned at the artifact's land |

## Two halves, one implementation

* **cheap** (`verify_declarations.audit`, imported by `tests/test_r4pp_declaration_truth.py`):
  refuses the shapes that made the nine fail -- a string command, an output outside the
  artifact, `metrics.json` missing from the declared set, a command that names no file in the
  artifact, a historical record whose bytes drifted.
* **measured** (`verify_declarations.copy_run`, run by `run.sh`): the stage's own copy
  mechanics -- copy to `<root>/experiments/.c55k-<id>-<pid>/`, delete every DECLARED output
  THERE, run the declared command with `cwd` = the copy, require rc 0, every declared output
  to reappear, `metrics.json` to equal the committed bytes, and the REAL tree to be untouched.
  The historical four are verified through the LANDED checker, never through a copy of its
  logic, so this artifact cannot pass by agreeing with itself.

A negative/positive control pair runs with every measurement: the same synthetic declaration
is REFUSED when its command writes nothing and ACCEPTED when it writes the record, so a
refusal cannot come from a stage that refuses everything.

## Reproduce

```
bash experiments/gpu-sim-r4pp/run.sh          # measures, writes output.log + metrics.json
bash experiments/gpu-sim-r4pp/run.sh --check  # replays into scratch, byte-compares both
python3 scripts/check_metrics_staleness.py --root . experiments/gpu-sim-<id>
```

## Findings for the PI (not fixed here, and not declaration defects)

* **gj6k's contrast is dead.** Under the current model the "before" (per-packet mutation) and
  "after" runs are the same analytical-bandwidth measurement: the ratio is 0.5191 for both.
  The record is history; if the contrast still matters it needs a new artifact against the
  current model, not a re-derived old one.
* **ugo9's `-Werror` build now fails on `-Wsign-compare`.** The record is history; the warning
  is a real (separate) finding in the compiled path.
* The copy-safety fixes for hc4w/vqjw overlap gpu-sim-injp's unlanded branch (it rewrites the
  same writers). They were landed here because this bead's declarations cannot be true without
  them; injp should rebase onto this and keep its remaining 45 artifacts.
