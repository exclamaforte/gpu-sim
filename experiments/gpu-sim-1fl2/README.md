# gpu-sim-1fl2: the fabric-band paragraph quotes the landed record

Cross-bead citations: experiments/gpu-sim-bbx5/metrics.json experiments/gpu-sim-bch9/metrics.json
(the landed bbx5 record this paragraph quotes -- bbx5 is a different bead, so its
numbers are deliberately borrowed rather than re-derived -- and bch9's record,
cited only to state that the retired 8.79%/2.58% values never appeared in it).

## The defect

`docs/training-parallelism-sim.md`'s last paragraph ("Fabric-band robustness")
quoted the pre-rework analysis: "5 of 12 100x8 rows flip", "8.79% worst-case
regret", a 2.58% flipped-row margin, and a minimax enumeration
(1110/1110/901/901/388 configs, 8.7891%). gpu-sim-bbx5 re-derived bch9+elq2 on
the collapsed-mirror pricing and LANDED at main 7c6528cf: the committed record
`experiments/gpu-sim-bbx5/metrics.json` says 6 of 12 flip (6 invariant),
worst-case regret 3.3176% carried by 405b/default/batch=1 (base margin 8.59%),
and one base winner moves -- llama3-8b/ring all_to_all/batch=1:
tp=5 pp=10 cp=16 dp=1 (margin 1.57%) -> tp=2 pp=20 cp=20 dp=1 (margin 2.30%).

The doc's numbers were not merely stale: they were never in the record it named.
8.79% and 2.58% do not appear in `experiments/gpu-sim-bch9/metrics.json` at all,
which is why the paragraph was rewritten from the landed record rather than
patched by eye.

## The fix

The paragraph is rewritten to the bbx5 record and names the record and the
fields it draws from (`pareto.rows`, `pareto.band`, `pareto.aggregates`). Two
claims are WITHDRAWN rather than restated because the record cannot support
them: the minimax feasible-set enumeration (1110/901/388 configs) and
"zero of N configs beat the base winner". The invariant/flipping margin argument
is kept and restated with the record's own numbers (invariant margins 0.00 x2,
2.30, 4.13, 4.35, 13.81; the flipped 405b row carries 8.59%, so margin does not
separate).

## Bound

`tests/test_1fl2_doc_numbers.py` (6 tests): every decimal in the paragraph must
occur in the landed record AT THE QUOTED PRECISION (0.811 is checked against
band.lo 0.81103 at one place, 2.30 against 2.3, ...); the retired claims must be
gone; the paragraph must cite the record and the fields; MEMBERSHIP IS NOT A
MAPPING, so every flipping-row value is pinned to its own
model/convention/batch row and each flipping row must be named exactly once (a
rotation of the real values across the real rows fails); two negative controls
prove both checks can fail (a decimal the record does not carry is reported
unprovenanced; a rotated mapping is rejected). The plant
`scripts/fs2y_mutations.d/1fl2_retired_table_restored.py` restores "5 of 12" and
"8.79%" and makes 3 of the 4 tests FAIL by assertion.

Ledger row: `1fl2_paragraph_quotes_landed_record`.

## Verification (`bash run.sh`)

`check_numbers.py` prints the record sha, the paragraph size, 15/15 decimals
provenanced, zero retired claims, and the citation; `verify_doc_numbers.sh` also
runs the section-0 docs gate (`scripts/check_docs_model_numbers.py`) because
this edit touches that document. `output.log` is the transcript; `metrics.json`
is derived from it and refuses to be written on any miss.
