# gpu-sim-bbx5 — bch9 + elq2 re-derived on the collapsed ring price

**FINDING.** The ring phase is now priced `steps * (alpha + hop_s)` in both
regimes (xyy1, landed as `322a25cb`). bch9's Pareto table and elq2's
`base_winner` were computed through the retired Python mirror
(`epic_cluster/nccl_cost.py`), so on the fixed tree their landed numbers no
longer reproduce. This record is the successor: it carries the corrected table,
a **field-by-field** delta against both landed records, and the pin that makes
the corrected numbers reproducible again.

The landed records were **not** rewritten (append-only). Their bytes are pinned
by sha256 in `metrics.json` (`pins`), and `verify.py` fails if they change.

## What moved (all of it is in `metrics.json`)

Measured on main `1b4f1f80` (the fixed mirror), CPU-only.

| | count |
|---|---|
| moved fields vs `experiments/gpu-sim-bch9/metrics.json` | **32** |
| moved fields vs `experiments/gpu-sim-elq2/metrics.json` | **10** |
| `base_winner` flips | **1** |
| bch9's own elq2 cross-check | 0 → **1 mismatch** |
| aggregate `worst_regret_pct_max` | 3.3173 → **3.3176** |

**The decision that changed:** `llama3-8b / ring all_to_all / batch 1` —
`tp=5 pp=10 cp=16 dp=1 zero=0` → `tp=2 pp=20 cp=20 dp=1 zero=0`. The 3.3%
underpricing of hop latency had picked a different parallel configuration; the
corrected margin is 1.57% → 2.30%.

Rows 2, 3, 6, 7 move their `distinct_winners` factor boundaries (~0.01 in the
fabric factor), rows 5 and 9 move regret (2.7417 → 2.7843; 3.3173 → 3.3176),
rows 4, 6, 7 move margins by ≤0.02 points. **No field moves because of a C code
path**: the whole delta is the Python mirror.

## The superseded pin, and the unpinned window

`experiments/gpu-sim-bch9/run.sh`'s reproducibility check is **retired by
name** in xyy1's FINDING. From xyy1's land until this record lands, bch9/elq2
reproducibility is **UNPINNED** (bch9's `run.sh` is red on the fixed tree — it
diff-checks against a table that can no longer be generated). The replacement
is this record's `verify.py` / `tests/test_bbx5.py`: it asserts the CURRENT
mirror's numbers against this record, with no tolerance — a tolerance that
accepted a mismatch would be a weaker pin than the one it replaces.

## Reproduce

```bash
python3 experiments/gpu-sim-bbx5/gen_record.py   # writes metrics.json
python3 experiments/gpu-sim-bbx5/verify.py       # the pin: exit 0 == WORKING
bash experiments/gpu-sim-bbx5/run.sh             # what job.json cites
```

`gen_record.py` re-runs bch9's and elq2's own generators on the current tree
(they are the code under test; this record does not fork them), walks both
landed records and the fresh outputs field by field, names the flip, and pins
the landed bytes. `verify.py` regenerates the record and requires it byte for
byte, so every stated number is derived, never typed.

## Notes

* The regime is bch9's own: 100×8 fabric, n_gpus=800, band [0.81103, 1.233]
  with 41 log-spaced factors + elq2's 5 (43 unique), batch 1 and 8, all
  conventions in `scaleout_answers`.
* `code.main` is a declared measurement base (`1b4f1f80`), not `HEAD`:
  a floating identity would make the byte-pin a false drift on every tree
  (jg22's lesson). `verify.py` asserts it is an ancestor of HEAD and that the
  mirror really charges the collapsed price.
