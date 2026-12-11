"""shard: y9or_load_invariance

Breaks the record's headline consistency: metrics.json's `modelled_s` no longer
equals the enforced_s the ten committed runs report.  That is the shape a
hand-edited or non-recomputed record takes (the FINDING quoting a number the runs
do not show), and the bound test must catch it.

Measured polarity: with this line mutated the bound arm FAILS; restored
byte-identically, it passes.
"""
MUTATIONS = {
    'y9or_load_invariance': (
        'experiments/gpu-sim-y9or/metrics.json',
        '  "modelled_s": 0.00183533,',
        '  "modelled_s": 0.00183503,',
    ),
}
