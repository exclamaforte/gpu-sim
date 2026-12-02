# gpu-sim-hc4w -- two land-blocking coin flips, both decided by the host rather than the branch

Both defects are the same shape: a test asserts a wall-clock or subprocess-derived fact that the machine,
not the code, can change, so a healthy branch reads as a regression on a loaded gate. Neither was fixed by
loosening what the test claims; both were fixed by making the observation independent of the machine.

## 1. A syntax-breaking plant was classified by a SUBPROCESS's report

`tests/test_vuoq_collect_guard.py::test_checker_refuses_syntax_breaking_plant` is load-bearing: it proves
`check_append_only.py` refuses a mutation that makes the target unparseable instead of certifying it as
coverage (gpu-sim-vuoq). The classification came from `pytest --collect-only` output. When the host takes
that subprocess away -- SIGBUS under memory pressure, a timeout, or a pytest that cannot start -- the
collector reports no `IndentationError`, the row falls through to the mutated RUN, and the refusal arrives
as a DIFFERENT sentence. The property held every time; the sentence did not, and the arm asserts the
sentence. On gpu-sim-8kjd's gate that produced base 0 failing / branch 1 failing.

Fix: `plant_verify.syntax_error()` parses the mutated module with `ast` and returns
`<Error> at <path>:<line>`; `check_append_only.py` asks it FIRST and keeps the pytest-collection net only
for import-time errors a parse cannot see. The refusal is now decided locally, and works even when pytest
can report nothing at all -- strictly stronger than the subprocess form.

Arms (each drives the checker as a program and asserts its verdict):
`test_the_syntax_refusal_does_not_depend_on_the_collector` runs the plant with a pytest that cannot start
(a bogus `PYTEST_ADDOPTS`), requires the exact refusal sentence and a restored tree -- and FAILS on the
pre-fix code (measured); `test_the_refusal_classification_is_stable_across_runs` requires one classification
across three runs; the pre-existing acceptance arm is unchanged; an in-process classifier arm is what the
liveness row binds.

## 2. A single wall-clock sample for an uncontended transfer

`tests/test_3v6d2_contention.py::Test3v6d2Contention::test_backward_compat_link_id_negative` took ONE
`perf_counter` sample of a 1 MiB transfer and required it in [0.9, 1.15] ms. The transfer's real cost is
about 1.11 ms, so the window left a few percent of headroom; a single scheduling bump inside that
1.1 ms puts one sample above the ceiling. It refused this bead's gate with the paired base side clean --
the same coin flip, from a second direction.

Fix: take the MINIMUM of several samples (scheduling noise only ever adds elapsed time, so the minimum
approximates the true cost and is immune to the spikes that flipped the single sample) and set the ceiling
where the contended path cannot reach it. The property is "uncontended", and the contended value for this
size and bandwidth is two transfers' worth, which the record states alongside the ceiling and the headroom
it leaves. The separation is preserved; the headroom goes from a few percent to tens of percent.

## What the record contains, and what it deliberately does not

`metrics.json` holds only reproducible facts: the arms (run as programs), the module's pytest count, the
ledger's own plant applied and restored, and the negative-link window, sample count, model cost and
contended value derived by arithmetic from the arm's own source constants.

The noise measurement -- raw single samples versus min-of-5 under the same load -- is a transcript
observation, printed by `run.sh --measure` into `output.log` with the load average it was taken under. It
is not in `metrics.json`, because a wall-clock maximum differs on every run and this record must reproduce
byte-for-byte (gpu-sim-96l8); a transcript is allowed to differ per run.

## Reproduce

    bash experiments/gpu-sim-hc4w/run.sh            # verify: writes nothing, diffs against committed bytes
    bash experiments/gpu-sim-hc4w/run.sh --measure  # regenerate metrics.json and output.log
