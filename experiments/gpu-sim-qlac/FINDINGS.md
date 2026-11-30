# gpu-sim-qlac — GPU work goes through the queue, and the guard for that must see the leak

## The measured leak

`experiments/gpu-sim-hqxw/measure.py` spawned two `allreduce_test_size` ranks:

    bin_ = M3D8 / "build" / "allreduce_test_size"
    procs[rank] = subprocess.Popen([str(bin_), ...])
    rcs = {r: p.wait(timeout=180) for r, p in procs.items()}

`p.wait(timeout=...)` **raises** on timeout; it kills nothing. Two ranks held the shared GPU at
100% for 2.5 minutes (942 MiB each) after their parent had given up, with no queue record, and
were killed by hand — twice in one evening (`4153204`/`4152484`, then `58423`/`67361`).
`scripts/gpu_run.sh` already existed and documented this exact failure; the spawn never used it.

## What changed

**`scripts/gpu_run.sh` submits to gpqueue.** `<timeout>` becomes the job's `--max-runtime`; `ts`
returns the id; the wrapper waits, copies the queue log to `--log`, appends the id to `--job-file`
(so an artifact can cite it), and exits with the job's own exit code (124 when the queue killed
it). A submission that yields no job id **fails closed** (exit 2) and never runs the command.

**`scripts/check_gpu_spawns.py`** refuses a GPU binary spawned outside it, with three rules:

| rule | what it refuses | why |
|---|---|---|
| A: queue, not a timeout | `timeout 180 <gpu-bin>` in `experiments/*/{measure.py,run.sh}` | a timeout bounds one child, records nothing, bounds no process group — the leaked ranks had exactly this shape |
| B: no orphans | a GPU spawn elsewhere under `experiments/` without its own session and a group kill (`start_new_session`/`os.setsid`/`PR_SET_PDEATHSIG` + a group kill) | tonight's leaks were children outliving their parent |
| C: the job id | an experiment that spawns GPU work without ≥1 resolving gpqueue id (and `--job-file`) in its artifact | GPU work without a job id is unverifiable |

Detection resolves path **expressions** and `ldd` linkage, not only string constants: the first
version of the check missed the measured leak (`bin_` is a `BinOp`, `str(bin_)` is a `Call`), and
that false negative is now a pinned test. A guard that cannot see its motivating shape is the
defect class it exists to refuse.

Rule B found a **live** case on main: `experiments/gpu-sim-pkb/test_pkb.py` spawned
`allreduce_test` with `communicate(timeout=30)` and then `p.kill()`, which reaps one pid and
nothing else. It now starts a new session and kills the group, so this branch is green rather
than waiving it.

## Evidence (CPU only, 1.4 s, no GPU)

`tests/test_qlac_gpu_spawn_guard.py`, 8 tests: the tree is clean; the measured leak shape is
caught at `measure.py:6`; a `timeout`-wrapped direct spawn is a violation; a queued spawn with no
job id is a violation; the complete contract passes; a helper with and without session+group kill;
and `gpu_run.sh` with a failing `ts` exits 2 with `SUBMISSION FAILED` and does **not** run the
command (a marker file must not exist). The ledger row binds the non-vacuity test and its plant
blinds the name detector, so the bound test fails by assertion.

Queue routing measured, not asserted: `gpu_run.sh 1m -- echo` produced job
`20261130t090529-21d569d1` (exit 0, record in `~/.local/state/gpqueue/jobs/`) and a deliberate
`exit 7` was preserved end to end.

## Ordering

This lands first. The guard flags `experiments/gpu-sim-hqxw/measure.py:67`; that branch routes the
collective through `gpu_run.sh` with a `run_ranks` helper that starts its own session and kills the
group, and it is re-submitted only after this lands, so main's suite never goes red on the guard.
