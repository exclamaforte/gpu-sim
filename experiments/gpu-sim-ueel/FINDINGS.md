# gpu-sim-ueel: a rank that overruns left the GPU and /dev/shm behind

Measured 2026-11-30: nine `allreduce_test_size` processes spawned by
`tests/test_hqxw_link_table.py::TestTwoRankCollectiveWithTopology` ran **11 h 40 m** after their parent
died -- 942 MiB of VRAM each (9.2 GiB, 100% util at 106 W and 39 C: spin-wait, not work, each main thread
~2.5 h of CPU ticks) -- and 19 `/dev/shm/gpusim-hqxw-4mib-*` segments (1.8 GB) were left with no live
owner. Nothing in gpqueue was running, so the queue could not see any of it: a queued job landing there
would have OOM'd or been culled by `killed_underused`.

## What was already fixed, and what was not

The **process** half was closed by the `gpu_run.sh` rework: ranks live in `run_ranks.py` (own session,
`PR_SET_PDEATHSIG`, `kill_group` in `try/except/finally`) and the run's own bound returns 2 rather than
the queue's 124. `run_ranks` was already killing what it spawned.

What remained, and is fixed here:

1. **The segments outlived the ranks.** Killing them leaves their `/dev/shm` names behind, and the fabric
   cannot clean up after itself: `allreduce_test_size` ends in `_exit(0)`, which skips the library's
   `atexit` unlink (gpu-sim-k4k9) -- so a *successful* run leaks too. `run_ranks` now reaps in its
   `finally`, on success as well as after a kill.
2. **The reap is scoped, not a prefix sweep.** `reap_segments()` removes a name only when it is the run's
   own (`/gpusim-<run_id>`, today's fabric) or carries a pid that is a rank **we spawned** (the
   owner-append naming contract). Anything else is reported and kept. A blanket `rm /dev/shm/gpusim-<p>*`
   is exactly what the sweeper (gpu-sim-a8mb) must not do, and this code runs inside every hqxw test.
3. **The test asserted nothing.** The "the segments are ours: leave nothing behind" loop was a no-op
   stub. The collective helper now asserts zero `gpusim-<run_id>*` segments and zero surviving rank
   processes after every run -- on the real binary, through the queue.

## The measurement in `output.log` (the CPU-side record) and `case_c_evidence.txt` (the case C transcript)

    A  teardown tests (CPU-only)                                     3 passed
    B  overrun reproduced: fake ranks, 3 s bound, real run_ranks
         hang_rc=2 (run_ranks' own bound, not the queue's 124)
         segments for THAT RUN's rid after                           0     (was: 9 procs + 19 segments)
         teardown message present                                    1
         (host-wide note: rank processes running the script or the   host_note_rank_procs
          shared binary anywhere on the host -- transcript only)
    C  case C under the committed mode (CPU-only by construction)    caseC_job=<none>, mode=cpu_fallback
         segments for THAT RUN's rid before / after                  0 / 0
         device citation (a SEPARATE run, cited by id)               job 20261202t132002-b061f410

`<none>` in row C is not a missing citation: it is the record saying that **this run submitted no queue job**
because `run.sh --measure`/`--verify` export `CUDA_VISIBLE_DEVICES=` themselves (see the `cpu_only=1` line that
opens `output.log`). The device run and the CPU record are different runs, and neither claims the other's
provenance:

* the committed `output.log` / `metrics.json` are what `bash run.sh --measure` reproduces on this machine with
  no device visible -- no environment variable to remember, no queue job, byte-reproducible under the gate;
* the device half is queue job `20261202t132002-b061f410`, cited by id in `job.json`: its queue-store record's
  cwd is this worktree and its command is this worktree's `run_ranks.py` (exit 0, log ends
  `run_ranks: ranks exited {1: 0, 0: 0}`). That record holds the INNER ranks' line and **no outer pytest
  summary**; the pytest summary in `case_c_evidence.txt` is this tree's own, printed by the committed test.
  Nothing is re-pasted into the tree. The r1-era job `20261202t111540-1f21a1d1` is deliberately NOT cited: it
  ran the r1-era tree, and no claim here rests on it.

`case_c_evidence.txt` is RE-CREATED BY EVERY RUN: its `mode=` line says which run wrote the copy you are
reading, and its `caseC_job_note=` line says in the same file whether that run submitted the job or whether the
cited job is a separate run (the gate's copy is always the latter). A reviewer following the recipe with the
device visible used to submit real queue jobs -- three of them, one of which timed out -- which is why the
export is now in the script rather than in the instructions.

The three new tests are CPU-only **on purpose**: the teardown is the subject, so the ranks are a script that
creates the segment the fabric would create and then hangs. Device time stays a single cited run.

## Cleanup performed, and how it was checked

Six `gpusim-hqxw-4mib-*` segments from the 2026-11-29 runs were still in `/dev/shm` at measure time. They
were reaped **after an owner check**: `scan_ranks.py` found no process running the binary (0), and `fuser`
was silent for each name. That is the same check the sweeper must do; the sweep itself belongs to
gpu-sim-a8mb, whose classifier still does not list `gpusim-hqxw-*`.

## Open, unproven, and deliberately not claimed

The ranks' own logs end at `VALUE OK` (all 1 048 576 elements correct): they can finish the collective and
still not reach the harness's `sleep`/`_exit(0)` path, spinning in userspace or the driver. `ptrace` was
unavailable (yama `ptrace_scope=1`, no passwordless sudo), so the spin site is **not established**. With
the teardown fixed, an overrun can no longer hold the card for hours, so this is a performance question
rather than a leak -- and it is not answered here.

## Which record is committed, and why it is not the real collective

`run.sh --measure`/`--verify` export the empty device list themselves, so the COMMITTED `metrics.json` is the
CPU-side one on any box's re-run -- a GPU being visible changes nothing: `pytest` is the verbatim `1 skipped, 4
deselected` case-C line, `mode` is `cpu_fallback`, `cpu_only` is derived from the run's own `cpu_only=1` line,
and the fallback's own summary (`3 passed`) plus `case_c_verdict: OK` carry the acceptance. The device half is a separate claim
with its own citation (PI RULE A, a citation must name the code it ran): the real 2-rank collective was run
at THIS rework's code by queue job `20261202t132002-b061f410` -- the queue record's cwd is this worktree and
its command is this worktree's `run_ranks.py`, exit 0, and its log ends `run_ranks: ranks exited {1: 0, 0:
0}`. The earlier job `20261202t111540-1f21a1d1` is deliberately NOT cited any more: it ran the r1-era tree,
and nothing in this record rests on it. It cannot be the committed record because a gate re-run cannot reach
the device, and a record a gate cannot reproduce is exactly a stale claim.

## What is deterministic here, and what deliberately is not

`metrics.json` is a function of the tree and of the run's RESULT: the collector test's own summary, the
segment counts **scoped to this run's own rid** (case B `gpusim-<RID>`, case C `gpusim-<C_RID>`, the rid
handed to the test through `UEEL_CASE_C_RID`), and `job_named` (1 when the artifact named the queue job this
run submitted). It carries no host-wide count -- no process scan, no "all `gpusim-hqxw*` segments" -- because
such a number changes when ANOTHER tenant's process runs or a leftover from another run exists, and then the
record is a function of the host rather than of this tree (PI ruling, 2026-12-02). Those observations are
`host_note_*` lines in `output.log`, where a reader can see them without a byte comparison promising they
are reproducible.

The literal job id lives in `job.json` (the citation) and, only when a run submitted one, in that run's
`output.log` (`caseC_job=<id>.json`). In the committed CPU-mode record `caseC_job` is `<none>` and the line under
it -- `caseC_job_note=this run submitted NO job ... the SEPARATE device run job.json cites is not the source of
any number in this file` -- says so, because `<none>` beside a literal id elsewhere is exactly the "a record
claims a provenance it lacks" defect. It cannot go in `metrics.json` at all: it embeds a timestamp, so a derived
record holding it would differ on every run and could never converge under a byte comparison. `metrics.json` therefore states THAT the run's own job was named and asserted (`job_named: 1`)
and `case_c_verdict: OK` from the run's own verdict line, while the id itself is a citation a reader can look
up in `~/.local/state/gpqueue/jobs`. The 96l8 stage compares `metrics.json` and restores every path the
measuring mode rewrote, so the log's job id neither blocks a stale-record verdict nor leaves the worktree
dirty.
