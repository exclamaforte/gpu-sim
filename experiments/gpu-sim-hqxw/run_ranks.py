#!/usr/bin/env python3
"""Run the two ranks of one collective, and make sure they cannot outlive this process.

gpu-sim-qlac, 2026-11-30: the leak this file exists to prevent was a parent that spawned two
`allreduce_test_size` ranks and then gave up. `subprocess.Popen(...).wait(timeout=180)` RAISES on
timeout and kills nothing, so the ranks kept the shared GPU at 100% for 2.5 minutes, 942 MiB each,
with nothing left to reap them -- killed by hand, twice in one evening.

THE RULES THIS FILE FOLLOWS (and scripts/check_gpu_spawns.py enforces statically):
  * it is never invoked directly: `scripts/gpu_run.sh` submits it to gpqueue, so the run has a job
    id, a wall clock and a queue-side kill;
  * each rank is started in its OWN SESSION (`start_new_session=True`) and, where the kernel
    supports it, with PR_SET_PDEATHSIG so the child dies when this parent does;
  * on timeout, on any exception and on SIGINT/SIGTERM, the WHOLE process group of each rank is
    killed with SIGKILL and reaped.

USAGE (through the wrapper):
    scripts/gpu_run.sh 180s -L "hqxw: 4 MiB collective" -- python3 experiments/gpu-sim-hqxw/run_ranks.py \
        --bin <allreduce_test_size> --uid <path> --size-bytes <n> --trace-dir <dir> --tag <tag> \
        -- plugin-env...
"""
import argparse
import ctypes
import os
import signal
import subprocess
import sys
import time

HAVE_PRCTL = False
try:  # PR_SET_PDEATHSIG is Linux-only; the session + group kill is the portable half.
    _libc = ctypes.CDLL("libc.so.6", use_errno=True)
    HAVE_PRCTL = hasattr(_libc, "prctl")
except OSError:
    _libc = None

PR_SET_PDEATHSIG = 1


def _child_preexec():
    """Ask the kernel to SIGKILL this child if its parent dies (best effort)."""
    if HAVE_PRCTL:
        try:
            _libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
        except Exception:
            pass


def kill_group(p):
    """Kill and reap the process GROUP a rank leads (it was started with start_new_session)."""
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            p.kill()
        except ProcessLookupError:
            pass
    try:
        p.communicate(timeout=10)
    except (subprocess.TimeoutExpired, ValueError):
        pass


def reap_segments(run_id, pids):
    """Unlink the /dev/shm segments THIS run created, and only those.

    gpu-sim-ueel: killing the processes was not enough. On 2026-11-30 nine abandoned ranks held
    8.5 GB of VRAM for 11.7 h AND left 19 `gpusim-hqxw-4mib-*` segments (1.8 GB) in /dev/shm that
    nobody owned -- the ranks' names were known to the run and never removed.

    Two shapes must both be handled, because the naming contract changed underneath us (a landed
    branch appends the owner pid; older builds do not):
      /gpusim-<run_id>            no owner in the name -- the run's name, unlink it
      /gpusim-<run_id>-<pid>      owner in the name -- unlink only when <pid> is a rank WE spawned
    A name we cannot attribute is REPORTED and left alone. A blanket rm of /dev/shm by prefix is
    exactly what the sweeper (gpu-sim-a8mb) must not do, and doing it here would be worse: this
    runs inside every hqxw test.

    The LAUNCHER is an owner too: since gpu-sim-64tp landed, the fabric appends the owner pid to the run
    id, and for a plain `run_ranks.py` launch that owner is THIS process (the ranks compute the name from
    their parent, so they agree on it). Measured the moment the landing reached this branch's base: the
    collective left /dev/shm/gpusim-hqxw-4mib-<rid>-<run_ranks pid> behind, and the test's own assertion
    named it.
    """
    import glob
    removed, kept = [], []
    names = ["/dev/shm/gpusim-" + run_id, "/dev/shm/gpusim-" + run_id + "-*"]
    for path in {p for pat in names for p in glob.glob(pat)}:
        tail = path.rsplit("-", 1)[-1]
        owned = path == "/dev/shm/gpusim-" + run_id or (tail.isdigit() and int(tail) in pids)
        if not owned:
            kept.append(path)
            continue
        try:
            os.unlink(path)
            removed.append(path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            kept.append("%s (%s)" % (path, exc))
    if kept:
        print("run_ranks: segments NOT removed (not attributable to this run): %s"
              % ", ".join(kept), file=sys.stderr)
    return removed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--uid", required=True)
    ap.add_argument("--size-bytes", type=int, required=True)
    ap.add_argument("--trace", required=True, help="prefix; rank r writes <prefix>.r<r>")
    ap.add_argument("--log", required=True, help="prefix; rank r writes <prefix>.r<r>.log")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--env", action="append", default=[],
                    help="KEY=VALUE for the ranks (repeatable)")
    args = ap.parse_args(argv)

    env = dict(os.environ)
    for kv in args.env:
        k, _, v = kv.partition("=")
        env[k] = v

    run_id = None
    for kv in args.env:
        if kv.startswith("GPUSIM_RUN_ID="):
            run_id = kv.split("=", 1)[1]
    if run_id is None:
        run_id = env.get("GPUSIM_RUN_ID")
    procs = {}
    try:
        for rank in (1, 0):                       # the waiting rank starts first
            trace = f"{args.trace}.r{rank}"
            open(trace, "w").close()
            e = dict(env, GPUSIM_RANK=str(rank), GPUSIM_TRACE=trace,
                     NCCL_HOSTID=f"node{rank}")
            log = open(f"{args.log}.r{rank}.log", "w")
            procs[rank] = subprocess.Popen(
                [args.bin, str(rank), "2", args.uid, str(args.size_bytes // 4)],
                env=e, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, preexec_fn=_child_preexec)
            if rank == 1:
                time.sleep(1)
        rcs = {rank: p.wait(timeout=args.timeout) for rank, p in procs.items()}
    except BaseException as exc:                 # includes TimeoutExpired and KeyboardInterrupt
        for p in procs.values():
            if p.poll() is None:
                kill_group(p)
        print(f"run_ranks: FAILED ({type(exc).__name__}: {exc}); every rank group was killed",
              file=sys.stderr)
        # gpu-sim-hqxw: 124 is gpqueue's "the queue killed this job" code, so returning it here
        # made OUR 60 s bound indistinguishable from an infrastructure kill (measured
        # 2026-11-30t163228-bdd3f370: the record said timed_out: False and exit 124, which reads as a
        # queue timeout and was in fact the plant biting). Our own bound gets its own code.
        return 2 if isinstance(exc, subprocess.TimeoutExpired) else 1
    finally:
        for p in procs.values():
            if p.poll() is None:
                kill_group(p)
        # gpu-sim-ueel: the ranks are gone, so their segments are garbage -- including on a CLEAN
        # exit, because allreduce_test_size ends in _exit(0) and skips the library's atexit unlink
        # (gpu-sim-k4k9). Unlink only names this run owns; report the rest.
        if run_id:
            reap_segments(run_id, {p.pid for p in procs.values()} | {os.getpid()})

    print(f"run_ranks: ranks exited {rcs}")
    return 0 if all(rc == 0 for rc in rcs.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
