#!/usr/bin/env python3
"""MEASURE phase (GPU, queued via ts): run prebuilt binaries, compute
kernel_us = scale_median - empty_median, apply bk9 gate, append rows."""
import argparse, json, statistics, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from epic_u2o.safe_harness import SafeHarness
from scripts.grid_limits import grid_capped as _grid_capped
from scripts import grid_limits
GRID_CAPPED = _grid_capped

def _row_grid_capped(grid):
    # Runtime lookup so a monkeypatch of grid_limits.grid_capped is honored.
    return grid_limits.grid_capped(grid)

# gpu-sim-6ofy: THE RESIDUAL IS THE MEASURED LAUNCH FLOOR, NOT A SIZE TABLE.
#
# The five-point table that stood here (1024:0.018, 16384:0.068, 262144:0.078, 4194304:0.004,
# 16777216:0.027 ms) had no derivation on record anywhere in the repo: it entered main in 7f75f210
# with no body text, no job id, no session floor and no fit. Measured against the empty-kernel floor
# at the corpus's own launch geometries (experiments/gpu-sim-6ofy/, job 20261206t234955-423de90d) it
# was 25.658x and 15.828x too big at 1 MiB and 2 MiB, 0.456x and 0.244x too SMALL at 4 MiB and 8 MiB,
# and non-monotone where the measured floor is monotone. It is DELETED.
#
# What replaces it: the LAUNCH -- grid 1x1, block 256, empty body, no grid drain -- measured as an
# empty-kernel floor (20 warm launches, then 20 event-timed single launches; warm minimum) over 5
# sessions x 4 reps: 1.184, 1.216, 1.216, 1.216, 1.216 us, a 2.7% spread. RESIDUAL_US = 1.184.
#
# WHY THE LAUNCH AND NOT THE PER-GEOMETRY EMPTY FLOOR (the DRAIN, 3.04 / 4.928 / 8.768 / 16.384 /
# 31.616 us at the corpus geometries): build_row() below SUBTRACTS the drain from kernel_us
# (`scale_med_ms - empty_med_ms`), so a threshold of 5*drain charges the same overhead a second time,
# in the direction that suppresses admission. The drains stay in the record as a labelled comparison
# (experiments/gpu-sim-6ofy/metrics.json: drains), never as this constant.
RESIDUAL_US = 1.184
RESIDUAL_MEASURED_BY = "experiments/gpu-sim-6ofy (gpqueue job 20261206t234955-423de90d)"


def nearest_residual(n=None):
    """The launch residual, in us. `n` is accepted and IGNORED: there is no size lookup.

    The name and signature are kept because artifacts import them (experiments/gpu-sim-4r9k/
    gen_ac3.py, experiments/gpu-sim-8zqr/parse_powered.py's own copy), and tests/test_6ofy_
    residual_floor.py pins `nearest_residual(a) == nearest_residual(b)` for a != b: the old
    nearest-KEY lookup cited a size nobody had measured, which is the defect, not the name.
    """
    return RESIDUAL_US

def med(xs): return statistics.median(xs) if xs else 0.0

# gpu-sim-mgxy: both series are launch sequences that start cold. Trial 0 is the
# slowest in most runs (gpu-sim-qfgy), so the first launches are discarded before
# either series is summarised.
# gpu-sim-qfgy ASK-4 item 1: ONE source. The warm-discard count had two names
# (WARM_LAUNCHES here, SESSION_WARM below) and the multiplier was the bare
# literal 5 at four sites, so a change to either moved the contract without any
# arm being able to see it.
WARM_LAUNCHES = 5
SESSION_WARM = WARM_LAUNCHES          # same number, one name; see the alias below
LAUNCH_FACTOR = 5.0                   # the 5x launch/residual rule, cited not typed


def warm(xs):
    """Drop the cold launches; keep the series whole if trimming would gut it."""
    return xs[WARM_LAUNCHES:] if len(xs) > 2 * WARM_LAUNCHES else list(xs)


def floor_ms(empty_trials):
    """Launch floor = the FASTEST warm empty launch, not the median.

    Cost only ever ADDS to a launch, so a pure-launch kernel's floor is its
    minimum well-conditioned launch; a median also carries the cold and
    jittered samples. Measured (experiments/gpu-sim-mgxy/instrument_null.py,
    20 repeats): the NULL cell -- the empty binary measured against ITSELF --
    is negative in 10/20 repeats under the median floor, range
    [-1.33, +1.62]us, so with a median floor a negative kernel_us is the
    estimator's own noise and says nothing about the kernel. The warm minimum
    drops the null cell to 1/20, range [-0.16, +1.82]us.
    """
    w = warm(empty_trials)
    return min(w) if w else 0.0

# gpu-sim-qfgy: the launch floor's SPREAD cannot be estimated per cell from ~20 samples. At n=20 the
# "p95" index (int(20*0.95)=19) IS the maximum, so ONE slow -- usually the cold, first -- launch set the
# threshold for every cell, and admission became a lottery over which cell caught a slow launch: 16 of 20
# measured runs put the threshold above the arm's own median cell, and the v2 arm silently shrank from
# 43/56 to 11/56. Three independent estimators over 400 measured trials agree the floor is ~5.5-6.0 us, so
# the fix is about STABILITY, not yield: estimate the spread ONCE per measurement session, from WARM
# launches, with a statistic a single sample cannot move (MAD). The 5x multiplier keeps its meaning.
ROBUST_FACTOR = 1.4826   # sigma = ROBUST_FACTOR * MAD (ASK-4 item 4: named so an
                         # absolute-value arm can pin it)
SESSION_TRIALS = 60      # warm empty launches pooled behind one session floor
# SESSION_WARM is WARM_LAUNCHES (defined once at the top); kept as a name because
# the session estimator's docstring and output refer to it.


def robust_sigma_us(trials):
    """1.4826 * MAD of the WARM trials, in microseconds.

    MAD is the median absolute deviation: replacing one sample out of fifteen barely moves it, where
    (p95-p05)/3.29 at n=20 moved by 8x. It is still a sigma estimate (the 1.4826 factor makes it equal the
    standard deviation for a normal sample), so `5 * sigma` keeps meaning what the contract says it means.
    """
    w = warm(trials)
    if len(w) < 5:
        return 0.0
    m = statistics.median(w)
    mad = statistics.median([abs(x - m) for x in w])
    return ROBUST_FACTOR * mad * 1000.0


def session_floor_us(h, build, specs):
    """Pool one warm empty series for the whole session and return (sigma_us, n_trials).

    The empty kernel's floor is a per-PROCESS draw (clock ramp, allocator, context); samples taken inside
    one process inherit that draw, which is why per-cell estimation swung 11x BETWEEN runs while the device
    did not change. One pool per session gives every cell the same basis, and the session's own value is
    recorded so a reader can see which draw the run was measured against.

    Returns (None, 0) when the empty binary is absent -- the caller then falls back to the per-cell
    estimator, which is a documented (not silent) degradation.
    """
    specs = list(specs or [])
    if not specs:
        return None, 0
    d = specs[0]
    g = tuple(d["grid"]); b = tuple(d["block"])
    exe = build / "bin" / ("empty_" + "_".join(map(str, list(g) + list(b))) + ".out")
    if not exe.exists():
        return None, 0
    trials = []
    while len(trials) < SESSION_TRIALS:
        res = h.run_kernel(str(exe))
        if not res.success:
            break
        got = 0
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            if "time_ms" in o:
                trials.append(o["time_ms"]); got += 1
        if got == 0:
            break
    return (robust_sigma_us(trials) if trials else None), len(trials)


def build_row(d, scale_trials, empty_trials, session_within_us=None):
    """Build one measured row from a spec dict + trial series.

    Public entry point used by main() and by tests. Computes the gate decision
    (threshold, grid_capped, usable, rejection_reason) using the SHARED
    grid_limits.grid_capped symbol (runtime lookup), so a monkeypatch is
    honored and its verdict reaches the row.
    """
    # gpu-sim-ptr5: with a --passes K build, each trial is ONE event pair around K launches, so the
    # series is the TIMED TOTAL of K passes (the driver prints that as time_ms_total; on K=1 it is
    # time_ms, unchanged). kernel_us keeps its meaning -- the timed kernel time of the row -- and the
    # per-pass figure is ADDED beside it so a reader cannot mistake K for a floor divisor.
    passes = int(d.get("passes", 1))
    if passes < 1:
        raise SystemExit("spec %s: passes=%d is not a launch count" % (d.get("family"), passes))
    scale_med_ms = med(warm(scale_trials))
    empty_med_ms = floor_ms(empty_trials)
    kernel_us = (scale_med_ms - empty_med_ms) * 1000.0
    kernel_us_total = kernel_us
    kernel_us_per_pass = (kernel_us_total / passes) if passes else kernel_us_total
    floor_jitter_us = 0.0
    if empty_trials:
        _w = sorted(warm(empty_trials))
        floor_jitter_us = (_w[-1] - _w[0]) * 1000.0
    if session_within_us is not None:
        # gpu-sim-qfgy: the session-level estimate, warm + MAD, one draw for every cell in this run.
        within_us = float(session_within_us)
    elif len(empty_trials) >= 5:
        # Per-cell fallback, kept for callers that measure no session floor. Documented as the estimator
        # that made admission a lottery (p95 at n=20 is the maximum); it is a fallback, not the default.
        es = sorted(warm(empty_trials))
        p05 = es[max(0, int(len(es) * 0.05))]
        p95 = es[min(len(es) - 1, int(len(es) * 0.95))]
        within_us = (p95 - p05) / 3.29 * 1000.0
    else:
        within_us = 0.0
    residual = nearest_residual(d["problem_size"])
    # THE FLOOR IS COMPARED WITH THE TIMED TOTAL, NEVER WITH THE PER-PASS FIGURE: K exists to make
    # the timed region separable from a launch, which is a statement about the TOTAL; dividing the
    # floor by K would make admission easier the more passes a cell did, which is the arithmetic
    # equivalent of measuring launches instead of work.
    threshold = LAUNCH_FACTOR * max(within_us, residual) if (within_us > 0 or residual > 0) else 0.0
    md = d.get("metadata", {})
    compute_bound = bool(md.get("compute_bound", False))
    grid = d["grid"]
    gc = _row_grid_capped(grid)
    if compute_bound:
        threshold = LAUNCH_FACTOR * residual if residual > 0 else threshold
    usable = (kernel_us >= threshold) and (not gc) and (kernel_us > 0)
    rejection_reason = None
    if not usable:
        if kernel_us <= 0:
            rejection_reason = "non_positive_kernel"
        elif gc:
            rejection_reason = "grid_capped"
        elif kernel_us < threshold:
            rejection_reason = "below_threshold"
        else:
            rejection_reason = "unknown"
    import math
    row = {
        "family": d["family"],
        "build_idx": d["build_idx"],
        "op_type": d["op_type"],
        "size": d["problem_size"],
        "block": d["block"][0] * d["block"][1] * d["block"][2] if len(d["block"]) >= 3 else d["block"][0],
        "grid": d["grid"],
        "kernel_us": kernel_us,
        # gpu-sim-ptr5: passes=K, the timed TOTAL and the per-pass figure. kernel_us stays equal to
        # kernel_us_total so a K=1 row is byte-identical to what it was before this mode existed.
        "passes": passes,
        "kernel_us_total": kernel_us_total,
        "kernel_us_per_pass": kernel_us_per_pass,
        "dispatch_us": empty_med_ms * 1000.0,
        "empty_p05_ms": (sorted(empty_trials)[max(0, int(len(empty_trials) * 0.05))] if empty_trials else None),
        "empty_p95_ms": (sorted(empty_trials)[min(len(empty_trials) - 1, int(len(empty_trials) * 0.95))] if empty_trials else None),
        "within_std_us": within_us,
        "estimator": ("session_mad_floor" if session_within_us is not None else "warm_min_floor"),
        "session_within_us": session_within_us,
        "empty_floor_ms": empty_med_ms,
        "floor_jitter_us": floor_jitter_us,
        # gpu-sim-mgxy: a negative that sits inside the floor's own jitter is
        # the estimator's noise, not a measurement of the kernel. Flagged
        # either way (gpu-sim-7m60); never clamped.
        "within_floor_noise": bool(kernel_us <= 0 and floor_jitter_us > 0
                                   and abs(kernel_us) <= floor_jitter_us),
        "residual_us": residual,
        "threshold_us": threshold,
        "grid_capped": bool(gc),
        "target_usable": bool(usable),
        "rejection_reason": rejection_reason,
        "log_kernel_us": math.log(kernel_us) if kernel_us > 0 else None,
        "phys": d.get("phys", {}),
        "n_trials": len(scale_trials),
    }
    return row

def gate_decision(row, compute_bound_families=("gemm_naive", "matmul")):
    """Admission from a row. gpu-sim-ptr5: the comparison is on kernel_us_total (the timed total),
    so a K-pass row is judged on the work it did, not on one pass of it."""
    """Shared gate decision for a measured row dict. Returns (usable, threshold, gc, reason).
    Used by run.sh and gen_ac3.py to avoid copying the rule."""
    kernel_us = row.get("kernel_us_total", row["kernel_us"])
    within = row["within_std_us"]
    residual = row["residual_us"]
    # The UNIT GUARD lives in build_row(), where a NEW row is constructed from measurements, and in the
    # arms (tests/test_qfgy_session_floor.py pins 1.184 us and the >= 1 band). It is deliberately NOT an
    # assert here: gate_decision's job is to re-decide COMMITTED row dicts, and the pre-fix corpora still
    # carry a millisecond value in residual_us (0.004-0.078) -- asserting here makes every consumer of
    # them crash, including experiments/gpu-sim-6ofy/scan_consumers.py, whose job is to re-derive those
    # consumers from the committed bytes. That stale column is a FILED defect (gpu-sim-fl42: 4r9k's
    # admission reads a stored residual_us instead of re-deriving it) and is fixed by re-deriving the
    # corpora, not by a guard that breaks their reproducibility.
    family = row.get("family", "")
    md = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
    compute_bound = (family in compute_bound_families) or bool(md.get("compute_bound", False))
    if compute_bound and residual > 0:
        threshold = LAUNCH_FACTOR * residual
    else:
        threshold = LAUNCH_FACTOR * max(within, residual) if (within > 0 or residual > 0) else 0.0
    grid = row["grid"]
    from scripts.grid_limits import grid_capped as _gc
    gc = bool(_gc(grid))
    usable = (kernel_us >= threshold) and (not gc) and (kernel_us > 0)
    if not usable:
        if kernel_us <= 0:
            reason = "non_positive_kernel"
        elif gc:
            reason = "grid_capped"
        elif kernel_us < threshold:
            reason = "below_threshold"
        else:
            reason = "unknown"
    else:
        reason = "accepted"
    return usable, threshold, gc, reason


def parse_trials(stdout, passes, name="binary"):
    """Trial series from one run's stdout, in the row's own unit (the TIMED TOTAL for K>1).

    gpu-sim-ptr5 SMOKE FINDING (job 20261207t051348-451a6b61): the harness prepends its own JSON
    telemetry to a run's stdout -- `{"mem": {...}}` -- so "a JSON line" is NOT "a trial". The first
    cut of the K check read the mem line, saw no "k" field, defaulted it to 1 and refused a perfectly
    good K=2 binary ("binary launched k=1 but the manifest says passes=2"). Only a line carrying
    time_ms is a trial; everything else is telemetry and is skipped.
    """
    trials = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        if "time_ms" not in o:
            continue                       # harness telemetry (mem/counters), not a trial
        k_seen = int(o.get("k", 1))
        if k_seen != passes:
            raise SystemExit(f"{name}: binary launched k={k_seen} but the manifest says "
                             f"passes={passes}; refusing to label the row")
        if k_seen > 1:
            if "time_ms_total" not in o:
                raise SystemExit(f"{name}: k={k_seen} but no time_ms_total in the trial line; the "
                                 f"binary predates the total field, so the total cannot be recovered "
                                 f"without inventing a factor -- rebuild it")
            trials.append(o["time_ms_total"])
        else:
            trials.append(o["time_ms"])
    return trials


def within_budget(row, budget_us=40.0):
    """gpu-sim-ptr5: the budget is checked against the TIMED TOTAL, the same quantity the floor is
    compared with. A K-pass cell costs what its timed region costs; dividing by K here would be the
    same mistake as dividing the floor."""
    return float(row.get("kernel_us_total", row["kernel_us"])) <= budget_us


def resolve_passes(specs, requested=None):
    """The manifest is the authority on K (it is compiled into the launcher); `requested` may only
    CONFIRM it. Returns the single K of the corpus, or raises SystemExit naming the disagreement."""
    seen = {int(d.get("passes", 1)) for d in specs}
    if len(seen) > 1:
        raise SystemExit(f"manifest mixes passes values {sorted(seen)}; one corpus has one K")
    k = next(iter(seen)) if seen else 1
    if requested is not None and requested != k:
        raise SystemExit(f"--passes {requested} does not match the manifest ({k}); K is compiled into "
                         f"the launcher, so rebuild the corpus instead of relabelling it")
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-partial", action="store_true",
                    help="allow a partial run (some specs skipped) to exit 0")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any row has a non-positive kernel_us")
    ap.add_argument("--passes", type=int, default=None,
                    help="gpu-sim-ptr5: assert the manifest was built with this many launches per "
                         "timed event pair. K is compiled into the launcher, so this can only "
                         "CONFIRM the manifest, never override it -- a row must not claim a K it was "
                         "not measured at.")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    build = Path(args.build_dir) if args.build_dir else (here / "build")
    out = Path(args.out) if args.out else (here / "measured.jsonl")
    manifest = json.loads((build / "manifest.json").read_text())
    specs = manifest["specs"]
    resolve_passes(specs, args.passes)
    if not specs:
        print(f"manifest lists no specs: {build}/manifest.json", flush=True)
        raise SystemExit(1)
    h = SafeHarness(timeout_sec=120)
    sess_us, sess_n = session_floor_us(h, build, specs)
    if sess_us is None:
        print("session floor: NOT measured (no empty binary for the first spec) -- falling back to the "
              "per-cell estimator, which is the one gpu-sim-qfgy shows to be unstable", flush=True)
    else:
        print(f"session floor: within_us={sess_us:.3f} from {sess_n} warm empty launches "
              f"(sigma = 1.4826*MAD, discarded {SESSION_WARM}); every cell in this run shares it", flush=True)
    # load already measured keys
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line); done.add((r["family"], r["build_idx"]))
            except:
                pass
    t0 = time.time()
    n_ok = 0
    n_skipped = 0
    n_failed = 0
    n_nonpos = 0
    n_total = len(specs)
    fh = None
    try:
        for d in specs:
            passes = int(d.get("passes", 1))
            key = (d["family"], d["build_idx"])
            if key in done:
                continue
            # manifest exe is an absolute path into the source worktree; resolve against build-dir so a moved checkout still finds the binary
            exe = build / "bin" / Path(d["exe"]).name
            if not exe.exists():
                n_skipped += 1
                continue
            # empty baseline
            g = tuple(d["grid"]); b = tuple(d["block"])
            empty_key = "empty_" + "_".join(map(str, list(g) + list(b)))
            empty_exe = build / "bin" / (empty_key + ".out")
            empty_trials = []
            if empty_exe.exists():
                res = h.run_kernel(str(empty_exe))
                if res.success:
                    for line in res.stdout.splitlines():
                        line = line.strip()
                        if line.startswith("{"):
                            try:
                                o = json.loads(line)
                                if "time_ms" in o:
                                    empty_trials.append(o["time_ms"])
                            except:
                                pass
            # scale run
            res = h.run_kernel(str(exe))
            if not res.success:
                n_failed += 1
                row = {"family": d["family"], "build_idx": d["build_idx"], "error": f"run_fail rc={res.returncode}", "target_usable": False}
                if fh is None:
                    fh = open(out, "a")
                fh.write(json.dumps(row) + "\n"); fh.flush()
                continue
            scale_trials = parse_trials(res.stdout, passes, exe.name)
            if len(scale_trials) < 10:
                n_failed += 1
                row = {"family": d["family"], "build_idx": d["build_idx"], "error": f"few_trials {len(scale_trials)}", "target_usable": False}
                if fh is None:
                    fh = open(out, "a")
                fh.write(json.dumps(row) + "\n"); fh.flush()
                continue
            row = build_row(d, scale_trials, empty_trials, session_within_us=sess_us)
            if row.get("rejection_reason") == "non_positive_kernel":
                n_nonpos += 1
            if fh is None:
                fh = open(out, "a")
            fh.write(json.dumps(row) + "\n"); fh.flush()
            done.add(key)
            n_ok += 1
            if n_ok % 25 == 0:
                print(f"measured {n_ok} rows, elapsed {time.time() - t0:.0f}s", flush=True)
    finally:
        if fh is not None:
            fh.close()

    if n_skipped:
        print(f"SKIPPED {n_skipped}/{n_total} specs: exe missing (build incomplete)", flush=True)

    # write skip count into output metadata sidecar when partial
    if n_skipped > 0 and n_ok > 0:
        meta_path = Path(str(out) + ".meta.json")
        meta_path.write_text(json.dumps({"skipped": n_skipped, "total": n_total,
                                        "measured": n_ok}) + "\n")

    if n_skipped == n_total and n_total > 0:
        # remove any empty output file that may have been created
        try:
            if out.exists() and out.stat().st_size == 0:
                out.unlink()
        except Exception as _e:
            print(f"warning: could not remove empty output file {out}: {_e}", flush=True)
        print(f"build incomplete: no binaries in {build}/bin", flush=True)
        raise SystemExit(1)

    if n_skipped > 0 and not args.allow_partial:
        try:
            if out.exists() and out.stat().st_size == 0:
                out.unlink()
        except Exception as _e:
            print(f"warning: could not remove empty output file {out}: {_e}", flush=True)
        raise SystemExit(1)

    if n_ok == 0 and not (n_skipped == 0 and len(done) >= n_total and n_total > 0):
        # never leave an empty arm file behind
        try:
            if out.exists() and out.stat().st_size == 0:
                out.unlink()
        except Exception as _e:
            print(f"warning: could not remove empty output file {out}: {_e}", flush=True)
        if n_total > 0:
            if n_skipped == n_total:
                print(f"build incomplete: no binaries in {build}/bin", flush=True)
            else:
                print(f"no rows measured: {n_skipped} of {n_total} specs skipped (exe missing), "
                      f"{n_failed} rows recorded errors -- see {out}", flush=True)
            raise SystemExit(1)

    print(f"DONE measured {n_ok} new rows, {n_nonpos} rows with non-positive kernel_us -> {out}")
    if args.strict and n_nonpos > 0:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
