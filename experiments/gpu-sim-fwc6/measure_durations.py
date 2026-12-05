#!/usr/bin/env python3
"""gpu-sim-fwc6: measure the suite's per-test durations (the bead's artifact).

Runs the SAME command the gate runs (`python -m pytest -m "not multiproc"
tests/`, CPU-only, pins set), plus the durations plugin, and writes:

  * durations.json -- nodeid -> [wall_s, cpu_s] for every test that ran;
  * conditions.json -- WHEN and on WHAT this measurement was taken (cpu quota,
    load1, host idle over a 10 s window, MemAvailable). Timings are only
    readable against the conditions they were taken under; the record itself
    stays a pure function of durations.json.

Usage: measure_durations.py <out-dir> [-- pytest args...]
Never writes outside <out-dir> (which run.sh puts under .lab/tmp).
"""
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
PLUGIN = HERE / "durations_plugin.py"


def _idle_percent(window=10.0):
    def stat():
        vals = [int(x) for x in
                pathlib.Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        return vals[3] + vals[4], sum(vals)
    i0, t0 = stat()
    time.sleep(window)
    i1, t1 = stat()
    return round(100.0 * (i1 - i0) / max(1, t1 - t0), 1)


def _mem_available_mb():
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return None


def _cpu_max():
    try:
        return pathlib.Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    except OSError:
        return None


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    out = pathlib.Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []

    env = dict(os.environ)
    env.update({
        "PYTHONPYCACHEPREFIX": str(REPO / ".lab" / "tmp" / "pycache"),
        "CUDA_VISIBLE_DEVICES": "",
        # the measurement must see EVERY test: the full lane, not the fast one
        "GPUSIM_FULL_SUITE": "1",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "GPUSIM_DURATIONS_OUT": str(out / "durations.json"),
    })
    for key in ("LAB_ROOT", "LAB_ROLE", "LAB_BRIDGE_SOCK"):
        env.pop(key, None)
    command = [sys.executable, "-m", "pytest", "-m", "not multiproc",
               "tests/", "-p", "durations_plugin", "-p", "no:cacheprovider",
               "-q"] + extra
    env["PYTHONPATH"] = str(HERE) + os.pathsep + env.get("PYTHONPATH", "")

    load1 = os.getloadavg()[0]
    idle = _idle_percent()
    t0 = time.time()
    proc = subprocess.run(command, cwd=str(REPO), env=env, text=True,
                          capture_output=True)
    wall = round(time.time() - t0, 1)
    (out / "suite.log").write_text((proc.stdout or "") + (proc.stderr or ""))
    conditions = {
        "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": wall,
        "exit_code": proc.returncode,
        "command": ["python", "-m", "pytest", "-m", "not multiproc", "tests/",
                    "-p", "durations_plugin", "-p", "no:cacheprovider", "-q"]
                   + extra,
        "host": {"cpu_max": _cpu_max(), "load1": round(load1, 2),
                 "idle_pct": idle, "mem_available_mb": _mem_available_mb()},
    }
    (out / "conditions.json").write_text(json.dumps(conditions, indent=2) + "\n")
    print("suite exit %d in %.1fs; durations -> %s"
          % (proc.returncode, wall, out / "durations.json"))
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
