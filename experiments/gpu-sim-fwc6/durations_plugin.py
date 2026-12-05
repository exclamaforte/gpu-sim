"""gpu-sim-fwc6: per-test WALL and CPU time for one suite run.

Loaded with `-p durations_plugin` by measure_durations.py. For each test it
brackets setup..teardown (the window a pytest report calls setup+call+teardown)
and records:

  * wall_s -- time.monotonic() delta;
  * cpu_s  -- CPU delta over the same window, INCLUDING waited children
              (utime+stime+cutime+cstime): the suite's expensive tests are
              subprocess-driven, and os.times() alone reports 0.0 s for a test
              that spent a minute inside a child (measured: the 409 s append-only
              walk showed cpu 0.0 in the first pass).

Both are recorded because the box is shared: wall time moves by an order of
magnitude with a foreign job's thread count, while CPU time is far less
sensitive to a noisy neighbour (PI note on this bead, 2026-11-03). The pair is
what lets a reader tell "slow test" from "busy neighbour".

The session writes GPUSIM_DURATIONS_OUT (a JSON object: nodeid -> [wall, cpu])
if that variable names a path. Nothing else is written.
"""
import json
import os
import time

DATA = {}


def _cpu_seconds():
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def pytest_runtest_setup(item):
    DATA[item.nodeid] = {"t0": time.monotonic(), "c0": _cpu_seconds()}


def pytest_runtest_teardown(item, nextitem):
    rec = DATA.get(item.nodeid)
    if not rec or "t0" not in rec:
        return
    t1 = time.monotonic()
    rec["wall_s"] = round(t1 - rec["t0"], 3)
    rec["cpu_s"] = round(_cpu_seconds() - rec["c0"], 3)


def pytest_sessionfinish(session, exitstatus):
    out = os.environ.get("GPUSIM_DURATIONS_OUT")
    if not out:
        return
    tests = {nodeid: [rec["wall_s"], rec["cpu_s"]]
             for nodeid, rec in DATA.items() if "wall_s" in rec}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"tests": tests}, fh, indent=0, sort_keys=True)
        fh.write("\n")
