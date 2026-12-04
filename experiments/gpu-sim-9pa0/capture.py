#!/usr/bin/env python3
"""gpu-sim-9pa0: drive the three arms through gpqueue and write the record.

    python3 experiments/gpu-sim-9pa0/capture.py --arms 1to1,2to1,plant

Each arm is its OWN gpqueue job (device work), and the artifact carries all three job ids -- no number without
the job id that produced it. The record's claim:

  ratio = busbw(1:1) / busbw(2:1) at the multi-MiB size
    ~2   -> the model and real NCCL agree
    ~1   -> NCCL is not using the declared uplink share (a FINDING: capture NCCL_DEBUG's topology section)
    >2.3 -> arbitration costs more than the model admits (the queueing term vg7i declares UNMODELLED)
  and the PLANT: the 1:1 spec behind a 2:1 label must NOT reproduce the 2:1 number.
"""
import argparse
import json
import re
import subprocess
import time
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GPQUEUE = Path("/home/gabe/Documents/gpqueue/gpqueue.py")
RAW = HERE / "raw"
RESULT_RE = re.compile(r"^RESULT arm=(\S+) tag=(\S+) nranks=(\d+) mean_busbw_gbps=([0-9.]+) spread=([0-9.]+)$", re.M)
DONE_RE = re.compile(r"^9PA0 ARM DONE arm=(\S+) label=(\S+) run_dir=(\S+)$", re.M)


def run_arm(arm, iters, timeout_min):
    cmd = [sys.executable, str(GPQUEUE), "submit", "--max-runtime", "%dm" % timeout_min,
           "--description", "9pa0 NCCL spine-leaf arm=%s" % arm,
           # FAKEIB_RING_MB=256: measured, the 16 MiB tag hangs against the default 64 MiB ring while the
           # 1 MiB tag in the same job passes (job 20261203t001548-adeb408c), and completes with 256
           # (job 20261204t005014-152762d9).
           "--", "env", "ARM=%s" % arm, "ITERS=%d" % iters, "FAKEIB_RING_MB=256",
           "bash", "experiments/gpu-sim-9pa0/run.sh"]
    cp = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO), timeout=timeout_min * 60 + 600)
    if cp.returncode != 0:
        raise SystemExit("gpqueue submit failed for arm %s:\n%s\n%s" % (arm, cp.stdout, cp.stderr))
    # THE ID IS A BARE LINE. `gpqueue submit` prints the job id and nothing else (measured: the first
    # capture run died here with "could not parse the job id" while the id -- 20261204t001411-c4ff48b6 --
    # was sitting in stdout), so match the id SHAPE rather than a "job:" label that is not printed.
    job_id = None
    for line in cp.stdout.splitlines():
        tok = line.strip()
        if re.fullmatch(r"\d{8}t\d{6}-[0-9a-f]{8}", tok):
            job_id = tok
            break
        m = re.search(r"(job|id)\s*[:=]\s*([0-9A-Za-z_-]+)", line, re.I)
        if m and not job_id:
            job_id = m.group(2)
    if not job_id:
        raise SystemExit("could not parse the job id from gpqueue submit:\n" + cp.stdout)
    # WAIT BY POLLING `status --json`, not `wait`. Measured on the first real capture: `wait` returned
    # before the queued job had run, so the arm "did not finish" with an empty log while the job was still
    # sitting in the queue. The queue on this box is shared and can hold a job for hours, so the wait is a
    # deadline, not a stopwatch on the job itself.
    terminal = {"finished", "failed", "canceled", "timed_out", "killed_oom", "killed_underused"}
    deadline = time.time() + timeout_min * 60 + 900
    state = None
    while time.time() < deadline:
        st = subprocess.run([sys.executable, str(GPQUEUE), "status", "--json"], capture_output=True,
                            text=True)
        try:
            for j in json.loads(st.stdout):
                if j.get("id") == job_id:
                    state = j.get("state")
        except ValueError:
            state = None
        if state in terminal:
            break
        time.sleep(15)
    w = type("W", (), {"returncode": 0 if state == "finished" else 1})()
    log = ""
    lg = subprocess.run([sys.executable, str(GPQUEUE), "logs", job_id], capture_output=True, text=True,
                        timeout=600)
    log = lg.stdout + lg.stderr
    results = [{"arm": m.group(1), "tag": m.group(2), "nranks": int(m.group(3)),
                "mean_busbw_gbps": float(m.group(4)), "spread": float(m.group(5))}
               for m in RESULT_RE.finditer(log)]
    done = DONE_RE.search(log)
    if not done:
        raise SystemExit("arm %s (job %s) did not finish; tail:\n%s" % (arm, job_id, log[-4000:]))
    return {"arm": arm, "job_id": job_id, "run_dir": done.group(3), "results": results,
            "exit_ok": w.returncode == 0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="1to1,2to1,plant")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--timeout-min", type=int, default=10)  # the gpqueue agent cap; a longer arm needs a trial pair
    ap.add_argument("--out", default=str(HERE / "metrics.json"))
    a = ap.parse_args(argv)

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    RAW.mkdir(parents=True, exist_ok=True)
    runs = []
    for arm in arms:
        r = run_arm(arm, a.iters, a.timeout_min)
        runs.append(r)
        # the raw per-arm record: metrics.json is a FUNCTION of these files (gen_metrics.build), so the
        # record cannot drift from the runs that produced it.
        (RAW / (arm + ".json")).write_text(json.dumps(r, indent=2) + "\n")
        print("9pa0: arm %s job %s -> %s" % (arm, r["job_id"], RAW / (arm + ".json")))

    def bw(name, tag):
        for r in runs:
            if r["arm"] == name:
                for res in r["results"]:
                    if res["tag"] == tag:
                        return res["mean_busbw_gbps"]
        return None

    small = {arm: bw(arm, "small") for arm in arms}
    large = {arm: bw(arm, "large") for arm in arms}
    ratio = None
    if large.get("1to1") and large.get("2to1"):
        ratio = large["1to1"] / large["2to1"]
    plant_ratio = None
    if large.get("1to1") and large.get("plant"):
        plant_ratio = large["1to1"] / large["plant"]

    verdict = None
    if ratio is not None:
        if 1.7 <= ratio <= 2.3:
            verdict = "model_and_nccl_agree"
        elif ratio < 1.7:
            verdict = "nccl_not_using_the_declared_uplink_share"
        else:
            verdict = "arbitration_costs_more_than_modelled"
    repro = None
    if ratio is not None and plant_ratio is not None:
        repro = abs(plant_ratio - ratio) <= 0.2 * ratio     # the plant reproduced the 2:1 number

    import gen_metrics
    record = gen_metrics.build()
    Path(a.out).write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: record[k] for k in ("busbw_gbps", "ratio_1to1_over_2to1", "model_ratio_vg7i",
                                             "verdict", "plant")}, indent=2))
    if repro:
        print("9PA0 FAIL: the plant REPRODUCED the 2:1 number -- the run is not reading the spec")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
