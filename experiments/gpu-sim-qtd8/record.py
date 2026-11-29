#!/usr/bin/env python3
"""Turn the committed arms and one queue job into the bead's record.

One writer, deterministic: metrics.json is a function of arms/*.json and the job id, so the
gate can regenerate it and byte-compare.  Nothing here reads the host's paths into the
record -- the queue log is copied with its checkout path and $HOME normalised out, and the
script refuses to write if either survives.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = HERE / "arms"
STORE = Path.home() / ".local/state/gpqueue/jobs"


def load_arm(name):
    p = ARMS / f"{name}.json"
    try:
        d = json.loads(p.read_text())
    except ValueError:
        # A crash IS the measurement: arm D's device-use path dies with SIGSEGV, and an
        # empty file is the only trace it leaves.  Recorded as such, not skipped.
        err = (ARMS / f"{name}.err").read_text(errors="replace").strip().splitlines()
        return {"verdict": "ARM PRODUCED NO JSON (crashed)", "driver_lib": None,
                "driver_count": None, "roundtrip_agreeing": 0, "roundtrip_total": 0,
                "runtime_count": None, "runtime_import_error": (err[-1] if err else None),
                "device0_name": None, "device0_bus": None, "device0_sm": None}
    drv = [r for r in d["records"] if r["layer"] == "driver" and "dev" in r]
    rt = [r for r in d["records"] if r["layer"] == "runtime"]
    count = [r for r in d["records"] if r.get("call") == "cuDeviceGetCount"]
    rc_count = [r for r in rt if r.get("call") == "cudaGetDeviceCount"]
    props = [r for r in rt if str(r.get("call", "")).startswith("get_device_properties(0)")]
    return {
        "verdict": d["verdict"],
        "driver_lib": next((r.get("value") for r in d["records"]
                           if r.get("call") == "dlopen"), None),
        "driver_count": count[0].get("value") if count else None,
        "roundtrip_agreeing": sum(1 for r in drv if (r.get("roundtrip") or {}).get("agrees")),
        "roundtrip_total": len(drv),
        "runtime_count": rc_count[0].get("value") if rc_count else None,
        "runtime_import_error": next((r.get("note") for r in rt if r.get("call") == "import torch"
                                      and r.get("rc") is None), None),
        "device0_name": props[0].get("name") if props else None,
        "device0_bus": props[0].get("pci_bus_id") if props else None,
        "device0_sm": props[0].get("multi_processor_count") if props else None,
    }


def main():
    job = sys.argv[1]
    arms = {p.stem: load_arm(p.stem) for p in sorted(ARMS.glob("*.json"))}
    store = STORE / f"{job}.json"
    rec = json.loads(store.read_text()) if store.exists() else {}
    log = STORE / f"{job}.log"
    out = HERE / "queue" / f"{job}.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = log.read_text(errors="replace") if log.exists() else ""
    text = text.replace(str(HERE.parents[1]), "<worktree>").replace(str(Path.home()), "<home>")
    if "/home/" in text or ".lab/wt" in text:
        sys.exit("record: a host path survived normalisation; refusing to write")
    out.write_text(text)
    (HERE / "output.log").write_text(text)
    d = {
        "bead": "gpu-sim-qtd8",
        "job": job,
        "job_state": rec.get("state"),
        "job_exit_code": rec.get("exit_code"),
        "arms": arms,
        # The criteria are about the MODELLED stack.  A first version compared "runtime
        # count == driver count" in any arm and was satisfied by arm A, where both are 1
        # because both are the REAL driver and the REAL runtime -- agreement about
        # nothing.  Every criterion below therefore requires the modelled count.
        "criteria": {
            "reverse_lookup_accepts_published": (
                any(a["driver_count"] == 8 for a in arms.values())
                and all(a["roundtrip_agreeing"] == a["roundtrip_total"] > 0
                        for a in arms.values() if a["driver_count"] == 8)),
            "counts_agree_in_one_process": any(
                a["driver_count"] == 8 and a["runtime_count"] == 8 for a in arms.values()),
            "properties_are_modelled": any(
                a["driver_count"] == 8 and a["device0_name"] == "NVIDIA B300"
                for a in arms.values()),
        },
        # The gate citation is the one field a re-run cannot derive: it names a gate run on
        # the tip that CARRIES this record, so it is supplied by the submitter (the same
        # discipline as the other beads) and defaults to the declared-unverifiable form.
        "gate": os.environ.get(
            "QTD8_GATE_CITATION",
            "UNVERIFIABLE FOR THIS TIP: no gate has run on the tip carrying this record yet; "
            "handle none; "
            "delta none: metrics.json is regenerated from the committed arms by record.py, so "
            "the same measurements produce the same record on any tip"),
        "log_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    metrics = HERE / "metrics.json"
    metrics.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
    jobjson = HERE / "job.json"
    # The store's command carries the checkout path it ran from.  A committed artifact may
    # not (the same rule the log copy follows), so it is normalised and then CHECKED.
    cmd = rec.get("cmd") or rec.get("command") or "bash experiments/gpu-sim-qtd8/run.sh"
    if isinstance(cmd, list):
        cmd = " ".join(cmd)
    cmd = cmd.replace(str(HERE.parents[1]), "<worktree>").replace(str(Path.home()), "<home>")
    if "/home/" in cmd or ".lab/wt" in cmd:
        sys.exit("record: a host path survived normalisation in the command; refusing")
    entry = {
        "job_id": job,
        "command": cmd,
        "exit_code": rec.get("exit_code"),
        "queue_state": rec.get("state"),
        "log": f"experiments/gpu-sim-qtd8/queue/{job}.log",
    }
    jobjson.write_text(json.dumps({"bead": "gpu-sim-qtd8", "gpu_used": True,
                                   "jobs": [entry], "cpu_runs": []},
                                  indent=2, sort_keys=True) + "\n")
    print(f"record: {metrics.name}, {jobjson.name}, queue/{job}.log")


if __name__ == "__main__":
    main()
