#!/usr/bin/env python3
"""gpu-sim-ox7m: the A1 probe's record, derived from its committed transcript.

`s2vc` (9acafbe5) made the per-node vdev view OPT-IN: `shim/vdev.c`
`vdev_view_count` returns 8 when `VDEV_VIEW_NODE` is set and 64 otherwise ("the
earlier behaviour").  `probe_vdev.py` set only `VDEV_NODE`, so on main its child
enumerated all 64 devices and five checks failed:
device_count_is_N, cudart_count_is_N, nvml_count_is_N,
nvml_private_count_is_N, nvml_uuids_distinct.

This module turns the probe's transcript into `metrics.json` -- and REFUSES to
write when any check is false, when the identity is not D1's, or when the
committed transcript is not from the node the record claims.  It records the
CLAIMS ONLY: host observations in the probe's JSON (peak RSS, MemAvailable,
free memory, the matmul error, torch version, the real libcudart path) are
excluded, because they are environment and cannot reproduce byte-for-byte.

  python3 gen_metrics.py                  # print the record
  python3 gen_metrics.py --write          # write metrics.json from output.log
  python3 gen_metrics.py --check [PATH]   # derive; cmp with the committed bytes
"""
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
OUT = EXP / "output.log"
JOB = EXP / "job.json"
METRICS = EXP / "metrics.json"
PROBE = ROOT / "experiments" / "gpu-sim-7q3w.4" / "probe_vdev.py"
NODE = 3
N = 8

# Host observations that must never enter the record (they move between runs).
EXCLUDED = ("peak_rss_mib", "mem_available_mib", "nvml_free_gib", "matmul_max_abs_err",
            "torch", "fake_device", "nvml_maps_paths", "nvml_count_rc", "nvml_handle_rc",
            "nvml_init_rc", "nvml_mem_rc", "nvml_name_rc", "is_available",
            "compute_capability")
# Probe check -> the name the stored 7q3w.4 record uses in a_item_map/A1.
STORED_CHECK_NAMES = {
    "device_count_is_N": "device_count_is_N",
    "every_device_named_D1": "name_is_D1",
    "identity_memory_is_D1": "total_mem_is_D1",
    "capability_is_real_12_0": "sm_count_is_D1",
    "nvml_uuids_are_node_local": "uuid_prefix",
    "nvml_private_count_is_N": "nvml_private_count",
    "matmul_ran_on_the_alias": "matmul_err",
}


def fail(msg):
    print("OX7M RECORD REFUSED: " + msg)
    raise SystemExit(1)


def parse(text):
    marker = '{\n  "measured"'
    i = text.index(marker)
    doc, _end = json.JSONDecoder().raw_decode(text[i:])
    return doc


def derive():
    text = OUT.read_text()
    # gfs7m: a committed artifact must not cite the worktree the land prunes.
    # The capture path is real during the run; it is scrubbed to <tree> before
    # commit, and this refusal makes a forgotten scrub impossible to commit.
    if ".lab/" + "wt" in text:
        fail("the transcript cites a prunable worktree path; scrub it to <tree> before committing")
    if 'FAIL:' in text.splitlines()[-1]:
        fail("the committed transcript ends in FAIL")
    doc = parse(text)
    measured, checks = doc["measured"], doc["checks"]
    problems = []
    if measured.get("node") != NODE:
        problems.append("the transcript is from node %r, not %d" % (measured.get("node"), NODE))
    if len(checks) != 14:
        problems.append("expected 14 checks in the probe, found %d" % len(checks))
    false_checks = sorted(k for k, v in checks.items() if v is not True)
    if false_checks:
        problems.append("checks are not all true: %s" % false_checks)
    if (measured.get("device_count"), measured.get("cudart_count"),
            measured.get("nvml_count"), measured.get("_device_count_nvml")) != (N, N, N, N):
        problems.append("device counts are not %d: %r" % (N, {
            k: measured.get(k) for k in ("device_count", "cudart_count", "nvml_count",
                                         "_device_count_nvml")}))
    uuids = measured.get("nvml_uuids") or []
    want_uuids = ["GPU-VDEV-N%d-D%02d" % (NODE, d) for d in range(N)]
    if uuids != want_uuids:
        problems.append("nvml uuids are not node %d's: %r" % (NODE, uuids))
    if set(measured.get("names") or []) != {"NVIDIA B300"}:
        problems.append("device names are not D1's: %r" % (measured.get("names"),))
    if set(measured.get("total_memory_gib") or []) != {288.0}:
        problems.append("total memory is not D1's: %r" % (measured.get("total_memory_gib"),))
    if not (ROOT / "experiments" / "gpu-sim-7q3w.4" / "probe_vdev.py").is_file():
        problems.append("probe_vdev.py is missing")
    else:
        probe = PROBE.read_text()
        if 'env["VDEV_VIEW_NODE"] = str(args.node)' not in probe:
            problems.append("probe_vdev.py does not set VDEV_VIEW_NODE (the wiring is gone)")
        if 'env["VDEV_NODE"] = str(args.node)' not in probe:
            problems.append("probe_vdev.py does not set VDEV_NODE")
    job = json.loads(JOB.read_text())
    jobs = job.get("ts_jobs") or []
    if len(jobs) != 1:
        problems.append("job.json must cite exactly one queue job for this capture, found %r" % jobs)
    if problems:
        for p in problems:
            print("OX7M RECORD REFUSED: " + p)
        raise SystemExit(1)
    record = {
        "bead": "gpu-sim-ox7m",
        "what": ("A1 (probe_vdev.py) re-measured with s2vc's per-node view wired: the child sees "
                 "its own 8 virtual B300 devices and all 14 identity checks pass"),
        "gate": ("none -- CPU-only re-derivation of the committed transcript; the capture is gpqueue "
                 "job %s, cited with its store record in job.json" % jobs[0]),
        "job": jobs[0],
        "node": NODE,
        "n": N,
        "checks": {k: checks[k] for k in sorted(checks)},
        "identity": {
            "device_count": measured["device_count"],
            "cudart_count": measured["cudart_count"],
            "nvml_count": measured["nvml_count"],
            "nvml_private_count": measured["_device_count_nvml"],
            "name": measured["names"][0],
            "total_memory_gib": measured["total_memory_gib"][0],
            "nvml_uuids": measured["nvml_uuids"],
            "sm_capability": "12.0",
        },
        "stored_claim": {
            "where": "experiments/gpu-sim-7q3w.4/metrics.json a_item_map/A1",
            "says": ("8 virtual B300 devices via NVML; checks device_count_is_N, name_is_D1, "
                     "total_mem_is_D1, sm_count_is_D1, uuid_prefix, nvml_private_count, matmul_err; "
                     "VDEV OK node=3"),
            "delta": ("IDENTICAL on every identity field once the view is wired: device_count=8, "
                      "nvml_private=8, name=NVIDIA B300, total=288.0 GiB, uuids N3-D00..D07. Before "
                      "the wiring this record's own re-run fails the five count/uuid checks, so the "
                      "stored claim was true only for the pre-s2vc tree it was measured on."),
            "check_name_map": STORED_CHECK_NAMES,
        },
        "excluded_host_values": list(EXCLUDED),
        "probe": "experiments/gpu-sim-7q3w.4/probe_vdev.py",
        "transcript": "experiments/gpu-sim-ox7m/output.log",
    }
    return record


def main(argv):
    if "--write" in argv:
        METRICS.write_text(json.dumps(derive(), indent=2) + "\n")
        print("wrote %s" % METRICS)
        return 0
    if "--check" in argv:
        record = json.dumps(derive(), indent=2) + "\n"
        target = Path(argv[argv.index("--check") + 1]) if "--check" in argv[:-1] else METRICS
        if target != METRICS:
            target.write_text(record)
            print("wrote %s" % target)
            return 0
        if not METRICS.exists() or METRICS.read_text() != record:
            fail("%s is not what the committed transcript derives" % METRICS)
        print("OX7M CHECK OK: %s reproduces from the committed transcript" % METRICS)
        return 0
    print(json.dumps(derive(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
