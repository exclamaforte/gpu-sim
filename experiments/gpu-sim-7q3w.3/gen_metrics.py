#!/usr/bin/env python3
"""Regenerate experiments/gpu-sim-7q3w.3/metrics.json and job.json from the transcript + sources.

gpu-sim-vpyz: the arm's dmabuf evidence is now CALL-TIME data recorded by the
shim and quoted by gpu_arm.sh (PROBE ONLY: fd=-1 errno=EBADF(9) probe_calls=1
attempts=1 registrations=0), not a hardcoded driver-capability claim.  This
generator is the artifact's measuring mode (measure.json).  It derives every
number it writes from the committed output.log transcript and hashes the
current arm sources, and REFUSES to write if the transcript/source still carries
the old inverted claim or lacks the recorded values.  `output.log` is declared a
transcript in measure.json: regenerating it requires the bounded CPU-only run
(capture_output.py), while this command is deterministic and touches no device.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent

ARM_SOURCE_FILES = ["run.sh", "gpu_arm.sh", "ibverbs_shim.c", "ibverbs.map",
                    "wire_probe.c", "nccl_arm.c"]

FORBIDDEN = (
    r"driver\s+cannot\s+export",
    r"driver\s+that\s+exports",
    r"needs\s+a\s+driver\s+that\s+exports",
    r"returned\s+fd\s*<\s*0",
    r"NOT[_ ]EXERCISED",
    r"owner:\s*gpu-sim-7q3w\.6",
)

SCOPE = ("SCOPE AMENDMENT (bead body): IN a-e; OUT numerics (gpu-sim-7q3w.5) "
         "and GDR/dmabuf (gpu-sim-7q3w.6)")
LETTERING = ("AMENDED IN LIST vs THE ARM'S LETTERS (reviewer nit 3): the ruling's "
             "letters are (b)=ABI _Static_assert, (c)=sysfs+FAKEIB_*, (d)=determinism; "
             "the arm's letters are (b)=numerics, (c)=dmabuf. Both mappings are now "
             "explicit here and in every line below.")
WHY_NO_GPU = (
    "the shim, the sysfs spoof and NCCL's own IB init all run without touching a device; "
    "earlier GPU runs of this bead are recorded in provenance.md sec. 9 and are not what "
    "output.log captures.")
WALL_BOUND_NOTE = (
    "run.sh builds and runs the CPU-only probes; gpu_arm.sh runs N=20 host-side arm "
    "iterations against the fake CUDA layer. 1200 s is headroom so a loaded box is not "
    "misread as a failing arm.")
GATE = (
    "none -- CPU-only host-side arms measured by measure.json; no queue job or gate "
    "citation is claimed here")
CONDITIONS = {
    "cpu_only": True,
    "gpqueue": False,
    "note": ("no device work is performed: the shim + LD_PRELOAD sysfs spoof against real "
             "libnccl; wall is a property of the box and is not part of any claim"),
}


def fail(msg):
    raise SystemExit("measuring mode FAILED: " + msg)


def one(pattern, text, what, flags=re.M):
    hits = re.findall(pattern, text, flags)
    if len(hits) != 1:
        fail("%s: expected exactly 1 match, found %d" % (what, len(hits)))
    return hits[0]


def hashes():
    out = {}
    for name in ARM_SOURCE_FILES:
        path = EXP / name
        if not path.is_file():
            fail("missing arm source %s" % name)
        out[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def parse_transcript(text):
    for pat in FORBIDDEN:
        m = re.search(pat, text, re.I)
        if m:
            fail("output.log repeats the old misleading claim %r: %r" % (pat, m.group(0)))

    run_rc = int(one(r"^RUN_SH_RC=(\d+)$", text, "RUN_SH_RC"))
    arm_rc = int(one(r"^GPU_ARM_RC=(\d+)$", text, "GPU_ARM_RC"))
    if run_rc != 0:
        fail("output.log records a failing run.sh rc=%d" % run_rc)
    if arm_rc != 1:
        fail("output.log records gpu_arm rc=%d; this record says the reds exit 1 by design" % arm_rc)

    built_bytes = int(one(r"^shim built: (\d+) bytes$", text, "shim build size"))

    charge = one(r"^bandwidth arm: (charge [^;]+); wall ", text, "measured charge model")
    if not re.fullmatch(r"charge 10G=\d+ ns 20G=\d+ ns ratio=[0-9.]+ "
                        r"\(bytes \d+/\d+\)", charge):
        fail("unexpected charge model line: %r" % charge)

    dist = one(r"^N=(\d+) exit-code distribution: rc=0 (\d+)/(\d+); nonzero (\d+)/(\d+)",
               text, "N-run distribution")
    n_runs, rc0, tot0, nonzero, tot1 = (int(x) for x in dist)
    if not (n_runs == tot0 == tot1 and rc0 == 0 and nonzero == n_runs):
        fail("unexpected exit distribution: %r" % (dist,))
    det = one(r"^N=(\d+) determinism: distinct signatures \(sorted assertion set \+ exit "
              r"code\) = (\d+) \(must be 1\)$", text, "determinism summary")
    if int(det[0]) != n_runs or int(det[1]) != 1:
        fail("unexpected determinism summary: %r" % (det,))

    fails_by_run = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        m = re.match(r"^run (\d+): ASSERT FAIL: (.*)$", line)
        if m:
            fails_by_run.setdefault(int(m.group(1)), []).append(m.group(2))
    if sorted(fails_by_run) != list(range(1, n_runs + 1)):
        fail("REDS VISIBLE does not name runs 1..%d: %r" % (n_runs, sorted(fails_by_run)))
    sets = {run: tuple(sorted(v)) for run, v in fails_by_run.items()}
    first = sets[1]
    for run, s in sets.items():
        if s != first:
            fail("run %d's failing assertion set differs from run 1" % run)
    if len(first) != len(fails_by_run[1]):
        fail("duplicate failing assertion lines within a run")
    fail_per_run = len(first)
    arm_failed = int(one(r"^GPU ARM FAILED: (\d+) assertion\(s\)", text,
                         "GPU ARM FAILED summary"))
    if arm_failed != fail_per_run:
        fail("GPU ARM FAILED says %d but REDS VISIBLE lists %d in run 1"
             % (arm_failed, fail_per_run))

    probes = {}
    for rank in ("0", "1"):
        m = re.search(
            r"^ASSERT ok: rank%s: PROBE ONLY: NCCL's capability probe called "
            r"ibv_reg_dmabuf_mr with its own deliberately invalid fd \(-1\); recorded "
            r"at call time: fd=(-?\d+) errno=([A-Z]+)\((\d+)\) probe_calls=(\d+) "
            r"attempts=(\d+) registrations=(\d+) -- the driver was not asked to export"
            % rank, text, re.M)
        if not m:
            fail("output.log is missing the PROBE ONLY recorded-values line for rank%s" % rank)
        fd, errsym, errnum, pcalls, attempts, regs = m.groups()
        if (int(fd), errsym, int(errnum)) != (-1, "EBADF", 9):
            fail("rank%s probe evidence is not fd=-1 errno=EBADF(9): %r" % (rank, m.groups()))
        if int(attempts) != int(pcalls) or int(pcalls) <= 0:
            fail("rank%s probe evidence is not probe-only: %r" % (rank, m.groups()))
        if int(regs) != 0:
            fail("rank%s probe evidence moved the registration counter: %r" % (rank, m.groups()))
        m2 = re.search(
            r"^ASSERT ok: rank%s: PROBE ONLY: recorded dmabuf_registrations=0; "
            r"fd=-1 errno=EBADF\(9\) probe_calls=(\d+) attempts=(\d+) registrations=0 "
            r"-- the probe registered nothing; this is not a driver export outcome$" % rank,
            text, re.M)
        if not m2 or (m2.group(1), m2.group(2)) != (pcalls, attempts):
            fail("rank%s's second PROBE ONLY line is missing or disagrees" % rank)
        probes[rank] = {
            "dmabuf_last_fd": int(fd),
            "dmabuf_last_errno": int(errnum),
            "dmabuf_probe_calls": int(pcalls),
            "dmabuf_attempts": int(attempts),
            "dmabuf_registrations": int(regs),
        }
    if probes["0"] != probes["1"]:
        fail("ranks disagree on the recorded probe evidence: %r" % (probes,))

    return {
        "run_rc": run_rc,
        "arm_rc": arm_rc,
        "built_bytes": built_bytes,
        "charge": charge,
        "n_runs": n_runs,
        "fail_per_run": fail_per_run,
        "probes": probes["0"],
    }


def main():
    write = "--write" in sys.argv[1:]
    text = (EXP / "output.log").read_text()
    arm_text = (EXP / "gpu_arm.sh").read_text()
    for pat in FORBIDDEN:
        m = re.search(pat, arm_text, re.I)
        if m:
            fail("gpu_arm.sh repeats the old misleading claim %r: %r" % (pat, m.group(0)))
    if "PROBE ONLY" not in arm_text:
        fail("gpu_arm.sh lost the PROBE ONLY wording")
    shim_text = (EXP / "ibverbs_shim.c").read_text()
    for key in ("dmabuf_probe_calls", "dmabuf_last_fd", "dmabuf_last_errno"):
        if key not in shim_text:
            fail("ibverbs_shim.c does not record %s" % key)

    t = parse_transcript(text)
    probes = t["probes"]
    src_hash = hashes()
    n = t["n_runs"]
    fail_per_run = t["fail_per_run"]
    static_asserts = shim_text.count("_Static_assert(")

    metrics = {
        "bead": "gpu-sim-7q3w.3",
        "scope": SCOPE,
        "result": {
            "a_transport_selection": {
                "verdict": "PASS",
                "evidence": ("gpu_arm.sh: rank0 and rank1 both 'NCCL_DEBUG names our mlx5_0 "
                             "as an IB device', 'channel went via NET/IB, not P2P/SHM', 'no "
                             "net plugin was loaded', 'Socket was never assigned to the comm' "
                             "-- NCCL's OWN IB transport, not our NET plugin, not Socket"),
            },
            "b_collective_numerics": {
                "verdict": "RED",
                "owner": "gpu-sim-7q3w.5",
                "why": ("NCCL's proxy advances from device KERNEL progress and the simulator's "
                        "kernel launches are no-ops, so no transfer ever starts; the arm asserts "
                        "'NCCL posted WRs and moved bytes on our QPs' and it FAILS (shim "
                        "counters reg_mr/post_send/bytes_written stay 0, NCCL logs "
                        "networkRmaSupport 0). Recorded as RED, not omitted and not softened. "
                        "Numerics are 7q3w.5's acceptance."),
            },
            "d_sysfs_surface": {
                "verdict": "PASS",
                "evidence": ("REALPATH OK: the one path NCCL's IB init reads "
                             "(/sys/class/infiniband/<dev>/device) is rewritten per rank to "
                             "distinct PCI bridges (0000:00:01.1 vs 0000:00:08.1), while six "
                             "untouched paths (including mlx5_9 -> NULL) prove the "
                             "interception is narrow"),
            },
            "e_transport_byte_identity": {
                "verdict": "PASS at stage 6",
                "evidence": ("wire_probe prints 'WIRE OK' on success; the check that WOULD print "
                             "'READ returned the peer's bytes' passed (it is the failure message "
                             "of that check, quoted by the reviewer as such), and the payload "
                             "memcmp is over 4096 bytes across two real processes"),
            },
            "lettering": LETTERING,
            "b_amendment_ABI": {
                "verdict": "PASS",
                "evidence": ("stage 3 builds the shim with %d _Static_asserts pinning NCCL's "
                             "verbs ABI against vendor/nccl/ibvcore.h; the build fails if the "
                             "ABI moves" % static_asserts),
            },
            "c_amendment_sysfs": {
                "verdict": "PASS",
                "evidence": ("REALPATH OK: one path (/sys/class/infiniband/<dev>/device) "
                             "rewritten per rank to distinct PCI bridges; FAKEIB_* env drives "
                             "speed/bandwidth/latency"),
            },
            "d_amendment_determinism": {
                "verdict": "PASS",
                "n": n,
                "evidence": (
                    "gpu_arm.sh re-executes itself N=%d (ARM_N); the summary prints 'N=%d "
                    "exit-code distribution: rc=0 0/%d; nonzero %d/%d' and 'N=%d determinism: "
                    "distinct signatures (sorted assertion set + exit code) = 1 (must be 1)'. "
                    "Each run's own log is arm-b-run-<i>.log; output.log keeps the full output "
                    "of run 1 and a REDS VISIBLE section that echoes every failing ASSERT line "
                    "verbatim with its run number (%d per run), followed by the deduped failing "
                    "set. The signature is the sorted ASSERT text plus rc, not a count, so two "
                    "runs failing different assertions cannot look identical."
                    % (n, n, n, n, n, n, fail_per_run)),
                "note": (
                    "the arm exits 1 in every run BY DESIGN: arm (b) numerics and the data path "
                    "are red. Arm (c) is PROBE ONLY: NCCL's capability probe passes its own "
                    "invalid fd (-1), recorded by the shim; the driver was not asked to export, "
                    "and (c) contributes no failing predicate. A green exit would mean the reds "
                    "were hidden."),
                "reds_visible": (
                    "output.log has a REDS VISIBLE section: every failing ASSERT line verbatim "
                    "with its run number (%d per run), then the deduped failing set, then the "
                    "full output of run 1. The per-run logs are arm-b-run-<i>.log in the run "
                    "dir." % fail_per_run),
            },
            "c_dmabuf": {
                "verdict": "PROBE_ONLY",
                "evidence": (
                    "NCCL's own capability probe called ibv_reg_dmabuf_mr with its own "
                    "deliberately invalid fd (-1); the shim recorded at call time "
                    "fd=%d errno=EBADF(%d) probe_calls=%d attempts=%d registrations=%d "
                    "(quoted in output.log). The driver was not asked to export a dma-buf and "
                    "this arm makes no claim about whether it can."
                    % (probes["dmabuf_last_fd"], probes["dmabuf_last_errno"],
                       probes["dmabuf_probe_calls"], probes["dmabuf_attempts"],
                       probes["dmabuf_registrations"])),
                "recorded": probes,
            },
        },
        "shim": {
            "built_bytes": t["built_bytes"],
            "charge_model": t["charge"] + " -- the model's charge, not wall, is what the arm asserts",
        },
        "conditions": CONDITIONS,
        "arm_exit_code": t["arm_rc"],
        "arm_exit_note": (
            "gpu_arm.sh exits 1 BY DESIGN at this tip: the reds in (b) are red; (c) is PROBE "
            "ONLY and contributes no failing predicate. A green exit here would mean the reds "
            "were hidden."),
        "gate": GATE,
        "artifacts_sha256": src_hash,
    }

    job = {
        "bead": "gpu-sim-7q3w.3",
        "ts_jobs": [],
        "gpu_used": False,
        "cpu_only": True,
        "why_no_gpu": WHY_NO_GPU,
        "cpu_runs": [
            {
                "command": "bash experiments/gpu-sim-7q3w.3/run.sh",
                "exit_code": t["run_rc"],
                "log": "experiments/gpu-sim-7q3w.3/output.log",
                "what": ("stages 1-7: vendored header SHA256, ABI pin diff, shim build with "
                         "its _Static_asserts, dlopen/dlvsym name lists, abi_probe QP state "
                         "machine + dmabuf probe/registration counter, wire_probe cross-process "
                         "bytes, sysfs realpath spoof"),
            },
            {
                "command": "bash experiments/gpu-sim-7q3w.3/gpu_arm.sh",
                "exit_code": t["arm_rc"],
                "appended_to": "experiments/gpu-sim-7q3w.3/output.log",
                "what": (
                    "the NCCL arm: (a) transport selection PASSES; (b) numerics and the data "
                    "path are RED by design and exit 1; (c) is PROBE ONLY -- NCCL's capability "
                    "probe called ibv_reg_dmabuf_mr with its own invalid fd (-1), recorded "
                    "fd=%d errno=EBADF(%d) probe_calls=%d attempts=%d registrations=%d (the "
                    "driver was not asked to export; no failing predicate). Each run keeps "
                    "arm-b-run-<i>.log; output.log has the REDS VISIBLE section (%d failing "
                    "lines per run) and the full output of run 1."
                    % (probes["dmabuf_last_fd"], probes["dmabuf_last_errno"],
                       probes["dmabuf_probe_calls"], probes["dmabuf_attempts"],
                       probes["dmabuf_registrations"], fail_per_run)),
            },
        ],
        "wall_bound_s": 1200,
        "wall_bound_note": WALL_BOUND_NOTE,
        "arm_sources_sha256": src_hash,
    }

    metrics_blob = json.dumps(metrics, indent=2, ensure_ascii=False) + "\n"
    job_blob = json.dumps(job, indent=2, ensure_ascii=False) + "\n"
    if write:
        (EXP / "metrics.json").write_text(metrics_blob)
        (EXP / "job.json").write_text(job_blob)
    sys.stdout.write("recorded: shim_built=%d probes=%r reds_per_run=%d N=%d\n"
                     % (t["built_bytes"], probes, fail_per_run, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
