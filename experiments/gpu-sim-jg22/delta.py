#!/usr/bin/env python3
"""gpu-sim-jg22: the field-by-field delta of the re-measured 7q3w.4 record.

The stored record is read from GIT at a PINNED commit (old-record.json), not
from a copy on disk and not from a moving `merge-base`: main's tip moves with
every land, so a record that cited it would be stale the moment someone else
landed.  The fresh record is the one the re-capture wrote in this worktree.

WHAT MOVED IS CLASSIFIED, NOT JUST LISTED.  The record's CLAIMS (the checks
dicts, the checkpoint hash, the A5 losses, d1_latency, the error-budget policy)
are compared directly; a claim that moved is a REFUSAL, because this bead's
whole question is whether the calendar/alias changes disturbed them.  The
record's HOST OBSERVATIONS (captured_at_utc, MemAvailable, RSS) differ on every
run by design; they are reported and classified environment.  The probes' OK
lines embed both kinds, so they are compared with the host tokens scrubbed:
a line that differs only in rss/mem is host-only, a line whose remaining text
differs is a claim that moved and is refused.

  python3 experiments/gpu-sim-jg22/delta.py            # print the report
  python3 experiments/gpu-sim-jg22/delta.py --write    # write metrics.json + delta.md
  python3 experiments/gpu-sim-jg22/delta.py --check    # recompute and diff the committed bytes
  python3 experiments/gpu-sim-jg22/delta.py --metrics <path>
  python3 experiments/gpu-sim-jg22/delta.py --md <path>
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
RECORD = "experiments/gpu-sim-7q3w.4"
PIN = EXP / "old-record.json"
METRICS = EXP / "metrics.json"
MD = EXP / "delta.md"
NEW_RECORD = ROOT / RECORD / "metrics.json"
NEW_JOB = ROOT / RECORD / "job.json"

# The cells the bead names, as paths into metrics.json (JSON-pointer form).
NAMED = [
    ("/result/increment_2_torch_distributed/checks",
     "all_reduce agreement + per-rank bus ids (the checks dict)"),
    ("/result/increment_2_torch_distributed/ok_line",
     "the DIST OK line (all_reduce value, bus-id formula, rss)"),
    ("/result/increment_3_training/checkpoint_agreement",
     "canonical checkpoint hash"),
    ("/result/increment_3_training/ok_line",
     "the TRAIN OK line (params, steps, checkpoint, rss)"),
    ("/d1_latency", "d1_latency (modelling choice)"),
    ("/error_budget", "error_budget"),
    ("/result/a5_reference/checks", "A5 DDP-vs-reference checks"),
    ("/result/refuse_control/ok_line", "the REFUSE control line"),
]

# Leaf paths that are HOST OBSERVATIONS: they differ on every run by design and
# are not claims about the code.  Everything else is a claim.
ENV_LEAF = re.compile(
    r"^/captured_at_utc$"
    r"|^/result/[a-z0-9_]+/(rss_sum_mib|mem_available_mib_start|"
    r"mem_available_mib_end|min_child_mem_available_mib)$"
    r"|^/error_budget/ram/this_run_mem_available_(start|end)_mib$"
)
OK_LINE_LEAF = re.compile(r"^/result/[a-z0-9_]+/ok_line$")

HOST_TOKEN = re.compile(
    r"\b(rss_sum|mem_available_start|end|min_child_mem_available)=\d+ MiB")


def scrub_ok_line(line):
    """The compare-stable form of an OK line: host numbers become a token."""
    return HOST_TOKEN.sub(lambda m: "%s=<host> MiB" % m.group(1), line)


def _git(*args):
    out = subprocess.run(["git", "-C", str(ROOT), *args],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit("git %s failed: %s" % (" ".join(args), out.stderr.strip()))
    return out.stdout


def _show(rev, path):
    out = subprocess.run(["git", "-C", str(ROOT), "show", "%s:%s" % (rev, path)],
                         capture_output=True)
    if out.returncode != 0:
        raise SystemExit("cannot read %s at %s: %s"
                         % (path, rev, out.stderr.decode("utf-8", "replace").strip()))
    return out.stdout


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_pin(resolve=False):
    """The pinned stored record.  Its bytes are verified, never assumed."""
    if PIN.exists():
        pin = json.loads(PIN.read_text())
        raw = _show(pin["rev"], pin["path"])
        got = _sha256(raw)
        if got != pin["sha256"]:
            raise SystemExit(
                "REFUSED: %s pins %s at %s with sha256 %s, but that commit's bytes hash to %s. "
                "A pinned record that no longer matches is not a stored record; re-read the pin."
                % (PIN.name, pin["path"], pin["rev"][:12], pin["sha256"][:12], got[:12]))
        return pin
    if not resolve:
        raise SystemExit("REFUSED: %s is missing and this mode does not resolve a pin" % PIN)
    base = _git("merge-base", "HEAD", "main").strip()
    raw = _show(base, RECORD + "/metrics.json")
    pin = {
        "rev": base,
        "path": RECORD + "/metrics.json",
        "sha256": _sha256(raw),
        "captured_at_utc": json.loads(raw)["captured_at_utc"],
        "why": ("the 7q3w.4 record as MAIN had it at this branch's merge-base; pinned by sha256 so "
                "a rebase or a later land cannot move what 'stored' means for this delta"),
    }
    PIN.write_text(json.dumps(pin, indent=2) + "\n")
    return pin


def _get(doc, pointer):
    cur = doc
    for part in pointer.strip("/").split("/"):
        if not part:
            continue
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return "(missing)"
    return cur


def _leaves(doc, path=""):
    if isinstance(doc, dict):
        for k in sorted(doc):
            yield from _leaves(doc[k], path + "/" + str(k))
    elif isinstance(doc, list):
        for i, v in enumerate(doc):
            yield from _leaves(v, path + "[%d]" % i)
    else:
        yield path, doc


def _nccl_lines(log):
    if isinstance(log, bytes):
        log = log.decode("utf-8", "replace")
    return [ln.strip() for ln in log.splitlines()
            if "NCCL" in ln and ("plugin" in ln.lower() or "ABI" in ln)]


def _stable(value, prefix):
    """A value's COMPARE-STABLE projection: host observations dropped, OK lines scrubbed.

    Only the CLAIM part of a named cell is compared.  An environment leaf (e.g.
    error_budget.ram.this_run_mem_available_*_mib) is removed from BOTH sides so
    the named cell's verdict is about the claim it names, not about which box
    ran it; the moved leaves are still reported in `moved`, classified.
    """
    if isinstance(value, dict):
        return {k: _stable(v, prefix + "/" + str(k)) for k, v in value.items()
                if not ENV_LEAF.match(prefix + "/" + str(k))}
    if isinstance(value, list):
        return [_stable(v, prefix + "[%d]" % i) for i, v in enumerate(value)]
    if OK_LINE_LEAF.match(prefix):
        return scrub_ok_line(str(value))
    return value


def compare(pin):
    """The delta, as a dict; raises SystemExit when a CLAIM moved."""
    old_raw = _show(pin["rev"], pin["path"])
    new_raw = NEW_RECORD.read_bytes()
    old = json.loads(old_raw)
    new = json.loads(new_raw)
    job = json.loads(NEW_JOB.read_text())
    old_log = _show(pin["rev"], RECORD + "/output.log")
    new_log = (ROOT / RECORD / "output.log").read_text()

    named = []
    for pointer, label in NAMED:
        a, b = _get(old, pointer), _get(new, pointer)
        verdict = "identical" if _stable(a, pointer) == _stable(b, pointer) else "claim-moved"
        named.append({"cell": label, "path": pointer,
                      "stored": a, "fresh": b, "verdict": verdict})
    nccl_old, nccl_new = _nccl_lines(old_log), _nccl_lines(new_log)
    named.append({"cell": "NCCL_DEBUG plugin/ABI lines", "path": "(output.log)",
                  "stored": nccl_old, "fresh": nccl_new,
                  "verdict": "identical" if nccl_old == nccl_new else "claim-moved"})

    moved, host_only, claim_moved = [], 0, []
    old_leaves = dict(_leaves(old))
    new_leaves = dict(_leaves(new))
    for path in sorted(set(old_leaves) | set(new_leaves)):
        a = old_leaves.get(path, "(missing)")
        b = new_leaves.get(path, "(missing)")
        if a == b:
            continue
        if OK_LINE_LEAF.match(path):
            if scrub_ok_line(str(a)) == scrub_ok_line(str(b)):
                host_only += 1
                moved.append({"path": path, "stored": a, "fresh": b,
                              "classification": "host-only (OK line differs only in rss/mem)"})
                continue
            claim_moved.append(path)
            moved.append({"path": path, "stored": a, "fresh": b,
                          "classification": "CLAIM-MOVED (the line is not host-only)"})
            continue
        if ENV_LEAF.match(path):
            moved.append({"path": path, "stored": a, "fresh": b,
                          "classification": "environment"})
            continue
        claim_moved.append(path)
        moved.append({"path": path, "stored": a, "fresh": b,
                      "classification": "CLAIM-MOVED"})

    if claim_moved:
        classification = "claim-moved"
    elif moved:
        classification = "superseded"
    else:
        classification = "identical"

    verdicts = {k: v.get("verdict") for k, v in (new.get("result") or {}).items()}
    claims = {
        "increments": verdicts,
        "all_increments_pass": bool(verdicts) and all(v == "PASS" for v in verdicts.values()),
        "checkpoint_sha256": {
            "stored": _get(old, "/result/increment_3_training/checkpoint_hashes"),
            "fresh": _get(new, "/result/increment_3_training/checkpoint_hashes"),
        },
        "checkpoint_agree": _get(new, "/result/increment_3_training/checkpoint_agreement/agrees"),
        "d1_latency": _get(new, "/d1_latency"),
        "distinct_bus_ids": sum(
            1 for key, value in (_get(new, "/result/increment_2_torch_distributed/checks") or {}).items()
            if value is True),
    }
    identity_ok = job.get("captured_at_utc") == new.get("captured_at_utc")
    exit_codes = [run.get("exit_code") for run in (job.get("cpu_runs") or [])]

    record = {
        "bead": "gpu-sim-jg22",
        "what": ("the 7q3w.4 8-node deliverable re-measured on current main; the field-by-field "
                 "delta against the stored record"),
        "gate": ("none -- CPU-only re-measurement; no gate run is claimed by this record "
                 "(the pre-submit gate is requested for this branch separately and its "
                 "outcome is cited in the bead comment)"),
        "old_record": {"rev": pin["rev"], "path": pin["path"], "sha256": pin["sha256"],
                       "captured_at_utc": pin.get("captured_at_utc")},
        "new_record": {"path": RECORD + "/metrics.json", "sha256": _sha256(new_raw),
                       "captured_at_utc": new.get("captured_at_utc")},
        "run_identity": {"job_json": RECORD + "/job.json",
                         "captured_at_utc": job.get("captured_at_utc"),
                         "equal_to_new_record": identity_ok,
                         "cpu_runs_exit_codes": exit_codes,
                         "ts_jobs": job.get("ts_jobs"),
                         "gpu_used": job.get("gpu_used")},
        "classification": classification,
        "named": named,
        "moved": moved,
        "compared": {"named": len(named), "leaves": len(set(old_leaves) | set(new_leaves)),
                     "moved": len(moved), "identical": len(set(old_leaves) | set(new_leaves)) - len(moved),
                     "host_only_ok_lines": host_only, "claim_moved": len(claim_moved)},
        "claims": claims,
    }

    # The record must be able to FAIL: a claim that moved, an increment that is
    # not PASS, or a job identity that disagrees with the record refuses to write.
    problems = []
    if not claims["all_increments_pass"]:
        problems.append("increments are not all PASS: %s" % verdicts)
    if not identity_ok:
        problems.append("job.json captured_at_utc %r != metrics %r"
                        % (job.get("captured_at_utc"), new.get("captured_at_utc")))
    if any(code != 0 for code in exit_codes):
        problems.append("job.json cpu_runs exit codes include a nonzero: %s" % exit_codes)
    if claim_moved:
        problems.append("CLAIMS moved (the bead asks whether the calendar/alias changes disturbed "
                        "them; a moved claim needs a filed regression, not a rewritten delta): %s"
                        % ", ".join(claim_moved))
    if problems:
        for problem in problems:
            print("DELTA REFUSED: %s" % problem)
        raise SystemExit(1)
    return record


def markdown(record):
    """The report, generated from the same structures as metrics.json."""
    out = []
    out.append("# gpu-sim-jg22: field-by-field delta of the 7q3w.4 record\n")
    out.append("Stored record: `%s:experiments/gpu-sim-7q3w.4/metrics.json` "
               "(captured %s, sha256 %s)."
               % (record["old_record"]["rev"], record["old_record"]["captured_at_utc"],
                  record["old_record"]["sha256"][:16]))
    out.append("Fresh record: this worktree, captured %s, sha256 %s."
               % (record["new_record"]["captured_at_utc"], record["new_record"]["sha256"][:16]))
    out.append("job.json capture identity: %s (equal to metrics.captured_at_utc: %s).\n"
               % (record["run_identity"]["captured_at_utc"],
                  record["run_identity"]["equal_to_new_record"]))
    out.append("**Classification: `%s`** -- %d leaves compared, %d moved "
               "(%d host-only OK lines, %d claims).\n"
               % (record["classification"], record["compared"]["leaves"],
                  record["compared"]["moved"], record["compared"]["host_only_ok_lines"],
                  record["compared"]["claim_moved"]))
    out.append("## Cells the bead names\n")
    out.append("| cell | path | stored | fresh | verdict |")
    out.append("|---|---|---|---|---|")
    for row in record["named"]:
        out.append("| %s | `%s` | `%s` | `%s` | **%s** |"
                   % (row["cell"], row["path"],
                      json.dumps(row["stored"])[:160].replace("|", "\\|"),
                      json.dumps(row["fresh"])[:160].replace("|", "\\|"),
                      row["verdict"]))
    out.append("")
    out.append("## Every field that moved\n")
    if not record["moved"]:
        out.append("identical: zero leaves differ.")
    else:
        out.append("| path | stored | fresh | classification |")
        out.append("|---|---|---|---|")
        for row in record["moved"]:
            out.append("| `%s` | `%s` | `%s` | %s |"
                       % (row["path"],
                          json.dumps(row["stored"])[:200].replace("|", "\\|"),
                          json.dumps(row["fresh"])[:200].replace("|", "\\|"),
                          row["classification"]))
    out.append("")
    out.append("## The claims, compared not assumed\n")
    out.append("increments: `%s`." % json.dumps(record["claims"]["increments"]))
    out.append("checkpoint hashes: `%s` (agree: %s)."
               % (json.dumps(record["claims"]["checkpoint_sha256"]["fresh"]),
                  record["claims"]["checkpoint_agree"]))
    out.append("d1_latency: `%s`." % json.dumps(record["claims"]["d1_latency"]))
    out.append("")
    out.append("## Reproduce\n")
    out.append("```\nbash experiments/gpu-sim-jg22/run.sh --check\n```")
    out.append("")
    return "\n".join(out)


def job_record(record):
    """The run identity for THIS bead, copied from the re-measured run's job.json.

    No number here is hand-typed: captured_at_utc, the per-increment commands,
    exit codes, logs and MemAvailable brackets are the run's own job.json, read
    programmatically.  The delta block names the pinned stored record the fresh
    one is compared against.
    """
    run = json.loads(NEW_JOB.read_text())
    return {
        "bead": "gpu-sim-jg22",
        "captured_at_utc": run.get("captured_at_utc"),
        "ts_jobs": run.get("ts_jobs", []),
        "gpu_used": bool(run.get("gpu_used", False)),
        "cpu_only": True,
        "why_no_gpu": (
            "the re-measured run is the 7q3w.4 capture: CPU float32 + gloo; CUDA "
            "is visible only for NVML/driver identity and AdamW's accelerator "
            "health check. No GPU kernel or GPU-training claim is made; a "
            "CPU-only capture has no queue id, so ts_jobs is empty."
        ),
        "cpu_runs": run.get("cpu_runs") or [],
        "refuse_control": run.get("refuse_control"),
        "delta": {
            "metrics": "experiments/gpu-sim-jg22/metrics.json",
            "old_record": record["old_record"],
            "new_record": record["new_record"],
            "classification": record["classification"],
        },
    }


def main(argv):
    mode = "print"
    metrics_out, md_out = METRICS, MD
    job_out = EXP / "job.json"
    for i, arg in enumerate(argv):
        if arg == "--write":
            mode = "write"
        elif arg == "--check":
            mode = "check"
        elif arg == "--job":
            mode = "job"
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                job_out = Path(argv[i + 1])
        elif arg == "--metrics":
            metrics_out = Path(argv[i + 1])
        elif arg == "--md":
            md_out = Path(argv[i + 1])
        elif arg in ("-h", "--help"):
            print(__doc__)
            return 0
    pin = load_pin(resolve=(mode == "write"))
    record = compare(pin)
    record_md = markdown(record)
    if mode == "print":
        print(record_md)
        return 0
    if mode == "job":
        job_out.write_text(json.dumps(job_record(record), indent=2) + "\n")
        print("wrote %s (run identity copied from %s)" % (job_out, NEW_JOB.name))
        return 0
    record_json = json.dumps(record, indent=2) + "\n"
    if mode == "write":
        metrics_out.write_text(record_json)
        md_out.write_text(record_md)
        (EXP / "job.json").write_text(json.dumps(job_record(record), indent=2) + "\n")
        print("wrote %s, %s and job.json (classification: %s)"
              % (metrics_out, md_out, record["classification"]))
        return 0
    # --check: the committed bytes must be what this tree derives, and the
    # verdict must be a PASS-shaped one.
    problems = []
    if not metrics_out.exists():
        problems.append("%s is missing" % metrics_out)
    elif metrics_out.read_text() != record_json:
        problems.append("%s differs from what this tree derives from the pinned stored record"
                        % metrics_out)
    if not md_out.exists():
        problems.append("%s is missing" % md_out)
    elif md_out.read_text() != record_md:
        problems.append("%s differs from what this tree derives" % md_out)
    if record["classification"] not in ("superseded", "identical"):
        problems.append("classification %r is not a PASS-shaped delta"
                        % record["classification"])
    if problems:
        for problem in problems:
            print("DELTA CHECK FAIL: %s" % problem)
        return 1
    print("DELTA CHECK OK: %s is reproducible from the pinned stored record %s:%s"
          % (metrics_out, pin["rev"][:12], pin["path"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
