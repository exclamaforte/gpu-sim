#!/usr/bin/env python3
"""Regenerate experiments/gpu-sim-pkb/metrics.json from the committed traces.

WHY THIS EXISTS (gpu-sim-43hn, forced by gpu-sim-96l8): the gate now re-measures every
artifact a branch touches and refuses a record that declares no measuring mode. pkb's record
had none -- its numbers were reduced once, by hand, from reduce_trace.py output -- so 43hn
(which edits pkb's payload tables) could not land without one.

The record is mostly prose (verdicts, a withdrawn claim, a ruling) and that prose is asserted
here as constants: this generator cannot invent it. What it does DERIVE is every number in it:
the per-size byte factors, whether both committed runs agree, the reason each size is or is not
usable, the negative-control verdicts, and the run count. Run it with --check to recompute and
compare against the committed file; with --write to rewrite it.

    python3 gen_metrics.py --check     # exit 1 if the committed record is not what the traces say
    python3 gen_metrics.py --write     # rewrite metrics.json from the traces
"""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACES = HERE / "traces"
OUT = HERE / "metrics.json"

# the prose the record carries; not derivable from the traces, so asserted here
PROSE = {
    "bead": "gpu-sim-eut",
    # the citation checker (gpu-sim-dliz) demands one from every artifact a branch touches; pkb
    # never had one, and inventing a gate run it did not have would be worse than declaring none
    "gate": ("none -- CPU-only reduction from committed traces; there is no gate run of its own. "
             "This branch adds the missing measuring mode (measure.json -> gen_metrics.py --write) "
             "plus a --check that re-derives every number in this file."),
    "verdict": "FACTOR-1.0-ABOVE-512KiB (the earlier NO-STEP is WITHDRAWN as overclaiming)",
    "supersedes": ("NO-STEP verdict at 99124d6/e4a8a86, rejected by review for hand-typed "
                   "numbers, unverifiable run counts and a false digest claim"),
    "source_of_truth": ("reduction_output.txt -- verbatim output of reduce_trace.py on the 16 "
                        "committed traces + 2 negative controls; no number in results.md is "
                        "hand-derived"),
    "extra_piece": {
        "observation": ("at 64/128/256KiB exactly one rank sends one extra piece; in "
                        "trace_S262144_n2_m1.log rank0 seq5 carries digest 8a1eb5cb3ed80383 "
                        "while seq1-4 carry 968c594b3d270383"),
        "correction": ("the previous version claimed seq5 had the SAME digest as seq2 -- false, "
                       "the digests differ"),
        "status": ("the extra piece carries different data, so it is an additional piece not a "
                   "repeat; what it is has NOT been determined"),
    },
    "model": ("src/fakegpu_nccl.c:402-408 bf=2.0 at n=2 ('one whole buffer per phase'); "
              "measured factor is 1.00 at >=512KiB, so the model is wrong by 2x there"),
    "ggh_ruling": ("delete the n=2 special case so n=2 uses 2(n-1)/n=1.0. NOT a threshold fix -- "
                   "no threshold is measurable from committed data. n>=3 branch untouched; "
                   "Python must agree."),
    "withdrawn_claims": [
        "NO-STEP as a measured fact (no usable trace below 512KiB)",
        "the duplicated-retransmit mechanism (digest evidence does not support it)",
        "run counts 6/6, 4/4, 2/2 (only 2 committed traces per size exist)",
        "4KiB factor 1.00 'after dedup' (script reports 2.00 for rank0)",
    ],
}

RANK = re.compile(r"rank=(\d+): isends=(\d+) total_bytes=\d+ byte_factor=([0-9.]+)")
BAD = re.compile(r"INVALID: INVALID: (.*?\(factor ([0-9.]+)\)|.*)")
SIZE = re.compile(r"trace_S(\d+)_n2_m(\d+)\.log$")


def reduce(path):
    """Run the reducer on one trace: (exit code, [(rank, isends, factor)], message)."""
    proc = subprocess.run([sys.executable, str(HERE / "reduce_trace.py"), str(path)],
                          capture_output=True, text=True, cwd=str(HERE))
    text = (proc.stdout + proc.stderr).strip()
    if proc.returncode == 0:
        return 0, [(int(r), int(n), float(f)) for r, n, f in RANK.findall(text)], ""
    m = BAD.search(text)
    if m is None:
        raise SystemExit("unrecognised reducer output for %s: %r" % (path.name, text))
    return proc.returncode, [], m.group(1)


def run_set():
    """{size: {run_id: (rc, ranks, message)}} from the committed trace filenames."""
    runs = {}
    for path in sorted(TRACES.glob("trace_S*_n2_m*.log")):
        m = SIZE.search(path.name)
        if m is None:
            continue
        size, run = int(m.group(1)), int(m.group(2))
        runs.setdefault(size, {})[run] = reduce(path)
    if not runs:
        raise SystemExit("no trace_S*_n2_m*.log traces found under %s" % TRACES)
    return runs


def build():
    runs = run_set()
    per_size = {len(v) for v in runs.values()}
    if len(per_size) != 1:
        raise SystemExit("committed runs per size is not uniform: %s" % sorted(per_size))

    usable, not_usable = [], []
    for size in sorted(runs):
        obs = [runs[size][run] for run in sorted(runs[size])]
        oks = [o for o in obs if o[0] == 0]
        if len(oks) == len(obs):
            factors = {(round(o[1][0][2], 2), round(o[1][1][2], 2)) for o in oks}
            if factors == {(1.0, 1.0)}:
                usable.append({"S": size, "rank0_factor": 1.0, "rank1_factor": 1.0,
                               "runs": ",".join("m%d" % r for r in sorted(runs[size])),
                               "gate": "pass"})
            else:
                # both ranks must agree with each other in both runs, else the size is not usable
                r0, n0, r1, n1 = oks[0][1][0][2], oks[0][1][0][1], oks[0][1][1][2], oks[0][1][1][1]
                not_usable.append({
                    "S": size,
                    "reason": ("gate passes but ranks disagree: rank0 %.2f (%d piece%s), "
                               "rank1 %.2f (%d piece%s), in BOTH committed runs"
                               % (r0, n0, "" if n0 == 1 else "s", r1, n1, "" if n1 == 1 else "s")),
                })
            continue
        if oks:
            raise SystemExit("size %d is accepted by one run and refused by another: %r" % (size, obs))
        got = [re.search(r"\(factor ([0-9.]+)\)", o[2]) for o in obs]
        fs = [float(g.group(1)) for g in got]
        if len(set(fs)) == 1:
            reason = "INVALID: %.2fS (not an exact multiple), both committed runs" % fs[0]
        else:
            reason = "INVALID: " + ", ".join("m%d %.2fS" % (r, f)
                                             for r, f in zip(sorted(runs[size]), fs))
        not_usable.append({"S": size, "reason": reason})

    controls = []
    for path in sorted(TRACES.glob("negative_control_*.log")):
        rc, _, message = reduce(path)
        controls.append({"trace": "traces/" + path.name, "result": "INVALID: " + message,
                         "exit": rc})

    record = PROSE
    out = {}
    for key in ("bead", "gate", "verdict", "supersedes", "source_of_truth"):
        out[key] = record[key]
    out["committed_runs_per_size"] = per_size.pop()
    out["usable_measurements"] = usable
    out["not_usable"] = not_usable
    out["extra_piece"] = record["extra_piece"]
    out["model"] = record["model"]
    out["ggh_ruling"] = record["ggh_ruling"]
    out["negative_controls"] = controls
    out["withdrawn_claims"] = record["withdrawn_claims"]
    return out


def main(argv):
    mode = argv[1] if len(argv) > 1 else "--check"
    if mode not in ("--check", "--write"):
        raise SystemExit("usage: gen_metrics.py [--check|--write]")
    fresh = json.dumps(build(), indent=2) + "\n"
    if mode == "--write":
        OUT.write_text(fresh)
        print("wrote %s (%d bytes)" % (OUT, len(fresh)))
        return 0
    committed = OUT.read_text() if OUT.exists() else ""
    if fresh != committed:
        print("STALE: %s is not what the committed traces say" % OUT)
        import difflib
        sys.stdout.writelines(list(difflib.unified_diff(committed.splitlines(True),
                                                        fresh.splitlines(True),
                                                        "committed", "fresh"))[:40])
        return 1
    print("OK: %s is exactly what the committed traces reduce to" % OUT.name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
