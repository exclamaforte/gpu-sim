#!/usr/bin/env python3
"""gpu-sim-9pa0: copy a SCALED arm's inputs out of its (prunable) run dir into the artifact.

    python3 experiments/gpu-sim-9pa0/scaled_inputs.py --arm 2to1 --job-id <id> --run-dir <dir> \
        [--design scaled|scaled-3iter] [--iters N] [--ring-mb MB]

The scaled arms (FAKEIB_DELAY_SCALE > 1) are the only device runs in which the declared per-pair rate
is visible above the emulation's own cost (see FINDING.md section 6).  Their evidence lives in scratch
(`.lab/tmp/build-9pa0/run-*`), which the land prunes, so the numbers must be copied out as bytes that do
not depend on the environment that produced them:

  counters-large-rank<N>.json   the shim's per-rank counters -- the arithmetic's input
  busbw-large.json              per-rank elapsed_s/busbw_gbps -- the measured times
  ring.json                     rank -> send peer, extracted from NCCL's own Channel lines
  provenance.json               arm, job id, command, exit, iters, spec key, scale, ring size

The extraction is deliberate about what it REFUSES to copy: no absolute paths, no pids, no timestamps and
no job-log text -- a committed input that changes with the host is a land-blocker (the reviewer replays in
a disposable clone).  Command and exit status ARE copied, because they are fields of the live run and a
hand-typed command can disagree with the run that produced the numbers.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUEUE_JOBS = Path.home() / ".local" / "state" / "gpqueue" / "jobs"
SEND_RE = re.compile(r"Channel 0[01]/0 : (\d+)\[0\] -> (\d+)\[0\] \[send\]")
RANKS = 8


def _ring_send_peers(run_dir: Path) -> dict:
    """rank -> send peer, from NCCL's own Channel 00/0 and 01/0 send lines.

    A REFUSAL, NOT A DEFAULT: both channels must name the same peer for a rank (the ring is per channel)
    and every rank must name exactly one; a missing line means the log is not the ring this arm ran.
    """
    peers, channels = {}, {}
    for r in range(RANKS):
        log = run_dir / ("large-rank%d.log" % r)
        if not log.exists():
            raise SystemExit("scaled_inputs: %s missing -- refusing to guess the ring from the spec" % log.name)
        seen = {}
        for line in log.read_text(errors="replace").splitlines():
            m = SEND_RE.search(line)
            if m:
                ch, src, dst = line.split("Channel ")[1][:2], int(m.group(1)), int(m.group(2))
                if src != r:
                    raise SystemExit("scaled_inputs: %s names a send from rank %d on rank %d's log"
                                     % (log.name, src, r))
                seen.setdefault(ch, set()).add(dst)
        if len(seen) != 2:
            raise SystemExit("scaled_inputs: rank %d has %d channels with a send peer (expected 2)"
                             % (r, len(seen)))
        allp = set().union(*seen.values())
        if len(allp) != 1:
            raise SystemExit("scaled_inputs: rank %d sends to %r across its channels -- not a ring" % (r, sorted(allp)))
        peers[r] = allp.pop()
    channels["source"] = ("NCCL INFO 'Channel 00/0' and 'Channel 01/0' send lines in large-rank<r>.log; "
                          "pids are not copied")
    return {"rank_to_send_peer": peers, "channels": 2, "source": channels["source"]}


def _without_tree_cd(command):
    """Drop a leading `cd <path> &&` from a recorded argv, and redact any remaining prunable tree path."""
    if isinstance(command, list):
        argv = list(command)
        if (len(argv) >= 3 and argv[0] in ("bash", "sh") and argv[1] == "-c"
                and isinstance(argv[2], str) and argv[2].startswith("cd ")):
            rest = argv[2].split(" && ", 1)
            argv = argv[:2] + ([rest[1]] if len(rest) == 2 else argv[2:])
        return [("/".join(x.split("/")[:2]) + "/<tree>" if (".lab/wt/" in x or ".lab/tmp/" in x) else x)
                for x in argv]
    if isinstance(command, str):
        return command.replace("cd /", "cd /")  # unchanged: scalar commands are not tree-wrapped here
    return command


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--spec-key", required=True)
    ap.add_argument("--iters", required=True, type=int)
    ap.add_argument("--scale", default="1000")
    ap.add_argument("--ring-mb", default="256")
    ap.add_argument("--design", default="scaled",
                    help="raw/<design>/<arm>; scaled-3iter for the earlier 3-iteration ring-256 arms")
    a = ap.parse_args(argv)
    run = Path(a.run_dir).resolve()
    out = HERE / "raw" / a.design / a.arm
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # THE LIVE RUN's identity: command + exit from the queue's own record, never typed here.
    job_json = QUEUE_JOBS / (a.job_id + ".json")
    if not job_json.exists():
        raise SystemExit("scaled_inputs: no queue record at %s -- the command/exit would be typed, not copied"
                         % job_json)
    job = json.loads(job_json.read_text())
    if "command" not in job or "exit_code" not in job:
        raise SystemExit("scaled_inputs: %s has no command/exit_code" % job_json)
    if job["exit_code"] != 0:
        raise SystemExit("scaled_inputs: job %s exited %r -- no record is taken from a failed run"
                         % (a.job_id, job["exit_code"]))

    for r in range(RANKS):
        src = run / ("counters-large-rank%d.json" % r)
        if not src.exists():
            raise SystemExit("scaled_inputs: %s missing" % src)
        data = json.loads(src.read_text())
        data["rank"] = r
        (out / ("counters-large-rank%d.json" % r)).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    busbw = json.loads((run / "busbw-large.json").read_text())
    (out / "busbw-large.json").write_text(json.dumps(busbw, indent=2, sort_keys=True) + "\n")
    ring = _ring_send_peers(run)
    (out / "ring.json").write_text(json.dumps(ring, indent=2, sort_keys=True) + "\n")
    prov = {"arm": a.arm, "job_id": a.job_id, "exit_code": job["exit_code"],
            # The queue wraps every job in `cd <tree> && ...`; the tree is a prunable .lab path and a
            # committed artifact must not cite one (the gate refuses such a citation).  Keep the command
            # that ran, with the harness's cd prefix removed.
            "command": _without_tree_cd(job["command"]),
            "max_runtime_seconds": job.get("max_runtime_seconds"),
            "spec_key": a.spec_key, "iters_large": a.iters,
            "fakeib_delay_scale": float(a.scale), "fakeib_ring_mb": int(a.ring_mb)}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n")
    print("scaled_inputs: %s <- job %s (%d counters, ring %s)"
          % (out.relative_to(HERE.parents[1]), a.job_id, RANKS,
             json.dumps(ring["rank_to_send_peer"], sort_keys=True)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
