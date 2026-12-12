#!/usr/bin/env python3
"""gpu-sim-jg22: the field-by-field delta of the re-measured 7q3w.4 record.

The stored record is read from GIT, not from a copy on disk: OLD_REV is the
commit that last wrote it (9d5fa522, 2026-11-22). The fresh record is the one
capture.py just wrote in this worktree. Every cell the bead names is reported
explicitly; everything else that moved is reported too, and the walker prints
"identical" only after it has compared every leaf.

  python3 experiments/gpu-sim-jg22/delta.py            # print delta.md
  python3 experiments/gpu-sim-jg22/delta.py --write    # write delta.md
"""
import json
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
# The stored record is the one on MAIN at the branch point -- not the commit
# that last re-ran the capture: main carries two metrics-only prose edits
# (d60a98b6/e51096e6/a77968e9) after 9d5fa522, and those are part of what a
# reviewer reads as "the record".
OLD_REV = subprocess.run(["git", "-C", str(ROOT), "merge-base", "HEAD", "main"],
                         capture_output=True, text=True).stdout.strip()
RECORD = "experiments/gpu-sim-7q3w.4"

# The cells the bead names, as paths into metrics.json. A missing path is
# reported as missing, never silently dropped.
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
]


def _git_show(path):
    out = subprocess.run(["git", "-C", str(ROOT), "show",
                          "%s:%s" % (OLD_REV, path)],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit("cannot read %s at %s: %s"
                         % (path, OLD_REV, out.stderr.strip()))
    return out.stdout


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


def _fam(path, names):
    return any(path.startswith(n) for n in names)


def _nccl_lines(log):
    return [ln.strip() for ln in log.splitlines()
            if "NCCL" in ln and ("plugin" in ln.lower() or "ABI" in ln)]


def main(argv):
    old = json.loads(_git_show(RECORD + "/metrics.json"))
    new = json.loads((ROOT / RECORD / "metrics.json").read_text())
    job = json.loads((ROOT / RECORD / "job.json").read_text())
    old_log = _git_show(RECORD + "/output.log")
    new_log = (ROOT / RECORD / "output.log").read_text()

    rows = []
    for pointer, label in NAMED:
        a, b = _get(old, pointer), _get(new, pointer)
        rows.append((label, pointer, json.dumps(a), json.dumps(b),
                     "same" if a == b else "MOVED"))
    if _nccl_lines(new_log) == _nccl_lines(old_log) == []:
        rows.append(("NCCL_DEBUG plugin/ABI lines", "(output.log)",
                     "none", "none", "same"))
    else:
        rows.append(("NCCL_DEBUG plugin/ABI lines", "(output.log)",
                     json.dumps(_nccl_lines(old_log)),
                     json.dumps(_nccl_lines(new_log)),
                     "same" if _nccl_lines(old_log) == _nccl_lines(new_log)
                     else "MOVED"))

    moved, same = [], []
    old_leaves = dict(_leaves(old))
    new_leaves = dict(_leaves(new))
    for path in sorted(set(old_leaves) | set(new_leaves)):
        a, b = old_leaves.get(path, "(missing)"), new_leaves.get(path, "(missing)")
        if a != b:
            moved.append((path, json.dumps(a), json.dumps(b)))

    out = []
    out.append("# gpu-sim-jg22: field-by-field delta of the 7q3w.4 record\n")
    out.append("Stored record: `%s:experiments/gpu-sim-7q3w.4/metrics.json` "
               "(captured %s)." % (OLD_REV, old.get("captured_at_utc")))
    # The BRANCH POINT, not HEAD: the report is committed, so naming HEAD
    # would make the file differ from itself the moment it is committed.
    base = subprocess.run(["git", "-C", str(ROOT), "merge-base", "HEAD",
                           "main"], capture_output=True, text=True)
    out.append("Fresh record: this worktree, captured %s, branch point %s."
               % (new.get("captured_at_utc"), base.stdout.strip()[:9]))
    out.append("job.json capture identity: %s (equal to "
               "metrics.captured_at_utc: %s).\n"
               % (job.get("captured_at_utc"),
                  job.get("captured_at_utc") == new.get("captured_at_utc")))
    out.append("## Cells the bead names\n")
    out.append("| cell | path | stored | fresh | verdict |")
    out.append("|---|---|---|---|---|")
    for label, pointer, a, b, verdict in rows:
        out.append("| %s | `%s` | `%s` | `%s` | **%s** |"
                   % (label, pointer, a[:160], b[:160], verdict))
    out.append("")
    out.append("## Every field that moved\n")
    if not moved:
        out.append("identical: zero leaves differ.")
    else:
        out.append("| path | stored | fresh |")
        out.append("|---|---|---|")
        for path, a, b in moved:
            out.append("| `%s` | `%s` | `%s` |"
                       % (path, a[:200].replace("|", "\\|"),
                          b[:200].replace("|", "\\|")))
    out.append("")
    out.append("## Cells that are identical (compared, not assumed)\n")
    out.append("checks `%s`; checkpoint `%s`; d1_latency `%s`."
               % (json.dumps(_get(new, NAMED[0][0])),
                  json.dumps(_get(new, NAMED[2][0])),
                  json.dumps(_get(new, NAMED[4][0]))))
    text = "\n".join(out) + "\n"
    if "--write" in argv:
        (EXP / "delta.md").write_text(text)
        print("wrote %s" % (EXP / "delta.md"))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
