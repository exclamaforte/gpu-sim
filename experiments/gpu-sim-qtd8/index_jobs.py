#!/usr/bin/env python3
"""Turn every job id this experiment cites into a committed, checkable index.

A citation in prose is a claim nobody can resolve: this bead's first two drafts cited job ids
that do not exist (`...080307`, `...054429-ddf3b9df`).  So the ids are collected from the
files, resolved against the queue store, and written to `jobs.json`; a test then refuses a
citation that is not in the index, and the index cannot contain an id the store does not know.

    python3 experiments/gpu-sim-qtd8/index_jobs.py

Only id/state/exit_code/description/created_at are copied -- deliberately not the store's cwd
or command, which carry the checkout path.
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
STORE = pathlib.Path.home() / ".local/state/gpqueue/jobs"
SOURCES = [HERE / "FINDINGS.md", HERE / "run_arms.sh", HERE / "run.sh",
           HERE.parents[1] / "tests" / "test_qtd8_shim_consistency.py"]
ID = re.compile(r"\b\d{8}t\d{6}-[0-9a-f]{8}\b")


def main():
    cited = set()
    for src in SOURCES:
        if src.exists():
            cited |= set(ID.findall(src.read_text(errors="replace")))
    index, missing = {}, []
    for job in sorted(cited):
        rec_path = STORE / f"{job}.json"
        if not rec_path.exists():
            missing.append(job)
            continue
        rec = json.loads(rec_path.read_text())
        desc = str(rec.get("description") or "")
        if "/home/" in desc or ".lab/wt" in desc:
            desc = "<description named a host path; not copied>"
        index[job] = {"state": rec.get("state"), "exit_code": rec.get("exit_code"),
                      "description": desc, "created_at": rec.get("created_at")}
    if missing:
        sys.exit("index_jobs: cited but not in the store: " + ", ".join(missing))
    (HERE / "jobs.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    print(f"index_jobs: {len(index)} jobs indexed")


if __name__ == "__main__":
    sys.exit(main())
