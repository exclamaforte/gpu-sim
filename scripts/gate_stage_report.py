#!/usr/bin/env python3
"""Report a failing gate stage: print ids/summary + tail, copy the full log."""
import argparse, re, shutil
from pathlib import Path


def stage_slug(name):
    """The one stage-slug rule, matching scripts/gate.sh's tr pipeline exactly.

    gpu-sim-q2lx: gate.sh computes the slug once in run_hard and passes it via
    --slug; this default keeps direct callers on the same name as the shell
    pass/fail copies (the old re.sub("_") built close_audit__concrete_artifacts_
    where the shell wrote close_audit_concrete_artifacts).
    """
    return re.sub(r"[^A-Za-z0-9_-]", "", name.replace(" ", "_").replace("/", "_"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--copy-to", required=True)
    ap.add_argument("--slug", default=None,
                    help="slug computed once by gate.sh; default: stage_slug(--stage)")
    args = ap.parse_args()
    log_path = Path(args.log)
    dest_dir = Path(args.copy_to)
    dest_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug if args.slug else stage_slug(args.stage)
    run_log = dest_dir / (slug + ".log")
    if log_path.is_file():
        shutil.copyfile(log_path, run_log)
    text = log_path.read_text(errors="replace") if log_path.is_file() else ""
    lines = text.splitlines()
    id_hits = [(i, ln) for i, ln in enumerate(lines)
               if re.match(r"^(FAILED|ERROR) ", ln)
               or "failed," in ln
               or "error during collection" in ln]
    id_lines = [ln for _, ln in id_hits]
    if id_lines:
        print("--- failing ids / summary ---")
        for ln in id_lines[-40:]:
            print("    " + ln)
    total = len(lines)
    printed_ids = min(len(id_lines), 40)
    tail_n = min(len(lines), 25)
    # count what is PRINTED by position: repeated lines are still separate lines
    printed_positions = ([i for i, _ in id_hits[-printed_ids:]]
                         if printed_ids else [])
    shown_positions = set(printed_positions) | set(range(total - tail_n, total))
    withheld = total - len(shown_positions)
    if withheld > 0:
        print(f"    ... {withheld} more lines withheld (full log: {run_log})")
    print("    --- tail ---")
    for ln in lines[-25:]:
        print("    " + ln)
    print(f"    full log: {run_log}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
