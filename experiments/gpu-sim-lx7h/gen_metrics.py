#!/usr/bin/env python3
"""gpu-sim-lx7h: the record derived from the preflight verification.

`verify_preflight.sh` prints one stable line per fact. This module turns that
transcript into `metrics.json` and REFUSES to write unless every fact is what the
bead requires. The positive arm is a real loopback btrfs image whose metadata is
driven into check_fs_headroom.py's failure band; if the loopback test skips,
the transcript says "9 passed, 1 skipped" instead of "9 passed" and this refusal
fires, so metrics.json cannot be written for a skipped positive arm.

  python3 gen_metrics.py                  # print the record
  python3 gen_metrics.py --write          # write metrics.json from output.log
  python3 gen_metrics.py --check [path]   # derive into scratch, diff committed
"""
import json
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
OUT = EXP / "output.log"
METRICS = EXP / "metrics.json"
GPU_RUN = ROOT / "scripts" / "gpu_run.sh"
HEADROOM = ROOT / "scripts" / "check_fs_headroom.py"
TEST = ROOT / "tests" / "test_lx7h_gpu_preflight.py"

LINES = {
    "parse": re.compile(r"^bash -n: ok$"),
    "cases": re.compile(r"^preflight cases: (\d+) passed$"),
    "nonbtrfs": re.compile(r"^non-btrfs target: rc=(\d+) (.+)$"),
}

# The incident this bead is about, from the bead (measured 2026-12-07T05:10Z).
INCIDENT = {
    "df_data_available_kib": 156324536,
    "metadata_used_pct": 96.80,
    "processes_in_D_state": "16-17",
}


def parse(path):
    got, problems = {}, []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        for name, rx in LINES.items():
            m = rx.match(line)
            if m:
                if name == "cases":
                    got[name] = int(m.group(1))
                elif name == "nonbtrfs":
                    got[name] = (int(m.group(1)), m.group(2).strip())
                else:
                    got[name] = True
                break
        else:
            problems.append("unrecognised transcript line: %r" % line[:120])
    return got, problems


def acceptance(got, problems):
    bad = list(problems)
    if not got.get("parse"):
        bad.append("the script does not parse")
    # 9 passed EXACTLY: a conditional skip (e.g. loopback btrfs unavailable)
    # prints "8 passed, 1 skipped", which does not match and must not be read as
    # a passing positive arm.
    if got.get("cases") != 9:
        bad.append("preflight cases passed: %r, expected 9" % (got.get("cases"),))
    nb = got.get("nonbtrfs") or (None, "")
    if nb[0] != 0 or not nb[1].startswith("not btrfs"):
        bad.append("a non-btrfs target is not accepted cleanly: %r" % (nb,))
    text = GPU_RUN.read_text(errors="replace")
    for needle, why in (
            ("check_fs_headroom.py", "the preflight no longer consults the metadata checker"),
            ("METADATA profile tripped", "the refusal no longer names the METADATA profile"),
            ("DATA profile tripped", "the refusal no longer names the DATA profile"),
            ("data profile    : avail=", "the refusal no longer prints the data number"),
            ("metadata profile:", "the refusal no longer prints the metadata number"),
            ("1048576", "the existing 1 GiB data floor is gone"),
            ("0.542", "the measured 542 MiB suite-peak floor justification is gone"),
            ("0.512", "the measured failure-point justification is gone")):
        if needle not in text:
            bad.append(why)
    if "GPU_RUN_FS_SIMULATE" in text:
        bad.append("the removed test hook GPU_RUN_FS_SIMULATE is back in gpu_run.sh")
    # The floor belongs to the checker, and it must still be the measured one.
    htext = HEADROOM.read_text(errors="replace")
    if '"1.05"' not in htext:
        bad.append("check_fs_headroom.py's measured 1.05 GiB floor is gone")
    # The positive and negative loopback arms must actually be in the bound tests.
    ttext = TEST.read_text(errors="replace")
    for needle, why in (
            ("mkfs.btrfs", "the test no longer builds a btrfs image"),
            ("udisksctl", "the test lost its non-root loopback mount path"),
            ("user.lx7h", "the test no longer fills metadata with real xattrs"),
            ("test_metadata_low_loopback_with_df_reporting_plenty_is_refused_naming_metadata",
             "the positive metadata-low loopback arm is gone"),
            ("test_healthy_loopback_btrfs_path_passes_and_prints_both_numbers",
             "the healthy loopback negative control is gone")):
        if needle not in ttext:
            bad.append(why)
    return bad


def record(got):
    return {
        "bead": "gpu-sim-lx7h",
        "what": ("gpu_run.sh's headroom preflight reads BOTH profiles: df's data "
                 "available (kept, right for non-btrfs/quota'd dirs) and the btrfs "
                 "METADATA headroom via scripts/check_fs_headroom.py, whose 1.05 GiB "
                 "free-metadata floor is the measured one. A refusal names which "
                 "quantity tripped and prints both numbers."),
        "gate": ("none -- CPU-only tooling verification; no gate run and no GPU job are "
                 "claimed by this record (the pre-submit gate is requested for this "
                 "branch separately and its outcome is cited in the bead comment)"),
        "incident": {
            "measured_at": "2026-12-07T05:10Z",
            "df_data_available_kib": INCIDENT["df_data_available_kib"],
            "metadata_used_pct": INCIDENT["metadata_used_pct"],
            "processes_in_D_state": INCIDENT["processes_in_D_state"],
            "why_it_matters": ("df's data number read 149 GiB free while the metadata "
                               "block group could not allocate; writes were BLOCKING, "
                               "not erroring, so a run started then hangs on its own "
                               "log write and reads as a hung job, not a refused one"),
        },
        "fix": {
            "data": "df -kP <dir> $4, floor 1048576 KiB (unchanged from gpu-sim-u6j5); empty/non-numeric reading fails closed",
            "metadata": ("python3 scripts/check_fs_headroom.py --path <dir>; rc 1 is a "
                         "refusal (that stage is also a hard gate stage, so the GPU lane "
                         "and the gate agree on the number)"),
            "floor_justification": ("check_fs_headroom.py's 1.05 GiB free-metadata floor "
                                    "(gpu-sim-cywp2/36ug): 0.512 GiB free was the measured "
                                    "rename() failure point and the lab suite's peak is "
                                    "0.542 GiB, so free minus peak must stay above the "
                                    "failure point (>= 1.054 GiB; the checker uses 1.05); "
                                    "the preflight does not re-guess it"),
            "unrunnable_preflight": ("a checker that cannot run for any other reason (rc "
                                     "other than 0/1/3) is refused and named separately from a "
                                     "full filesystem -- the o4ke lesson -- and claims neither "
                                     "quantity tripped; under --require-readable-metadata rc 3 "
                                     "is the checker's own unreadable-METADATA refusal, not "
                                     "this case"),
            "df_unreadable": ("a df that reports no numeric available KiB is refused as "
                              "DATA (avail=unknown), not treated as enough space"),
            "healthy_negative_arm": ("1.5 GiB loopback btrfs image: real df reports >= "
                                     "1 GiB available and real check_fs_headroom.py rc 0 "
                                     "-> preflight rc 0, both numbers printed"),
            "loopback_positive_arm": ("256 MiB loopback btrfs image filled through real "
                                      "xattr writes until check_fs_headroom.py rc 1 "
                                      "(metadata in its failure band), df stubbed to "
                                      "the incident's 156,324,536 KiB -> preflight rc 2 "
                                      "names METADATA and prints both numbers"),
        },
        "cases": {
            "count": got["cases"],
            "arms": [
                "healthy 1.5 GiB loopback btrfs: real df + real checker -> rc 0, both numbers printed",
                "metadata-low 256 MiB loopback btrfs (xattr-filled until checker rc 1) + df reports 149 GiB -> rc 2, named METADATA, both numbers printed",
                "data shortfall on healthy loopback btrfs -> rc 2, named DATA, metadata number still printed",
                "unreadable df (header only) -> rc 2, named DATA with avail=unknown",
                "existing 1 GiB data floor boundary: 1048576 KiB passes, 1048575 KiB refuses",
                "warm-but-writable 92.5% metadata (checker rc 0) -> preflight follows rc and passes",
                "unrunnable checker (exit 2) -> separate refusal with both lines, neither quantity claimed",
                "real non-btrfs target (/dev/shm): rc 0, 'not btrfs'",
                "preflight is CALLED before argument parsing",
            ],
        },
        "non_btrfs_target": {"rc": got["nonbtrfs"][0], "line": got["nonbtrfs"][1]},
        "transcript": "experiments/gpu-sim-lx7h/output.log",
        "binding": {
            "test": "tests/test_lx7h_gpu_preflight.py",
            "mutation": "scripts/fs2y_mutations.d/lx7h_df_only_preflight.py",
            "ledger_row": "tests/fs2y_ledger.d/lx7h_preflight_reads_metadata.json",
            "note": ("the plant restores the df-only preflight: the extraction drift "
                     "assertion (checker consulted, both profiles named, 1 GiB floor "
                     "kept) fails first, so 8 of 9 arms fail by assertion (only the "
                     "call-order source check still passes); restored, 9 passed"),
        },
    }


def main(argv):
    write = "--write" in argv
    check = "--check" in argv
    if not OUT.exists():
        print("gen_metrics: missing %s" % OUT, file=sys.stderr)
        return 2
    got, problems = parse(OUT)
    bad = acceptance(got, problems)
    if bad:
        print("gen_metrics: REFUSING -- the transcript does not meet the acceptance:",
              file=sys.stderr)
        for b in bad:
            print("  - %s" % b, file=sys.stderr)
        return 1
    text = json.dumps(record(got), indent=1, sort_keys=True) + "\n"
    if write:
        METRICS.write_text(text)
        print("wrote %s" % METRICS.relative_to(ROOT), file=sys.stderr)
        return 0
    if check:
        rest = argv[argv.index("--check") + 1:]
        if rest and not rest[0].startswith("--"):
            target = Path(rest[0])
            if not target.is_absolute():
                target = (Path.cwd() / target).resolve()
            target.write_text(text)
            print("wrote %s (derived)" % target, file=sys.stderr)
            return 0
        if METRICS.exists() and METRICS.read_text() != text:
            print("gen_metrics: %s is not what the committed transcript derives"
                  % METRICS.relative_to(ROOT), file=sys.stderr)
            return 1
        print("metrics match the transcript", file=sys.stderr)
        return 0
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
