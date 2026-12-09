#!/usr/bin/env python3
"""gpu-sim-n7tp rework, item (3): compare the flag-OFF runs, field by field.

The claim under test is FINDING.md's "with the flag absent every existing output
is byte-for-byte unchanged".  This program measures what is actually true by
comparing four runs of the SAME 9pa0 1:1 workload: two on the branch tip and two
on main (a51c42d), all with GPUSIM_WIRE_ACCOUNTING absent.

It does not decide the claim by shape; it MEASURES which fields differ:

  * counters JSON: raw byte comparison (sha256 per file pair);
  * ring files: the record stream is parsed with the struct layout from
    ibverbs_ring.inc and every field plus payload compared;
  * stdout/rank logs: compared after masking the tokens that a same-tree repeat
    pair shows to vary run-to-run (pid/tid, pointers, ports, elapsed/bandwidth);
  * spec/link-table/topology-dump: raw bytes.

A SAME-TREE repeat pair is the control: a field that differs there is not an
effect of the flag.  A cross-tree pair may differ only in fields already seen to
vary between two runs of one tree; every other field must be identical.

Exit 0 iff every assertion holds, so the report is a record that can fail.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import struct
import sys
from collections import Counter

REC = struct.Struct("<IIQQQIIQIIQ")   # struct ring_rec, ibverbs_ring.inc
REC_FIELDS = ["len", "kind", "wr_id", "addr", "rkey", "imm", "dest_qpn",
              "ready_ns", "nbytes", "status", "tag"]
RING_TAIL_RESERVE = 256               # RING_TAIL_RESERVE in ibverbs_ring.inc
RUNS = ["branch1", "branch2", "main1", "main2"]
SAME_TREE = [("branch1", "branch2"), ("main1", "main2")]
CROSS_TREE = [("branch1", "main1"), ("branch2", "main2"),
              ("branch1", "main2"), ("branch2", "main1")]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ring(path):
    """Return the header and the record stream of one FAKEIB ring file.

    The header size is DERIVED (file_size - cap), because cap is the one field
    whose meaning is fixed by the mapping code and does not depend on the size
    of pthread_mutex_t in the header.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head32 = f.read(32)
        if len(head32) != 32:
            raise SystemExit("%s: short ring header" % path)
        magic, cap, hhead, tail = struct.unpack("<QQQQ", head32)
        hdr = size - cap
        if hdr < 32 or hdr > 4096:
            raise SystemExit("%s: implausible header size %d (cap %d)" % (path, hdr, cap))
        dcap = cap - RING_TAIL_RESERVE
        if tail > dcap:
            raise SystemExit("%s: tail %d wraps the data cap %d; the linear parser "
                             "cannot read this ring" % (path, tail, dcap))
        f.seek(hdr)
        blob = f.read(tail)
        if len(blob) != tail:
            raise SystemExit("%s: short data region (%d of %d)" % (path, len(blob), tail))
    recs = []
    pos = 0
    while pos < tail:
        if pos + REC.size > len(blob):
            raise SystemExit("%s: truncated record at %d" % (path, pos))
        vals = REC.unpack_from(blob, pos)
        r = dict(zip(REC_FIELDS, vals))
        total = (r["len"] + 7) & ~7
        if total < REC.size or r["nbytes"] > total - REC.size:
            raise SystemExit("%s: bad record at %d (len=%d nbytes=%d)"
                             % (path, pos, r["len"], r["nbytes"]))
        r["payload"] = blob[pos + REC.size:pos + REC.size + r["nbytes"]]
        r["pos"] = pos
        recs.append(r)
        pos += total
    if pos != tail:
        raise SystemExit("%s: record stream ends at %d, header tail %d" % (path, pos, tail))
    return {"magic": magic, "cap": cap, "head": hhead, "tail": tail,
            "hdr_size": hdr, "records": recs}


def ring_files(out):
    d = os.path.join(out, "run", "rings")
    return {os.path.basename(p): p for p in sorted(glob.glob(os.path.join(d, "ring-*.bin")))}


def compare_rings(a, b):
    fa, fb = ring_files(a), ring_files(b)
    r = {"files_a": len(fa), "files_b": len(fb),
         "file_sets_equal": sorted(fa) == sorted(fb),
         "records_a": 0, "records_b": 0, "tail_a": 0, "tail_b": 0,
         "head_a": 0, "head_b": 0, "files": [],
         "field_diff_counts": {}, "payload_diffs": 0, "files_equal_records": 0}
    if not r["file_sets_equal"]:
        r["missing_in_a"] = sorted(set(fb) - set(fa))
        r["missing_in_b"] = sorted(set(fa) - set(fb))
        return r
    for name in sorted(fa):
        ra, rb = parse_ring(fa[name]), parse_ring(fb[name])
        r["records_a"] += len(ra["records"])
        r["records_b"] += len(rb["records"])
        r["tail_a"] += ra["tail"]
        r["tail_b"] += rb["tail"]
        r["head_a"] += ra["head"]
        r["head_b"] += rb["head"]
        fr = {"file": name, "records_a": len(ra["records"]),
              "records_b": len(rb["records"]), "tail": ra["tail"],
              "head_a": ra["head"], "head_b": rb["head"],
              "magic_equal": ra["magic"] == rb["magic"],
              "cap_equal": ra["cap"] == rb["cap"],
              "tail_equal": ra["tail"] == rb["tail"],
              "head_equal": ra["head"] == rb["head"],
              "field_diffs": {}, "payload_diffs": 0}
        if len(ra["records"]) != len(rb["records"]):
            fr["record_count_mismatch"] = True
        else:
            rec_equal = True
            for i, (x, y) in enumerate(zip(ra["records"], rb["records"])):
                for f in REC_FIELDS:
                    if x[f] != y[f]:
                        fr["field_diffs"].setdefault(f, {"count": 0, "samples": []})
                        fr["field_diffs"][f]["count"] += 1
                        if len(fr["field_diffs"][f]["samples"]) < 3:
                            fr["field_diffs"][f]["samples"].append(
                                {"record": i, "a": x[f], "b": y[f],
                                 "a_hex": hex(x[f]), "b_hex": hex(y[f])})
                        rec_equal = False
                if x["payload"] != y["payload"]:
                    fr["payload_diffs"] += 1
                    rec_equal = False
            if rec_equal and fr["tail_equal"] and fr["head_equal"]:
                r["files_equal_records"] += 1
        for f, d in fr["field_diffs"].items():
            r["field_diff_counts"][f] = r["field_diff_counts"].get(f, 0) + d["count"]
        r["payload_diffs"] += fr["payload_diffs"]
        r["files"].append(fr)
    return r


def read_text(path):
    with open(path, "r", errors="replace") as f:
        return f.read()


def normalize(text, run_dir, tree):
    t = text
    t = t.replace(run_dir, "<RUN>")
    t = t.replace(os.path.realpath(tree), "<TREE>")
    t = re.sub(r"nccl-rank(\d+):\d+:\d+", r"nccl-rank\1:<PID>:<TID>", t)
    t = re.sub(r"0x[0-9a-fA-F]+", "0x<PTR>", t)
    t = re.sub(r"::1<\d+>", "::1<PORT>", t)
    t = re.sub(r"elapsed_s=[0-9.eE+-]+", "elapsed_s=<T>", t)
    t = re.sub(r"busbw_gbps=[0-9.eE+-]+", "busbw_gbps=<BW>", t)
    t = re.sub(r"mean_busbw_gbps=[0-9.eE+-]+", "mean_busbw_gbps=<BW>", t)
    t = re.sub(r"spread=[0-9.eE+-]+", "spread=<S>", t)
    t = re.sub(r"\b[0-9]+(?:\.[0-9]+)? us\b", "<T> us", t)
    return t


BW_RE = re.compile(r"BW rank=(\d+) world=(\d+) nbytes=(\d+) iters=(\d+) "
                   r"elapsed_s=([0-9.]+) busbw_gbps=([0-9.]+) bad=(\d+)")


def structured(out):
    """The workload's own asserted numbers, with only its timing fields dropped."""
    run = os.path.join(out, "run")
    bw = {}
    busbw = {}
    bad_lines = []
    for path in sorted(glob.glob(os.path.join(run, "small-rank*.log")) +
                       glob.glob(os.path.join(run, "large-rank*.log"))):
        tag = os.path.basename(path).split("-rank")[0]
        for line in read_text(path).splitlines():
            m = BW_RE.search(line)
            if m:
                rank = int(m.group(1))
                bw["%s/rank%d" % (tag, rank)] = [int(m.group(2)), int(m.group(3)),
                                                 int(m.group(4)), int(m.group(7))]
            elif re.search(r"\bFAIL\b|bad=[1-9]", line):
                bad_lines.append(line.strip())
    # busbw-<tag>.json is a timing artefact: keep the asserted fields, drop the measured time.
    for path in sorted(glob.glob(os.path.join(run, "busbw-*.json"))):
        data = json.load(open(path))
        busbw[os.path.basename(path)] = {
            "arm_label": data.get("arm_label"), "tag": data.get("tag"),
            "ranks": [[r.get("rank"), r.get("nbytes"), r.get("iters"), r.get("bad")]
                      for r in data.get("ranks", [])],
        }
    results = {}
    for line in read_text(os.path.join(out, "stdout.log")).splitlines():
        m = re.search(r"RESULT arm=(\S+) tag=(\S+) nranks=(\d+)", line)
        if m:
            results["%s/%s" % (m.group(1), m.group(2))] = int(m.group(3))
        if "9PA0 RUN FAIL" in line:
            bad_lines.append(line.strip())
    return {"bw": bw, "busbw": busbw, "results": results,
            "failure_lines": bad_lines[:20], "failure_line_count": len(bad_lines)}


def compare_stdout(a, b):
    sa, sb = structured(a), structured(b)
    tree_a = json.load(open(os.path.join(a, "tree.json")))["tree"]
    tree_b = json.load(open(os.path.join(b, "tree.json")))["tree"]
    r = {"structured_equal": sa == sb,
         "bw_lines_a": len(sa["bw"]), "bw_lines_b": len(sb["bw"]),
         "results_a": sa["results"], "results_b": sb["results"],
         "failure_line_count_a": sa["failure_line_count"],
         "failure_line_count_b": sb["failure_line_count"],
         "files": [], "files_multiset_equal": 0, "files_sequence_equal": 0}
    if not r["structured_equal"]:
        r["structured_a"] = sa
        r["structured_b"] = sb
    logs_a = sorted(glob.glob(os.path.join(a, "run", "small-rank*.log")) +
                    glob.glob(os.path.join(a, "run", "large-rank*.log")))
    for pa in logs_a:
        name = os.path.basename(pa)
        pb = os.path.join(b, "run", name)
        if not os.path.exists(pb):
            r["files"].append({"file": name, "missing_in_b": True})
            continue
        na = normalize(read_text(pa), os.path.join(a, "run"), tree_a).splitlines()
        nb = normalize(read_text(pb), os.path.join(b, "run"), tree_b).splitlines()
        multiset_equal = Counter(na) == Counter(nb)
        sequence_equal = na == nb
        fr = {"file": name, "lines_a": len(na), "lines_b": len(nb),
              "multiset_equal": multiset_equal, "sequence_equal": sequence_equal}
        if multiset_equal:
            r["files_multiset_equal"] += 1
        else:
            only_a = list((Counter(na) - Counter(nb)).elements())[:10]
            only_b = list((Counter(nb) - Counter(na)).elements())[:10]
            fr["only_a"] = only_a
            fr["only_b"] = only_b
        if sequence_equal:
            r["files_sequence_equal"] += 1
        r["files"].append(fr)
    # the harness's own stdout, with the run dir / tree masked
    na = normalize(read_text(os.path.join(a, "stdout.log")),
                   os.path.join(a, "run"), tree_a).splitlines()
    nb = normalize(read_text(os.path.join(b, "stdout.log")),
                   os.path.join(b, "run"), tree_b).splitlines()
    r["stdout_log"] = {"lines_a": len(na), "lines_b": len(nb),
                       "multiset_equal": Counter(na) == Counter(nb),
                       "sequence_equal": na == nb}
    if not r["stdout_log"]["multiset_equal"]:
        r["stdout_log"]["only_a"] = list((Counter(na) - Counter(nb)).elements())[:20]
        r["stdout_log"]["only_b"] = list((Counter(nb) - Counter(na)).elements())[:20]
    return r


def compare_files(a, b, rel):
    pa, pb = os.path.join(a, rel), os.path.join(b, rel)
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return {"file": rel, "exists_a": os.path.exists(pa), "exists_b": os.path.exists(pb),
                "equal": False}
    ba, bb = open(pa, "rb").read(), open(pb, "rb").read()
    return {"file": rel, "bytes": len(ba), "equal": ba == bb,
            "sha256_a": sha256_bytes(ba), "sha256_b": sha256_bytes(bb)}


def compare_counters(a, b):
    da = os.path.join(a, "run")
    db = os.path.join(b, "run")
    fa = {os.path.basename(p): p for p in sorted(glob.glob(os.path.join(da, "counters-*.json")))}
    fb = {os.path.basename(p): p for p in sorted(glob.glob(os.path.join(db, "counters-*.json")))}
    r = {"files_a": len(fa), "files_b": len(fb),
         "file_sets_equal": sorted(fa) == sorted(fb), "files": [],
         "identical": 0}
    if not r["file_sets_equal"]:
        r["missing_in_a"] = sorted(set(fb) - set(fa))
        r["missing_in_b"] = sorted(set(fa) - set(fb))
        return r
    for name in sorted(fa):
        ba, bb = open(fa[name], "rb").read(), open(fb[name], "rb").read()
        eq = ba == bb
        r["identical"] += int(eq)
        r["files"].append({"file": name, "equal": eq,
                           "sha256_a": sha256_bytes(ba), "sha256_b": sha256_bytes(bb),
                           "bytes": len(ba)})
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--branch-sha", required=True)
    ap.add_argument("--main-sha", required=True)
    args = ap.parse_args(argv)

    report = {"bead": "gpu-sim-n7tp", "item": "flag-off: every existing output unchanged",
              "branch_sha": args.branch_sha, "main_sha": args.main_sha,
              "flag": "GPUSIM_WIRE_ACCOUNTING removed with env -u",
              "workload": "9pa0 ARM=1to1: 8 ranks, 1 MiB x 10 iters + 16 MiB x 3 iters, scale 1.0",
              "runs": {}, "pairs": {}, "failures": []}

    for name in RUNS:
        d = os.path.join(args.out, name)
        tree = json.load(open(os.path.join(d, "tree.json")))
        rc = int(read_text(os.path.join(d, "exit_code")).strip())
        command = read_text(os.path.join(d, "command.txt")).strip()
        # the report is committed: redact the per-run absolute paths (they are
        # environment, not code) and keep the code hashes, which ARE the record.
        for p in (tree["tree"], os.path.join(d, "run"), args.out.rstrip("/")):
            command = command.replace(p, {tree["tree"]: "<TREE>",
                                          os.path.join(d, "run"): "<RUN>"}.get(p, "<OUT>"))
        report["runs"][name] = {
            "head": tree["head"], "dirty": tree["dirty"],
            "tree_class": "branch worktree" if name.startswith("branch")
                          else "disposable worktree at %s" % args.main_sha,
            "exit_code": rc, "command": command,
            "sha256": tree["sha256"],
        }
    # what the two trees actually differ in: the shim is the code under test;
    # the runner's 1:1 path is unchanged (the flagoff/README names the diff).
    branch_shas = report["runs"]["branch1"]["sha256"]
    main_shas = report["runs"]["main1"]["sha256"]
    report["code_under_test"] = {
        "files": {p: {"branch": branch_shas[p], "main": main_shas.get(p),
                       "equal": branch_shas[p] == main_shas.get(p)}
                  for p in branch_shas},
        "files_differing_between_trees": sorted(
            p for p in branch_shas if branch_shas[p] != main_shas.get(p)),
    }

    def check(cond, msg):
        if not cond:
            report["failures"].append(msg)

    for name in RUNS:
        want = args.branch_sha if name.startswith("branch") else args.main_sha
        check(report["runs"][name]["head"] == want,
              "%s: HEAD %s is not %s" % (name, report["runs"][name]["head"], want))
        check(report["runs"][name]["dirty"] == "",
              "%s: tree dirty: %r" % (name, report["runs"][name]["dirty"]))
        check(report["runs"][name]["exit_code"] == 0,
              "%s: workload exit %d" % (name, report["runs"][name]["exit_code"]))
        d = os.path.join(args.out, name)
        env = read_text(os.path.join(d, "env.txt")).splitlines()
        extra = [x for x in read_text(os.path.join(d, "extra_outputs.txt")).splitlines() if x]
        report["runs"][name]["env"] = env
        report["runs"][name]["extra_outputs"] = extra
        check(not any(e.startswith("GPUSIM_WIRE_ACCOUNTING=") for e in env),
              "%s: GPUSIM_WIRE_ACCOUNTING was present in the workload environment" % name)
        check(not extra, "%s: unexpected accounting/wire output(s): %r" % (name, extra))

    nondeterministic_ring_fields = set()
    nondeterministic_stdout_files = set()

    for a, b in SAME_TREE + CROSS_TREE:
        key = "%s-vs-%s" % (a, b)
        pair = {"kind": "same-tree" if (a, b) in SAME_TREE else "cross-tree",
                "counters": compare_counters(os.path.join(args.out, a),
                                             os.path.join(args.out, b)),
                "rings": compare_rings(os.path.join(args.out, a),
                                       os.path.join(args.out, b)),
                "stdout": compare_stdout(os.path.join(args.out, a),
                                         os.path.join(args.out, b)),
                "derived": [compare_files(os.path.join(args.out, a),
                                          os.path.join(args.out, b), p)
                            for p in ("run/specs/spec_1to1.json",
                                      "run/link_table.json",
                                      "run/nccl_topo_dump.xml")],
                "other": [compare_files(os.path.join(args.out, a),
                                        os.path.join(args.out, b), p)
                          for p in ("run/id.bin", "run/small-rank0.rc",
                                    "run/large-rank0.rc")]}
        report["pairs"][key] = pair
        if pair["kind"] == "same-tree":
            nondeterministic_ring_fields |= set(pair["rings"]["field_diff_counts"])
            for fr in pair["stdout"]["files"]:
                if not fr.get("multiset_equal", False):
                    nondeterministic_stdout_files.add(fr["file"])

        # the assertions: what the flag-off claim may and may not say
        check(pair["counters"]["file_sets_equal"] and
              pair["counters"]["identical"] == pair["counters"]["files_a"],
              "%s: counters files not byte-identical" % key)
        check(pair["rings"]["file_sets_equal"],
              "%s: ring file sets differ" % key)
        check(pair["rings"]["records_a"] == pair["rings"]["records_b"],
              "%s: ring record counts differ" % key)
        check(pair["rings"]["tail_a"] == pair["rings"]["tail_b"],
              "%s: ring bytes written differ" % key)
        check(pair["rings"]["payload_diffs"] == 0,
              "%s: %d ring payloads differ" % (key, pair["rings"]["payload_diffs"]))
        check(pair["stdout"]["structured_equal"],
              "%s: the workload's asserted BW/RESULT facts differ" % key)
        for d in pair["derived"]:
            check(d["equal"], "%s: %s is not byte-identical" % (key, d["file"]))

        # id.bin is NCCL's random unique id and MUST vary between runs; the rc
        # files are the harness's own exit codes and must be identical.
        for d in pair["other"]:
            if d["file"].endswith(".rc"):
                check(d["equal"], "%s: %s differ" % (key, d["file"]))
    # a cross-tree pair may not differ in any ring field that two runs of the
    # SAME tree did not already differ in.
    for a, b in CROSS_TREE:
        key = "%s-vs-%s" % (a, b)
        fields = set(report["pairs"][key]["rings"]["field_diff_counts"])
        check(fields <= nondeterministic_ring_fields,
              "%s: ring fields %s differ but are stable between same-tree runs"
              % (key, sorted(fields - nondeterministic_ring_fields)))
        for d in report["pairs"][key]["stdout"]["files"]:
            if d.get("missing_in_b"):
                continue
            check(d["multiset_equal"] or d["file"] in nondeterministic_stdout_files,
                  "%s: %s differs but is stable between same-tree runs"
                  % (key, d["file"]))

    report["measured_nondeterminism"] = {
        "ring_fields": sorted(nondeterministic_ring_fields),
        "rank_log_files": sorted(nondeterministic_stdout_files),
        "other_files": sorted({d["file"] for pair in report["pairs"].values()
                               if pair["kind"] == "same-tree"
                               for d in pair["other"] if not d["equal"]}),
        "note": "measured by the two same-tree repeat pairs; a cross-tree pair is "
                "required to stay inside this set",
    }
    for a, b in CROSS_TREE:
        key = "%s-vs-%s" % (a, b)
        for d in report["pairs"][key]["other"]:
            check(d["equal"] or d["file"] in report["measured_nondeterminism"]["other_files"],
                  "%s: %s differs but is stable between same-tree runs" % (key, d["file"]))
    report["verdict"] = {
        "ok": not report["failures"],
        "counters_byte_identical": all(
            p["counters"]["identical"] == p["counters"]["files_a"]
            for p in report["pairs"].values()),
        "rings_identical_except_measured_fields": all(
            p["rings"]["payload_diffs"] == 0 and
            set(p["rings"]["field_diff_counts"]) <= nondeterministic_ring_fields
            for p in report["pairs"].values()),
        "stdout_identical_after_measured_mask": all(
            p["stdout"]["structured_equal"] and
            all(f.get("multiset_equal", False) or f["file"] in nondeterministic_stdout_files
                for f in p["stdout"]["files"])
            for p in report["pairs"].values()),
    }

    print(json.dumps(report, indent=1, sort_keys=True))
    return 0 if report["verdict"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
