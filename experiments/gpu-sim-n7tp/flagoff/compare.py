#!/usr/bin/env python3
"""gpu-sim-n7tp rework, item (3): compare the flag-OFF runs, field by field.

The claim under test is FINDING.md's "with the flag absent every existing output
is byte-for-byte unchanged".  This program MEASURES what is true by comparing
four runs of the SAME 9pa0 1:1 workload -- two on the branch tip, two on main
(a51c42d) -- all with GPUSIM_WIRE_ACCOUNTING absent, all under `setarch -R`.

The two same-tree repeat pairs are the control: a field that differs between two
runs of ONE tree is run-to-run nondeterminism, not an effect of the flag.  A
cross-tree pair may differ only in fields the same-tree pairs already showed to
vary.

What is compared, and how:
  * counters JSON  -- raw bytes, sha256 per file pair;
  * ring files     -- the record stream is parsed with struct ring_rec from
                      ibverbs_ring.inc: framing fields, per-run identity fields,
                      the absolute ready_ns, and payloads.  Data payloads
                      (nbytes > 64, the all-reduce buffers) are compared as a
                      MULTISET per ring; the 64-byte NCCL control messages are
                      compared separately;
  * stdout         -- the harness stdout and every rank log, after masking the
                      tokens measured to vary between two runs of ONE tree;
  * derived files  -- spec (bytes), link table (with its absolute spec path
                      redacted), NCCL topology dump (equality only: it carries
                      host PCI facts, so it is not committed).

The report is written to OUT/report.json.  Exit 0 iff every assertion holds, so
the record is one that can fail.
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
FRAMING_FIELDS = {"len", "kind", "nbytes", "status", "tag", "imm"}
IDENTITY_FIELDS = {"wr_id", "addr", "rkey", "dest_qpn"}
TIMING_FIELDS = {"ready_ns"}
RING_TAIL_RESERVE = 256               # RING_TAIL_RESERVE in ibverbs_ring.inc
CONTROL_BYTES = 64                    # NCCL's own header-sized messages
RUNS = ["branch1", "branch2", "main1", "main2"]
SAME_TREE = [("branch1", "branch2"), ("main1", "main2")]
CROSS_TREE = [("branch1", "main1"), ("branch2", "main2"),
              ("branch1", "main2"), ("branch2", "main1")]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_text(path):
    with open(path, "r", errors="replace") as f:
        return f.read()


def parse_ring(path):
    """Header + record stream of one FAKEIB ring file.

    The header size is DERIVED (file_size - cap): cap is fixed by the mapping
    code, and the size of pthread_mutex_t must not be guessed here.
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
        recs.append(r)
        pos += total
    if pos != tail:
        raise SystemExit("%s: record stream ends at %d, header tail %d" % (path, pos, tail))
    return {"magic": magic, "cap": cap, "head": hhead, "tail": tail, "records": recs}


def ring_files(out):
    d = os.path.join(out, "run", "rings")
    return {os.path.basename(p): p for p in sorted(glob.glob(os.path.join(d, "ring-*.bin")))}


def compare_rings(a, b):
    fa, fb = ring_files(a), ring_files(b)
    r = {"files_a": len(fa), "files_b": len(fb),
         "file_sets_equal": sorted(fa) == sorted(fb),
         "records_a": 0, "records_b": 0, "tail_a": 0, "tail_b": 0,
         "head_a": 0, "head_b": 0,
         "field_diff_counts": {}, "data_sequence_diffs": 0,
         "control_sequence_diffs": 0,
         "data_multiset_mismatch_rings": [], "control_multiset_mismatch_rings": [],
         "files_equal_records": 0, "files": []}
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
              "field_diffs": {}, "data_sequence_diffs": 0,
              "control_sequence_diffs": 0,
              "data_multiset_equal": True, "control_multiset_equal": True}
        if len(ra["records"]) != len(rb["records"]):
            fr["record_count_mismatch"] = True
        else:
            data_a, data_b = Counter(), Counter()
            ctrl_a, ctrl_b = Counter(), Counter()
            rec_equal = True
            for x, y in zip(ra["records"], rb["records"]):
                for f in REC_FIELDS:
                    if x[f] != y[f]:
                        fr["field_diffs"].setdefault(f, {"count": 0, "samples": []})
                        fr["field_diffs"][f]["count"] += 1
                        if len(fr["field_diffs"][f]["samples"]) < 3:
                            fr["field_diffs"][f]["samples"].append(
                                {"record": x.get("pos"), "a": x[f], "b": y[f],
                                 "a_hex": hex(x[f]), "b_hex": hex(y[f])})
                        rec_equal = False
                if x["payload"] != y["payload"]:
                    if x["nbytes"] > CONTROL_BYTES:
                        fr["data_sequence_diffs"] += 1
                    else:
                        fr["control_sequence_diffs"] += 1
                if x["nbytes"] > CONTROL_BYTES:
                    data_a[sha256_bytes(x["payload"])] += 1
                    data_b[sha256_bytes(y["payload"])] += 1
                elif x["nbytes"]:
                    ctrl_a[sha256_bytes(x["payload"])] += 1
                    ctrl_b[sha256_bytes(y["payload"])] += 1
            fr["data_multiset_equal"] = data_a == data_b
            fr["control_multiset_equal"] = ctrl_a == ctrl_b
            if not fr["data_multiset_equal"]:
                r["data_multiset_mismatch_rings"].append(name)
            if not fr["control_multiset_equal"]:
                r["control_multiset_mismatch_rings"].append(name)
            if rec_equal and fr["tail_equal"] and fr["head_equal"] \
                    and fr["data_multiset_equal"] and fr["control_multiset_equal"]:
                r["files_equal_records"] += 1
        for f, d in fr["field_diffs"].items():
            r["field_diff_counts"][f] = r["field_diff_counts"].get(f, 0) + d["count"]
        r["data_sequence_diffs"] += fr["data_sequence_diffs"]
        r["control_sequence_diffs"] += fr["control_sequence_diffs"]
        r["files"].append(fr)
    return r


def compare_counters(a, b):
    da, db = os.path.join(a, "run"), os.path.join(b, "run")
    fa = {os.path.basename(p): p for p in sorted(glob.glob(os.path.join(da, "counters-*.json")))}
    fb = {os.path.basename(p): p for p in sorted(glob.glob(os.path.join(db, "counters-*.json")))}
    r = {"files_a": len(fa), "files_b": len(fb),
         "file_sets_equal": sorted(fa) == sorted(fb), "files": [], "identical": 0}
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


TIMING_TOKEN = re.compile(r"\b[0-9]+\.[0-9]+\b")


def normalize(text, run_dir, trees):
    """Mask ONLY tokens measured to vary between two runs of the SAME tree."""
    t = text.replace(run_dir, "<RUN>")
    for tree in sorted(trees, key=len, reverse=True):
        t = t.replace(tree, "<TREE>")
    t = re.sub(r"nccl-rank(\d+):\d+:\d+", r"nccl-rank\1:<PID>:<TID>", t)
    t = re.sub(r"0x[0-9a-fA-F]+", "0x<PTR>", t)
    t = re.sub(r"(proxy listening socket at )[0-9.]+<\d+>", r"\1<ADDR><PORT>", t)
    t = re.sub(r"::1<\d+>", "::1<PORT>", t)
    t = re.sub(r"CPU core \d+", "CPU core <CORE>", t)
    t = re.sub(r"\b[A-Z][a-z]{2} [ 0-9]\d [0-9]{2}:[0-9]{2}\b", "<MTIME>", t)
    out = []
    for line in t.splitlines():
        if "timings" in line:
            line = TIMING_TOKEN.sub("<S>", line)
        line = re.sub(r"elapsed_s=[0-9.eE+-]+", "elapsed_s=<T>", line)
        line = re.sub(r"busbw_gbps=[0-9.eE+-]+", "busbw_gbps=<BW>", line)
        line = re.sub(r"mean_busbw_gbps=[0-9.eE+-]+", "mean_busbw_gbps=<BW>", line)
        line = re.sub(r"spread=[0-9.eE+-]+", "spread=<S>", line)
        out.append(line)
    return out


BW_RE = re.compile(r"BW rank=(\d+) world=(\d+) nbytes=(\d+) iters=(\d+) "
                   r"elapsed_s=([0-9.]+) busbw_gbps=([0-9.]+) bad=(\d+)")


def structured(out):
    """The workload's own asserted numbers, with only its timing fields dropped."""
    run = os.path.join(out, "run")
    bw, busbw, bad_lines = {}, {}, []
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


def compare_stdout(a, b, trees):
    sa, sb = structured(a), structured(b)
    r = {"structured_equal": sa == sb,
         "bw_lines_a": len(sa["bw"]), "bw_lines_b": len(sb["bw"]),
         "results_a": sa["results"], "results_b": sb["results"],
         "failure_line_count_a": sa["failure_line_count"],
         "failure_line_count_b": sb["failure_line_count"],
         "files": [], "files_multiset_equal": 0, "files_sequence_equal": 0}
    if not r["structured_equal"]:
        r["structured_a"] = sa
        r["structured_b"] = sb
    logs_a = sorted(glob.glob(os.path.join(a, "run", "*-rank*.log")))
    for pa in logs_a:
        name = os.path.basename(pa)
        pb = os.path.join(b, "run", name)
        if not os.path.exists(pb):
            r["files"].append({"file": name, "missing_in_b": True})
            continue
        na = normalize(read_text(pa), os.path.join(a, "run"), trees)
        nb = normalize(read_text(pb), os.path.join(b, "run"), trees)
        fr = {"file": name, "lines_a": len(na), "lines_b": len(nb),
              "multiset_equal": Counter(na) == Counter(nb),
              "sequence_equal": na == nb}
        r["files_multiset_equal"] += int(fr["multiset_equal"])
        r["files_sequence_equal"] += int(fr["sequence_equal"])
        if not fr["multiset_equal"]:
            fr["only_a"] = list((Counter(na) - Counter(nb)).elements())[:10]
            fr["only_b"] = list((Counter(nb) - Counter(na)).elements())[:10]
        r["files"].append(fr)
    na = normalize(read_text(os.path.join(a, "stdout.log")),
                   os.path.join(a, "run"), trees)
    nb = normalize(read_text(os.path.join(b, "stdout.log")),
                   os.path.join(b, "run"), trees)
    r["stdout_log"] = {"lines_a": len(na), "lines_b": len(nb),
                       "multiset_equal": Counter(na) == Counter(nb),
                       "sequence_equal": na == nb}
    if not r["stdout_log"]["multiset_equal"]:
        r["stdout_log"]["only_a"] = list((Counter(na) - Counter(nb)).elements())[:20]
        r["stdout_log"]["only_b"] = list((Counter(nb) - Counter(na)).elements())[:20]
    return r


def compare_text(a, b, rel, redactor=lambda s: s):
    pa, pb = os.path.join(a, rel), os.path.join(b, rel)
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return {"file": rel, "exists_a": os.path.exists(pa),
                "exists_b": os.path.exists(pb), "equal": False}
    ta, tb = redactor(read_text(pa)), redactor(read_text(pb))
    return {"file": rel, "bytes": len(ta), "equal": ta == tb,
            "sha256_a": sha256_bytes(ta.encode()), "sha256_b": sha256_bytes(tb.encode())}


REDACT_SPEC_PATH = lambda s: re.sub(r'"spec": ".*"', '"spec": "<SPEC>"', s)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--branch-sha", required=True)
    ap.add_argument("--main-sha", required=True)
    args = ap.parse_args(argv)

    report = {"bead": "gpu-sim-n7tp",
              "item": "flag-off: which existing outputs the absent flag changes",
              "branch_sha": args.branch_sha, "main_sha": args.main_sha,
              "flag": "GPUSIM_WIRE_ACCOUNTING and GPUSIM_WIRE_ACCOUNTING_OUT removed with env -u",
              "workload": "9pa0 ARM=1to1: 8 ranks, 1 MiB x 10 iters + 16 MiB x 3 iters, scale 1.0, ASLR off",
              "runs": {}, "pairs": {}, "failures": []}

    trees = set()
    for name in RUNS:
        d = os.path.join(args.out, name)
        tree = json.load(open(os.path.join(d, "tree.json")))
        trees.add(tree["tree"])
        rc = int(read_text(os.path.join(d, "exit_code")).strip())
        command = read_text(os.path.join(d, "command.txt")).strip()
        # the report is committed: redact per-run absolute paths (environment,
        # not code) and keep the code hashes, which ARE the record.
        command = command.replace(tree["tree"], "<TREE>")
        command = command.replace(os.path.join(d, "run"), "<RUN>")
        command = command.replace(args.out.rstrip("/"), "<OUT>")
        report["runs"][name] = {
            "head": tree["head"], "dirty": tree["dirty"],
            "tree_class": "branch worktree" if name.startswith("branch")
                          else "disposable worktree at %s" % args.main_sha,
            "exit_code": rc, "command": command, "sha256": tree["sha256"],
        }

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

    nondet_fields = set()
    nondet_data_seq = False
    nondet_control_seq = False
    nondet_control_rings = set()

    for a, b in SAME_TREE + CROSS_TREE:
        key = "%s-vs-%s" % (a, b)
        kind = "same-tree" if (a, b) in SAME_TREE else "cross-tree"
        pair = {"kind": kind,
                "counters": compare_counters(os.path.join(args.out, a),
                                             os.path.join(args.out, b)),
                "rings": compare_rings(os.path.join(args.out, a),
                                       os.path.join(args.out, b)),
                "stdout": compare_stdout(os.path.join(args.out, a),
                                         os.path.join(args.out, b), trees),
                "derived": [compare_text(os.path.join(args.out, a),
                                         os.path.join(args.out, b), p, r)
                            for p, r in (("run/specs/spec_1to1.json", lambda s: s),
                                         ("run/link_table.json", REDACT_SPEC_PATH),
                                         ("run/nccl_topo_dump.xml", lambda s: s))],
                "other": [compare_text(os.path.join(args.out, a),
                                       os.path.join(args.out, b), p)
                          for p in ("run/id.bin", "run/small-rank0.rc",
                                    "run/large-rank0.rc")]}
        report["pairs"][key] = pair
        if kind == "same-tree":
            nondet_fields |= set(pair["rings"]["field_diff_counts"])
            nondet_data_seq |= pair["rings"]["data_sequence_diffs"] > 0
            nondet_control_seq |= pair["rings"]["control_sequence_diffs"] > 0
            nondet_control_rings |= set(pair["rings"]["control_multiset_mismatch_rings"])

        # --- assertions: what the flag-off claim may and may not say ----------
        check(pair["counters"]["file_sets_equal"] and
              pair["counters"]["identical"] == pair["counters"]["files_a"],
              "%s: counters files not byte-identical (%d/%d)"
              % (key, pair["counters"]["identical"], pair["counters"]["files_a"]))
        r = pair["rings"]
        check(r["file_sets_equal"], "%s: ring file sets differ" % key)
        check(r["records_a"] == r["records_b"],
              "%s: ring record counts differ (%d vs %d)"
              % (key, r["records_a"], r["records_b"]))
        check(r["tail_a"] == r["tail_b"],
              "%s: ring bytes written differ (%d vs %d)" % (key, r["tail_a"], r["tail_b"]))
        # the framing (kind/len/nbytes/status/tag/imm) is the semantic structure
        check(set(r["field_diff_counts"]) <= IDENTITY_FIELDS | TIMING_FIELDS,
              "%s: framing fields differ: %s"
              % (key, sorted(set(r["field_diff_counts"]) - IDENTITY_FIELDS - TIMING_FIELDS)))
        # the all-reduce DATA is the same multiset per ring, in every pair
        check(not r["data_multiset_mismatch_rings"],
              "%s: data payload multiset differs in rings %s"
              % (key, r["data_multiset_mismatch_rings"]))
        check(pair["stdout"]["structured_equal"],
              "%s: the workload's asserted BW/RESULT facts differ" % key)
        check(pair["stdout"]["files_multiset_equal"] == len(pair["stdout"]["files"]),
              "%s: rank-log multiset differs after masking" % key)
        check(pair["stdout"]["stdout_log"]["multiset_equal"],
              "%s: harness stdout multiset differs after masking" % key)
        for d in pair["derived"]:
            check(d["equal"], "%s: %s is not byte-identical" % (key, d["file"]))
        for d in pair["other"]:
            if d["file"].endswith(".rc"):
                check(d["equal"], "%s: %s differ" % (key, d["file"]))

    # a cross-tree pair may not vary in any field/ring the same-tree pairs did not
    for a, b in CROSS_TREE:
        key = "%s-vs-%s" % (a, b)
        r = report["pairs"][key]["rings"]
        check(set(r["field_diff_counts"]) <= nondet_fields,
              "%s: record fields %s vary but not between same-tree runs"
              % (key, sorted(set(r["field_diff_counts"]) - nondet_fields)))
        check(set(r["control_multiset_mismatch_rings"]) <= nondet_control_rings,
              "%s: control payload variation in rings %s, not seen between same-tree runs"
              % (key, sorted(set(r["control_multiset_mismatch_rings"]) - nondet_control_rings)))
        check(nondet_data_seq or r["data_sequence_diffs"] == 0,
              "%s: data payload ORDER varies but not between same-tree runs" % key)

    report["measured_nondeterminism"] = {
        "record_fields": sorted(nondet_fields),
        "data_payload_order_varies": nondet_data_seq,
        "control_payload_bytes_vary": nondet_control_seq,
        "control_payload_rings": sorted(nondet_control_rings),
        "other_files": sorted({d["file"] for pair in report["pairs"].values()
                               if pair["kind"] == "same-tree"
                               for d in pair["other"] if not d["equal"]}),
        "masked_stdout_tokens": ["run/tree absolute paths", "host:pid:tid", "0x pointers",
                                 "proxy socket address:port", "CPU core id",
                                 "file mtime", "timings floats", "elapsed_s/busbw/spread"],
        "note": "measured by the two same-tree repeat pairs; every cross-tree pair is "
                "required to stay inside this set, and the all-reduce DATA multiset per "
                "ring is required to be identical regardless of pair",
    }
    report["verdict"] = {
        "ok": not report["failures"],
        "counters_byte_identical": all(
            p["counters"]["identical"] == p["counters"]["files_a"]
            for p in report["pairs"].values()),
        "ring_framing_identical": all(
            set(p["rings"]["field_diff_counts"]) <= IDENTITY_FIELDS | TIMING_FIELDS and
            p["rings"]["records_a"] == p["rings"]["records_b"] and
            p["rings"]["tail_a"] == p["rings"]["tail_b"]
            for p in report["pairs"].values()),
        "ring_data_multiset_identical": all(
            not p["rings"]["data_multiset_mismatch_rings"]
            for p in report["pairs"].values()),
        "stdout_identical_after_mask": all(
            p["stdout"]["structured_equal"] and
            p["stdout"]["files_multiset_equal"] == len(p["stdout"]["files"]) and
            p["stdout"]["stdout_log"]["multiset_equal"]
            for p in report["pairs"].values()),
    }

    path = os.path.join(args.out, "report.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)
    summary = {"verdict": report["verdict"], "failures": report["failures"],
               "counters": {k: [p["counters"]["identical"], p["counters"]["files_a"]]
                            for k, p in report["pairs"].items()},
               "ring_data_multiset_mismatch": {k: p["rings"]["data_multiset_mismatch_rings"]
                                               for k, p in report["pairs"].items()},
               "ring_records": {k: [p["rings"]["records_a"], p["rings"]["records_b"]]
                                for k, p in report["pairs"].items()},
               "measured_nondeterminism": report["measured_nondeterminism"]}
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0 if report["verdict"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
