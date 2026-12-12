#!/usr/bin/env python3
"""gpu-sim-jg22: the negative controls that make both records able to fail.

A record that cannot fail is not a record.  Each plant below runs against
COPIES under .lab/tmp (the tree is never touched) and MUST make its checker
refuse; the untouched copies must pass first, so a checker that refuses
everything is not mistaken for a strict one.

  plant 1  the 7q3w.4 record's measuring mode: drop the REFUSE-control section
           from the transcript -> capture.py --rebuild must refuse (the REFUSE
           control is not PASS).
  plant 2  the same mode: make job.json's increment-3 exit code disagree with
           the transcript -> rebuild must refuse (the ATTEMPT line is not in
           output.log).  This is the identity<-transcript binding.
  plant 3  this bead's delta: change a CLAIM (the canonical checkpoint hash) in
           the fresh record -> delta.compare must refuse (a moved claim needs a
           filed regression, not a rewritten delta).

Exit 0 only when the positive control passes AND all three plants bite.
"""
import contextlib
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
REC = ROOT / "experiments" / "gpu-sim-7q3w.4"
SCRATCH = ROOT / ".lab" / "tmp" / "jg22" / "negative"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _quiet(fn):
    """Run fn with its own output captured: a plant's FAIL line is not our verdict."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            rc = fn()
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
    return rc, buf.getvalue()


def _copy_inputs(dst):
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for name in ("output.log", "job.json", "metrics.json"):
        shutil.copyfile(REC / name, dst / name)


def _capture(dst):
    cap = _load(REC / "capture.py", "jg22_negative_capture")
    cap.EXP = dst
    cap.OUT = dst / "output.log"
    cap.JOB = dst / "job.json"
    cap.METRICS = dst / "metrics.json"
    cap.ROOT = ROOT
    return cap


def _delta(dst):
    d = _load(EXP / "delta.py", "jg22_negative_delta")
    d.NEW_RECORD = dst / "metrics.json"
    d.NEW_JOB = dst / "job.json"
    return d


def main():
    results = []

    # positive control: untouched copies must reproduce and compare cleanly
    dst = SCRATCH / "clean"
    _copy_inputs(dst)
    cap = _capture(dst)
    rc, out = _quiet(lambda: cap.rebuild(["--out", str(dst / "rebuilt.json")]))
    same = (dst / "rebuilt.json").exists() and \
        (dst / "rebuilt.json").read_bytes() == (dst / "metrics.json").read_bytes()
    results.append(("control: the committed record reproduces", rc == 0 and same,
                    out.strip().splitlines()[-1] if out.strip() else "exit %d" % rc))
    d = _delta(dst)
    record = d.compare(d.load_pin())
    results.append(("control: the committed delta compares cleanly",
                    record["classification"] == "superseded",
                    "classification %s" % record["classification"]))

    # plant 1: a transcript whose REFUSE control is missing must be refused
    dst = SCRATCH / "plant1"
    _copy_inputs(dst)
    text = (dst / "output.log").read_text()
    marker = "=== increment 5:"
    cut = text.find(marker)
    (dst / "output.log").write_text(text[:cut] if cut >= 0 else text)
    cap = _capture(dst)
    rc, out = _quiet(lambda: cap.rebuild(["--out", str(dst / "rebuilt.json")]))
    results.append(("plant 1: a transcript without the REFUSE control is refused",
                    rc != 0, (out.strip().splitlines() or ["exit %d" % rc])[-1]))

    # plant 2: job.json disagreeing with the transcript must be refused
    dst = SCRATCH / "plant2"
    _copy_inputs(dst)
    job = json.loads((dst / "job.json").read_text())
    job["cpu_runs"][3]["exit_code"] = 7
    (dst / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    cap = _capture(dst)
    rc, out = _quiet(lambda: cap.rebuild(["--out", str(dst / "rebuilt.json")]))
    results.append(("plant 2: job.json disagreeing with output.log is refused",
                    rc != 0, (out.strip().splitlines() or ["exit %d" % rc])[-1]))

    # plant 3: a moved CLAIM must make the delta refuse
    dst = SCRATCH / "plant3"
    _copy_inputs(dst)
    metrics = json.loads((dst / "metrics.json").read_text())
    hashes = metrics["result"]["increment_3_training"]["checkpoint_hashes"]
    hashes[0] = "0" * 64
    (dst / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    d = _delta(dst)
    rc, out = _quiet(lambda: d.compare(d.load_pin()))
    results.append(("plant 3: a moved checkpoint claim is refused by the delta",
                    rc != 0, (out.strip().splitlines() or ["exit %d" % rc])[-1]))

    bad = [name for name, ok, _ in results if not ok]
    for name, ok, detail in results:
        print("%s %s -- %s" % ("PASS" if ok else "FAIL", name, detail))
    print("NEGATIVE CONTROLS: %d/%d bit" % (len(results) - len(bad), len(results)))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
