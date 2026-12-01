#!/usr/bin/env python3
"""scripts/ci_gates.py -- the gate the lab harness actually looks for.

Runs gate.sh (--fast by default, full if CI_GATES_FULL=1) with a 900 s internal
timeout so that a gate that exceeds the budget reports an honest 'GATES NOT
EVALUATED' instead of being killed silently. Streams output so the harness can
distinguish a running gate from a hung one.

THE 900 s BUDGET IS PAIRED WITH THE HARNESS (gpu-sim-qpzu, measured 2026-11-29).
The lab runs this script through _gate_check, which has its OWN subprocess
timeout, and when that fires first the land does NOT refuse -- it proceeds on a
"gate unavailable" note. So the inner cap must stay strictly BELOW the outer
one and the two must move together: 900 here, 960 in the harness (lab.py
_gate_check). 290 s was below the gate's runtime on a green tree (377 s total,
of which the append-only stage alone was 304.3 s), which is what froze every land
from 2026-11-23 to 2026-11-29.

Exit codes: 0 = gate passed, 1 = gate failed, 2 = NOT EVALUATED (timed out).
2 is deliberately non-zero: 'we did not check' must never be reported as
'green' by a caller that only looks at the return code.
"""
import os
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# THE ORDERED PAIR (PI ruling 2026-12-01, second revision): the inner cap and the harness's outer
# _gate_check budget move together, and the INNER MUST STAY STRICTLY BELOW THE OUTER so the outer can still
# report a verdict instead of being killed first (a shorter outer timeout returns None and the land proceeds
# UNVERIFIED instead of refusing -- gpu-sim-qpzu).
#
# DERIVED, not picked. Components, each with the file it came from:
#   unit suite        1001.70 s  .lab/runs/gpu-sim-kme7/land-20261201T120431Z/unit-suite.log
#                                ("1 failed, 1463 passed, 16 skipped, 4 deselected in 1001.70s")
#   append-only walk   900 s     worst measured: the e2lf test's stage hit its own 902 s subprocess bound
#                                while another project trained (gpu-sim-s11n records the queue waits:
#                                1101-3014 s); 206.7 s warm with the build cache at 100 rows today
#                                (.lab/tmp/oui0_stage_e2e.log)
#   orchestration      300 s     the non-suite --fast stages (fs2y shard load, freshness, spawn guard,
#                                isolation, ledger lints) -- observed at 180-260 s on recent gates
#   ---------------------------------
#   need              2201.70 s
#   margin              25%  ->   2752 s
# OUTER (lab.gate.json presubmit.timeout) = 3000 s. INNER = 2400 s, i.e. 600 s below the outer: it fires
# first, names itself ("GATES NOT EVALUATED: ... exceeded 2400s cap"), and leaves the outer budget enough
# room to record that verdict. Raising either without the other, or letting the inner reach the outer, is
# the defect this pair exists to prevent.
TIMEOUT_S = 2400


def _pump(stream):
    """Forward the child's output as it arrives."""
    for line in stream:
        sys.stdout.write(line)
        sys.stdout.flush()


def main() -> int:
    args = ["bash", str(ROOT / "scripts" / "gate.sh")]
    if os.environ.get("CI_GATES_FULL") != "1":
        args.append("--fast")
    proc = subprocess.Popen(args, cwd=str(ROOT), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    # The timeout must be enforced on a thread that does NOT read the child's
    # stdout. Iterating over proc.stdout blocks until the child exits, so a
    # proc.wait(timeout=...) placed after that loop can never fire -- measured:
    # with TIMEOUT_S=1 a broken variant ran 5 minutes and printed nothing.
    pump = threading.Thread(target=_pump, args=(proc.stdout,), daemon=True)
    pump.start()
    try:
        proc.wait(timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        pump.join(timeout=5)
        print(f"\nGATES NOT EVALUATED: gate exceeded {TIMEOUT_S}s cap "
              f"(full gate ~10-13 min; use --fast or raise the cap)")
        return 2
    pump.join(timeout=5)
    if proc.returncode == 3:
        # gpu-sim-p3cu B4: gate.sh's third outcome must not be laundered one layer up. Before this,
        # a deferred gate fell into the generic '!= 0' branch and the land read it as a branch red
        # without saying why -- and the opposite mistake is worse: a deferral must never read as a
        # pass. It is neither, so it is named and still counted as a failure AT LAND.
        print("GATE DEFERRED (NOT a pass): the machine prevented a stage, so this gate judged "
              "nothing about the branch; at land a deferral counts as GATE FAIL")
        return 1
    if proc.returncode != 0:
        print("GATE FAIL: one or more hard checks failed (see FAIL lines above)")
        return 1
    print("GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())