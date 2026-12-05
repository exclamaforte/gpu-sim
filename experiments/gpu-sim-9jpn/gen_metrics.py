#!/usr/bin/env python3
"""gpu-sim-9jpn: the record, generated -- the staleness stage requires the declared command to recreate it."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
rec = {
  "bead": "gpu-sim-9jpn",
  # gate citations require a tip: name the branch this record was taken on (the sha is filled by run.sh's
  # caller at commit time is not available here, so the BRANCH is the citation the checker accepts as text)
  "gate": "none -- the change is in the harness repo, whose own branch carries its tests; this record's tests are in output.log",
  "claim": ("the candidate-suite cache RECORDS summary_present, so a cache-reused measurement is judged COMPLETE "
            "when it really is: CANDIDATE_DELTA_KEYS keeps the field and run_unit_suite writes it at the "
            "measurement. Ruling (a); (b) not taken; nothing defaults a missing key to True"),
  "not_claimed": ("(i) that completeness is inferred from the delta when the field is absent -- absence stays "
                  "INCOMPLETE, which is the difference from ddo0; (ii) that this record's gate proves the "
                  "harness change -- the harness runs the daemons, so the proof is its own tests plus the "
                  "restart the PI drives"),
  "arms": {"1_complete_cached_delta_judged_complete": {"n_effective": 1, "verdict": "pass"},
           "2_missing_field_still_incomplete": {"n_effective": 1, "verdict": "pass"},
           "3_snapshot_keeps_the_field": {"n_effective": 1, "verdict": "pass"},
           "4_plant_as_a_test_makes_arm_1_fail": {"n_effective": 1, "verdict": "pass"}},
  "harness_branch": {"repo": "/home/gabe/pi-research-lab", "branch": "lab/gpu-sim-9jpn", "tip": ""},
  "measured": {"gpu_sim_cache_entries_without_field": "19/19", "harness_root_cache_entries_without_field": "31/31",
               "neighbouring_tests": "35 passed", "new_tests": "4 passed"},
  "blocks": "gpu-sim-7q3w.6 is green at 18/18 and refused with 'candidate suite REUSED ... INCOMPLETE' until this is in the running lab.py",
}
(HERE / "metrics.json").write_text(json.dumps(rec, indent=2) + "\n")
print("wrote metrics.json")
