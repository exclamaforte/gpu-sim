"""Mutation for fwc6_slow_lane_matches_measurement (gpu-sim-fwc6).

The pre-fix shape: the RECORDED policy drifts from the measurement it is supposed to be
derived from -- the threshold in policy.json is raised above tests that were marked slow
because of it, so the marked set no longer equals the measured over-threshold set. Red by
ASSERTION in tests/test_fwc6_slow_lane.py (both directions are checked), not by a parse
error: the file stays valid JSON with a plausible number.
"""
import json
import os

MUTATIONS = {"fwc6_policy_threshold":
             "fwc6: the recorded threshold drifts from the measurement it was derived from"}


def apply(root):
    path = os.path.join(root, "experiments", "gpu-sim-fwc6", "policy.json")
    backup = open(path).read()
    data = json.loads(backup)
    # a plausible but unmeasured value: high enough that marked tests are no longer "over
    # threshold", and LONGER as a literal so the mutation changes the file's byte length
    # (tests/test_96uk_mutation_byte_length.py refuses a mutation that does not).
    data["slow_lane_threshold_s"] = 12345.5
    open(path, "w").write(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return backup, path
