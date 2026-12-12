# gpu-sim-jg22: field-by-field delta of the 7q3w.4 record

Stored record: `1b4f1f802c51c0f587035b2671ed0f41b200081f:experiments/gpu-sim-7q3w.4/metrics.json` (captured 2026-11-22T22:13:05.976829+00:00, sha256 310407a57ed59539).
Fresh record: this worktree, captured 2026-12-12T11:00:52.192813+00:00, sha256 4e50a9b0980f1531.
job.json capture identity: 2026-12-12T11:00:52.192813+00:00 (equal to metrics.captured_at_utc: True).

**Classification: `superseded`** -- 137 leaves compared, 19 moved (3 host-only OK lines, 0 claims).

## Cells the bead names

| cell | path | stored | fresh | verdict |
|---|---|---|---|---|
| all_reduce agreement + per-rank bus ids (the checks dict) | `/result/increment_2_torch_distributed/checks` | `{"eight_ranks": true, "each_rank_is_its_node": true, "process_group_world_size_8": true, "every_rank_sees_8": true, "every_rank_names_b300": true, "nvml_and_cud` | `{"eight_ranks": true, "each_rank_is_its_node": true, "process_group_world_size_8": true, "every_rank_sees_8": true, "every_rank_names_b300": true, "nvml_and_cud` | **identical** |
| the DIST OK line (all_reduce value, bus-id formula, rss) | `/result/increment_2_torch_distributed/ok_line` | `"DIST OK: 8 ranks x 8 B300, 64 distinct bus ids (0x0b+n*0x20), all_reduce=36.0 on every rank, rss_sum=4728 MiB, mem_available_start=13431 MiB end=12948 MiB pref` | `"DIST OK: 8 ranks x 8 B300, 64 distinct bus ids (0x0b+n*0x20), all_reduce=36.0 on every rank, rss_sum=4707 MiB, mem_available_start=14144 MiB end=14537 MiB pref` | **identical** |
| canonical checkpoint hash | `/result/increment_3_training/checkpoint_agreement` | `{"agrees": true, "distinct": ["f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555"], "values": ["f30a6a97343ded9c45d86f37421435680031cfd64152069e7` | `{"agrees": true, "distinct": ["f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555"], "values": ["f30a6a97343ded9c45d86f37421435680031cfd64152069e7` | **identical** |
| the TRAIN OK line (params, steps, checkpoint, rss) | `/result/increment_3_training/ok_line` | `"TRAIN OK: 8 ranks x 12,609,536 params, 3 real AdamW steps, rank-sharded data, checkpoint_sha256=f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc55` | `"TRAIN OK: 8 ranks x 12,609,536 params, 3 real AdamW steps, rank-sharded data, checkpoint_sha256=f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc55` | **identical** |
| d1_latency (modelling choice) | `/d1_latency` | `{"marking": "MODELLING CHOICE (not a vendor figure)", "nvlink_us": 1.0, "nic_us": 5.0, "source": {"nic_latency_us": "MODELLING CHOICE, not a vendor figure: deri` | `{"marking": "MODELLING CHOICE (not a vendor figure)", "nvlink_us": 1.0, "nic_us": 5.0, "source": {"nic_latency_us": "MODELLING CHOICE, not a vendor figure: deri` | **identical** |
| error_budget | `/error_budget` | `{"ram": {"preflight_required_mib": 10576, "this_run_mem_available_start_mib": 13471, "this_run_mem_available_end_mib": 14026, "pi_passing_run_start_mib": 10633,` | `{"ram": {"preflight_required_mib": 10576, "this_run_mem_available_start_mib": 14512, "this_run_mem_available_end_mib": 14943, "pi_passing_run_start_mib": 10633,` | **identical** |
| A5 DDP-vs-reference checks | `/result/a5_reference/checks` | `{"eight_way_run_ok": true, "eight_checkpoint_hashes_equal": true, "one_way_reference_ran": true, "final_loss_within_tolerance": true, "max_param_delta_within_to` | `{"eight_way_run_ok": true, "eight_checkpoint_hashes_equal": true, "one_way_reference_ran": true, "final_loss_within_tolerance": true, "max_param_delta_within_to` | **identical** |
| the REFUSE control line | `/result/refuse_control/ok_line` | `"REFUSE: MemAvailable 10496 MiB < required 10576 MiB (8*1194 + 1024 margin); no rank launched. measured_start=10496 MiB (forced control)"` | `"REFUSE: MemAvailable 10496 MiB < required 10576 MiB (8*1194 + 1024 margin); no rank launched. measured_start=10496 MiB (forced control)"` | **identical** |
| NCCL_DEBUG plugin/ABI lines | `(output.log)` | `[]` | `[]` | **identical** |

## Every field that moved

| path | stored | fresh | classification |
|---|---|---|---|
| `/captured_at_utc` | `"2026-11-22T22:13:05.976829+00:00"` | `"2026-12-12T11:00:52.192813+00:00"` | environment |
| `/error_budget/ram/this_run_mem_available_end_mib` | `14026` | `14943` | environment |
| `/error_budget/ram/this_run_mem_available_start_mib` | `13471` | `14512` | environment |
| `/result/a5_reference/mem_available_mib_start` | `13522` | `14880` | environment |
| `/result/increment_1_concurrent_nodes/mem_available_mib_end` | `13675` | `14114` | environment |
| `/result/increment_1_concurrent_nodes/mem_available_mib_start` | `13101` | `14589` | environment |
| `/result/increment_1_concurrent_nodes/min_child_mem_available_mib` | `7112` | `8182` | environment |
| `/result/increment_1_concurrent_nodes/ok_line` | `"CONCURRENT OK: 8 processes device_count=8 name=NVIDIA B300 rss_sum=8999 MiB (budget 9184 MiB) mem_available_start=13101 MiB end=13675 MiB preflight_required=10208 MiB"` | `"CONCURRENT OK: 8 processes device_count=8 name=NVIDIA B300 rss_sum=8983 MiB (budget 9184 MiB) mem_available_start=14589 MiB end=14114 MiB preflight_required=10208 MiB"` | host-only (OK line differs only in rss/mem) |
| `/result/increment_1_concurrent_nodes/rss_sum_mib` | `8999` | `8983` | environment |
| `/result/increment_2_torch_distributed/mem_available_mib_end` | `12948` | `14537` | environment |
| `/result/increment_2_torch_distributed/mem_available_mib_start` | `13431` | `14144` | environment |
| `/result/increment_2_torch_distributed/min_child_mem_available_mib` | `10321` | `11287` | environment |
| `/result/increment_2_torch_distributed/ok_line` | `"DIST OK: 8 ranks x 8 B300, 64 distinct bus ids (0x0b+n*0x20), all_reduce=36.0 on every rank, rss_sum=4728 MiB, mem_available_start=13431 MiB end=12948 MiB preflight_required=5824 MiB"` | `"DIST OK: 8 ranks x 8 B300, 64 distinct bus ids (0x0b+n*0x20), all_reduce=36.0 on every rank, rss_sum=4707 MiB, mem_available_start=14144 MiB end=14537 MiB preflight_required=5824 MiB"` | host-only (OK line differs only in rss/mem) |
| `/result/increment_2_torch_distributed/rss_sum_mib` | `4728` | `4707` | environment |
| `/result/increment_3_training/mem_available_mib_end` | `14026` | `14943` | environment |
| `/result/increment_3_training/mem_available_mib_start` | `13471` | `14512` | environment |
| `/result/increment_3_training/min_child_mem_available_mib` | `6685` | `7687` | environment |
| `/result/increment_3_training/ok_line` | `"TRAIN OK: 8 ranks x 12,609,536 params, 3 real AdamW steps, rank-sharded data, checkpoint_sha256=f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555 equal on all 8 ranks; rss_sum=9921 MiB` | `"TRAIN OK: 8 ranks x 12,609,536 params, 3 real AdamW steps, rank-sharded data, checkpoint_sha256=f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555 equal on all 8 ranks; rss_sum=9953 MiB` | host-only (OK line differs only in rss/mem) |
| `/result/increment_3_training/rss_sum_mib` | `9921` | `9953` | environment |

## The claims, compared not assumed

increments: `{"a2_node_isolation": "PASS", "increment_1_concurrent_nodes": "PASS", "increment_2_torch_distributed": "PASS", "increment_3_training": "PASS", "a5_reference": "PASS", "refuse_control": "PASS"}`.
checkpoint hashes: `["f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555", "f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555", "f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555", "f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555", "f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555", "f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555", "f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555", "f30a6a97343ded9c45d86f37421435680031cfd64152069e7b605e12e8afc555"]` (agree: True).
d1_latency: `{"marking": "MODELLING CHOICE (not a vendor figure)", "nvlink_us": 1.0, "nic_us": 5.0, "source": {"nic_latency_us": "MODELLING CHOICE, not a vendor figure: derived from the fabric calendar's per-hop alpha for IB/NIC, 5.0 us (epic_cluster/nccl_cost.py FABRICS['ib_400g']). The ConnectX-8 per-hop latency is unsourced; this is a model parameter, not a measurement.", "nvlink_latency_us": "MODELLING CHOICE, not a vendor figure: derived from the fabric calendar's per-hop alpha for NVLink, 1.0 us (epic_cluster/nccl_cost.py FABRICS['nvlink4_h100']). The B300 NVLink per-link latency is unsourced; this is a model parameter, not a measurement."}}`.

## Reproduce

```
bash experiments/gpu-sim-jg22/run.sh --check
```
