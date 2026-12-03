# gpu-sim-vg7i — a leaf switch is an object, and its oversubscription is derived

Cross-node fabric was the missing vocabulary: `nodes[].devices` and `{node, device}` endpoints were the whole
spec grammar, so a spine-leaf had to be drawn as GPU-to-GPU links with the switch implied, and the per-link
share of an oversubscribed uplink had to be back-computed by hand. This branch makes the switch a declared
object, derives every switch-link rate from that declaration, generates every instance from ONE description,
and measures the three properties the bead's acceptance names.

## What is on the branch

| piece | where |
|---|---|
| switch objects in the spec (`ports`, `uplinks`, `port_gbs`, `oversubscription`), the endpoint grammar `{switch: <name>}`, and the derivation | `epic_cluster/fabric_spec.py` (`validate_switches`, `resolve_switches`) |
| the path search traverses switches | `epic_cluster/link_model.py` (`_dev_index`, `_endpoint_index`, `_adjacency`) |
| ONE description → spec, instances 8x8 / 4x8 / UNEVEN 6+10 (+ a 1:1 control) | `epic_cluster/spine_leaf.py` |
| the three acceptance measurements, each asserting its own property | `experiments/gpu-sim-vg7i/acceptance.py` |
| the record, reproduced by `bash run.sh` | `experiments/gpu-sim-vg7i/{gen_metrics.py,run.sh,metrics.json,output.log}` |
| the generated instances (reviewable artifacts, re-emitted by `spine_leaf.py --instance`) | `specs/generated/spine_leaf_*.json` |

**Nothing about a switch link is typed.** The loader derives it and refuses a spec that types it:

```
downlink (device <-> leaf):  bw = port_gbs                      shared_group = None
                             (intra-rack traffic never crosses the uplink, so it is not charged the ratio)
uplink  (leaf <-> spine):    bw = uplinks * share_gbs            shared_group = "<leaf>/uplinks"
                             with share_gbs = port_gbs * uplinks / ports = port_gbs / ratio
```

The uplink's declared bandwidth is the leaf's POOL capacity and the group size is its uplink count, so the
model's existing contention rule — `effective_bw = bw / |shared_group|` in `epic_cluster/topology.py`, the
single authority the device emitter also follows — reproduces the per-pair share. The declared ratio is
**checked** against `ports:uplinks` (8 ports with 3 uplinks and a "2:1" label is refused, not averaged), and a
switch without `ports` fails the load rather than defaulting.

## Acceptance (a) — intra-rack stays at line rate as the rack grows

Same payload (1 GiB), same port rate (1800 GB/s), two uplinks' worth of traffic irrelevant because the transfer
never leaves the rack:

| devices per rack | measured | achieved | link |
|---|---|---|---|
| 2 | 598.523 µs | 1794.0 GB/s | nvlink5 |
| 4 | 598.523 µs | 1794.0 GB/s | nvlink5 |
| 8 | 598.523 µs | 1794.0 GB/s | nvlink5 |
| 16 | 598.523 µs | 1794.0 GB/s | nvlink5 |

spread across rack sizes: **0.000 %**. The producer also asserts the model identity `t == S/B + 2·alpha` on
every size, so the constant value is the downlink at its port rate and not a coincidence of two errors.

## Acceptance (b) — the declared oversubscription, measured through the same path search

256 MiB, 8 devices per rack, rack 0 → rack 1:

| leaf | declared | derived share | measured | achieved |
|---|---|---|---|---|
| 2:1 | 8 ports : 4 uplinks | 900.0 GB/s | 303.262 µs | 885.2 GB/s |
| 1:1 | 8 ports : 8 uplinks | 1800.0 GB/s | 154.131 µs | 1741.6 GB/s |

measured ratio **1.968**. The residual under 2.0 is the 5.0 µs latency term, which the declaration does not
scale; the producer recovers it independently from both leaves, requires the two to agree exactly, and reports
it. **The ratio is derived, not asserted beside the measurement**: editing the declaration moves the cost —

```
8:3 -> 402.7 µs @ 675 GB/s     2:1 -> 303.3 µs @ 900 GB/s     1:1 -> 154.1 µs @ 1800 GB/s
```

and the share each time is `port_gbs · uplinks / ports`, recomputed in the record from the description.

## Acceptance (c) — no silent direct-link fallback

Removing all 8 leaf↔spine links from the 2:1 acceptance spec (`describe(2, 8, 8, 4)`: two racks × four
uplinks) makes the same transfer **raise** (`no path between rank 0 and rank 8`). It does not route through an
implied direct link; `acceptance.py` refuses to produce a record if it ever does. (The reviewer caught this
number: 32 is the 8x8 instance's uplink count, not the acceptance spec's — `metrics.json` recorded
`removed_links: 8` all along, and the prose is now the same number as the record.)

## Piece 3 — NCCL's own view, from the same description

`epic_cluster/nccl_topo.py` emits the topology XML from the SAME description the spec generator uses, and it is
the single emitter: the pre-existing C-header-driven generator
(`experiments/gpu-sim-s2vc/gen_topo_xml.py`) now delegates to it, and an arm asserts the two paths produce the
same bytes.

The vocabulary is the captured dump's, not invented — `experiments/gpu-sim-m3d.8/topo_dump.xml` (taken with
`NCCL_TOPO_DUMP_FILE` and no shims) uses `<system><cpu><pci><gpu/>` and `<nic><net/>`. A `<switch>` element does
not appear there, so none is emitted, and the validator REFUSES any tag outside that set (an arm plants a
`<switch>` and requires the refusal). What the emitter does say, from the description:

| instance | GPUs | buses | tags |
|---|---|---|---|
| 8x8 | 64 | 0000:01:00.0 .. 0000:e8:00.0 | cpu, gpu, pci, system |
| 4x8 | 32 | 0000:01:00.0 .. 0000:68:00.0 | cpu, gpu, pci, system |
| uneven 6+10 | 16 | 0000:01:00.0 .. 0000:2a:00.0 | cpu, gpu, pci, system |

one NUMA domain per rack, in rack order, with unique PCI buses — the library's device view and our model's rack
layout are the same view.

**Not represented, and not faked:** the leaf/spine graph itself (ports, uplinks, declared oversubscription) has
no element in that schema. The record carries the gap in an `unrepresented` field and the module carries it in
`UNREPRESENTED`, so "NCCL agrees with our model" is claimed for the part both can express and named as a
boundary for the part only ours can.

## UNMODELLED — stated here, not left as an omission

* **Queueing.** The model prices bandwidth sharing and per-hop latency. It gives correct serialisation (two
  flows on one uplink do not overlap) but **no superlinear latency growth as utilisation approaches capacity**.
  There is no load curve in this model, and none is implied by the measurements above.
* **Switch arbitration and buffering.** A switch is a vertex with a port rate and a per-hop latency, not a
  device with queues.
* **The per-hop switch latency** is the fabric calendar's alpha (a modelling choice), not a measured switch hop.
* **Any real NIC or spine.** This measures the model's declared topology; the device half of a spine-leaf is not
  exercised here at all. When a later question needs the load curve, it arrives as its own named, measured
  parameter — not as an emergent property nobody chose.

## Reproduce

```
bash experiments/gpu-sim-vg7i/run.sh --measure   # regenerate metrics.json + output.log (CPU only)
bash experiments/gpu-sim-vg7i/run.sh             # verify: re-derive and compare with the committed bytes
python3 epic_cluster/spine_leaf.py --instance 8x8 --out specs/generated/spine_leaf_8x8.json
```

`run.sh` exports `CUDA_VISIBLE_DEVICES=` itself and pins five thread counts; `TMPDIR` stays inside the repo.
The record carries no clock reading and no host fact: every number is a function of the committed description
and this tree's code.
