#!/usr/bin/env python3
"""gpu-sim-ntf6: the epic's LITERAL clause -- a real torch.distributed all-reduce.

gpu-sim-7q3w says "a real all-reduce through torch.distributed produces
numerically correct results on modelled GPUs".  The 2-rank arm in
experiments/gpu-sim-7q3w.3 calls ncclAllReduce directly (a more direct test of
NCCL, not the clause as written), and the only torch.distributed record
(7q3w.4) used SHM.  This is the missing arm: torch's own process group, NCCL
backend, on the vdev stack, with the verbs shim carrying the bytes.

Run by run_torch_arm.sh, one process per rank, each in its own UTS namespace:

    RANK=0 WORLD_SIZE=2 LOCAL_RANK=0 python3 torch_allreduce.py

Expected: SUM(1.0 from rank0, 2.0 from rank1) == 3.0 on BOTH ranks, exactly
(no tolerance: the whole point is that the bytes crossed our wire intact).
Prints one line the launcher parses; exits non-zero on any mismatch.
"""
import os
import resource
import sys

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
local = int(os.environ.get("LOCAL_RANK", rank))

# The vdev runtime shim answers the device surface; every virtual device is the
# one real GPU, so this must be the modelled count, not the real card count.
count = torch.cuda.device_count()
if count < world:
    sys.exit(f"TORCH-ARM FAIL rank={rank}: device_count={count} < world={world}")
torch.cuda.set_device(local)
name = torch.cuda.get_device_name(local)
# torch.cuda.nccl.version() is the version torch was BUILT against, not the
# shared object it loaded at run time.  Report both: the record must name the
# NCCL that actually executed.
build_version = ".".join(str(v) for v in torch.cuda.nccl.version())
try:
    import ctypes
    _nccl = ctypes.CDLL("libnccl.so.2")
    _v = ctypes.c_int()
    _nccl.ncclGetVersion(ctypes.byref(_v))
    loaded_version = str(_v.value)
except Exception as e:  # report, never hide
    loaded_version = f"unavailable({e})"

dist.init_process_group(backend="nccl", init_method="env://")
if dist.get_world_size() != world or dist.get_rank() != rank:
    sys.exit(f"TORCH-ARM FAIL rank={rank}: group is "
             f"{dist.get_rank()}/{dist.get_world_size()}, expected {rank}/{world}")

n = 1 << 20  # 1 Mi floats = 4 MiB, the same shape as the direct-NCCL arm
# Sum of 1..world: 3.0 at 2 ranks, 36.0 at 8 ranks.  Derived from world, never
# a literal, so the 8-rank arm cannot accidentally grade itself against 3.0.
expected = world * (world + 1) / 2.0
t = torch.full((n,), float(rank + 1), dtype=torch.float32, device=f"cuda:{local}")
dist.all_reduce(t, op=dist.ReduceOp.SUM)
torch.cuda.synchronize()

v = t.cpu()
bad = int((v != expected).sum().item())
first = float(v[0])
print(f"TORCH-ARM identity rank={rank} devices={count} name={name} "
      f"nccl_build={build_version} nccl_loaded={loaded_version}")
print(f"TORCH-ARM ok rank={rank} world={world} n={n} value={first:.1f} "
      f"expected={expected:.1f} bad={bad} first16={[float(x) for x in v[:16]]}")
print(f"TORCH-ARM rss rank={rank} maxrss_kb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}")
dist.destroy_process_group()
sys.exit(0 if bad == 0 else 1)
