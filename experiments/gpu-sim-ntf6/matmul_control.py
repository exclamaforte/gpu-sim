#!/usr/bin/env python3
"""S2a control 2: a REAL torch op through the libcuda forwarder (gpu-sim-ntf6).

The forwarder must be transparent to a real driver consumer, not only to the
simulation. This program runs the same small CUDA matmul twice -- once with the
real libcuda.so.1 and once with the shim's shadow directory on LD_LIBRARY_PATH
-- and prints numbers that must agree bit for bit. It also asserts the result
against a CPU computation, so a silent all-zeros "success" cannot pass: if the
launch were dropped instead of forwarded, `b` would not equal `a @ a`.

Run:
    CUDA_VISIBLE_DEVICES= python3 matmul_control.py            # real driver
    LD_LIBRARY_PATH=<shim shadow dir> python3 matmul_control.py  # through the shim
"""
import torch

torch.manual_seed(0)
print("torch", torch.__version__, "cuda_build", torch.version.cuda,
      "available", torch.cuda.is_available())
assert torch.cuda.is_available(), "no CUDA device visible"

n = 64
a = torch.arange(n * n, dtype=torch.float32, device="cuda").reshape(n, n) % 97.0
b = a @ a                       # real CUDA matmul, real kernels
b_sum = b.sum().item()
b_max = b.max().item()
cpu = (a.cpu() @ a.cpu())
same = bool(torch.equal(b.cpu(), cpu))
print("device", torch.cuda.get_device_name(0))
print("b_sum", b_sum, "b_max", b_max, "equal_cpu", same)
assert same, "GPU matmul disagrees with CPU: the forwarder did not forward launches"
print("RESULT: PASS")
