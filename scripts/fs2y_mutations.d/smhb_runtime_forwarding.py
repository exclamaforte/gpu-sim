MUTATIONS = {"smhb_runtime_forwarding": "smhb: make the runtime's cudaGetDriverEntryPoint answer NULL/0, so the export ask fails (gpu-sim-smhb)"}

"""Mutation for smhb_runtime_forwarding (gpu-sim-smhb).

The fix this bead ships is the RUNTIME's forwarding: cudaGetDriverEntryPoint must hand
back the driver function for cuMemGetHandleForAddressRange (fc_lookup), so the caller can
export pool memory as a real fd. This mutation makes that surface answer NULL/0 while
still returning CUDA_SUCCESS, which is exactly the bug 7q3w.6's arm could not see.

The bound test rebuilds the runtime from src/ (arm.py) and runs the probe, so the plant
fails as a TEST ASSERTION ("supported=1" / "a REAL fd"), not as a compile error: the
mutated function is valid C and the log line still names the symbol.
"""


def apply(root):
    import os

    path = os.path.join(root, "src", "fakecuda.c")
    backup = open(path).read()
    old = (
        "CUresult cudaGetDriverEntryPoint(const char *symbol, void **funcPtr, unsigned long long flags, int *supported) {\n"
        "    (void)flags;\n"
        "    if (funcPtr) *funcPtr = fc_lookup(symbol);\n"
        "    if (supported) *supported = (fc_lookup(symbol) != NULL) ? 1 : 0;\n"
    )
    new = (
        "CUresult cudaGetDriverEntryPoint(const char *symbol, void **funcPtr, unsigned long long flags, int *supported) {\n"
        "    (void)flags;\n"
        "    if (funcPtr) *funcPtr = NULL;   /* mutated (smhb plant): no forwarding */\n"
        "    if (supported) *supported = 0;  /* mutated (smhb plant) */\n"
    )
    mutated = backup.replace(old, new, 1)
    if mutated == backup:
        raise RuntimeError("smhb_runtime_forwarding anchor not found")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
