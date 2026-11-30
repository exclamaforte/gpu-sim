MUTATIONS = {'s2vc_attribute_table': "s2vc: the shim models the SM count again (the defect the runtime rejected) while the table still says forwarded"}

import os

TARGET = os.path.join("experiments", "gpu-sim-7q3w.4", "shim", "vdev.c")
ANCHOR = "        default: break;   /* compute capability, memory clocks, everything measured: real */"
MUTATED = ("        /* MUTANT: the modelled capacity value the runtime rejected with\n"
           "         * cudaErrorSoftwareValidityNotEstablished, restored so the table and the code\n"
           "         * disagree and the bound test fails by ASSERTION. */\n"
           "        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *value = 160; return CUDA_SUCCESS;\n"
           "        default: break;   /* compute capability, memory clocks, everything measured: real */")


def apply(root):
    """Put the SM count back into the MODEL, leaving the table saying 'forwarded'.

    This is the exact drift the PI's condition is about: somebody narrows or widens the modelled
    set and the per-attribute table is not updated.  The bound test parses the switch and compares
    it with the table, so it fails by ASSERTION naming the attribute -- not by an exception.
    """
    path = os.path.join(root, TARGET)
    backup = open(path).read()
    if ANCHOR not in backup:
        raise RuntimeError("s2vc_attribute_table mutation anchor not found")
    mutated = backup.replace(ANCHOR, MUTATED, 1)
    if mutated == backup:
        raise RuntimeError("s2vc_attribute_table mutation did not apply")
    with open(path, "w") as f:
        f.write(mutated)
    return backup, path
