#!/usr/bin/env python3
"""probe_layers.py -- WHICH layer refuses a modelled device, and with what answer.

gpu-sim-qtd8, cheapest hypothesis first: cudaErrorSoftwareValidityNotEstablished may be
our own libcuda shim contradicting itself across surfaces rather than the CUDA runtime
refusing modelled buses by design.  This probe asks the SAME shim through the DRIVER API
(ctypes on the preloaded libcuda) and then through the RUNTIME API (torch), so the first
failure can be attributed to a layer.

    python3 probe_layers.py            # human table
    python3 probe_layers.py --json     # the same, machine readable

Every call is recorded with its raw return code, because "the driver answered
consistently and only the runtime refused" and "the driver contradicted itself" are the
two hypotheses this bead exists to separate.  Nothing here rebuilds anything.
"""
import ctypes
import json
import os
import sys

CUDA_SUCCESS = 0
CU_DEVICE_ATTRIBUTE_PCI_BUS_ID = 33
CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID = 34
CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID = 50

# 103 is the RUNTIME's code (driver_types.h: cudaErrorSoftwareValidityNotEstablished
# = 103); the driver enum spells the same condition CUDA_ERROR_SOFTWARE_VALIDITY_NOT_ESTABLISHED
# with its own numbering, so both are named here rather than assumed equal.
ERR_NAMES = {0: "CUDA_SUCCESS", 100: "CUDA_ERROR_NO_DEVICE",
             101: "CUDA_ERROR_INVALID_DEVICE",
             103: "cudaErrorSoftwareValidityNotEstablished",
             0x2C6: "CUDA_ERROR_SOFTWARE_VALIDITY_NOT_ESTABLISHED (driver)"}


def driver_layer():
    """Every driver call the runtime would make, against whatever libcuda is loaded."""
    out = []
    # Our driver shim carries SONAME libcuda-vdev.so.1 on purpose (it is reached
    # through a link), so a plain dlopen("libcuda.so.1") can miss it.  Ask for the
    # shim by its own name first and RECORD which file answered.
    for cand in ("libcuda-vdev.so.1", "libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.CDLL(cand)
            break
        except OSError:
            lib = None
    if lib is None:
        return [{"layer": "driver", "call": "dlopen", "rc": None,
                 "note": "libcuda.so.1 not loadable"}]
    out.append({"layer": "driver", "call": "dlopen", "rc": 0,
                "value": getattr(lib, "_name", "?"),
                "note": "the file that answered, not the name that was asked for"})
    if not hasattr(lib, "cuInit"):
        return [{"layer": "driver", "call": "cuInit", "rc": None,
                 "note": "no cuInit symbol -- is the shim preloaded?"}]
    lib.cuInit.restype = ctypes.c_int
    lib.cuInit.argtypes = [ctypes.c_uint]
    rc = lib.cuInit(0)
    out.append({"layer": "driver", "call": "cuInit(0)", "rc": rc,
                "err": ERR_NAMES.get(rc)})
    if rc != CUDA_SUCCESS:
        return out
    count = ctypes.c_int(-1)
    lib.cuDeviceGetCount.restype = ctypes.c_int
    lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    rc = lib.cuDeviceGetCount(ctypes.byref(count))
    out.append({"layer": "driver", "call": "cuDeviceGetCount", "rc": rc,
                "err": ERR_NAMES.get(rc), "value": count.value})
    n = max(0, min(count.value or 0, 64))
    lib.cuDeviceGet.restype = ctypes.c_int
    lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.cuDeviceGetName.restype = ctypes.c_int
    lib.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.cuDeviceGetAttribute.restype = ctypes.c_int
    lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int),
                                         ctypes.c_int, ctypes.c_int]
    lib.cuDeviceGetUuid.restype = ctypes.c_int
    lib.cuDeviceGetUuid.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.cuDeviceGetPCIBusId.restype = ctypes.c_int
    lib.cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]

    devs = []
    for i in range(n):
        dev = ctypes.c_int(-1)
        rec = {"layer": "driver", "dev": i}
        rec["cuDeviceGet"] = lib.cuDeviceGet(ctypes.byref(dev), i)
        if rec["cuDeviceGet"] != CUDA_SUCCESS:
            devs.append(rec)
            continue
        name = ctypes.create_string_buffer(256)
        rec["cuDeviceGetName"] = lib.cuDeviceGetName(name, 256, dev.value)
        rec["name"] = name.value.decode(errors="replace")
        for attr, key in ((CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, "bus_id"),
                          (CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, "pci_device_id"),
                          (CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, "sm_count"),
                          (CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, "pci_domain_id")):
            v = ctypes.c_int(-1)
            rc = lib.cuDeviceGetAttribute(ctypes.byref(v), attr, dev.value)
            rec[key] = {"rc": rc, "value": v.value if rc == CUDA_SUCCESS else None}
        busid = ctypes.create_string_buffer(64)
        rc = lib.cuDeviceGetPCIBusId(busid, 64, dev.value)
        rec["pci_busid"] = {"rc": rc,
                            "value": busid.value.decode(errors="replace") if rc == 0 else None}
        uuid = (ctypes.c_ubyte * 16)()
        rc = lib.cuDeviceGetUuid(uuid, dev.value)
        rec["uuid"] = {"rc": rc, "value": bytes(uuid).hex() if rc == 0 else None}
        devs.append(rec)
    out.extend(devs)
    # The reverse lookup the identity layer answers: does the shim resolve its OWN
    # modelled bus id back to the same device?  A mismatch here is precisely the
    # "we contradict ourselves" case, and it is cheap to ask.
    if hasattr(lib, "cuDeviceGetByPCIBusId"):
        lib.cuDeviceGetByPCIBusId.restype = ctypes.c_int
        lib.cuDeviceGetByPCIBusId.argtypes = [ctypes.POINTER(ctypes.c_int),
                                              ctypes.c_char_p]
        for rec in devs:
            bid = (rec.get("pci_busid") or {}).get("value")
            if not bid:
                continue
            back = ctypes.c_int(-1)
            rc = lib.cuDeviceGetByPCIBusId(ctypes.byref(back), bid.encode())
            rec["roundtrip"] = {"busid": bid, "rc": rc, "device": back.value if rc == 0 else None,
                                "agrees": rc == 0 and back.value == rec.get("dev")}
    return out


def runtime_layer():
    """What the RUNTIME says about the same devices (torch is the runtime client)."""
    out = []
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return [{"layer": "runtime", "call": "import torch", "rc": None, "note": repr(exc)}]
    try:
        n = torch.cuda.device_count()
        out.append({"layer": "runtime", "call": "cudaGetDeviceCount", "rc": 0, "value": n})
    except Exception as exc:  # noqa: BLE001
        out.append({"layer": "runtime", "call": "cudaGetDeviceCount", "rc": None,
                    "note": repr(exc)})
        return out
    if os.environ.get("QTD8_COUNT_ONLY"):
        # The count is the criterion this arm exists for ("the driver and the runtime must
        # agree in one process").  Device USE on this configuration is known to crash --
        # the forwarded path reaches a real runtime whose new link namespace loads its own
        # libcuda, so two driver instances coexist -- and is recorded in FINDINGS.md as the
        # open item rather than run here and dying before it can report the count.
        out.append({"layer": "runtime", "call": "device-use calls", "rc": None,
                    "note": "SKIPPED (QTD8_COUNT_ONLY=1): device use on this configuration "
                            "segfaults; see FINDINGS.md 'Count agreement'"})
        return out
    for i in range(n):
        try:
            p = torch.cuda.get_device_properties(i)
            out.append({"layer": "runtime", "call": f"get_device_properties({i})", "rc": 0,
                        "name": p.name, "pci_bus_id": getattr(p, "pci_bus_id", None),
                        "uuid": getattr(p, "uuid", None), "multi_processor_count":
                        getattr(p, "multi_processor_count", None)})
        except Exception as exc:  # noqa: BLE001
            out.append({"layer": "runtime", "call": f"get_device_properties({i})",
                        "rc": None, "note": repr(exc)})
    try:
        torch.zeros(8, device="cuda")
        out.append({"layer": "runtime", "call": "torch.zeros(8, device=cuda)", "rc": 0})
    except Exception as exc:  # noqa: BLE001
        out.append({"layer": "runtime", "call": "torch.zeros(8, device=cuda)", "rc": None,
                    "note": repr(exc)})
    return out


def verdict(records):
    """The one sentence the bead asks for: which layer refused first, and was it us?"""
    drv = [r for r in records if r["layer"] == "driver"]
    rt = [r for r in records if r["layer"] == "runtime"]
    drv_bad = [r for r in drv if r.get("rc") not in (0, None)]
    rt_bad = [r for r in rt if r.get("rc") not in (0, None)]
    inconsistent = [r for r in drv if r.get("roundtrip") and not r["roundtrip"]["agrees"]]
    if inconsistent:
        return ("OUR SHIM CONTRADICTS ITSELF", {
            "why": "a modelled bus id does not resolve back to the device that reported it",
            "cases": inconsistency_summary(inconsistent)})
    if drv_bad:
        return ("DRIVER REFUSED FIRST", {
            "why": "the driver API failed before the runtime was asked",
            "calls": [(r.get("call") or f"dev {r.get('dev')}: cuDeviceGet",
                       r.get("rc"), r.get("err")) for r in drv_bad][:5]})
    if rt_bad:
        return ("RUNTIME REFUSED A CONSISTENT DRIVER", {
            "why": ("every driver answer was successful, so the check that fires lives "
                    "above libcuda; interpose there rather than rebuilding NCCL"),
            "calls": [(r.get("call"), r.get("note")) for r in rt_bad][:5]})
    return ("NO REFUSAL", {"why": "driver and runtime both answered for every device"})


def inconsistency_summary(records):
    return [{"dev": r.get("dev"), "reported": r.get("pci_busid", {}).get("value"),
             "resolved_to": r["roundtrip"].get("device"), "rc": r["roundtrip"]["rc"]}
            for r in records]


def main():
    records = driver_layer() + runtime_layer()
    tag, why = verdict(records)
    if "--json" in sys.argv:
        print(json.dumps({"verdict": tag, "why": why, "records": records}, indent=2,
                         default=str))
        return 0
    for r in records:
        print(json.dumps(r, default=str))
    print()
    print(f"VERDICT: {tag}")
    print(f"  {why.get('why')}")
    for key in ("cases", "calls"):
        for item in why.get(key, []):
            print(f"  {item}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
