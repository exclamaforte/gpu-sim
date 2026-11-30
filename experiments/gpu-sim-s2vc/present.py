#!/usr/bin/env python3
"""present.py -- run a real torch+NCCL job against the modelled cluster.

Called by run.sh inside the mount namespace.  ONE invocation writes the four
artifacts of this bead (run.sh is the fifth, and it is committed source):

    <out>/logs/child-<rank>.log     the rank's stdout+stderr (unbuffered, faulthandler)
    <out>/logs/topo-rank<r>.xml     NCCL's OWN topology document, per rank
    <out>/logs/ib-rank<r>/          the /sys/class/infiniband view that rank reads
    <out>/output.log                the transcript this process prints (run.sh tees)
    <out>/metrics.json              identity + transport facts, measured here
    <out>/job.json                  the job record for THIS invocation

Every number is read from the spec named by $LAB_SPEC.  Nothing here knows that
a B300 rack has eight devices or eight nodes: the shape is the spec's, and a
spec field that is missing stops the run instead of defaulting (D1).

The ranks are placed one per node (wrapping when there are more ranks than
nodes), each in its OWN UTS namespace with a node-derived hostname.  That is
what makes the job a cluster rather than one host: NCCL's peer information is
keyed by host hash, so ranks on the same node fuse their topology XML and
ranks on different nodes must use the network transport (our libibverbs shim).

    present.py <ranks> [<devices>]        # devices default: spec-derived
"""
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = Path(os.environ.get("S2VC_OUT", str(HERE))).resolve()
LOGS = OUT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
# The IB view a rank's NCCL realpath()s is LIVE state (a symlink into /sys must
# exist while the rank runs) and it must NOT be the committed artifact: an
# absolute sysfs symlink inside experiments/ is a hole the host grows into any
# tool that walks the tree (measured 2026-11-28: pytest --collect-only never
# returned once conftest's collect_ignore_glob was removed, and the same collect
# took 1.8s with this directory skipped).  So the run writes the live view under
# gitignored .lab/tmp and COMMITS a snapshot of it whose `device` entry is the
# link's TARGET AS TEXT.  Transient peer state (the modelled wire's rings) stays
# out of the tree for the same reason: it is rewritten every invocation.
IB_VIEWS = Path(os.environ.get("S2VC_IB_VIEWS", str(REPO / ".lab" / "tmp" / "s2vc-ib-views")))
# The control run (NCCL_IB_DISABLE=1) falls back to the HOST's own socket network:
# its NCCL topology dump names this box's real interfaces and addresses, which is an
# environment leak in a committed artifact (reviewer, verdict at c955ae5c).  Its dump
# therefore goes here, under .lab/tmp, and the record keeps only the transport counts.
HOST_TOPO = Path(os.environ.get("S2VC_HOST_TOPO", str(REPO / ".lab" / "tmp" / "s2vc-host-topo")))
RING_DIR = Path(os.environ.get("S2VC_RING_DIR", str(REPO / ".lab" / "tmp" / "s2vc-rings")))

IB_DEV = "mlx5_0"


def _name(path):
    """A COMMITTED record names a library, never the checkout it ran in.

    /proc/self/maps answers absolute paths, and the artifact tree is the tree
    that ran it: committed verbatim, `identity.mapped` is a function of WHERE
    the run happened (measured: a worktree path under .lab/wt/ in a metrics.json
    that a fresh clone can never reproduce).  The assertion this field serves is
    real-copy vs modelled-copy, which the basename carries exactly.
    """
    return os.path.basename(path.rstrip("/"))


def utcnow():
    return datetime.now(timezone.utc)


def probe(per_node, n_nodes):
    """Ask each of the three surfaces the same question, and print rc + value."""
    out = {}
    rt = ctypes.CDLL("libcudart.so.13")
    rt.cudaGetDeviceCount.restype = ctypes.c_int
    n = ctypes.c_int(-1)
    rc = rt.cudaGetDeviceCount(ctypes.byref(n))
    out["runtime_count"] = {"rc": rc, "value": n.value}
    total = per_node * n_nodes
    sample = sorted({0, min(per_node, total - 1), total - 1})  # spec-derived, no literals
    busids = {}
    for d in sample:
        b = ctypes.create_string_buffer(64)
        rc = rt.cudaDeviceGetPCIBusId(b, 64, d)
        busids[d] = {"rc": rc, "value": b.value.decode()}
    out["runtime_busid"] = busids
    drv = ctypes.CDLL("libcuda.so.1")
    dbus = {}
    for d in sample:
        b = ctypes.create_string_buffer(64)
        rc = drv.cuDeviceGetPCIBusId(b, 64, ctypes.c_int(d))
        dbus[d] = {"rc": rc, "value": b.value.decode()}
    out["driver_busid"] = dbus
    nl = ctypes.CDLL("libnvidia-ml.so.1")
    m = ctypes.c_uint(0)
    rc = nl.nvmlInit_v2()
    nl.nvmlDeviceGetCount_v2(ctypes.byref(m))
    out["nvml"] = {"init_rc": rc, "count": m.value}
    # which copies are actually mapped: a MIXED set (real for one call, ours for
    # another) would explain an identity that disagrees with every API we trace.
    mapped = set()
    for line in open("/proc/self/maps"):
        path = line.split()[-1]
        if any(k in path for k in ("libnvidia-ml", "libcuda.so", "libcudart",
                                   "libibverbs")):
            mapped.add(_name(path))
    out["mapped"] = sorted(mapped)
    return out


def write_ib_sysfs(outdir, bus):
    """The LIVE /sys/class/infiniband view ONE rank reads (scratch, never committed).

    NCCL's IB path reads exactly one sysfs fact (src/transport/net_ib/init.cc):
    /sys/class/infiniband/<dev>/device, realpath()s it, and truncates the last
    character to merge the ports of one PCI device.  Our sysfs_spoof.c rewrites
    that prefix to this directory.  The symlink target is the rank's OWN first
    modelled device, so the NIC and the GPU sit behind the same modelled bridge
    -- which is what makes NCCL attach them to the same node.  It is a symlink
    because NCCL realpath()s it inside the namespace, where /sys/bus/pci/devices
    IS the modelled tree; the committed copy is snapshot_ib_view()'s text.
    """
    dev = Path(outdir) / "infiniband" / IB_DEV
    (dev / "ports" / "1" / "gids").mkdir(parents=True, exist_ok=True)
    (dev / "ports" / "1" / "gid_attrs" / "ndevs").mkdir(parents=True, exist_ok=True)
    target = f"/sys/bus/pci/devices/0000:{bus:02x}:00.0"
    link = dev / "device"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target)
    (dev / "node_guid").write_text(f"0x{0x248a + bus:04x}\n")
    (dev / "node_type").write_text("1: IB_CA\n")
    (dev / "ports" / "1" / "state").write_text("4: ACTIVE\n")
    (dev / "ports" / "1" / "rate").write_text("400\n")
    (dev / "ports" / "1" / "gids" / "0").write_text(
        f"fe80:0000:0000:0000:0000:0000:0000:{bus:04x}\n")
    (dev / "ports" / "1" / "gid_attrs" / "ndevs" / "0").write_text(f"eth{bus}\n")


def snapshot_ib_view(src, dst):
    """Commit the view as BYTES: every symlink becomes a file holding its target.

    os.walk(followlinks=False) on purpose: a symlink is never descended, so a
    snapshot of a view that pointed OUTSIDE the tree cannot walk outside it.
    The evidence the record carries is which device the NIC sat behind; a text
    target says that, and a symlink says that plus "this checkout has a live
    hole into /sys" (see IB_VIEWS above for the measurement).
    """
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    for root, dirs, files in os.walk(src, followlinks=False):
        rootp = Path(root)
        rel = rootp.relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in list(dirs) + files:
            p = rootp / name
            if p.is_symlink():
                (dst / rel / name).write_text(os.readlink(p) + "\n")
            elif p.is_file():
                shutil.copyfile(p, dst / rel / name)


def clean_previous_run():
    """ONE INVOCATION, ONE ARTIFACT SET -- remove what a previous run left here.

    Every file under <out>/logs is read as THIS run's record, and the directory
    was carrying a previous 8-rank invocation beside a 2-rank one: child-2..7.log,
    topo-rank2..7.xml, counters-rank2..7.json, ib-rank2..7/ and ~90 nccl_<pid>.log
    files (newest Nov 23, so not even this code).  The reviewer blocker-1 shape is
    exactly that: a cited record a reader cannot say belongs to the run.  Only the
    names THIS file writes are removed, and every removal is printed.
    """
    owned = ("child-*.log", "child_program.py", "counters-rank*.json",
             # topo_ours.xml is NOT here: run.sh regenerates it before this file
             # starts (gen_topo_xml), so cleaning it would delete the artifact this
             # very invocation just wrote -- measured on job 20261128t225506-4eaf5bb7,
             # which came out one file short.
             "topo-rank*.xml", "topo.xml", "nccl_*.log",
             "gdb-rank*.cmd", "strace-rank*.log")
    for pat in owned:
        for p in sorted(LOGS.glob(pat)):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
            print(f"cleared a previous invocation: logs/{p.name}")
    for p in sorted(LOGS.glob("ib-rank*")):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            print(f"cleared a previous invocation: logs/{p.name}/")
    # The invocation's own record files: a stale job.json would make record_job.py's
    # join read a previous invocation's facts, and a stale queue/ copy would cite a
    # log for a job that did not produce these logs.
    for name in ("invocation.json", "job.json"):
        p = OUT / name
        if p.is_file():
            p.unlink()
            print(f"cleared a previous invocation: {name}")
    qdir = OUT / "queue"
    if qdir.is_dir():
        shutil.rmtree(qdir, ignore_errors=True)
        print("cleared a previous invocation: queue/")


CHILD = r'''
import ctypes, json, os, resource, sys, torch, torch.distributed as dist
rank, world, dev = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])

# D1-style probe before torch is imported: which library answers the count, and
# does cuInit succeed at all.  Printed unbuffered so a traceback cannot eat it.
def _dbg_counts():
    import ctypes as C
    m = {}
    for tag, lib, countfn, initfn in (
            ("rt", "libcudart.so.13", "cudaGetDeviceCount", None),
            ("drv", "libcuda.so.1", "cuDeviceGetCount", "cuInit")):
        try:
            h = C.CDLL(lib)
            n = C.c_int(-1)
            rc = getattr(h, countfn)(C.byref(n))
            m[tag] = {"count_rc": rc, "count": n.value}
            if initfn:
                ri = getattr(h, initfn)(C.c_int(0))
                n2 = C.c_int(-1)
                rc2 = getattr(h, countfn)(C.byref(n2))
                m[tag]["init"] = {"init_rc": ri, "count_rc": rc2, "count": n2.value}
        except Exception as e:
            m[tag] = {"error": repr(e)}
    # LD_* answer ABSOLUTE paths into the checkout that ran this; the child log is
    # committed, so it records the NAME of each entry (shim vs real copy), which is
    # the fact the probe is about.  See _name() in the parent for the measurement.
    _nm = lambda v: None if v is None else ":".join(
        os.path.basename(x) for x in v.split(":") if x)
    m["env"] = {k: _nm(os.environ.get(k)) for k in (
        "VDEV_VIEW_NODE", "VDEV_LOCAL_DEV", "CUDA_VISIBLE_DEVICES",
        "LD_PRELOAD", "LD_LIBRARY_PATH")}
    print("CHILD-DBG rank", rank, json.dumps(m, sort_keys=True), flush=True)


_dbg_counts()

# WHICH LIBRARY ANSWERS, AND WITH WHAT.  libnccl.so.2 has no NEEDED on
# libcudart and no dynamic cudaDeviceGetPCIBusId reference (readelf/nm), so the
# bus id NCCL builds can differ from the one this process' interposer answers.
# Name the runtime/driver surfaces and the mapped copies per rank: a claim about
# NCCL's own view is worth nothing without both.
def _probe():
    out = {"uid": os.environ.get("VDEV_LOCAL_DEV")}
    rt = ctypes.CDLL("libcudart.so.13")
    b = ctypes.create_string_buffer(64)
    rc = rt.cudaDeviceGetPCIBusId(b, 64, dev)
    out["runtime"] = {"rc": rc, "value": b.value.decode()}
    drv = ctypes.CDLL("libcuda.so.1")
    b = ctypes.create_string_buffer(64)
    rc = drv.cuDeviceGetPCIBusId(b, 64, ctypes.c_int(dev))
    out["driver"] = {"rc": rc, "value": b.value.decode()}
    maps = []
    for line in open("/proc/self/maps"):
        p = line.split()[-1]
        if any(k in p for k in ("libcuda", "libcudart", "libnvidia-ml", "libnccl")):
            maps.append(os.path.basename(p))
    out["mapped"] = sorted(set(maps))
    print("PROBE " + json.dumps(out, sort_keys=True))
_probe()
# A rank view owns exactly ONE modelled device: its driver handle is 0 (the
# physical card) and the modelled identity is carried by VDEV_LOCAL_DEV.  Using
# the modelled local index as a CUDA index would ask for device 1..N-1 of a
# one-card host, which is exactly the 'initialization error' measured before.
dev_idx = 0 if torch.cuda.device_count() == 1 else dev
torch.cuda.set_device(dev_idx)
dist.init_process_group("nccl", rank=rank, world_size=world,
                        init_method="tcp://127.0.0.1:%s" % os.environ["PORT"])
# AFTER init: if NCCL's static runtime loaded a REAL driver copy, or the runtime
# surface changed under us, this is where it shows.  The pre-init probe cannot
# see a library NCCL opens later, and that difference is the whole question.
_probe()
print("NCCL_VERSION " + json.dumps(list(torch.cuda.nccl.version())))
t = torch.ones(4, dtype=torch.float32, device="cuda")
dist.all_reduce(t)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print("RESULT " + json.dumps({
    "rank": rank, "dev": dev, "world": world,
    "name": torch.cuda.get_device_name(dev),
    "value": t[0].item(),
    "peak_rss_kib": peak,
    "hostname": os.uname().nodename,
}))
dist.destroy_process_group()
'''

# gdb batch script for S2VC_GDB=1: name the library that answers the driver
# attribute call, and the frames above it, for the first few hits only.
# The gdb script must contain a LITERAL backslash-n for printf: a normal
# Python string turns it into a newline and gdb rejects the unterminated quote.
GDB_SCRIPT = r"""
set pagination off
set confirm off
set breakpoint pending on
set $n = 0
break dlopen
commands
silent
set $n = $n + 1
if $n <= 60
printf "GDBDLOPEN %d %s\n", $n, $rdi
end
continue
end
break cuDeviceGetAttribute
commands
silent
printf "GDBATTR attr=%d dev=%d\n", $rsi, $rdx
info symbol $pc
bt 3
continue
end
run
"""



# ---------------------------------------------------------------- host leak ---
# NCCL's INIT/TOPO debug output names the interfaces and addresses of the box it runs
# on ("via <host-if>:<ipv4>", "<host-if> ..."), even when every modelled link
# is NVLink/IB.  A committed child log is an artifact, so those tokens are this host's
# identity leaking into the record (reviewer, verdict at c955ae5c, named the same leak
# in the control's topology dump).  They are redacted with stable placeholders AFTER
# parsing -- the transport/value evidence is extracted from the raw text first -- and
# the substitution is mechanical and counted, not selective.
IFACE_RE = re.compile(r"\b(?:en|wl|eth|ib|tailscale|docker|br-|veth|virbr|tap)[A-Za-z0-9_.:-]*\b")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def redact_host_tokens(paths):
    """Replace this host's interface names and IPv4 addresses with placeholders.

    Real names are discovered from /sys/class/net plus any IPv4 literal in the text
    (NCCL prints both), so the mapping does not hardcode this machine.  Returns
    (n_interfaces, n_addresses) for the record.
    """
    host_ifaces = set()
    try:
        host_ifaces = {n for n in os.listdir("/sys/class/net") if n != "lo"}
    except OSError:
        pass
    names, addrs = {}, {}
    for path in paths:
        if not path.is_file():
            continue
        text = path.read_text(errors="replace")

        def iface_sub(m, _text=text):
            tok = m.group(0)
            base = tok.split(":")[0]
            if base not in host_ifaces:
                return tok
            if base not in names:
                names[base] = f"<host-if-{len(names) + 1}>"
            return tok.replace(base, names[base], 1)

        def ip_sub(m):
            tok = m.group(0)
            if tok not in addrs:
                addrs[tok] = f"<host-ip-{len(addrs) + 1}>"
            return addrs[tok]

        new = IFACE_RE.sub(iface_sub, text)
        new = IPV4_RE.sub(ip_sub, new)
        if new != text:
            path.write_text(new)
    return len(names), len(addrs)



# The acceptance this record stands or falls on, as ruled (not as I would prefer it).
SCOPE_RULING = {
    "ruling_source": "PI comment on gpu-sim-s2vc, 2026-11-29 05:18 (quoted; ... marks omitted text)",
    "ruling": (
        "RULE A, WITH A BINDING CONDITION. Land the identity-layer two-shape demo, with the "
        "intra-node NVLink criterion recorded as EXPLICITLY UNMEASURED and the reason stated "
        "as a MEASUREMENT, not as impossibility: ... a modelled PCI bus is refused by the "
        "CUDA runtime with cudaErrorSoftwareValidityNotEstablished; forwarding the real bus "
        "on both surfaces makes NCCL log busId 1000 and init succeed. ... The bead may NOT "
        "close on a summary: the unmeasured clause must appear in the artifact and in the "
        "close reason. ... B is committed work, not an option I am declining. ... Do not "
        "describe A as the end state."),
    "not_the_end_state": (
        "the mechanism that would put modelled GPUs into NCCL's own graph is committed work "
        "under gpu-sim-qtd8 (filed by the PI; the cheap hypothesis first: our libcuda shim is "
        "already interposed, so the refusal may be an inconsistent answer of OURS rather than "
        "a check inside NCCL)"),
    "intra_node_nvlink": "EXPLICITLY UNMEASURED",
    "why_unmeasured": [
        ("NCCL's own topo dump per rank = ONE pci busid 0000:01:00.0 class 0x03 dev 0 sm 120 "
         "(the physical card, aliased N times); topo_ours.xml is OUR document and is not "
         "consumed (USE_TOPO_FILE=1 breaks the graph)"),
        ("a modelled PCI bus is refused by the CUDA runtime with "
         "cudaErrorSoftwareValidityNotEstablished; forwarding the real bus on both surfaces "
         "makes NCCL log busId 1000 and init succeed"),
    ],
    "withdrawn_claims": [
        ("the 8-rank / {NET/IB/0: 112} / 8 distinct buses / [8.0] x 8 claim belongs to "
         "tip 9f751d6a, whose record is not this one; it is WITHDRAWN here"),
        ("the bus ids this record asserts (e.g. [11, 43]) are OUR identity surfaces "
         "(driver + NVML + runtime views), not NCCL's busId, which stays 1000 for the "
         "aliased card"),
    ],
}

def parse_children(ranks, devs, per_node):
    """Read what the ranks actually did out of their own logs.

    The identity lines are emitted for EVERY device a process enumerates, so a
    rank's own device is selected by index: taking the first match would compare
    rank 1's device 1 against the rank's device 0 print.
    """
    facts = {"values": [], "transport": {}, "rank_identity": [], "hostnames": []}
    for r in range(ranks):
        log = LOGS / f"child-{r}.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        m = re.search(r"^RESULT (\{.*\})$", text, re.M)
        value = json.loads(m.group(1)) if m else None
        facts["values"].append(value)
        facts["hostnames"].append(value.get("hostname") if value else None)
        # NCCL's own connection lines: "Channel 00/0 : 0[0] -> 1[0] via NET/IB/0"
        for via in re.findall(r"via ([A-Za-z0-9/_.+-]+)", text):
            facts["transport"][via] = facts["transport"].get(via, 0) + 1
        local = devs[r] % per_node
        rec = {"rank": r, "node": devs[r] // per_node, "local": local}
        for dev, bus in re.findall(r"VDEV_PROPS dev=(\d+) pciBusID=(\d+)", text):
            if int(dev) == local:
                rec["props_dev"], rec["props_bus"] = int(dev), int(bus)
        for idx, bus in re.findall(r"VDEV_NVML_PCIINFO idx=(\d+) -> '([0-9A-Fa-f:.]+)'", text):
            if int(idx) == local:
                rec["nvml_idx"], rec["nvml_bus"] = int(idx), bus
        facts["rank_identity"].append(rec)
    return facts


def main():
    # A previous invocation's rank files must not sit beside this one's: every
    # file under <out>/logs is read as this run's record (see clean_previous_run).
    clean_previous_run()
    ranks = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    # The rank interpreter must be the one that HAS torch and the wheel NCCL;
    # the queue PATH is not the lab venv (measured: a queued job python3 was
    # /usr/bin/python3 and every rank died on "No module named torch").  run.sh
    # derives it from the wheel path and exports it.
    PY = os.environ.get("S2VC_PYTHON", sys.executable)
    spec_name = os.environ["LAB_SPEC"]
    spec = json.loads((HERE.parent.parent / "specs" / spec_name).read_text())
    per_node = len(spec["nodes"][0]["devices"])
    n_nodes = len(spec["nodes"])
    total = per_node * n_nodes
    if len(sys.argv) > 2 and sys.argv[2].strip():
        devs = [int(x) for x in sys.argv[2].split(",")]
    else:
        # rank r -> node (r % n_nodes), local device (r // n_nodes): one rank per
        # node until every node has one, then the next device on each node.  Both
        # numbers are the spec's.
        devs = [(r % n_nodes) * per_node + (r // n_nodes) for r in range(ranks)]
    if ranks > total:
        sys.exit(f"present: {ranks} ranks need {ranks} devices, the spec "
                 f"{spec_name} has {total} ({n_nodes} x {per_node}); refusing")
    if len(set(devs)) != len(devs):
        sys.exit(f"present: device assignment {devs} is not one device per rank")
    for d in devs:
        if not 0 <= d < total:
            sys.exit(f"present: device {d} is outside the spec shape "
                     f"({n_nodes} nodes x {per_node} devices); refusing")

    ib_enabled = os.environ.get("NCCL_IB_DISABLE", "0") != "1"
    started = utcnow()
    facts = probe(per_node, n_nodes)
    print("identity:", json.dumps(facts, sort_keys=True))
    print(f"shape: {spec_name} -> {n_nodes} node(s) x {per_node} devices "
          f"({total} total), ranks={ranks}, devices={devs}, ib={ib_enabled}")

    # The project's metrics schema carries a GATE CITATION; a metrics.json
    # without one is INVALID to scripts/check_gate_citations.py.  The citation
    # is supplied by the caller that ran the gate, never invented here.
    # The env the CHILDREN receive.  Built before the record on purpose: the record
    # used to read os.environ in this parent, where the knobs are unset, so metrics.json
    # said null while NCCL's own transcript said 1 (reviewer, verdict at c955ae5c).
    env = dict(os.environ)
    env.update({
        # DEFAULTS THAT ARE MEASURED TO WORK, and named as workarounds in the record:
        # every modelled device aliases the one card, so NCCL_MULTI_RANK_GPU_ENABLE=1 is
        # the licence it asks for ("Multiple Ranks are using the same GPU/Partition");
        # NCCL_P2P_DISABLE=1 is a workaround for that same alias and is therefore the
        # reason an intra-node NVLink edge cannot appear while it is on.  P2P is left ON
        # for a shape whose modelled node holds more than one device (run_all.sh), so the
        # knob is per-shape rather than a blanket default.
        "NCCL_MULTI_RANK_GPU_ENABLE": os.environ.get("NCCL_MULTI_RANK_GPU_ENABLE", "1"),
        "NCCL_P2P_DISABLE": os.environ.get(
            "NCCL_P2P_DISABLE", "1" if per_node * n_nodes <= 1 else "0"),
        "NCCL_IB_DISABLE": os.environ.get("NCCL_IB_DISABLE", "0"),
        "NCCL_IB_HCA": os.environ.get("NCCL_IB_HCA", IB_DEV),
        "NCCL_DEBUG": "INFO",
        "NCCL_DEBUG_SUBSYS": "INIT,GRAPH,TOPO,NET,TRANSPORT",
        "PORT": str(30000 + os.getpid() % 9000),
    })
    knob_names = ("NCCL_MULTI_RANK_GPU_ENABLE", "NCCL_P2P_DISABLE", "NCCL_IB_DISABLE",
                  "NCCL_IB_HCA", "USE_TOPO_FILE", "VIEW_PER_NODE")

    doc = {
        "bead": "gpu-sim-s2vc",
        "captured_at_utc": utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "shape_chosen": spec_name,
        "spec": {"nodes": n_nodes, "devices_per_node": per_node, "devices": total},
        "identity": facts,
        "acceptance_scope": SCOPE_RULING,
        "gate": os.environ.get("S2VC_GATE_CITATION", ""),
        "evidence": {
            "ranks": ranks,
            "devices": devs,
            # WHAT THE CHILDREN ACTUALLY RECEIVED, and what each one is for.
            "knobs": {k: env.get(k) for k in knob_names},
            "knob_source": ("the env dict handed to the children by this process, not "
                            "this process's os.environ (which has them unset)"),
            "knob_meaning": {
                "NCCL_MULTI_RANK_GPU_ENABLE": ("workaround: NCCL's licence for several "
                                               "ranks on one physical GPU -- every modelled "
                                               "device aliases the one card"),
                "NCCL_P2P_DISABLE": ("workaround for the alias; keeping it on for an "
                                     "intra-node shape is what would be needed for a "
                                     "P2P/NVLink edge"),
            },
            "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
            "host_tokens_redacted": {"interfaces": 0, "addresses": 0,
                                     "why": ("NCCL's debug output names the real host's "
                                             "interfaces and IPv4 addresses even when the "
                                             "modelled links are NVLink/IB; placeholders "
                                             "keep the trace structure without the host "
                                             "identity")},
            "nccl_topo_dump": ("committed per rank -- NCCL's own document over the "
                               "modelled wire" if ib_enabled else
                               "omitted from the record: in the IB-disabled control NCCL "
                               "uses this HOST's real socket network, and its dump names "
                               "the host's real interfaces and addresses (an environment "
                               "leak); the file is under .lab/tmp/s2vc-host-topo and the "
                               "transport counts it produced are in evidence.transport"),
        },
    }

    if not ib_enabled:
        HOST_TOPO.mkdir(parents=True, exist_ok=True)
    # Rings from a previous invocation would be read as this run's peer state, and
    # they are PEER STATE, not evidence: every invocation rewrites them, nothing
    # asserts on their bytes, and committed verbatim they are 2 x 64 MiB of
    # nondeterministic wire in the tree.  Default lives under .lab/tmp (RING_DIR).
    ring = Path(os.environ.get("FAKEIB_RING_DIR", str(RING_DIR)))
    shutil.rmtree(ring, ignore_errors=True)
    ring.mkdir(parents=True, exist_ok=True)
    env.update({
        "FAKEIB_NRANKS": str(ranks),
        "FAKEIB_RING_DIR": str(ring),
        "FAKEIB_RING_MB": os.environ.get("FAKEIB_RING_MB", "64"),
        "FAKEIB_BW_GBPS": os.environ.get("FAKEIB_BW_GBPS", "400"),
        "FAKEIB_LATENCY_US": os.environ.get("FAKEIB_LATENCY_US", "1.2"),
    })
    child_src = LOGS / "child_program.py"
    child_src.write_text(CHILD)

    procs, handles = [], []
    for r in range(ranks):
        fh = open(LOGS / f"child-{r}.log", "w")
        handles.append(fh)
        gdev = devs[r]
        local = gdev % per_node
        node = gdev // per_node
        bus0 = int(spec["models"][spec.get("default_model") or next(iter(spec["models"]))]["pci_bus_base"]) \
            + node * int(spec["models"][spec.get("default_model") or next(iter(spec["models"]))]["pci_bus_node_stride"])
        # live view: scratch (a symlink into /sys must exist at run time, and must
        # not be committed); committed snapshot: text, see RING_DIR/IB_VIEWS note.
        ibdir = LOGS / f"ib-rank{r}"
        viewdir = IB_VIEWS / f"ib-rank{r}"
        shutil.rmtree(viewdir, ignore_errors=True)
        write_ib_sysfs(viewdir, bus0)
        snapshot_ib_view(viewdir, ibdir)
        renv = dict(env, VDEV_LOCAL_DEV=str(local), VDEV_VIEW_NODE=str(node))
        renv.update({
            "FAKEIB_RANK": str(r),
            "FAKEIB_SYSFS": str(viewdir),
            "FAKEIB_COUNTERS_FILE": str(LOGS / f"counters-rank{r}.json"),
            # RELATIVE on purpose: NCCL prints this value into the rank transcript
            # ("NCCL_TOPO_DUMP_FILE set by environment to <value>"), and the child
            # log is committed -- an absolute value puts this checkout name in the
            # record.  The child inherits present.py cwd, so the file still lands
            # where the probe reads it.
            "NCCL_TOPO_DUMP_FILE": os.path.relpath(
                (LOGS if ib_enabled else HOST_TOPO) / f"topo-rank{r}.xml"),
            "NCCL_TOPO_DUMP_FILE_RANK": str(r),
        })
        if r and os.environ.get("STAGGER"):
            # rank 0 owns the TCPStore; the others can exhaust their connect
            # window while it is still enumerating devices.
            import time
            time.sleep(float(os.environ["STAGGER"]))
        hostname = f"s2vc-node{node}"
        # Each rank in its own UTS namespace: NCCL keys peers by host hash, so
        # same-node ranks fuse and cross-node ranks must use NET.
        child = [PY, "-X", "faulthandler", "-u", str(child_src),
                 str(r), str(ranks), str(local)]
        # S2VC_STRACE=1 / S2VC_GDB=1: two probes for the same question -- which
        # path answers NCCL's statically linked CUDA runtime.  strace names the
        # files it reads; gdb names the library that answers the symbol.
        if os.environ.get("S2VC_STRACE") == "1":
            inner = (f'hostname {hostname}; exec strace -f -qq -e trace=openat,readlink,readlinkat,stat,lstat '
                     f'-o {LOGS}/strace-rank{r}.log "$@"')
        elif os.environ.get("S2VC_GDB") == "1":
            # Whose cuDeviceGetAttribute answers CUDA's work?  Break the symbol
            # and let gdb name the library; a shim that is loaded but never on
            # the call path looks identical to a correct one from the outside.
            script = LOGS / f"gdb-rank{r}.cmd"
            script.write_text(GDB_SCRIPT)
            inner = f'hostname {hostname}; exec gdb -q -batch -x {script} --args "$@"'
        else:
            inner = f'hostname {hostname}; exec "$@"'
        argv = ["unshare", "-u", "-r", "--", "bash", "-c", inner, "bash"] + child
        procs.append(subprocess.Popen(
            argv, env=renv, stdout=fh, stderr=subprocess.STDOUT, text=True))

    rcs = []
    for r, p in enumerate(procs):
        try:
            p.wait(timeout=int(os.environ.get("RANK_TIMEOUT", "600")))
        except subprocess.TimeoutExpired:
            p.kill()
        rcs.append(p.returncode)
        print(f"--- rank {r} rc={p.returncode}")
    print("rcs:", json.dumps(rcs))

    measured = parse_children(ranks, devs, per_node)
    # Redact this host's own interfaces/addresses from the committed child logs.  After
    # parsing, so the parsed transport and value evidence come from NCCL's untouched
    # text; before the record is written, so the artifact carries placeholders only.
    n_if, n_ip = redact_host_tokens(sorted(LOGS.glob("child-*.log")))
    doc["evidence"]["host_tokens_redacted"]["interfaces"] = n_if
    doc["evidence"]["host_tokens_redacted"]["addresses"] = n_ip
    doc["evidence"].update(measured)
    finished = utcnow()
    net = {k: v for k, v in measured["transport"].items() if k.startswith("NET")}
    doc["evidence"]["transport_net"] = net

    # ---- assertions: the run states its own result, and fails if it is wrong --
    problems = []
    expected = float(ranks)
    for r, v in enumerate(measured["values"]):
        if v is None:
            problems.append(f"rank {r} printed no RESULT line")
        elif v["value"] != expected:
            problems.append(f"rank {r} value {v['value']} != expected {expected}")
    if any(rc != 0 for rc in rcs):
        problems.append(f"rank exit codes {rcs}")

    # The transport is a MEASUREMENT, not a claim: cross-node must be NET, and
    # IB must be what carries it when the fabric is enabled, or Socket when the
    # control disables IB.
    cross_node = len({devs[r] // per_node for r in range(ranks)}) > 1
    doc["evidence"]["cross_node"] = cross_node
    if cross_node:
        if ib_enabled:
            if not any("IB" in k for k in net):
                problems.append(f"no NET/IB connection measured; saw {measured['transport']}")
        else:
            if any("IB" in k for k in net):
                problems.append(f"IB disabled but saw NET/IB: {measured['transport']}")
            if not any("SOCKET" in k.upper() for k in net):
                problems.append(f"IB disabled and no NET/Socket fallback: {measured['transport']}")
    elif ranks > 1:
        # A one-rank collective has nothing to connect to: no connection lines
        # exist, and demanding one is a wrong assertion, not a finding.
        if not any(k.startswith("P2P") or k.startswith("SHM") for k in measured["transport"]):
            problems.append(f"single-node run has no intra-node connection: {measured['transport']}")

    # Identity: the rank's own device must be the SAME bus on the runtime and
    # NVML surfaces (the reviewer's blocker 3 was two formulas inside one rank).
    seen_buses = set()
    for r, rec in enumerate(measured["rank_identity"]):
        if "props_bus" not in rec or "nvml_bus" not in rec:
            problems.append(f"rank {r} did not report both identity surfaces: {rec}")
            continue
        hexbus = f"{rec['props_bus']:02X}"
        if hexbus not in rec["nvml_bus"].upper():
            problems.append(f"rank {r} runtime bus {rec['props_bus']} != NVML {rec['nvml_bus']}")
        seen_buses.add(rec["props_bus"])
    if len(seen_buses) != ranks:
        problems.append(f"ranks do not present {ranks} distinct buses: {sorted(seen_buses)}")

    for p in problems:
        print("ASSERT FAIL:", p)
    print(f"ASSERT transport: {json.dumps(measured['transport'], sort_keys=True)}")
    print(f"ASSERT identity: buses {sorted(seen_buses)} across {ranks} ranks")
    doc["assertions"] = {"ok": not problems, "problems": problems}

    (OUT / "metrics.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")

    # The INVOCATION record, not job.json: the queue job id does not exist while this
    # process runs, and the pre-submit gate requires job.json's `jobs` entry to name a
    # store job that finished exit 0 (em4 provenance).  So THIS process writes what it
    # measured, and record_job.py -- one writer, deterministic given its inputs --
    # builds job.json from this file plus the gpqueue store record.  Two writers of one
    # record is exactly what the "writer is a generator" rule forbids.
    invocation = {
        "bead": "gpu-sim-s2vc",
        "gpu_used": True,
        "invocation_id": (f"s2vc-{ranks}ranks-{spec_name}-ib{int(ib_enabled)}-"
                          f"{started.strftime('%Y%m%dt%H%M%S')}"),
        "what": f"torch+NCCL {ranks} ranks, shape {spec_name}, "
                f"{n_nodes} nodes x {per_node} devices, ib={ib_enabled}",
        "command": ["bash", "experiments/gpu-sim-s2vc/run.sh"],
        "ranks": ranks, "devices": devs, "shape": spec_name,
        "spec": {"nodes": n_nodes, "devices_per_node": per_node},
        "hostnames": measured["hostnames"],
        "transport": measured["transport"],
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "wall_s": round((finished - started).total_seconds(), 1),
        "rcs": rcs,
        "state": "finished" if (all(rc == 0 for rc in rcs) and not problems) else "failed",
    }
    (OUT / "invocation.json").write_text(json.dumps(invocation, indent=2) + "\n")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
