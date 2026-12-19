#!/usr/bin/env python3
"""btrfs METADATA headroom -- fail before rename() dies with a lying ENOSPC.

gpu-sim-cywp.  Observed: every atomic write (editor temp+rename, `git checkout`,
`git commit`, gate writes) failed

    ENOSPC: no space left on device, rename ...

while `df -h /home` reported 70 GiB free and `dd` into the same directory
succeeded.  /home is btrfs with metadata DUP and the device FULLY ALLOCATED:

    btrfs filesystem usage --raw /home
        Device allocated     998036733952
        Device unallocated         1048576     <- 1 MiB: no new chunk can be made
    btrfs filesystem df --raw /home
        Metadata, DUP: total=13421772800  used=10665132032

Appending to a file reuses existing extents, so it works; every path that needs a
new metadata transaction can fail once the metadata block group is full.  `df`
reports the DATA profile and cannot see this, which is why the error sends people
hunting the wrong thing.  /tmp is not an escape either: it is a quota-limited
tmpfs (gpu-sim-u6j5).

This check reads the numbers that actually decide it, and fails loudly BEFORE
the box becomes unusable:

  metadata used/total  >= --pct (default 97%)           -> FAIL
  metadata used/total  >= --warm-pct (default 90%) AND
      device unallocated < --unalloc-gib (default 1)    -> FAIL (cannot grow it)
        ... but only when FREE METADATA ITSELF is below
      --free-floor-gib (default 1.05)                    -> otherwise OK

WHY THE FREE-METADATA FLOOR EXISTS (gpu-sim-cywp2, measured 2026-12-06). The warm
rule above is expressed as a RATIO, and a ratio is not the number that decides
whether rename() dies. Measured on this box the same evening:

  96.8% used -> free metadata 0.55 GiB -> rename() DID fail ENOSPC (Dolt manifest,
                                          and gates died mid-suite)
  92.5% used -> free metadata 1.20 GiB -> writes fine; two gates COMPLETED at
                                          91.3% earlier the same night

So the failure boundary is around half a GiB of FREE METADATA, while the warm
ratio alone failed the box for hours at a state where writes demonstrably worked.
Worse, the ratio is not even a proxy for the free amount: it moves with the
ALLOCATED block-group size, which changes as chunks are added or removed (the same
box reported 16.00 GiB total at 92.5% and 17.18 GiB total at 96.8%).

User-space reclamation helps when it targets the right scratch: clearing stale
gate scratch outside the tree moved free metadata 839 MiB -> 1.34 GiB
(gpu-sim-z8ux; REMEDY steps 1-4). Freeing ordinary files moves the ratio far
less: freeing 2.6 GB of data (23k .pyc) moved it 92.7% -> 92.5%, and freeing
33.5 GB earlier moved it 96.8% -> 96.6%. Those are chunk allocations, not file
counts. Only REMEDY step 5 (`sudo btrfs balance start -musage=50 /home`)
needs root; a guard that blocks all work when user-space remedies remain, or
that is keyed to the ratio instead of the thing that actually fails, becomes a
permanent outage with a number attached.

THE FLOOR IS NOT A GUESS, AND MY FIRST NUMBER WAS WRONG IN A SPECIFIC WAY (reviewer
verdict on gpu-sim-36ug, NEEDS-REWORK at 8347fa1c). The requirement is that a gate's
own peak write must not carry the box into the failure band:

    free  -  peak  >  failure_threshold
    0.512 GiB (the measured free when rename() died) + 0.542 GiB (the pessimistic
    LINEAR extrapolation of the 51-test peak, 17.3 MB, to the 1635-test lane)
                                                              =>  floor >= 1.054 GiB

I first shipped 1.0 and justified it as "1.8x margin", which was floor/peak
(1.0/0.542) -- a margin over the WORKLOAD, not over the failure point. Those are
different quantities and only the second one is safety. The floor is now 1.05: it
still runs a gate at today's 1.18 GiB free, and it closes only the 1.00-1.04 band.
The last resort (REMEDY step 5) is `sudo btrfs balance start -musage=50 /home`;
this rule only stops the guard from refusing work the box can still do.

On a non-btrfs path (CI, another machine, a container) it prints one line and
exits 0: there is nothing to measure, and a skip is not a failure.

`--simulate` exists so the failure paths are testable without filling the box.

`--require-readable-metadata` is the GPU preflight's opt-in (gpu-sim-ebmg): a
non-btrfs path still prints the skip and exits 0 (metadata is not applicable),
while a btrfs path whose metadata usage cannot be read exits 3 with a FAIL line.
The gate keeps the default note semantics (exit 0 on unreadable) unless it
opts in.
Under the same opt-in, a non-positive metadata total or a failed `stat -f`
(fstype unknown) also fails closed (exit 3 / FAIL) instead of being treated as
a skip or as "nothing to measure" (gpu-sim-rg0s); default semantics are
unchanged.
"""
import argparse
import os
import re
import subprocess
import sys

GiB = 1024 ** 3
MiB = 1024 ** 2


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def fstype(path):
    r = run(["stat", "-f", "-c", "%T", path])
    if r.returncode == 0:
        return (r.stdout or "").strip()
    return ""


def read_btrfs(path):
    """Return (meta_used, meta_total, unalloc) in bytes, or raise RuntimeError."""
    r = run(["btrfs", "filesystem", "df", "--raw", path])
    if r.returncode != 0:
        raise RuntimeError("btrfs filesystem df failed: " +
                           ((r.stderr or r.stdout or "").strip() or "no output"))
    used = total = None
    for line in (r.stdout or "").splitlines():
        m = re.match(r"\s*Metadata,\s*\S+:\s*total=(\d+),\s*used=(\d+)", line)
        if m:
            total, used = int(m.group(1)), int(m.group(2))
            break
    if used is None:
        raise RuntimeError("could not find a 'Metadata, <profile>: total=, used=' "
                           "line in `btrfs filesystem df --raw` output")
    u = run(["btrfs", "filesystem", "usage", "--raw", path])
    unalloc = None
    if u.returncode == 0:
        for line in (u.stdout or "").splitlines():
            m = re.match(r"\s*Device unallocated:\s*(\d+)", line)
            if m:
                unalloc = int(m.group(1))
                break
    # Non-root on an old btrfs-progs prints a warning and omits the per-device
    # block; a missing unallocated is "unknown", not zero.
    return used, total, unalloc


def human(n):
    if n is None:
        return "unknown"
    for unit, size in (("GiB", GiB), ("MiB", MiB)):
        if n >= size:
            return f"{n / size:.2f} {unit}"
    return f"{n} B"


REMEDY = """\
Remedies, in the order that actually worked when this last fired (cheap first):
  1. python3 scripts/reap_scratch_labs.py --root "${XDG_CACHE_HOME:-$HOME/.cache}" \
       --apply --older-than-hours 12 --pattern '*-gate-tmp' --pattern '*-gate'
     # gpu-sim-z8ux: stale GATE scratch OUTSIDE the tree.  MEASURED 2026-12-13:
     # five trees (79 GB, ~293k files, 2-6 days old, no live owner) and the
     # reclaim moved free metadata 839 MiB -> 1.34 GiB.  The gate runs this
     # itself now (scripts/gate.sh preflight); run it by hand if a refusal
     # still fires.  The live-owner guard is the same one the .lab/tmp walk uses.
  2. python3 scripts/reap_appendonly_worktrees.py      # disposable test trees
  3. git worktree prune                                # stale registrations
  4. rm -rf .lab/tmp/implementer/lab-suite-*           # leaked pytest scratch
     (only dirs older than ~2 days with no live process -- u6j5 made .lab/tmp
     the sanctioned scratch dir, so this is the pile that grows)
  5. sudo btrfs balance start -musage=50 /home        # last resort, needs root
Appending to a file still works when this fires (it reuses existing extents);
rename() does not.  'df' is NOT the number to look at -- it reports the data
profile and said 70 GiB free during the outage."""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--path", default=os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))),
        help="path on the filesystem to check (default: this repo)")
    ap.add_argument("--pct", type=float,
                    default=float(os.environ.get("FS_HEADROOM_PCT", "97")))
    ap.add_argument("--warm-pct", type=float,
                    default=float(os.environ.get("FS_HEADROOM_WARM_PCT", "90")))
    ap.add_argument("--unalloc-gib", type=float,
                    default=float(os.environ.get("FS_HEADROOM_UNALLOC_GIB", "1")))
    ap.add_argument("--free-floor-gib", type=float,
                    default=float(os.environ.get("FS_HEADROOM_FREE_FLOOR_GIB", "1.05")),
                    help="the warm rule fires only when FREE metadata is below this "
                         "(gpu-sim-cywp2: the measured rename() failure was ~0.55 GiB free)")
    ap.add_argument("--simulate", default=None,
                    help="test hook: 'used,total,unalloc' in bytes ('-' for "
                         "unknown unallocated). Skips the btrfs calls.")

    ap.add_argument("--require-readable-metadata", action="store_true",
                    help="fail closed (exit 3) when the path is btrfs but metadata "
                         "usage cannot be read; non-btrfs stays a skip (exit 0). "
                         "Off by default to keep the gate's note semantics.")
    args = ap.parse_args(argv)

    if args.simulate:
        parts = args.simulate.split(",")
        if len(parts) != 3:
            print("--simulate wants used,total,unalloc", file=sys.stderr)
            return 2
        used, total = int(parts[0]), int(parts[1])
        unalloc = None if parts[2] == "-" else int(parts[2])
        fs = "btrfs(simulated)"
    else:
        fs = fstype(args.path)
        if args.require_readable_metadata and not fs:
            print(f"FS METADATA HEADROOM: FAIL -- could not determine filesystem "
                  f"type at {args.path}: stat -f failed (metadata cannot be "
                  f"measured; gpu-sim-rg0s)")
            print(f"Refusing to treat an unclassifiable filesystem as non-btrfs "
                  f"under --require-readable-metadata (gpu-sim-rg0s); check that "
                  f"`stat -f -c %T {args.path}` works and retry.")
            return 3
        if fs != "btrfs":
            print(f"not btrfs ({fs or 'unknown'} at {args.path}): metadata "
                  f"headroom is a btrfs property, nothing to check here")
            return 0
        try:
            used, total, unalloc = read_btrfs(args.path)
        except RuntimeError as e:
            if args.require_readable_metadata:
                print(f"FS METADATA HEADROOM: FAIL -- could not read btrfs metadata "
                      f"usage at {args.path}: {e}")
                print(f"Refusing to treat unreadable btrfs metadata as headroom "
                      f"(gpu-sim-ebmg): this is a measurement failure, not a data-space "
                      f"shortage. Check that `btrfs filesystem df --raw {args.path}` "
                      f"works for this user (btrfs-progs installed, path readable).")
                return 3
            # Unable to look is not the same as fine -- but it is also not proof
            # of a problem, and this stage must not fail on a missing tool.
            print(f"could not read btrfs metadata usage at {args.path}: {e}")
            return 0

    if args.require_readable_metadata and total <= 0:
        print(f"FS METADATA HEADROOM: FAIL -- btrfs reported non-positive metadata "
              f"total ({total}) at {args.path}: metadata usage cannot be measured "
              f"(gpu-sim-rg0s)")
        print("Refusing to treat a non-positive metadata total as headroom under "
              "--require-readable-metadata (gpu-sim-rg0s).")
        return 3
    if total <= 0:
        print(f"btrfs reported total=0 for metadata at {args.path}; nothing to "
              f"measure")
        return 0
    pct = 100.0 * used / total
    floor = args.unalloc_gib * GiB
    free = total - used
    free_floor = args.free_floor_gib * GiB
    short = f"metadata {human(used)}/{human(total)} = {pct:.1f}% " \
            f"(limit {args.pct:.0f}%), free {human(free)} " \
            f"(warm floor {human(free_floor)}), device unallocated {human(unalloc)}"
    full = pct >= args.pct
    # gpu-sim-cywp2: the warm rule fires on the RATIO but is decided by the FREE
    # amount -- see the module docstring for the two measured points (0.55 GiB free
    # failed; 1.20 GiB free wrote fine, two gates completed). Without the floor a
    # box that can still write refuses all work until someone with root intervenes.
    warm = (pct >= args.warm_pct
            and (unalloc is not None and unalloc < floor)
            and free < free_floor)

    if full or warm:
        why = ("The metadata block group is full" if full else
               "The metadata block group is filling and the device is fully "
               "allocated, so it cannot be grown")
        print(f"FS METADATA HEADROOM: FAIL -- {short}. {why}; the next "
              f"rename() can die with ENOSPC while df reports free space.")
        print(REMEDY)
        return 1

    print(f"fs metadata headroom OK: {short}. (df free space is the DATA "
          f"profile and is not authoritative on btrfs.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
