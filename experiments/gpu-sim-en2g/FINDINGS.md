# gpu-sim-en2g: freshness is a CONTENT question, and the gate builds its own subject

CPU-only. `job.json` carries `"jobs": []` and `"cpu_only": true`: the subject is a build artifact and one
gate stage line, not a device.

## The unsatisfiable hard gate (measured twice by the reviewer)

    lab land gpu-sim-64tp  ->  LANDING GATE FAILED: libfakegpu freshness
                                "libfakegpu.so is stale: make -q libfakegpu.so reports it out of date"

Why no action could fix it: the land MERGES the branch first, which writes `src/fakegpu_fabric.c` (in
`SRCS` since gpu-sim-3v6d.1) with mtime NOW, and only then runs the landing gate in that tree. mtime says
the library is out of date; the next land re-merges and rewrites the file again. And the refusal itself
poisons main: the abort resets the tree, rewriting the source once more, so from then on every land of
every bead fails this stage until someone runs `make` by hand.

## What changed

1. **Freshness is decided by CONTENT.** `make` embeds sha256 of `SRCS` in the library -- generated
   `build/srcs_sha.h`, on purpose: a `-D` on the command line left the OLD hash inside whichever object
   happened not to be recompiled (measured: relinking after an edit still embedded the previous hash).
   The check recomputes that hash from disk and compares. A land-style rewrite with identical bytes is
   FRESH; a real edit is stale even when its mtime is back-dated. Headers are not in `SRCS` and nothing
   embeds their hash, so for headers the narrow mtime question remains.
2. **The stage builds its own subject**: `scripts/gate.sh` runs `make -q libfakegpu.so || make
   libfakegpu.so` before the check. The check is NOT relaxed and there is no exemption list.
3. **The docstring is current**: `src/fakegpu_fabric.c` IS in `SRCS` (gpu-sim-3v6d.1) -- the old text said
   the opposite and told readers a fabric edit could not affect this check, which is exactly what failed.
   The source list is parsed from the Makefile, never repeated.

## The acceptance is both clauses, and both are measured here

    A  the tree as built                                    fresh
    B  a land-style rewrite of src/fakegpu_fabric.c,
       identical bytes, mtime now                          fresh   <- a FAILED land no longer poisons main
    C  a real edit to that file                             stale   <- the property still bites
    D  after `make`                                         fresh   <- a fabric-editing branch can land
    E  restored                                             fresh
    F  tests/test_libfakegpu_freshness.py                   8 passed

`metrics.json` carries those six as `cases` and states the two acceptance clauses as booleans; the gate
citation is the RULE with `--cite` for read time (PI ruling on gpu-sim-64tp), because a derived value
committed as a fact goes stale by construction -- which is this bead's own subject.
