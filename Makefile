# Makefile for libfakegpu.so — the LD_PRELOAD interposer.
#
# Build:
#   make
#
# Run a CUDA binary against the fake GPU:
#   LD_PRELOAD=./libfakegpu.so FAKEGPU_NUM_DEVICES=2 ./my_cuda_binary
#
# Self-test (builds a tiny workload against shim/cuda_runtime.h):
#   make check
#
# TREE-WIDE POLICY (gpu-sim-xy8): -Werror=return-type is in CFLAGS below.
# Falling off the end of a non-void function is UB no test can reliably
# catch (gpu-sim-urr's miss test PASSED on the broken code -- rax luck;
# only the flag's rc=2 build failure caught it). A clean full rebuild from
# zero .o files produces 0 warnings, which is what makes adopting it free.
# Deliberately NOT blanket -Werror: one warning class as an error has a
# known blast radius; blanket suppression would hide unrelated warnings
# people may care about. If you add a C file, it builds under this flag.

CC ?= gcc
NVCC ?= nvcc
CFLAGS  = -O2 -g -fPIC -Wall -Wextra -Wno-unused-parameter -fvisibility=default -Werror=return-type
# -Werror=return-type (gpu-sim-urr rework): falling off the end of a non-void
# function is UB the test suite cannot reliably catch (a negative control
# showed the miss test PASSING on the broken code -- rax residue luck). The
# flag makes the class a build failure instead. Verified clean on all SRCS.
LDFLAGS = -shared -lm -lpthread
# gpu-sim-en2g: GENERATED, and generated only when the sources change, because the library carries the
# hash of the sources it was built from. A -D on the command line put the old hash inside whatever object
# happened not to be recompiled (measured: relinking after an edit still embedded the previous hash), so
# the value lives in a header that depends on SRCS.
SRCS_SHA_H = build/srcs_sha.h
INCLUDES = -Iinclude -Ishim -Ibuild -I/home/gabe/.local/cuda-sysroot/opt/cuda/targets/x86_64-linux/include

LIB = libfakegpu.so
SRCS = src/fakegpu_config.c src/fakegpu_random.c src/fakegpu_pool.c \
       src/fakegpu_latency.c src/fakegpu_cuda.c src/fakegpu_nccl.c \
       src/fakegpu_topology.c src/fakegpu_transport.c \
       src/fakegpu_fabric.c src/fakegpu_driverentry.c \
       src/fakegpu_kernelexec.c
# fakegpu_fabric.c is the link-cost ENFORCER (modelled delay per link).  It used
# to be absent here, so the shipped library could predict a collective but never
# enforce or serialise one: the fabric lived only in test binaries and in
# experiments/gpu-sim-m3d.8 (gpu-sim-3v6d.1).
# gpu-sim-en2g: SLEEP-FREE FRESHNESS. The library carries the hash of the sources it was built from,
# so "is libfakegpu.so fresh" is a CONTENT question, not an mtime one. Merging a branch -- or a land
# that fails and resets -- rewrites a source file without changing it; mtime alone calls that stale and
# NO action can fix it (measured: every land of a fabric-touching branch refused, and the refusal left
# main stale for every later land). A real edit changes the hash, so the property the check defends is
# exactly the same -- it is now the property that is measured.
SRCS_SHA := $(shell cat $(SRCS) | sha256sum | cut -d' ' -f1)
OBJS = $(SRCS:.c=.o)

TEST_BIN = build/fake_client
VEC_BIN  = build/test_zero_fill_smoke
RING_BIN = build/ring_allreduce
FABRIC_TEST_BIN = build/test_fabric
FIFO_TEST_BIN = build/test_fabric_fifo

.PHONY: all check clean

all: $(LIB) libfakecuda.so libfakenccl.so

# gpu-sim-torch-harness: NCCL-only interposer for torch.
# Preloading all of $(LIB) also replaces cuda*/cu*, while torch's real libcudart
# resolves the driver through dlopen("libcuda.so.1")+dlsym -- so fake handles
# reach the real driver and torch dies in cuEventRecordWithFlags. This target
# exports ONLY nccl*, so a torch program computes on the real GPU while every
# collective is simulated.
# gpu-sim-ffcc rework: the TARGET-ONLY inputs need the same content question the
# SRCS hash answers, or a real edit with an old mtime is invisible. The reviewer
# measured it: after a clean `make all`, appending a comment to src/fakecuda.c
# and setting its mtime to 2020 made the old guard print PASS for libfakecuda.so.
# So each shim with inputs outside SRCS links a MARKER object carrying the hash
# of ITS OWN inputs plus their list, and the checker asks the content question of
# that marker (mtime is kept only for a library built before it existed).
CUDA_OWN = src/fakecuda.c
NCCL_OWN = shim/exports_nccl.map
CUDA_OWN_SHA := $(shell cat $(CUDA_OWN) | sha256sum | cut -d' ' -f1)
NCCL_OWN_SHA := $(shell cat $(NCCL_OWN) | sha256sum | cut -d' ' -f1)

libfakenccl.so: $(OBJS) shim/exports_nccl.map build/own_nccl.o
	$(CC) $(LDFLAGS) -shared -Wl,--version-script=shim/exports_nccl.map \
	    -o $@ $(OBJS) build/own_nccl.o -ldl -lpthread

$(LIB): $(OBJS)
	$(CC) $(LDFLAGS) -o $@ $(OBJS) -ldl -lpthread

$(SRCS_SHA_H): $(SRCS) Makefile
	@mkdir -p build
	@printf '#define GPUSIM_SRCS_SHA "%s"\n' '$(SRCS_SHA)' > $@

build/own_cuda.h: $(CUDA_OWN) Makefile
	@mkdir -p build
	@printf '#define GPUSIM_OWN_SRCS "%s"\n#define GPUSIM_OWN_SRCS_SHA "%s"\n' \
	    '$(CUDA_OWN)' '$(CUDA_OWN_SHA)' > $@

build/own_nccl.h: $(NCCL_OWN) Makefile
	@mkdir -p build
	@printf '#define GPUSIM_OWN_SRCS "%s"\n#define GPUSIM_OWN_SRCS_SHA "%s"\n' \
	    '$(NCCL_OWN)' '$(NCCL_OWN_SHA)' > $@

build/own_cuda.o: build/own_cuda.h shim/own_marker.c
	$(CC) $(CFLAGS) -Ibuild -DGPUSIM_OWN_HEADER='"own_cuda.h"' \
	    -c -o $@ shim/own_marker.c

build/own_nccl.o: build/own_nccl.h shim/own_marker.c
	$(CC) $(CFLAGS) -Ibuild -DGPUSIM_OWN_HEADER='"own_nccl.h"' \
	    -c -o $@ shim/own_marker.c

src/%.o: src/%.c include/fakegpu.h shim/cuda_runtime.h shim/nccl.h $(SRCS_SHA_H)
	$(CC) $(CFLAGS) $(INCLUDES) -c -o $@ $<

build/%: tests/%.c $(LIB) shim/cuda_runtime.h shim/nccl.h
	@mkdir -p build
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ $< -L. -lfakegpu -Wl,-rpath,$(CURDIR)

# gpu-sim-u2o.20: the build inputs must be TRACKED, or `make check` below is
# evidence about one working tree rather than about the repository. A clean
# clone could not build libfakegpu.so at all until the five untracked SRCS
# files, the header and the three test programs were committed, so every
# "make check passes" claim made before that -- including the reviewer's own
# validation of gpu-sim-8dw -- was true here and unreproducible elsewhere.
# Quality gates: scripts/gate.sh runs them all (docs-vs-model, close audit,
# guard uniqueness, libfakegpu freshness, pytest). "make gate-fast" skips the suite.
gate:
	./scripts/gate.sh

gate-fast:
	./scripts/gate.sh --fast

check: guard-build-inputs $(LIB)
	@python3 tests/test_model_fault.py
	@python3 tests/test_model_agreement.py
	@python3 scripts/check_guard_uniqueness.py
	@mkdir -p build
	@$(CC) $(CFLAGS) $(INCLUDES) -o build/test_fakegpu_memcpy tests/test_fakegpu_memcpy.c -L. -lfakegpu -Wl,-rpath,$(CURDIR)
	@build/test_fakegpu_memcpy
	@mkdir -p build
	@$(CC) $(CFLAGS) $(INCLUDES) -o build/test_nccl_refusal tests/test_nccl_refusal.c -L. -lfakegpu -Wl,-rpath,$(CURDIR) -lpthread -lrt -ldl -lm
	@build/test_nccl_refusal
	@python3 scripts/gen_growth_list.py --check
	@python3 experiments/gpu-sim-6kp/test_net_plugin.py
	@mkdir -p build
	@$(CC) $(CFLAGS) -Iinclude -o build/test_retransmit \
	    experiments/gpu-sim-4tw/test_retransmit.c src/fakegpu_fabric.c -lpthread
	@build/test_retransmit
	@echo "--- fabric FIFO / ESIZE contract (gpu-sim-6n6) ---"
	@$(MAKE) --no-print-directory test-fifo
	@echo "--- fabric channel isolation / zero-length (gpu-sim-ast, z3a) ---"
	@$(CC) $(CFLAGS) -Iinclude -o build/test_fabric_identity tests/test_fabric_identity.c src/fakegpu_fabric.c -lpthread
	@build/test_fabric_identity
	@python3 tests/test_prose_numbers_lint.py
	@python3 tests/test_bead_prose_numbers_lint.py
	@python3 tests/test_prose_numbers_strict.py
	@python3 tests/test_prose_numbers_grammar.py
	@python3 scripts/check_prose_numbers.py
	@mkdir -p build
	$(CC) $(CFLAGS) $(INCLUDES) -o $(TEST_BIN) tests/fake_client.c -L. -lfakegpu -Wl,-rpath,$(CURDIR)
	$(TEST_BIN)
	@echo "--- reference workloads under LD_PRELOAD ---"
	$(CC) $(CFLAGS) $(INCLUDES) -o $(VEC_BIN)  tests/test_zero_fill_smoke.c     -L. -lfakegpu -Wl,-rpath,$(CURDIR)
	$(CC) $(CFLAGS) $(INCLUDES) -o $(RING_BIN) tests/ring_allreduce.c -L. -lfakegpu -Wl,-rpath,$(CURDIR)
	LD_PRELOAD=$(CURDIR)/$(LIB) FAKEGPU_NUM_DEVICES=4 $(VEC_BIN)
	LD_PRELOAD=$(CURDIR)/$(LIB) FAKEGPU_NUM_DEVICES=4 $(RING_BIN)
	@echo "--- -cudart=none fake path, no LD_PRELOAD (gpu-sim-u2o.6.1.3) ---"
	@bash tests/test_cudart_none.sh
	@echo "--- real-layout device-property overlay (gpu-sim-u2o.19) ---"
	@$(NVCC) -cudart=none -arch=sm_120 -Xlinker -rpath -Xlinker $(CURDIR) tests/test_device_prop_overlay.cu -o build/test_device_prop_overlay -L. -lfakegpu
	@./build/test_device_prop_overlay
	@echo "--- shim device-property sizeof (gpu-sim-m64) ---"
	@$(CC) $(CFLAGS) $(INCLUDES) -o build/test_shim_prop_size tests/test_shim_prop_size.c
	@./build/test_shim_prop_size
	@echo "--- resolver attachment (gpu-sim-urr) ---"
	@$(CC) $(CFLAGS) $(INCLUDES) -o build/test_resolver_attach tests/test_resolver_attach.c -L. -lfakegpu -Wl,-rpath,$(CURDIR)
	@./build/test_resolver_attach
	@echo "--- heterogeneous compute (gpu-sim-m3d.12) ---"
	@$(CC) $(CFLAGS) $(INCLUDES) -o build/test_m3d_12_hetero tests/test_m3d_12_hetero.c -L. -lfakegpu -Wl,-rpath,$(CURDIR)
	@./build/test_m3d_12_hetero

.PHONY: guard-build-inputs
# The guard runs FIRST, as a prerequisite: a red guard stops the suite before
# it can go green on untracked state. (An earlier form of this wiring replaced
# `check`'s recipe with the guard alone, so `make check` passed without
# building or testing anything -- the vacuous gate this bead exists to kill.
# The 2026-10-04 rebase caught it because the clean-clone log held only the
# guard's 14 lines.)
guard-build-inputs:
	bash tests/assert_build_inputs_tracked.sh

# No `check-only` (suite without the guard) is offered: a guard-free gate
# alongside the guarded one is how `make check` silently stops meaning
# anything the next time someone reaches for the shorter name.

.PHONY: test-fabric
test-fabric: $(FABRIC_TEST_BIN)
	@echo "--- fabric multi-process tests ---"
	@for t in basic barrier8 killpeer stale size reg slowstart neverstart; do \
	  ./$(FABRIC_TEST_BIN) $$t || exit 1; \
	done
	@echo "fabric tests PASS"
	@$(MAKE) --no-print-directory test-fifo

$(FABRIC_TEST_BIN): tests/test_fabric.c src/fakegpu_fabric.c include/fakegpu_fabric.h
	@mkdir -p build
	$(CC) $(CFLAGS) -Iinclude -o $@ tests/test_fabric.c src/fakegpu_fabric.c -lpthread

# RED test for gpu-sim-6n6: FIFO delivery per peer, and an oversize head reported
# as ESIZE instead of being silently skipped (which reorders and loses the head).
# Standalone until the fabric fix lands; then it joins `check` so the property is
# enforced from then on.
.PHONY: test-fifo
$(FIFO_TEST_BIN): tests/test_fabric_fifo.c src/fakegpu_fabric.c include/fakegpu_fabric.h
	@mkdir -p build
	$(CC) $(CFLAGS) -Iinclude -o $@ tests/test_fabric_fifo.c src/fakegpu_fabric.c -lpthread

test-fifo: $(FIFO_TEST_BIN)
	@./$(FIFO_TEST_BIN)


# gpu-sim-ntf6 S2a: the libcuda FORWARDER, installed as a libcuda.so.1 shadow
# (never in SRCS: it defines driver symbols and must not be linked into
# libfakegpu/libfakenccl). It deliberately does NOT link fakegpu_kernelexec.o:
# fg_kernel_exec is resolved from the already-loaded fake runtime at launch
# time, so the shim and the library that owns the fake pool share ONE executor
# and one kernel-name census (a private copy would have its own pool registry).
# The forwarding surface is GENERATED from the driver it forwards to (see
# scripts/gen_cudaforward_tramps.py): one tail-jump trampoline per exported cu*
# symbol, so a symbol a driver update adds is forwarded without editing source.
# The generated files are build/ products, not committed: they describe THIS
# host's driver, and the shim's runtime census prints what was resolved.
FGCUDAFORWARD_REAL ?= /usr/lib/libcuda.so.1
build/fgcudaforward_tramps.s build/fgcudaforward_table.h: scripts/gen_cudaforward_tramps.py $(FGCUDAFORWARD_REAL)
	python3 scripts/gen_cudaforward_tramps.py $(FGCUDAFORWARD_REAL) build/fgcudaforward_tramps.s build/fgcudaforward_table.h

build/fgcudaforward_tramps.o: build/fgcudaforward_tramps.s
	$(CC) -fPIC -c -o $@ $<

src/fakegpu_cudaforward.o: build/fgcudaforward_table.h

libfgcudaforward.so: src/fakegpu_cudaforward.o build/fgcudaforward_tramps.o
	$(CC) $(LDFLAGS) -shared -o $@ $^ -ldl

libfakecuda.so: src/fakecuda.o src/fakegpu_config.o src/fakegpu_random.o src/fakegpu_pool.o src/fakegpu_latency.o src/fakegpu_topology.o build/own_cuda.o
	$(CC) $(LDFLAGS) -o $@ $^ -ldl -lpthread -lm

src/fakecuda.o: src/fakecuda.c include/fakegpu.h include/fakegpu_topology.h
	$(CC) $(CFLAGS) $(INCLUDES) -c -o $@ $<

clean:
	rm -f $(OBJS) $(LIB) src/*.o build/own_*.o build/own_*.h $(TEST_BIN) $(VEC_BIN) $(RING_BIN) libfakecuda.so
