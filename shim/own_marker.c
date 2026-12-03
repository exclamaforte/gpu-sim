/* gpu-sim-ffcc: the content marker for a shim's OWN inputs.
 *
 * The SRCS hash (build/srcs_sha.h, gpu-sim-en2g) covers the sources every shim
 * links. A shim can have inputs OUTSIDE SRCS -- libfakecuda.so compiles
 * src/fakecuda.c, libfakenccl.so links shim/exports_nccl.map -- and a real edit
 * there with an old mtime was invisible to the freshness guard (measured by the
 * reviewer). This object is compiled per target with -DGPUSIM_OWN_HEADER naming
 * a generated header that holds the hash of THAT target's own inputs and their
 * list; the checker reads the pair out of the .so and recomputes the hash from
 * the files on disk.
 */
#ifndef GPUSIM_OWN_HEADER
#error "compile with -DGPUSIM_OWN_HEADER=\"own_<target>.h\""
#endif
#include GPUSIM_OWN_HEADER

const char *gpusim_own_srcs = "GPUSIM_OWN_SRCS=" GPUSIM_OWN_SRCS;
const char *gpusim_own_srcs_sha = "GPUSIM_OWN_SRCS_SHA=" GPUSIM_OWN_SRCS_SHA;
