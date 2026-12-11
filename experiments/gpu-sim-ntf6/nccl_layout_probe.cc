// gpu-sim-ntf6: where the numbers in src/fakegpu_kernelexec.c's NCCL layout
// table come from. Compile it against the NCCL source tree the SHIPPED .so was
// built from, and diff its output against the table; the table is only as
// trustworthy as this file is reproducible.
//
//   git clone --depth 1 --branch v2.32.6-1 https://github.com/NVIDIA/nccl /scratch/nccl-2.32.6
//   cd /scratch/nccl-2.32.6
//   mkdir -p build/include
//   sed -e 's/${nccl:Major}/2/' -e 's/${nccl:Minor}/32/' -e 's/${nccl:Patch}/6/' \
//       -e 's/${nccl:Suffix}/+cuda13.5/' -e 's/${nccl:Version}/23206/' \
//       src/nccl.h.in > build/include/nccl.h
//   g++ -O0 -std=c++17 -I build/include -I src/include -I src/include/plugin -I src \
//       -I /usr/local/cuda/include -o layout_probe \
//       <this repo>/experiments/gpu-sim-ntf6/nccl_layout_probe.cc
//   ./layout_probe
//
// The version MUST match libnccl.so.2's build string ("NCCL version
// 2.32.6+cuda13.5" here), not the pip include dir: that one reports 2.32.3, one
// patch level off, which is exactly the drift this pinning exists to catch.
//
// Offsetof of a struct is not an ABI promise NCCL makes -- it is a property of
// the build. So the table is version-keyed and every number it uses is
// re-asserted at runtime (rank < nRanks, non-null channels, and in S2 the FIFO
// invariant) before an executor trusts it.
#include "device.h"

#include <stddef.h>
#include <stdio.h>

// src/include/collectives.h needs libcu++ (cuda/atomic), which is a toolchain
// header; the struct itself is four fields and its layout is asserted here.
struct fg_fifo_mirror {
  int mode;
  long offset;
  long size;
  void* ptr;
};
static_assert(offsetof(fg_fifo_mirror, mode) == 0 &&
                  offsetof(fg_fifo_mirror, offset) == 8 &&
                  offsetof(fg_fifo_mirror, size) == 16 &&
                  offsetof(fg_fifo_mirror, ptr) == 24,
              "ncclConnFifo (collectives.h:28) is 32 bytes on LP64");

int main(void) {
  printf("ncclDevKernelArgs size=%zu comm=%zu channelMask=%zu workStorageType=%zu workBuf=%zu\n",
         sizeof(struct ncclDevKernelArgs), offsetof(struct ncclDevKernelArgs, comm),
         offsetof(struct ncclDevKernelArgs, channelMask),
         offsetof(struct ncclDevKernelArgs, workStorageType),
         offsetof(struct ncclDevKernelArgs, workBuf));
  printf("ncclKernelComm size=%zu rank=%zu nRanks=%zu buffSizes=%zu channels=%zu\n",
         sizeof(struct ncclKernelComm), offsetof(struct ncclKernelComm, rank),
         offsetof(struct ncclKernelComm, nRanks), offsetof(struct ncclKernelComm, buffSizes),
         offsetof(struct ncclKernelComm, channels));
  printf("ncclDevChannel size=%zu peers=%zu\n", sizeof(struct ncclDevChannel),
         offsetof(struct ncclDevChannel, peers));
  printf("ncclDevChannelPeer size=%zu send=%zu recv=%zu\n", sizeof(struct ncclDevChannelPeer),
         offsetof(struct ncclDevChannelPeer, send), offsetof(struct ncclDevChannelPeer, recv));
  printf("ncclConnInfo size=%zu buffs=%zu tail=%zu head=%zu stepSize=%zu connFifo=%zu step=%zu\n",
         sizeof(struct ncclConnInfo), offsetof(struct ncclConnInfo, buffs),
         offsetof(struct ncclConnInfo, tail), offsetof(struct ncclConnInfo, head),
         offsetof(struct ncclConnInfo, stepSize), offsetof(struct ncclConnInfo, connFifo),
         offsetof(struct ncclConnInfo, step));
  printf("ncclConnFifo size=%zu mode=%zu offset=%zu size=%zu ptr=%zu\n",
         sizeof(fg_fifo_mirror), offsetof(fg_fifo_mirror, mode),
         offsetof(fg_fifo_mirror, offset), offsetof(fg_fifo_mirror, size),
         offsetof(fg_fifo_mirror, ptr));
  printf("consts NCCL_STEPS=%d NCCL_MAX_CONNS=%d MAXCHANNELS=%d NCCL_NUM_PROTOCOLS=%d\n",
         NCCL_STEPS, NCCL_MAX_CONNS, MAXCHANNELS, NCCL_NUM_PROTOCOLS);
  printf("proto LL=%d LL128=%d SIMPLE=%d NUM=%d\n", (int)NCCL_PROTO_LL, (int)NCCL_PROTO_LL128,
         (int)NCCL_PROTO_SIMPLE, (int)NCCL_NUM_PROTOCOLS);
  return 0;
}
