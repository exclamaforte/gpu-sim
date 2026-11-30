/* audit.c -- name the files a library reads to build its identity view.
 *
 * WHY (gpu-sim-s2vc): NCCL asked NVML about 0000:01:00.0 while every API we own
 * was traced at ZERO calls, and every sysfs/procfs surface we knew of was
 * shadowed without changing the value.  The NCCL frames resolved to
 * commAlloc -> ncclNvmlDeviceGetHandleByPciBusId, i.e. the string arrives as a
 * parameter built from a FILE READ.  This interposes the opens so the file names
 * itself instead of being guessed at.
 *
 * Compiled into the preloaded NVML shim.  Logging only, capped, and silent unless
 * VDEV_DEBUG_OPEN is set -- a diagnostic must not become part of the illusion.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <fcntl.h>

static int budget = 3000;

static int interesting(const char *p) {
    if (!p || budget <= 0) return 0;
    /* ANY /sys or /proc open, AND any relative path that looks like a PCI device
     * name: openat() calls carry a path RELATIVE to a dirfd on /sys/bus/pci/devices
     * ("0000:0b:00.0/uevent"), which no absolute-path filter can see.  That gap is
     * why an earlier audit found nothing while NCCL still knew the physical bus. */
    if (strstr(p, "/sys/") || strstr(p, "/proc/")) return 1;
    return strstr(p, "0000:") != NULL;
}

static void note(const char *how, const char *p) {
    if (!getenv("VDEV_DEBUG_OPEN")) return;
    if (!interesting(p)) return;
    budget--;
    fprintf(stderr, "VDEV_OPEN %s %s\n", how, p);
}

#define REAL_FN(name) \
    static __typeof__(name) *real_##name; \
    if (!real_##name) real_##name = (__typeof__(name) *)dlsym(RTLD_NEXT, #name)

int open(const char *path, int flags, ...) {
    REAL_FN(open);
    if (!real_open) return -1;
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap);
    }
    note("open", path);
    return real_open(path, flags, mode);
}

int open64(const char *path, int flags, ...) {
    REAL_FN(open64);
    if (!real_open64) return open(path, flags);
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap);
    }
    note("open64", path);
    return real_open64(path, flags, mode);
}

int openat(int dirfd, const char *path, int flags, ...) {
    REAL_FN(openat);
    if (!real_openat) return -1;
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap);
    }
    note("openat", path);
    return real_openat(dirfd, path, flags, mode);
}
