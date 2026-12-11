/*
 * fakegpu_pool.c — per-device virtual address pools for fake device pointers,
 * plus a generic opaque-handle registry for streams/events/nccl comms.
 *
 * Design:
 *   - A pool per device is a MAP_ANONYMOUS region (default 256 MiB each) placed
 *     in the upper user-address half so the pointers look "device-like".
 *   - cudaMalloc bumps an offset inside the active device's pool and records
 *     (ptr,size) so cudaFree can locate the block; frees are lazily coalesced
 *     via a high-water mark reset (good enough for CI). Unknown ptrs still
 *     return success (CI robustness).
 *   - Streams, events and nccl comms are opaque handles generated as small
 *     integer handles from a shared registry, stored as cast pointers.
 */
#include "fakegpu.h"
#include "fakegpu_topology.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

#define FGPU_POOL_ALIGN 4096UL

struct fg_pool {
    void    *base;      /* start of mapped region (device-like address)   */
    void    *brk;       /* current bump pointer                           */
    size_t   cap;       /* total capacity                                 */
    int      memfd;     /* gpu-sim-7q3w.6: file behind the arena, or -1   */
};

static struct fg_pool *g_pools = NULL;  /* array[num_devices] */
static int g_pools_inited = 0;

/* gpu-sim-7q3w.6: a dma-buf requires a FILE behind the memory. memfd_create is
 * glibc>=2.27; the raw syscall keeps the shim building on older toolchains and
 * the MFD_* constants are defined by the kernel ABI, not by glibc headers. */
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
static int fg_memfd_create(const char *name)
{
#ifdef SYS_memfd_create
    return (int)syscall(SYS_memfd_create, name, (unsigned int)MFD_CLOEXEC);
#else
    (void)name;
    errno = ENOSYS;
    return -1;
#endif
}

/* ---- handle registry ----------------------------------------------------- */

typedef struct fg_hnode {
    uint64_t id;
    void    *ptr;            /* the opaque pointer returned to the caller */
    int      kind;           /* 0 free, 1 stream, 2 event, 3 comm ...     */
    const char *name;        /* kind 9 only: kernel symbol for deviceFun   */
    struct fg_hnode *next;
    struct fg_hnode *prev;
} fg_hnode_t;

static fg_hnode_t *g_handles = NULL;    /* singly linked free-style list */
static uint64_t g_next_id = 1;

void fg_pool_init(void)
{
    if (g_pools_inited) return;
    const struct fg_config *c = fg_cfg();
    int n = c->num_devices;
    if (n < 1) n = 1;

    g_pools = (struct fg_pool *)calloc((size_t)n, sizeof(*g_pools));
    if (!g_pools) return; /* caller treats failures gracefully */

    /* Hint an address in the upper half so pointers look device-like. */
    char *hint_base = (char *)0x700000000000ULL; /* x86-64 upper canonical */

    fg_topo_t *topo = fg_topo();

    for (int i = 0; i < n; i++) {
        struct fg_pool *p = &g_pools[i];
        size_t dev_cap = c->device_mem_mb * 1024 * 1024;
        if (topo && i < topo->n_dev && topo->devs[i].mem_bytes > 0) {
            dev_cap = (size_t)topo->devs[i].mem_bytes;
        }
        p->cap = dev_cap;
        /* gpu-sim-7q3w.6: prefer a MEMFD-BACKED arena (MAP_SHARED over a memfd)
         * so a range of device memory is exportable as a dma-buf fd; fall back
         * to the old anonymous mapping (memfd = -1, export refuses honestly) if
         * memfd/truncate/mmap fails, and keep every address/allocator semantic
         * identical either way. */
        p->memfd = -1;
        {
            int mfd = fg_memfd_create("fg-pool");
            if (mfd >= 0 && ftruncate(mfd, (off_t)dev_cap) == 0) {
                p->base = mmap(hint_base + (size_t)i * (dev_cap + (1ULL << 32)),
                               dev_cap, PROT_READ | PROT_WRITE,
                               MAP_SHARED, mfd, 0);
                if (p->base == MAP_FAILED) {
                    p->base = mmap(NULL, dev_cap, PROT_READ | PROT_WRITE,
                                   MAP_SHARED, mfd, 0);
                }
                if (p->base != MAP_FAILED) {
                    p->memfd = mfd;
                    p->brk = p->base;
                    continue;
                }
                close(mfd);
            } else if (mfd >= 0) {
                close(mfd);
            }
        }
        p->base = mmap(hint_base + (size_t)i * (dev_cap + (1ULL << 32)),  /* sparse hints */
                       dev_cap,
                       PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p->base == MAP_FAILED) {
            p->base = mmap(NULL, dev_cap, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        }
        p->brk = p->base;
    }
    g_pools_inited = 1;
}

/* active device chosen by cudaSetDevice (default 0) */
static struct fg_pool *fg_active_pool(void)
{
    if (!g_pools_inited) fg_pool_init();
    int d = fg_cfg()->current_device;
    if (d < 0) d = 0;
    if (d >= fg_cfg()->num_devices) d = 0;
    return &g_pools[d];
}

void *fg_pool_alloc(size_t size)
{
    if (!g_pools_inited) fg_pool_init();
    if (!g_pools) return NULL;
    struct fg_pool *p = fg_active_pool();
    if (!p->base) return NULL;
    if (size == 0) size = 1;
    /* align up */
    size_t aligned = (size + FGPU_POOL_ALIGN - 1) & ~(FGPU_POOL_ALIGN - 1);
    if ((size_t)((char *)p->brk + aligned - (char *)p->base) > p->cap) {
        return NULL; /* out of fake memory */
    }
    void *ptr = p->brk;
    p->brk = (char *)p->brk + aligned;
    return ptr;
}

/* ---- gpu-sim-7q3w.6: dma-buf export over the pool -------------------------
 *
 * The model's device memory lives in ONE memfd-backed arena per device, so a
 * RANGE of it exports as a dup of that arena's fd plus a FILE OFFSET (the
 * kernel's dmabuf fd names the whole file; ibv_reg_dmabuf_mr's `offset` is the
 * caller's, and NCCL passes 0, so the shim asks us for the real offset by
 * (fd, iova) instead of trusting that argument).
 *
 * Both helpers return 0 on success and an errno on refusal; a refusal is the
 * honest answer for memory that has no file behind it (the anonymous fallback)
 * or for an fd that is not one of our arenas. */
int fg_pool_dmabuf_fd(void *ptr, size_t len, int *out_fd, uint64_t *out_off)
{
    if (!g_pools_inited) fg_pool_init();
    if (!ptr || !out_fd || !out_off) return EINVAL;
    if (len == 0) return EINVAL;
    uintptr_t a = (uintptr_t)ptr;
    for (int i = 0; i < fg_cfg()->num_devices; i++) {
        struct fg_pool *p = &g_pools[i];
        if (!p || !p->base || p->memfd < 0) continue;
        uintptr_t b = (uintptr_t)p->base;
        if (a < b || a + len < a || a + len > b + p->cap) continue;
        int fd = dup(p->memfd);
        if (fd < 0) return errno;
        *out_fd = fd;
        *out_off = (uint64_t)(a - b);
        return 0;
    }
    return ENOENT;
}

int fg_pool_offset_for_fd(int fd, uint64_t iova, size_t len, uint64_t *out_off)
{
    if (fd < 0 || !out_off) return EINVAL;
    if (!g_pools_inited) fg_pool_init();
    struct stat st;
    if (fstat(fd, &st) != 0) return errno;
    for (int i = 0; i < fg_cfg()->num_devices; i++) {
        struct fg_pool *p = &g_pools[i];
        if (!p || !p->base || p->memfd < 0) continue;
        struct stat ps;
        if (fstat(p->memfd, &ps) != 0) continue;
        if (ps.st_dev != st.st_dev || ps.st_ino != st.st_ino) continue;
        uint64_t b = (uint64_t)(uintptr_t)p->base;
        if (iova < b || iova + len < iova || iova + len > b + p->cap) return ERANGE;
        *out_off = iova - b;
        return 0;
    }
    return ENOENT;
}

int fg_pool_is_fake(const void *p)
{
    if (!g_pools_inited || !g_pools) return 0;
    for (int i = 0; i < fg_cfg()->num_devices; i++) {
        struct fg_pool *p_ = &g_pools[i];
        if (p_ && p_->base && p >= p_->base && p < (void *)((char *)p_->base + p_->cap))
            return 1;
    }
    return 0;
}

/* gpu-sim-9hvm: the copy APIs must reject a destination they cannot serve
 * BEFORE dereferencing it.  fg_pool_is_fake answers only about the first byte;
 * a copy that starts inside the pool and runs past its end still faults, so the
 * whole [p, p+len) range is checked (with overflow). */
int fg_pool_range_is_fake(const void *p, size_t len)
{
    if (!g_pools_inited || !g_pools || !p) return 0;
    uintptr_t a = (uintptr_t)p;
    if (len > UINTPTR_MAX - a) return 0;          /* wraps: cannot be a pool range */
    for (int i = 0; i < fg_cfg()->num_devices; i++) {
        struct fg_pool *q = &g_pools[i];
        if (!q || !q->base) continue;
        uintptr_t b = (uintptr_t)q->base;
        if (a >= b && a + len <= b + q->cap) return 1;
    }
    return 0;
}

/* ---- opaque handle registry --------------------------------------------- */

fg_handle_t *fg_handle_make(int kind)
{
    fg_hnode_t *node = (fg_hnode_t *)calloc(1, sizeof(*node));
    if (!node) return NULL;
    node->id = g_next_id++;
    node->kind = kind;
    /* the "pointer" returned to the caller: a small unique integer cast up. */
    node->ptr = (void *)(0x5ULL | (node->id << 3));
    node->next = g_handles;
    if (g_handles) g_handles->prev = node;
    g_handles = node;
    return (fg_handle_t *)node;
}

void fg_handle_free(fg_handle_t *h)
{
    if (!h) return;
    fg_hnode_t *node = (fg_hnode_t *)h;
    if (node->next) node->next->prev = node->prev;
    if (node->prev) node->prev->next = node->next;
    else g_handles = node->next;
    node->kind = 0;
    /* keep node around a moment is unnecessary; just free it */
    free(node);
}

void *fg_handle_ptr(fg_handle_t *h)
{
    return h ? ((fg_hnode_t *)h)->ptr : NULL;
}

/* ---- kernel symbol map (gpu-sim-urr) -------------------------------------- *
 * Same list, same alloc discipline, new kind 9: no second registry. A kind-9
 * node stores the registrant's pointer in ptr (nothing is handed back to a
 * caller for these) and the kernel symbol in name. Lookup is a walk, like
 * everything else here; the launch path measures it (urr acceptance 4). */
void fg_handle_record_name(const void *key, const char *name)
{
    fg_hnode_t *node;
    if (!key || !name) return;
    for (node = g_handles; node; node = node->next)
        if (node->kind == FG_HANDLE_NAME && node->ptr == key) {
            if (node->name && strcmp(node->name, name) == 0) return;
            free((void *)node->name);
            node->name = strdup(name);
            return;
        }
    node = (fg_hnode_t *)calloc(1, sizeof(*node));
    if (!node) return;
    node->id = g_next_id++;
    node->kind = FG_HANDLE_NAME;
    node->ptr = (void *)key;
    node->name = strdup(name);
    node->next = g_handles;
    if (g_handles) g_handles->prev = node;
    g_handles = node;
}

const char *fg_handle_find_name(const void *key)
{
    fg_hnode_t *node;
    if (!key) return NULL;
    for (node = g_handles; node; node = node->next)
        if (node->kind == FG_HANDLE_NAME && node->ptr == key)
            return node->name;
    return NULL; /* miss: the caller promises NULL -> scalar default, so the
                    function must deliver it, not fall off the end (urr
                    rework: that was UB handed to the resolver as a name). */
}
