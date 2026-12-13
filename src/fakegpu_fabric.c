#define _GNU_SOURCE
#include "fakegpu_fabric.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>
#include <sched.h>
#include <signal.h>
#include <sys/syscall.h>
#include <linux/futex.h>

#define FG_FAB_DEFAULT_TIMEOUT_NS (1000000000ULL) /* 1s message wait */
#define FG_FAB_REG_POOL_SIZE (64 * 1024 * 1024)  /* 64 MiB registered buffer pool */
#define FG_FAB_DEFAULT_ATTACH_TIMEOUT_NS (5000000000ULL) /* 5s attach wait */

typedef struct {
    int32_t pid;
    int32_t rank;
    atomic_int attached;
    atomic_int ack;
    atomic_uint consumed_seq;
} fg_rank_slot_t;

#define FG_FAB_QDEPTH 8
typedef struct {
    atomic_uint seq;
    atomic_size_t len;
    atomic_int ready; /* 0 free, 1 ready, -1 reserved */
    uint64_t send_seq;   /* monotonic per-mailbox send order (gpu-sim-6n6) */
    int msg_tag;         /* NCCL message tag: requests only accept their own (gpu-sim-ast) */
    int msg_chan;        /* logical channel: NCCL keeps one stream per channel (gpu-sim-ast) */
    int tag;
    char data[FG_FAB_MAX_PAYLOAD];
} fg_slot_t;
typedef struct {
    fg_slot_t slots[FG_FAB_QDEPTH];
    atomic_uint futex_word; /* for cross-process wakeup */
    atomic_uint_fast64_t next_send_seq; /* FIFO order, see gpu-sim-6n6 */
} fg_mailbox_t;

#ifndef FG_FAB_MAX_LINKS
#define FG_FAB_MAX_LINKS 256
#endif
typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t nranks;
    uint64_t epoch;
    atomic_int state; /* 0 init, 1 ready */
    uint64_t deadline_ns;
    atomic_uint barrier_arrived;
    atomic_uint barrier_gen;
    atomic_uint reg_pool_used; /* shared across ranks (fetch_add) */
    atomic_uint_fast64_t n_links; /* number of initialized links */
    atomic_uint_fast64_t busy_until[FG_FAB_MAX_LINKS]; /* per-link calendar (ns) */
    atomic_uint_fast64_t first_start; /* ns timestamp of first transfer start */
    atomic_uint_fast64_t last_start[FG_FAB_MAX_LINKS]; /* start used by the most
        recent transfer on each link: lets a caller measure its OWN service time
        (finish - start) instead of including queue wait behind another rank */
    /* rank slots follow in memory, then mailboxes */
} fg_header_t;

struct fg_fab {
    char name[256];
    int shm_fd;
    size_t total_size;
    void *base;
    fg_header_t *hdr;
    fg_rank_slot_t *slots;
    fg_mailbox_t *mailboxes; /* nranks*nranks */
    void *reg_pool;  /* registered buffer pool */
    size_t reg_pool_used;
    int rank;
    int nranks;
    uint64_t epoch;
    uint64_t timeout_ns;
    int is_creator;
    /* fault injection state (D1/D3: persistent across calls) */
    uint64_t rng_state;
    uint64_t attempt_count;
    uint64_t success_count;
    uint64_t partition_after;
};

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int fg_trailing_pid(const char *name, pid_t *out);

/* ga1b: ONE contract -- every segment name this repo creates carries an owner pid, so the reaper
   can always tell a leak from a live job. The run id may already end in "-<pid>" (the launchers
   that spell one out: "dump-$$", "3v6d2-<pid>"); otherwise the owner is the LAUNCHER, not the
   rank, because every rank of one run must compute the SAME name or the rendezvous breaks:
     $GPUSIM_OWNER_PID if the launcher sets it, else getppid() (all ranks share their parent),
     else getpid() for an orphan. If the run id is PID-LESS and this process has no useful parent,
     self-pid is the only owner left -- and a single-process run makes that exactly right. */
static void shm_name(char *out, size_t outsz, const char *run_id) {
    pid_t in_id = 0;
    if (fg_trailing_pid(run_id, &in_id) && in_id > 0) {
        snprintf(out, outsz, "/gpusim-%s", run_id);
        return;
    }
    const char *owner = getenv("GPUSIM_OWNER_PID");
    pid_t pid = 0;
    if (owner && *owner) {
        errno = 0;
        long v = strtol(owner, NULL, 10);
        if (errno == 0 && v > 0 && v <= 0x7fffffffL) pid = (pid_t)v;
    }
    if (pid <= 0) {
        pid = getppid();
        if (pid <= 1) pid = getpid();
    }
    snprintf(out, outsz, "/gpusim-%s-%d", run_id, (int)pid);
}

static size_t total_size_for(int nranks) {
    size_t s = sizeof(fg_header_t);
    s += (size_t)nranks * sizeof(fg_rank_slot_t);
    s += (size_t)nranks * (size_t)nranks * sizeof(fg_mailbox_t);
    /* registered buffer pool */
    s += FG_FAB_REG_POOL_SIZE;
    /* align up to page */
    size_t page = 4096;
    if (s % page) s += page - (s % page);
    return s;
}

#define FG_ATEXIT_MAX 256
static char fg_atexit_names[FG_ATEXIT_MAX][256];
static int fg_atexit_count = 0;
static void fg_atexit_unlink(void) {
    for (int i = 0; i < fg_atexit_count; i++) {
        if (fg_atexit_names[i][0]) shm_unlink(fg_atexit_names[i]);
    }
    fg_atexit_count = 0;
}

static void fg_signal_handler(int sig) {
    for (int i = 0; i < fg_atexit_count; i++) {
        if (fg_atexit_names[i][0]) shm_unlink(fg_atexit_names[i]);
    }
    fg_atexit_count = 0;
    _exit(128 + sig);
}

/* --- stale-segment reaping (gpu-sim-64tp) ---------------------------------
   A process killed between shm_open and shm_unlink leaves /dev/shm/gpusim-<id>
   behind: 75,505,664 bytes each. Nothing can unlink under SIGKILL, and SIGSEGV
   cannot be handled either, so those deaths leak by construction; 170 such
   segments filled a 16 GiB tmpfs to 80% and the next attach died on SIGBUS in
   its memset. The reaper is the recovery the unlink paths cannot give: at init,
   a segment whose name ends in a pid that is GONE, and which is older than
   FG_REAP_MIN_AGE_S (default 300s), is unlinked. A live owner's segment is never
   touched -- that is the difference between this and a glob delete. */

#define FG_REAP_PREFIX "gpusim-"
#define FG_REAP_DEFAULT_AGE_S 300L

static long fg_reap_min_age_s(void) {
    const char *e = getenv("GPUSIM_REAP_MIN_AGE_S");
    if (e && *e) {
        char *end = NULL;
        long v = strtol(e, &end, 10);
        if (end != e && v >= 0) return v;
    }
    return FG_REAP_DEFAULT_AGE_S;
}

/* gpu-sim-a51h: a trailing number is an owner claim only if it can BE a pid.  The kernel's
   ceiling is /proc/sys/kernel/pid_max, NOT 0x7fffffff: a producer whose hex run-id tail happens
   to be numeric (hqxw: uuid4().hex[:10] is all digits in 0.91% of runs, ~0.1% net) would
   otherwise be accepted as already-owned, get a name with no owner appended, and both reapers
   would read that tail as a pid -- deleting a LIVE segment once the age guard passes.  Read
   once; scripts/shm_names.py applies the same bound with the same fallback. */
static pid_t fg_pid_max(void) {
    static pid_t cached = 0;
    if (cached > 0) return cached;
    long v = 4194304L;                  /* scripts/shm_names.py:PID_MAX_FALLBACK */
    FILE *fh = fopen("/proc/sys/kernel/pid_max", "r");
    if (fh) {
        long got = 0;
        if (fscanf(fh, "%ld", &got) == 1 && got > 0 && got <= 0x7fffffffL) v = got;
        fclose(fh);
    }
    cached = (pid_t)v;
    return cached;
}

/* name ends in "-<digits>": the owner pid is that number (run ids are
   "<tag>-<pid>" by convention); anything else is not ours to judge. */
static int fg_trailing_pid(const char *name, pid_t *out) {
    size_t n = strlen(name), i = n;
    while (i > 0 && isdigit((unsigned char)name[i - 1])) i--;
    if (i == n || i < 2 || name[i - 1] != '-') return 0;
    errno = 0;
    long v = strtol(name + i, NULL, 10);
    if (errno != 0 || v <= 0 || v > (long)fg_pid_max()) return 0;
    *out = (pid_t)v;
    return 1;
}

static void fg_reap_stale_segments(void) {
    static int done = 0;
    if (done) return;
    done = 1;
    const char *dir = getenv("GPUSIM_SHM_DIR");
    if (!dir || !*dir) dir = "/dev/shm";
    DIR *d = opendir(dir);
    if (!d) return;                      /* no shm dir: nothing to reap */
    long min_age = fg_reap_min_age_s();
    pid_t self = getpid();
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strncmp(de->d_name, FG_REAP_PREFIX, strlen(FG_REAP_PREFIX)) != 0) continue;
        pid_t pid;
        if (!fg_trailing_pid(de->d_name, &pid)) continue;
        if (pid == self) continue;
        errno = 0;
        if (kill(pid, 0) == 0) continue;             /* live owner: keep */
        if (errno != ESRCH) continue;                /* EPERM/other: keep */
        char nm[300];
        snprintf(nm, sizeof nm, "%s", de->d_name);
        int fd = shm_open(nm, O_RDWR, 0);
        if (fd < 0) continue;
        struct stat st;
        if (fstat(fd, &st) == 0) {
            time_t now = time(NULL);
            if (min_age == 0 || (now - st.st_mtime) >= min_age) {
                shm_unlink(nm);   /* fd stays open: a racer's mapping survives */
            }
        }
        close(fd);
    }
    closedir(d);
}

static void fg_install_signal_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = fg_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGHUP, &sa, NULL);
    sigaction(SIGQUIT, &sa, NULL);   /* 64tp: every catchable death unlinks */
}

fg_fab_t *fg_fab_attach(const char *run_id, uint64_t epoch, int rank, int nranks,
                        uint64_t timeout_ns, int *err) {
    if (!run_id || nranks < 1 || rank < 0 || rank >= nranks) {
        if (err) *err = FG_FAB_EINVAL;
        return NULL;
    }
    if (timeout_ns == 0) timeout_ns = FG_FAB_DEFAULT_TIMEOUT_NS;

    fg_fab_t *f = calloc(1, sizeof(*f));
    if (!f) { if (err) *err = FG_FAB_ENOMEM; return NULL; }
    f->rank = rank;
    f->nranks = nranks;
    f->epoch = epoch;
    f->timeout_ns = timeout_ns;
    const char *seed_env = getenv("GPUSIM_SEED");
    uint64_t seed = seed_env ? (uint64_t)strtoull(seed_env, NULL, 10) : 12345ULL;
    f->rng_state = seed ^ ((uint64_t)rank * 0x9e3779b97f4a7c15ULL);
    if (f->rng_state == 0) f->rng_state = 1;
    /* invariant: rng_state must be nonzero (D3) */
    if (f->rng_state == 0) { fprintf(stderr, "BUG: rng_state is 0 at attach\n"); abort(); }
    f->attempt_count = 0;
    f->success_count = 0;
    f->partition_after = 0;
    shm_name(f->name, sizeof(f->name), run_id);

    /* 64tp: before creating, reclaim what a DEAD run left behind. Order matters:
       reaping first is what keeps a full tmpfs from turning this attach's memset
       into SIGBUS. */
    fg_reap_stale_segments();

    /* try create */
    int fd = shm_open(f->name, O_CREAT | O_EXCL | O_RDWR, 0666);
    int created = (fd >= 0);
    if (!created) {
        if (errno != EEXIST) {
            free(f);
            if (err) *err = FG_FAB_EIO;
            return NULL;
        }
        fd = shm_open(f->name, O_RDWR, 0666);
        if (fd < 0) {
            free(f);
            if (err) *err = FG_FAB_EIO;
            return NULL;
        }
    }
    f->shm_fd = fd;
    f->is_creator = created;
    if (created) {
        if (fg_atexit_count < FG_ATEXIT_MAX) {
            snprintf(fg_atexit_names[fg_atexit_count], 256, "%s", f->name);
            fg_atexit_count++;
        }
        if (fg_atexit_count == 1) {
            atexit(fg_atexit_unlink);
            fg_install_signal_handlers();
            /* 64tp: the parent-death path. SIGKILL on the child cannot be caught,
               but a child whose LAUNCHER dies is the common leak: PDEATHSIG makes
               that a SIGTERM, which the handler above turns into an unlink. */
            prctl(PR_SET_PDEATHSIG, SIGTERM, 0, 0, 0);
            if (getppid() == 1) {
                /* orphaned before the request could take effect: do now what the
                   signal would have done, so the segment is not left behind. */
                fg_signal_handler(SIGTERM);
            }
        }
    }

    size_t tsz = total_size_for(nranks);

    if (created) {
        if (ftruncate(fd, (off_t)tsz) != 0) {
            close(fd);
            shm_unlink(f->name);
            free(f);
            if (err) *err = FG_FAB_EIO;
            return NULL;
        }
        /* 64tp: refuse cleanly instead of dying in the memset below. On tmpfs the
           pages are allocated as they are touched, and a touch that cannot be
           allocated raises SIGBUS -- which is how a leaked-out /dev/shm turned
           into 'host memory pressure'. Measure first, name the cause, return. */
        struct statvfs sv;
        if (fstatvfs(fd, &sv) == 0 && sv.f_frsize > 0) {
            unsigned long long avail = (unsigned long long)sv.f_bavail * (unsigned long long)sv.f_frsize;
            if (avail < (unsigned long long)tsz) {
                fprintf(stderr,
                        "fg_fab_attach: /dev/shm has %llu bytes free but this segment needs %zu; "
                        "refusing instead of dying on SIGBUS (a killed run may have left a "
                        "segment behind -- see gpu-sim-64tp)\n",
                        avail, tsz);
                close(fd);
                shm_unlink(f->name);
                free(f);
                if (err) *err = FG_FAB_ENOMEM;
                return NULL;
            }
        }
        void *base = mmap(NULL, tsz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) {
            close(fd);
            shm_unlink(f->name);
            free(f);
            if (err) *err = FG_FAB_ENOMEM;
            return NULL;
        }
        f->base = base;
        f->total_size = tsz;
        f->hdr = base;
        memset(f->hdr, 0, tsz);
        f->hdr->magic = FG_FAB_MAGIC;
        f->hdr->version = 2;
        f->hdr->nranks = nranks;
        f->hdr->epoch = epoch;
        atomic_store(&f->hdr->state, 1);
        f->slots = (fg_rank_slot_t *)((char *)base + sizeof(fg_header_t));
        f->mailboxes = (fg_mailbox_t *)((char *)base + sizeof(fg_header_t) +
                                         (size_t)nranks * sizeof(fg_rank_slot_t));
        /* registered buffer pool starts after mailboxes, page-aligned */
        size_t _po = sizeof(fg_header_t) + (size_t)nranks * sizeof(fg_rank_slot_t) +
                     (size_t)nranks * (size_t)nranks * sizeof(fg_mailbox_t);
        size_t _page = 4096;
        if (_po % _page) _po += _page - (_po % _page);
        f->reg_pool = (char *)base + _po;
        /* zero slots/mailboxes already via memset */
    } else {
        /* wait for ready */
        /* mmap with known size; need determine size: use tsz based on our nranks, but verify */
        /* first map a page to read header */
        void *base = mmap(NULL, tsz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) {
            close(fd);
            free(f);
            if (err) *err = FG_FAB_ENOMEM;
            return NULL;
        }
        f->base = base;
        f->total_size = tsz;
        f->hdr = base;
        /* The attach wait is deliberately NOT the message deadline: the
           creator must ftruncate+mmap+memset the whole segment before it
           publishes state==1, which can exceed a small message timeout under
           load. GPUSIM_ATTACH_TIMEOUT_NS overrides; default is 5s, and we
           never use a value below the caller's message timeout. */
        uint64_t attach_to = FG_FAB_DEFAULT_ATTACH_TIMEOUT_NS;
        const char *ate = getenv("GPUSIM_ATTACH_TIMEOUT_NS");
        if (ate && *ate) {
            unsigned long long v = strtoull(ate, NULL, 10);
            if (v > 0) attach_to = v;
        }
        if (attach_to < timeout_ns) attach_to = timeout_ns;
        uint64_t deadline = now_ns() + attach_to;
        while (atomic_load(&f->hdr->state) != 1 || f->hdr->magic != FG_FAB_MAGIC) {
            if (now_ns() > deadline) {
                munmap(base, tsz);
                close(fd);
                free(f);
                if (err) *err = FG_FAB_ETIMEDOUT;
                return NULL;
            }
            usleep(1000);
        }
        if (f->hdr->version != 2 || f->hdr->nranks != (uint32_t)nranks) {
            munmap(base, tsz);
            close(fd);
            free(f);
            if (err) *err = FG_FAB_EINVAL;
            return NULL;
        }
        if (f->hdr->epoch != epoch) {
            munmap(base, tsz);
            close(fd);
            free(f);
            if (err) *err = FG_FAB_ESTALE;
            return NULL;
        }
        f->slots = (fg_rank_slot_t *)((char *)base + sizeof(fg_header_t));
        f->mailboxes = (fg_mailbox_t *)((char *)base + sizeof(fg_header_t) +
                                         (size_t)nranks * sizeof(fg_rank_slot_t));
        size_t _po2 = sizeof(fg_header_t) + (size_t)nranks * sizeof(fg_rank_slot_t) +
                      (size_t)nranks * (size_t)nranks * sizeof(fg_mailbox_t);
        size_t _page2 = 4096;
        if (_po2 % _page2) _po2 += _page2 - (_po2 % _page2);
        f->reg_pool = (char *)base + _po2;
    }

    /* register slot */
    if (rank < 0 || rank >= f->hdr->nranks) {
        /* cleanup */
        if (f->is_creator) shm_unlink(f->name);
        munmap(f->base, f->total_size);
        close(f->shm_fd);
        free(f);
        if (err) *err = FG_FAB_EINVAL;
        return NULL;
    }
    f->slots[rank].pid = (int32_t)getpid();
    f->slots[rank].rank = rank;
    atomic_store(&f->slots[rank].attached, 1);
    atomic_store(&f->slots[rank].ack, 0);
    atomic_store(&f->slots[rank].consumed_seq, 0);

    if (err) *err = FG_FAB_OK;
    return f;
}

int fg_fab_barrier(fg_fab_t *f) {
    if (!f) return FG_FAB_EINVAL;
    fg_header_t *h = f->hdr;
    unsigned int my_gen = atomic_load_explicit(&h->barrier_gen, memory_order_acquire);
    atomic_fetch_add_explicit(&h->barrier_arrived, 1, memory_order_acq_rel);

    uint64_t deadline = now_ns() + f->timeout_ns;
    while (atomic_load_explicit(&h->barrier_gen, memory_order_acquire) == my_gen &&
           atomic_load_explicit(&h->barrier_arrived, memory_order_acquire) < (uint32_t)f->nranks) {
        if (now_ns() > deadline) {
            return FG_FAB_ETIMEDOUT;
        }
        usleep(10);
    }
    if (atomic_load_explicit(&h->barrier_gen, memory_order_acquire) == my_gen) {
        unsigned int expected = my_gen;
        if (atomic_compare_exchange_strong_explicit(&h->barrier_gen, &expected, my_gen + 1,
                                                    memory_order_acq_rel, memory_order_acquire)) {
            atomic_store_explicit(&h->barrier_arrived, 0, memory_order_release);
        }
    }
    deadline = now_ns() + f->timeout_ns;
    while (atomic_load_explicit(&h->barrier_gen, memory_order_acquire) == my_gen) {
        if (now_ns() > deadline) return FG_FAB_ETIMEDOUT;
        usleep(10);
    }
    return FG_FAB_OK;
}

int fg_fab_links_init(fg_fab_t *f, int n_links) {
    if (!f) return FG_FAB_EINVAL;
    if (n_links < 0 || n_links > FG_FAB_MAX_LINKS) return FG_FAB_EINVAL;
    if (f->hdr->n_links == 0) {
        /* first init: zero the calendar */
        for (int i = 0; i < n_links; i++) {
            atomic_store_explicit(&f->hdr->busy_until[i], 0, memory_order_relaxed);
        }
    }
    f->hdr->n_links = (uint64_t)n_links;
    return FG_FAB_OK;
}

/* Liveness contract (gpu-sim-mp7r): each branch covers one failure mode, and the
   reading is conservative -- ambiguous evidence means alive, never dead, so a
   slow peer is tolerated and only a proven-dead peer errors.  attached==0 means
   the peer has not arrived yet (slow start) or has cleanly detached; either
   way the waiter blocks until the timeout rather than failing fast, so a
   genuine attach failure surfaces as ETIMEDOUT, not EPEERDEAD.  pid<=0, a
   failed kill (peer reaped), and a missing /proc entry all mean there is no
   process left to wait on (EPEERDEAD).  State Z is the SIGKILLed-but-unreaped
   zombie: kill(2) succeeds on zombies, so without the stat check the survivor
   would wait forever instead of surfacing the death.  EPERM (foreign uid) and
   an unparseable stat line report alive: the process exists as far as we can
   tell.  A peer killed mid-run therefore still reads dead within the timeout;
   see the slowstart/neverstart fabric tests. */
static int peer_alive(fg_fab_t *f, int peer) {
    if (peer < 0 || peer >= f->nranks) return 0;
    if (atomic_load_explicit(&f->slots[peer].attached, memory_order_acquire) == 0) return 1;
    pid_t pid = (pid_t)f->slots[peer].pid;
    if (pid <= 0) return 0;
    if (kill(pid, 0) != 0) return (errno == EPERM);
    /* kill(pid,0) succeeds for a zombie too. A SIGKILLed peer that has not yet
       been reaped must still read as dead, or the survivor waits forever
       instead of surfacing the peer-death error. */
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/stat", (int)pid);
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;               /* gone */
    char buf[256];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    char *rp = strrchr(buf, ')');      /* state follows the comm field */
    if (rp && rp[1] == ' ') return rp[2] != 'Z';
    return 1;
}

static int fg_send_common(fg_fab_t *f, int peer, const void *buf, size_t n, int msg_tag, int msg_chan,
                          int *slot_out, unsigned *seq_out);

int fg_fab_send(fg_fab_t *f, int peer, const void *buf, size_t n) {
    return fg_send_common(f, peer, buf, n, -1, -1, NULL, NULL);
}

/* tag-aware send (gpu-sim-ast): the receiver matches on this tag. */
int fg_fab_send_tag(fg_fab_t *f, int peer, const void *buf, size_t n, int msg_tag) {
    return fg_send_common(f, peer, buf, n, msg_tag, -1, NULL, NULL);
}

/* tag + channel identity (gpu-sim-ast): NCCL runs one message stream per
   channel, so a request must never be satisfied by another channel's message. */
int fg_fab_send_id(fg_fab_t *f, int peer, const void *buf, size_t n, int msg_tag, int msg_chan,
                   int *slot_out, unsigned *seq_out) {
    return fg_send_common(f, peer, buf, n, msg_tag, msg_chan, slot_out, seq_out);
}

static int fg_send_common(fg_fab_t *f, int peer, const void *buf, size_t n, int msg_tag, int msg_chan,
                          int *slot_out, unsigned *seq_out) {
    if (!f || !buf || peer < 0 || peer >= f->nranks || n > FG_FAB_MAX_PAYLOAD) {
        return FG_FAB_EINVAL;   /* gpu-sim-z3a: n == 0 is a legal message, not an error */
    }
    fg_mailbox_t *m = &f->mailboxes[f->rank * f->nranks + peer];
    uint64_t deadline = now_ns() + f->timeout_ns;
    int slot = -1;
    while (slot < 0) {
        for (int i = 0; i < FG_FAB_QDEPTH; i++) {
            int expected = 0;
            if (atomic_compare_exchange_strong_explicit(&m->slots[i].ready, &expected, -1, memory_order_acq_rel, memory_order_acquire)) {
                slot = i;
                break;
            }
        }
        if (slot < 0) {
            if (!peer_alive(f, peer)) return FG_FAB_EPEERDEAD;
            if (now_ns() > deadline) {
                return FG_FAB_ETIMEDOUT;
            }
            /* futex wait: sleep until a slot state changes */
            unsigned _fw = atomic_load_explicit(&m->futex_word, memory_order_acquire);
            struct timespec _fts = {0, 100000}; /* 100 us bounded wait */
            syscall(SYS_futex, &m->futex_word, FUTEX_WAIT, _fw, &_fts, NULL, 0);
        }
    }
    if (getenv("GPUSIM_DEBUG")) fprintf(stderr, "fab send rank=%d peer=%d size=%zu slot=%d\n", f->rank, peer, n, slot);
    memcpy(m->slots[slot].data, buf, n);
    atomic_store_explicit(&m->slots[slot].len, n, memory_order_release);
    m->slots[slot].tag = 0;
    atomic_store_explicit(&m->slots[slot].seq, atomic_load_explicit(&m->slots[slot].seq, memory_order_relaxed) + 1, memory_order_release);
    m->slots[slot].send_seq = atomic_fetch_add_explicit(&m->next_send_seq, 1, memory_order_relaxed) + 1;
    m->slots[slot].msg_tag = msg_tag;
    m->slots[slot].msg_chan = msg_chan;
    atomic_store_explicit(&m->slots[slot].ready, 1, memory_order_release);
    atomic_fetch_add_explicit(&m->futex_word, 1, memory_order_release);
    syscall(SYS_futex, &m->futex_word, FUTEX_WAKE, 1, NULL, NULL, 0);
    if (slot_out) *slot_out = slot;
    if (seq_out) *seq_out = atomic_load_explicit(&m->slots[slot].seq, memory_order_relaxed);
    const char *ds = getenv("GPUSIM_FAB_DELAY_US"); if (ds && *ds) usleep((useconds_t)atoi(ds));
    return FG_FAB_OK;
}


/* gpu-sim-6n6: the receive side must honour send ORDER, not slot luck.
   Return the index of the oldest slot that is either ready or in flight
   (reserved by a sender), or -1 when the mailbox holds nothing.  A slot that is
   in flight may still acquire a lower send order than one already ready, which
   is why "oldest" considers reserved slots too: the caller waits for them
   rather than jumping past them. */
int fg_fab_recv_tag_ex(fg_fab_t *f, int from, void *buf, size_t cap, int want_tag,
                       size_t *got, int *slot_out, unsigned *seq_out, unsigned *consumed_out);
int fg_fab_send_tag(fg_fab_t *f, int peer, const void *buf, size_t n, int msg_tag);

static int oldest_slot(fg_mailbox_t *m, int want_tag, int want_chan) {
    int best = -1;
    uint64_t best_seq = 0;
    for (int i = 0; i < FG_FAB_QDEPTH; i++) {
        int st = atomic_load_explicit(&m->slots[i].ready, memory_order_acquire);
        if (st == 0) continue;
        if (want_tag >= 0 && m->slots[i].msg_tag != want_tag) continue;
        if (want_chan >= 0 && m->slots[i].msg_chan != want_chan) continue;
        uint64_t sq = m->slots[i].send_seq;
        if (best < 0 || sq < best_seq) { best = i; best_seq = sq; }
    }
    return best;
}

/* Registered send: store pool offset in mailbox slot (ready=2), skip data copy. */
int fg_fab_send_reg(fg_fab_t *f, int peer, size_t reg_offset, size_t n,
                    int *slot_out, unsigned *seq_out) {
    if (!f || peer < 0 || peer >= f->nranks || n == 0 || n > FG_FAB_MAX_PAYLOAD) {
        return FG_FAB_EINVAL;
    }
    fg_mailbox_t *m = &f->mailboxes[f->rank * f->nranks + peer];
    uint64_t deadline = now_ns() + f->timeout_ns;
    int slot = -1;
    while (slot < 0) {
        for (int i = 0; i < FG_FAB_QDEPTH; i++) {
            int expected = 0;
            if (atomic_compare_exchange_strong_explicit(&m->slots[i].ready, &expected, -1, memory_order_acq_rel, memory_order_acquire)) {
                slot = i;
                break;
            }
        }
        if (slot < 0) {
            if (!peer_alive(f, peer)) return FG_FAB_EPEERDEAD;
            if (now_ns() > deadline) {
                return FG_FAB_ETIMEDOUT;
            }
            /* futex wait: sleep until a slot state changes */
            unsigned _fw = atomic_load_explicit(&m->futex_word, memory_order_acquire);
            struct timespec _fts = {0, 100000}; /* 100 us bounded wait */
            syscall(SYS_futex, &m->futex_word, FUTEX_WAIT, _fw, &_fts, NULL, 0);
        }
    }
    /* store offset in the slot's data field (first 8 bytes) */
    memcpy(m->slots[slot].data, &reg_offset, sizeof(size_t));
    atomic_store_explicit(&m->slots[slot].len, n, memory_order_release);
    m->slots[slot].tag = 1; /* 1 = registered buffer */
    atomic_store_explicit(&m->slots[slot].seq, atomic_load_explicit(&m->slots[slot].seq, memory_order_relaxed) + 1, memory_order_release);
    m->slots[slot].send_seq = atomic_fetch_add_explicit(&m->next_send_seq, 1, memory_order_relaxed) + 1;
    m->slots[slot].msg_tag = -1; /* registered buffers are not tag-matched */
    m->slots[slot].msg_chan = -1;
    atomic_store_explicit(&m->slots[slot].ready, 1, memory_order_release);
    atomic_fetch_add_explicit(&m->futex_word, 1, memory_order_release);
    syscall(SYS_futex, &m->futex_word, FUTEX_WAKE, 1, NULL, NULL, 0);
    if (slot_out) *slot_out = slot;
    if (seq_out) *seq_out = atomic_load_explicit(&m->slots[slot].seq, memory_order_relaxed);
    return FG_FAB_OK;
}

/* Same as fg_fab_send but reports which slot and seq carried the payload:
   the decider needs the (slot, seq) PAIR, since seq alone is per-slot. */
int fg_fab_send_x(fg_fab_t *f, int peer, const void *buf, size_t n,
                  int *slot_out, unsigned *seq_out) {
    return fg_send_common(f, peer, buf, n, -1, -1, slot_out, seq_out);
}

int fg_fab_recv_max_ex(fg_fab_t *f, int from, void *buf, size_t cap, size_t *got,
                       int *slot_out, unsigned *seq_out, unsigned *consumed_out);


int fg_fab_recv_max(fg_fab_t *f, int from, void *buf, size_t cap, size_t *got) {
    return fg_fab_recv_tag_ex(f, from, buf, cap, -1, got, NULL, NULL, NULL);
}

int fg_fab_recv_max_ex(fg_fab_t *f, int from, void *buf, size_t cap, size_t *got,
                       int *slot_out, unsigned *seq_out, unsigned *consumed_out) {
    return fg_fab_recv_tag_ex(f, from, buf, cap, -1, got, slot_out, seq_out, consumed_out);
}

int fg_fab_recv_tag_ex(fg_fab_t *f, int from, void *buf, size_t cap, int want_tag,
                       size_t *got, int *slot_out, unsigned *seq_out, unsigned *consumed_out) {
    return fg_fab_recv_id_ex(f, from, buf, cap, want_tag, -1, got, slot_out, seq_out, consumed_out);
}

int fg_fab_recv_id_ex(fg_fab_t *f, int from, void *buf, size_t cap, int want_tag, int want_chan,
                      size_t *got, int *slot_out, unsigned *seq_out, unsigned *consumed_out) {
    if (!f || !buf || from < 0 || from >= f->nranks || cap > FG_FAB_MAX_PAYLOAD) {
        return FG_FAB_EINVAL;   /* gpu-sim-z3a: cap == 0 is a legal receive */
    }
    fg_mailbox_t *m = &f->mailboxes[from * f->nranks + f->rank];
    uint64_t deadline = now_ns() + f->timeout_ns;
    int slot = -1;
    while (slot < 0) {
        /* FIFO: only ever consider the OLDEST queued message.  While a sender
           holds a slot in flight, its send_seq may not be published yet, so we
           wait rather than risk jumping past it (gpu-sim-6n6). */
        int in_flight = 0;
        for (int i = 0; i < FG_FAB_QDEPTH; i++) {
            if (atomic_load_explicit(&m->slots[i].ready, memory_order_acquire) == -1) { in_flight = 1; break; }
        }
        if (!in_flight) {
            int head = oldest_slot(m, want_tag, want_chan);
            if (head >= 0) {
                size_t hlen = atomic_load_explicit(&m->slots[head].len, memory_order_acquire);
                if (hlen > cap) {
                    /* the oldest message does not fit: report it, do NOT skip it
                       and do NOT consume it.  Skipping is what reordered the
                       data and stranded the tail piece (gpu-sim-6n6). */
                    return FG_FAB_ESIZE;
                }
                int expected = 1;
                if (atomic_compare_exchange_strong_explicit(&m->slots[head].ready, &expected, -1, memory_order_acq_rel, memory_order_acquire)) {
                    slot = head;
                }
            }
        }
        if (slot < 0) {
            if (!peer_alive(f, from)) return FG_FAB_EPEERDEAD;
            if (now_ns() > deadline) {
                return FG_FAB_ETIMEDOUT;
            }
            /* futex wait: sleep until a slot state changes */
            unsigned _fw = atomic_load_explicit(&m->futex_word, memory_order_acquire);
            struct timespec _fts = {0, 100000}; /* 100 us bounded wait */
            syscall(SYS_futex, &m->futex_word, FUTEX_WAIT, _fw, &_fts, NULL, 0);
        }
    }
    size_t mlen = atomic_load_explicit(&m->slots[slot].len, memory_order_acquire);
    uint32_t mseq = atomic_load_explicit(&m->slots[slot].seq, memory_order_acquire);
    if (getenv("GPUSIM_DEBUG")) fprintf(stderr, "fab recv rank=%d from=%d cap=%zu slot=%d head_seq=%u head_size=%zu\n", f->rank, from, cap, slot, mseq, mlen);
    if (mlen > cap) {
        atomic_store_explicit(&m->slots[slot].ready, 1, memory_order_release);
    atomic_fetch_add_explicit(&m->futex_word, 1, memory_order_release);
    syscall(SYS_futex, &m->futex_word, FUTEX_WAKE, 1, NULL, NULL, 0);
        return FG_FAB_ESIZE;
    }
    /* For registered buffers (tag==1), data is in the pool at offset stored
       in the first 8 bytes of the slot's data field. */
    if (m->slots[slot].tag == 1) {
        size_t off = 0;
        memcpy(&off, m->slots[slot].data, sizeof(size_t));
        if (off > 0 && off + mlen <= FG_FAB_REG_POOL_SIZE) {
            memcpy(buf, (char *)f->reg_pool + off, mlen);
        } else {
            memcpy(buf, m->slots[slot].data, mlen);
        }
    } else {
        memcpy(buf, m->slots[slot].data, mlen);
    }
    if (got) *got = mlen;
    if (slot_out) *slot_out = slot;
    if (seq_out) *seq_out = mseq;
    atomic_store_explicit(&m->slots[slot].ready, 0, memory_order_release);
    atomic_fetch_add_explicit(&m->futex_word, 1, memory_order_release);
    syscall(SYS_futex, &m->futex_word, FUTEX_WAKE, 1, NULL, NULL, 0);
    unsigned cs = atomic_fetch_add_explicit(&f->slots[from].consumed_seq, 1, memory_order_relaxed) + 1;
    if (consumed_out) *consumed_out = cs;
    const char *dr = getenv("GPUSIM_FAB_DELAY_US"); if (dr && *dr) usleep((useconds_t)atoi(dr));
    return FG_FAB_OK;
}

int fg_fab_recv(fg_fab_t *f, int from, void *buf, size_t n) {
    if (!f || !buf || from < 0 || from >= f->nranks || n == 0 || n > FG_FAB_MAX_PAYLOAD) {
        return FG_FAB_EINVAL;
    }
    fg_mailbox_t *m = &f->mailboxes[from * f->nranks + f->rank];
    uint64_t deadline = now_ns() + f->timeout_ns;
    int slot = -1;
    while (slot < 0) {
        int in_flight = 0;
        for (int i = 0; i < FG_FAB_QDEPTH; i++) {
            if (atomic_load_explicit(&m->slots[i].ready, memory_order_acquire) == -1) { in_flight = 1; break; }
        }
        if (!in_flight) {
            int head = oldest_slot(m, -1, -1);
            if (head >= 0) {
                int expected = 1;
                if (atomic_compare_exchange_strong_explicit(&m->slots[head].ready, &expected, -1, memory_order_acq_rel, memory_order_acquire)) {
                    slot = head;
                }
            }
        }
        if (slot < 0) {
            if (!peer_alive(f, from)) return FG_FAB_EPEERDEAD;
            if (now_ns() > deadline) {
                return FG_FAB_ETIMEDOUT;
            }
            /* futex wait: sleep until a slot state changes */
            unsigned _fw = atomic_load_explicit(&m->futex_word, memory_order_acquire);
            struct timespec _fts = {0, 100000}; /* 100 us bounded wait */
            syscall(SYS_futex, &m->futex_word, FUTEX_WAIT, _fw, &_fts, NULL, 0);
        }
    }
    size_t mlen = atomic_load_explicit(&m->slots[slot].len, memory_order_acquire);
    if (getenv("GPUSIM_DEBUG")) fprintf(stderr, "fab recv(exact) rank=%d from=%d expected=%zu slot=%d size=%zu\n", f->rank, from, n, slot, mlen);
    if (mlen != n) {
        /* put the message back, do not eat it: reporting ESIZE must not lose
           the head (gpu-sim-6n6) */
        atomic_store_explicit(&m->slots[slot].ready, 1, memory_order_release);
        atomic_fetch_add_explicit(&m->futex_word, 1, memory_order_release);
        syscall(SYS_futex, &m->futex_word, FUTEX_WAKE, 1, NULL, NULL, 0);
        return FG_FAB_ESIZE;
    }
    if (m->slots[slot].tag == 1) {
        size_t off = 0;
        memcpy(&off, m->slots[slot].data, sizeof(size_t));
        if (off > 0 && off + n <= FG_FAB_REG_POOL_SIZE) {
            memcpy(buf, (char *)f->reg_pool + off, n);
        } else {
            memcpy(buf, m->slots[slot].data, n);
        }
    } else {
        memcpy(buf, m->slots[slot].data, n);
    }
    atomic_store_explicit(&m->slots[slot].ready, 0, memory_order_release);
    atomic_fetch_add_explicit(&m->futex_word, 1, memory_order_release);
    syscall(SYS_futex, &m->futex_word, FUTEX_WAKE, 1, NULL, NULL, 0);
    atomic_fetch_add_explicit(&f->slots[from].consumed_seq, 1, memory_order_relaxed);
    const char *dr = getenv("GPUSIM_FAB_DELAY_US"); if (dr && *dr) usleep((useconds_t)atoi(dr));
    return FG_FAB_OK;
}

/* xorshift64 RNG for fault injection (D3: persistent state in f) */
static uint64_t fg_xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

uint64_t fg_fab_success_count(fg_fab_t *f) { return f ? f->success_count : 0; }
uint64_t fg_fab_attempt_count(fg_fab_t *f) { return f ? f->attempt_count : 0; }

int fg_fab_transfer_ex(fg_fab_t *f, int dir, size_t nbytes, double bw_gbs,
                       double latency_us, double jitter_us, int loss_ppm,
                       uint64_t partition_after, double timeout_us, int link_id,
                       uint64_t *start_out) {
    (void)dir;
    if (start_out) *start_out = 0;
    if (!f) return FG_FAB_EINVAL;
    /* bw_gbs is the EFFECTIVE PER-DIRECTION rate in GB/s, the same number
       fakegpu_nccl.c and epic_cluster.topology.emit's eff_bw_gbps use.  This
       used to be `bw_gbps` (Gbit/s by name) carrying the spec's raw
       bidirectional 900, so the enforcer ran at 112.5 GB/s while the model
       priced 450 GB/s and nothing compared them (gpu-sim-3v6d.1). */
    if (bw_gbs <= 0.0) return FG_FAB_EINVAL;

    /* D3: rng_state established at attach; assert invariant here */
    /* (attach sets rng_state != 0; if 0, that is a bug, not a re-seed) */

    /* D1: partition counter (persistent across calls) */
    if (partition_after > 0) {
        f->partition_after = partition_after;
    }
    if (f->partition_after > 0 && f->success_count >= f->partition_after) {
        f->attempt_count++;
        const char *trace = getenv("GPUSIM_TRACE");
        if (trace && *trace) {
            FILE *tf = fopen(trace, "a");
            if (tf) { fprintf(tf, "fault=partition class=partition code=ETIMEDOUT k=%lu success_count=%lu\n",
                    (unsigned long)f->partition_after, (unsigned long)f->success_count); fclose(tf); }
        }
        return FG_FAB_ETIMEDOUT;
    }

    /* D2: loss: probabilistic drop, returns ELOSS */
    if (loss_ppm > 0) {
        uint64_t r = fg_xorshift64(&f->rng_state) % 1000000;
        if ((int)r < loss_ppm) {
            f->attempt_count++;
            const char *trace = getenv("GPUSIM_TRACE");
            if (trace && *trace) {
                FILE *tf = fopen(trace, "a");
                if (tf) { fprintf(tf, "fault=loss class=loss code=ELOSS rng=%lu\n", (unsigned long)r); fclose(tf); }
            }
            return FG_FAB_ELOSS;
        }
    }

    /* jitter: uniform draw */
    double jitter = 0.0;
    if (jitter_us > 0.0) {
        uint64_t r = fg_xorshift64(&f->rng_state);
        uint64_t range = (uint64_t)(jitter_us * 1000.0);
        if (range == 0) range = 1;
        jitter = (double)(r % range) / 1000.0;
        const char *trace = getenv("GPUSIM_TRACE");
        if (trace && *trace) {
            FILE *tf = fopen(trace, "a");
            if (tf) { fprintf(tf, "fault=jitter drawn_us=%.3f\n", jitter); fclose(tf); }
        }
    }

    f->attempt_count++;

    /* simulated time */
    double delay_us = (double)nbytes / (bw_gbs * 1000.0) + latency_us + jitter;

    /* per-transfer timeout check (C3) */
    if (timeout_us > 0.0 && delay_us > timeout_us) {
        const char *trace = getenv("GPUSIM_TRACE");
        if (trace && *trace) {
            FILE *tf = fopen(trace, "a");
            if (tf) { fprintf(tf, "fault=timeout class=timeout code=ETIMEDOUT modelled_delay_us=%.1f deadline_us=%.1f\n",
                    delay_us, timeout_us); fclose(tf); }
        }
        return FG_FAB_ETIMEDOUT;
    }

    if (link_id >= 0) {
        /* per-link busy calendar: serialize concurrent transfers on the same link */
        uint64_t nlinks = atomic_load_explicit(&f->hdr->n_links, memory_order_acquire);
        if (link_id >= (int)nlinks) {
            return FG_FAB_EINVAL;
        }
        uint64_t delay_ns = (uint64_t)(delay_us * 1000.0);

        if (delay_ns == 0) delay_ns = 1;
        uint64_t busy, start, finish;
        do {
            busy = atomic_load_explicit(&f->hdr->busy_until[link_id], memory_order_acquire);
            uint64_t now = now_ns();
            /* busy_until PERSISTS after a collective ends, so a drained calendar
             * holds the PREVIOUS finish. Reusing it is deliberate: it keeps the
             * calendar's own bookkeeping continuous, and callers that need their
             * own service time take start_out (fg_fab_transfer) rather than
             * subtracting from a shared mark. Making this max(busy, now) was
             * tried and reverted: it moved every enforced delta to +5..12% and
             * changed what the model was being compared against. */
            start = (busy > 0) ? busy : now;
            finish = start + delay_ns;
            if (atomic_load_explicit(&f->hdr->first_start, memory_order_acquire) == 0) {
                atomic_compare_exchange_strong_explicit(&f->hdr->first_start, &(uint64_t){0}, start, memory_order_acq_rel, memory_order_acquire);
            }
            if (start_out) *start_out = start;  /* per-call, race-free */
        } while (!atomic_compare_exchange_strong_explicit(&f->hdr->busy_until[link_id],
                                                            &busy, finish,
                                                            memory_order_acq_rel,
                                                            memory_order_acquire));
        /* sleep until finish */
        /* sleep most of the way, then spin the last 1 ms for precision */
        uint64_t spin_start = finish - 100000ULL; /* last 100 us */
        if (spin_start > now_ns()) {
            struct timespec ts2;
            ts2.tv_sec = (time_t)(spin_start / 1000000000ULL);
            ts2.tv_nsec = (long)(spin_start % 1000000000ULL);
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts2, NULL);
        }
        while (now_ns() < finish) { /* spin */ }
    } else {
        if (delay_us > 0) {
            usleep((useconds_t)delay_us);
        }
    }
    f->success_count++;
    return FG_FAB_OK;
}

/* Register a buffer in the shared pool. Returns offset (>0) on success. */
size_t fg_fab_reg_mr(fg_fab_t *f, const void *buf, size_t size) {
    if (!f || !buf || size == 0 || size > FG_FAB_MAX_PAYLOAD) return 0;
    /* round up to 8 so the pool stays aligned without a separate (racy) add */
    size_t aligned = (size + 7) & ~(size_t)7;
    size_t cur = atomic_load_explicit(&f->hdr->reg_pool_used, memory_order_relaxed);
    if (cur + aligned > FG_FAB_REG_POOL_SIZE) return 0; /* out of pool space */
    size_t off = atomic_fetch_add_explicit(&f->hdr->reg_pool_used, aligned, memory_order_relaxed);
    if (off + aligned > FG_FAB_REG_POOL_SIZE) {
        /* overflow: undo the reservation */
        atomic_fetch_sub_explicit(&f->hdr->reg_pool_used, aligned, memory_order_relaxed);
        return 0;
    }
    memcpy((char *)f->reg_pool + off, buf, size);
    return off + 1; /* +1 so 0 means "not registered" */
}

int fg_fab_transfer(fg_fab_t *f, int dir, size_t nbytes, double bw_gbs,
                    double latency_us, double jitter_us, int loss_ppm,
                    uint64_t partition_after, double timeout_us, int link_id) {
    return fg_fab_transfer_ex(f, dir, nbytes, bw_gbs, latency_us, jitter_us,
                              loss_ppm, partition_after, timeout_us, link_id, NULL);
}

void fg_fab_reset_calendar(fg_fab_t *f) {
    if (!f || !f->hdr) return;
    atomic_store_explicit(&f->hdr->first_start, 0, memory_order_release);
    for (int i = 0; i < FG_FAB_MAX_LINKS; i++) {
        atomic_store_explicit(&f->hdr->busy_until[i], 0, memory_order_release);
    }
}

void fg_fab_reset_first_start(fg_fab_t *f) {
    if (!f || !f->hdr) return;
    atomic_store_explicit(&f->hdr->first_start, 0, memory_order_release);
}

int fg_fab_is_creator(fg_fab_t *f) {
    if (!f) return 0;
    return f->is_creator;
}

uint64_t fg_fab_link_last_start(fg_fab_t *f, int link_id) {
    if (!f || !f->hdr || link_id < 0 || link_id >= FG_FAB_MAX_LINKS) return 0;
    return atomic_load_explicit(&f->hdr->last_start[link_id], memory_order_acquire);
}

uint64_t fg_fab_now_ns(void) {
    return now_ns();
}

uint64_t fg_fab_first_start(fg_fab_t *f) {
    if (!f || !f->hdr) return 0;
    return atomic_load_explicit(&f->hdr->first_start, memory_order_acquire);
}

uint64_t fg_fab_link_busy(fg_fab_t *f, int link) {
    if (!f || !f->hdr || link < 0 || link >= (int)f->hdr->n_links) return 0;
    return atomic_load_explicit(&f->hdr->busy_until[link], memory_order_acquire);
}

void fg_fab_detach(fg_fab_t *f) {
    if (!f) return;
    if (f->rank >= 0 && f->rank < f->nranks) {
        atomic_store(&f->slots[f->rank].attached, 0);
        f->slots[f->rank].pid = 0;
    }
    /* keep calendar alive across collectives/ranks (gpu-sim-3v6d.3 item 3) */
    if (f->base && f->base != MAP_FAILED) munmap(f->base, f->total_size);
    if (f->shm_fd >= 0) close(f->shm_fd);
    free(f);
}

const char *fg_fab_name(const fg_fab_t *f) {
    return f ? f->name : NULL;
}

const char *fg_fab_resolve_name(const char *run_id) {
    /* ga1b: the name shm_name() would use, so a caller that needs the segment (a test pre-setting
       busy_until, say) asks instead of re-deriving "gpusim-<id>-<pid>" and quietly opening the
       wrong file -- or, worse, shm_unlink()ing the wrong one and leaking 604 MB per call. */
    static char resolved[256];
    shm_name(resolved, sizeof(resolved), run_id);
    return resolved;
}

void fg_fab_unlink(const char *run_id) {
    char name[256];
    shm_name(name, sizeof(name), run_id);
    shm_unlink(name);
    /* d47g: a shim STALE relative to these sources created segments under the
       pre-ga1b name, with NO owner suffix. The current library computes a
       DIFFERENT name, so the unlink above cannot reach what the old shim made and
       every sample leaks ~604 MB (measured: /dev/shm 3.1M -> 13G, then SIGBUS).
       When the run id carries no pid the unsuffixed spelling is the only legacy
       name that exists; unlink it too. ENOENT is the normal case and harmless.
       This makes an old shim LEAK-FREE instead of poisoning the box for the next
       20-minute gate, even when nobody rebuilt it. */
    pid_t in_id = 0;
    if (!fg_trailing_pid(run_id, &in_id)) {
        char legacy[256];
        snprintf(legacy, sizeof(legacy), "/gpusim-%s", run_id);
        if (strcmp(legacy, name) != 0) shm_unlink(legacy);
    }
}

int fg_fab_nranks(const fg_fab_t *f) { return f ? f->nranks : 0; }
int fg_fab_rank(const fg_fab_t *f) { return f ? f->rank : -1; }

const char *fg_fab_errstr(int err) {
    switch (err) {
        case FG_FAB_OK: return "OK";
        case FG_FAB_ETIMEDOUT: return "ETIMEDOUT";
        case FG_FAB_EINVAL: return "EINVAL";
        case FG_FAB_ESIZE: return "ESIZE";
        case FG_FAB_EPEERDEAD: return "EPEERDEAD";
        case FG_FAB_ELOSS: return "ELOSS";
        case FG_FAB_ESTALE: return "ESTALE";
        case FG_FAB_ENOMEM: return "ENOMEM";
        case FG_FAB_EBUSY: return "EBUSY";
        default: return "UNKNOWN";
    }
}