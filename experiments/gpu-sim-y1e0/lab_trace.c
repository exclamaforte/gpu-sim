/* y1e0: LD_PRELOAD shim that records every removal/rename of a path whose
 * name mentions "lab-gate", with the calling pid and its cmdline. The gate
 * scratch root (/var/tmp/lab-gate) is deleted at a suite's end and no visible
 * process ever owns the removal, so the caller must be caught in-process.
 *
 * Only paths containing "lab-gate" are logged (the root, its sandboxes, and
 * lab-gate-* legacy dirs), so the log stays tiny even for a 5500-test suite.
 *
 * Build: gcc -shared -fPIC -O2 -o lab_trace.so lab_trace.c -ldl
 * Use:   LD_PRELOAD=/abs/lab_trace.so LAB_TRACE_FILE=/abs/trace.log <cmd>
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int (*real_rmdir)(const char *);
static int (*real_unlinkat)(int, const char *, int);
static int (*real_unlink)(const char *);
static int (*real_rename)(const char *, const char *);

static int interesting(const char *p) {
    return p && strstr(p, "lab-gate") != NULL;
}

static void logline(const char *fn, const char *a, const char *b) {
    const char *path = getenv("LAB_TRACE_FILE");
    if (!path) return;
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return;
    char cmd[220] = "";
    int cfd = open("/proc/self/cmdline", O_RDONLY);
    if (cfd >= 0) {
        ssize_t n = read(cfd, cmd, sizeof cmd - 1);
        if (n > 0) {
            cmd[n] = 0;
            for (ssize_t i = 0; i < n; i++) if (cmd[i] == 0) cmd[i] = ' ';
        }
        close(cfd);
    }
    char buf[4600];
    int n = snprintf(buf, sizeof buf, "pid=%d fn=%s path=%s%s%s cmd=%s\n",
                     (int)getpid(), fn, a ? a : "(null)",
                     b ? " -> " : "", b ? b : "", cmd);
    if (n > 0) {
        ssize_t w = write(fd, buf, (size_t)(n < (int)sizeof buf ? n : (int)sizeof buf));
        (void)w;
    }
    close(fd);
}

int rmdir(const char *p) {
    if (!real_rmdir) real_rmdir = dlsym(RTLD_NEXT, "rmdir");
    if (interesting(p)) logline("rmdir", p, NULL);
    return real_rmdir(p);
}

int unlink(const char *p) {
    if (!real_unlink) real_unlink = dlsym(RTLD_NEXT, "unlink");
    if (interesting(p)) logline("unlink", p, NULL);
    return real_unlink(p);
}

int unlinkat(int dirfd, const char *p, int flags) {
    if (!real_unlinkat) real_unlinkat = dlsym(RTLD_NEXT, "unlinkat");
    if (interesting(p)) logline((flags & AT_REMOVEDIR) ? "unlinkat-DIR" : "unlinkat", p, NULL);
    return real_unlinkat(dirfd, p, flags);
}

int rename(const char *a, const char *b) {
    if (!real_rename) real_rename = dlsym(RTLD_NEXT, "rename");
    if (interesting(a) || interesting(b)) logline("rename", a, b);
    return real_rename(a, b);
}
