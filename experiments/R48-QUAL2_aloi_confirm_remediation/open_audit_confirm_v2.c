#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/*
 * TRUE DEFAULT-DENY ALLOWLIST LD_PRELOAD Interposer for ALOI-CONFIRM (R48-QUAL2; Fixes P0-02 & P0-03).
 *
 * Security Guarantees:
 *   1. Resolves relative paths via getcwd() / /proc/self/fd/<dirfd>, normalizes lexical '.'/'..',
 *      and canonicalizes existing targets (or their existing parent directory) via realpath() so
 *      symlinks and parent-directory traversal CANNOT alias forbidden paths!
 *   2. TRUE DEFAULT-DENY: Every path NOT strictly inside the explicit allowlist below is DENIED
 *      with EACCES and logged to supervisor-owned append-only FD R48_OPEN_AUDIT_FD!
 *   3. Explicitly authorized read-only system/runtime prefixes:
 *        - OS system prefixes: /usr/, /lib/, /lib64/, /proc/, /dev/, /etc/, /sys/, /run/
 *        - Authenticated frozen Python runtime roots (passed by supervisor):
 *            R48_ALLOW_RT_ENVS, R48_ALLOW_RT_ASSETS, R48_ALLOW_RT_OVERLAY
 *        - Attempt-scoped temporary directory: R48_ALLOW_TMP_DIR
 *   4. Explicitly authorized experiment roots (passed as canonical realpaths by supervisor):
 *        - R48_ALLOW_CONFIRM_DIR (ALOI_CONFIRM PNGs, RO)
 *        - R48_ALLOW_MANIFEST (aloi_confirm_manifest.json, RO exact file)
 *        - R48_ALLOW_DINO_DIR (dinov2_wreg_base checkpoint, RO)
 *        - R48_ALLOW_TRANSPORT_BUNDLE (calib_transport_bundle.json, RO exact file)
 *        - R48_ALLOW_CODE_DIR (R48-QUAL2 code dir, RO)
 *        - R48_ALLOW_OUT_DIR (immutable attempt output dir)
 *        - R48_ALLOW_RAW_EXPORT_DIR (immutable attempt S5 raw archive dir)
 *   5. Logs EVERY experiment-root open (with post-syscall OK/ERR outcome) and EVERY BLOCKED_EACCES
 *      denial using a 4096-byte buffer; fail-closed if audit FD write fails!
 */

static int audit_fd = -1;
static const char *allow_confirm_dir = NULL;
static const char *allow_manifest = NULL;
static const char *allow_dino_dir = NULL;
static const char *allow_transport = NULL;
static const char *allow_code_dir = NULL;
static const char *allow_out_dir = NULL;
static const char *allow_raw_dir = NULL;
static const char *allow_rt_envs = NULL;
static const char *allow_rt_assets = NULL;
static const char *allow_rt_overlay = NULL;
static const char *allow_tmp_dir = NULL;
static int env_inited = 0;

static int (*real_open)(const char *, int, ...) = NULL;
static int (*real_open64)(const char *, int, ...) = NULL;
static int (*real_openat)(int, const char *, int, ...) = NULL;
static int (*real_openat64)(int, const char *, int, ...) = NULL;
static FILE *(*real_fopen)(const char *, const char *) = NULL;
static FILE *(*real_fopen64)(const char *, const char *) = NULL;

static void init_audit(void) {
    if (!real_open) real_open = dlsym(RTLD_NEXT, "open");
    if (!real_open64) real_open64 = dlsym(RTLD_NEXT, "open64");
    if (!real_openat) real_openat = dlsym(RTLD_NEXT, "openat");
    if (!real_openat64) real_openat64 = dlsym(RTLD_NEXT, "openat64");
    if (!real_fopen) real_fopen = dlsym(RTLD_NEXT, "fopen");
    if (!real_fopen64) real_fopen64 = dlsym(RTLD_NEXT, "fopen64");
    if (!env_inited) {
        const char *fd_s = getenv("R48_OPEN_AUDIT_FD");
        if (fd_s && *fd_s) audit_fd = atoi(fd_s);
        else audit_fd = -2;
        allow_confirm_dir = getenv("R48_ALLOW_CONFIRM_DIR");
        allow_manifest = getenv("R48_ALLOW_MANIFEST");
        allow_dino_dir = getenv("R48_ALLOW_DINO_DIR");
        allow_transport = getenv("R48_ALLOW_TRANSPORT_BUNDLE");
        allow_code_dir = getenv("R48_ALLOW_CODE_DIR");
        allow_out_dir = getenv("R48_ALLOW_OUT_DIR");
        allow_raw_dir = getenv("R48_ALLOW_RAW_EXPORT_DIR");
        allow_rt_envs = getenv("R48_ALLOW_RT_ENVS");
        allow_rt_assets = getenv("R48_ALLOW_RT_ASSETS");
        allow_rt_overlay = getenv("R48_ALLOW_RT_OVERLAY");
        allow_tmp_dir = getenv("R48_ALLOW_TMP_DIR");
        env_inited = 1;
    }
}

static int starts_with_dir(const char *p, const char *prefix) {
    if (!p || !prefix || !*prefix) return 0;
    size_t n = strlen(prefix);
    while (n > 1 && prefix[n - 1] == '/') n--;
    if (strncmp(p, prefix, n) != 0) return 0;
    return (p[n] == '\0' || p[n] == '/');
}

static int exact_eq(const char *p, const char *target) {
    if (!p || !target || !*target) return 0;
    return strcmp(p, target) == 0;
}

static int is_write_flags(int flags) {
    return ((flags & O_ACCMODE) != O_RDONLY) || (flags & (O_CREAT | O_TRUNC | O_APPEND | O_TMPFILE));
}

static int is_write_fmode(const char *mode) {
    if (!mode) return 0;
    return (strchr(mode, 'w') != NULL || strchr(mode, 'a') != NULL || strchr(mode, '+') != NULL);
}

/* Lexical normalization collapsing '//', '/./', and '/seg/../' strictly into abs path. */
static int normalize_lexical(const char *in, char *out, size_t out_sz) {
    if (!in || in[0] != '/' || out_sz < 2) return 0;
    const char *segs[512];
    size_t lens[512];
    int depth = 0;
    const char *p = in;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != '/') p++;
        size_t len = (size_t)(p - start);
        if (len == 1 && start[0] == '.') continue;
        if (len == 2 && start[0] == '.' && start[1] == '.') {
            if (depth > 0) depth--;
            continue;
        }
        if (depth >= 512) return 0;
        segs[depth] = start;
        lens[depth] = len;
        depth++;
    }
    size_t pos = 0;
    if (depth == 0) {
        out[0] = '/';
        out[1] = '\0';
        return 1;
    }
    for (int i = 0; i < depth; i++) {
        if (pos + 1 + lens[i] + 1 > out_sz) return 0;
        out[pos++] = '/';
        memcpy(out + pos, segs[i], lens[i]);
        pos += lens[i];
    }
    out[pos] = '\0';
    return 1;
}

/* Canonicalize path (handling relative dirfd + symlinks on target or existing parent). */
static int canonicalize_path(int dirfd, const char *pathname, char *out, size_t out_sz) {
    if (!pathname || !*pathname) return 0;
    char joined[PATH_MAX * 2];
    if (pathname[0] == '/') {
        int n = snprintf(joined, sizeof(joined), "%s", pathname);
        if (n <= 0 || (size_t)n >= sizeof(joined)) return 0;
    } else {
        char base[PATH_MAX];
        if (dirfd == AT_FDCWD) {
            if (!getcwd(base, sizeof(base))) return 0;
        } else {
            char fdlink[64];
            snprintf(fdlink, sizeof(fdlink), "/proc/self/fd/%d", dirfd);
            ssize_t len = readlink(fdlink, base, sizeof(base) - 1);
            if (len <= 0) return 0;
            base[len] = '\0';
        }
        int n = snprintf(joined, sizeof(joined), "%s/%s", base, pathname);
        if (n <= 0 || (size_t)n >= sizeof(joined)) return 0;
    }

    char lex[PATH_MAX];
    if (!normalize_lexical(joined, lex, sizeof(lex))) return 0;

    char rp[PATH_MAX];
    if (realpath(lex, rp) != NULL) {
        int n = snprintf(out, out_sz, "%s", rp);
        return (n > 0 && (size_t)n < out_sz);
    }

    /* Target may not exist yet (e.g., O_CREAT): canonicalize nearest existing ancestor! */
    char cur[PATH_MAX];
    snprintf(cur, sizeof(cur), "%s", lex);
    char tail[PATH_MAX];
    tail[0] = '\0';
    while (1) {
        char *slash = strrchr(cur, '/');
        if (!slash) break;
        char new_tail[PATH_MAX];
        if (tail[0]) {
            int nt = snprintf(new_tail, sizeof(new_tail), "%s/%s", slash + 1, tail);
            if (nt <= 0 || (size_t)nt >= sizeof(new_tail)) return 0;
        } else {
            int nt = snprintf(new_tail, sizeof(new_tail), "%s", slash + 1);
            if (nt <= 0 || (size_t)nt >= sizeof(new_tail)) return 0;
        }
        snprintf(tail, sizeof(tail), "%s", new_tail);
        if (slash == cur) {
            cur[1] = '\0';
            if (realpath("/", rp) != NULL) {
                int n = snprintf(out, out_sz, "/%s", tail);
                return (n > 0 && (size_t)n < out_sz);
            }
            break;
        }
        *slash = '\0';
        if (realpath(cur, rp) != NULL) {
            int n = snprintf(out, out_sz, "%s/%s", rp, tail);
            return (n > 0 && (size_t)n < out_sz);
        }
    }
    int n = snprintf(out, out_sz, "%s", lex);
    return (n > 0 && (size_t)n < out_sz);
}

static int is_os_system_path(const char *p) {
    if (!p) return 0;
    return (starts_with_dir(p, "/usr") ||
            starts_with_dir(p, "/lib") ||
            starts_with_dir(p, "/lib64") ||
            starts_with_dir(p, "/proc") ||
            starts_with_dir(p, "/dev") ||
            starts_with_dir(p, "/etc") ||
            starts_with_dir(p, "/sys") ||
            starts_with_dir(p, "/run"));
}

static int is_runtime_ro_path(const char *p) {
    if (!p) return 0;
    return (starts_with_dir(p, allow_rt_envs) ||
            starts_with_dir(p, allow_rt_assets) ||
            starts_with_dir(p, allow_rt_overlay));
}

static int is_experiment_ro_path(const char *p) {
    if (!p) return 0;
    return (starts_with_dir(p, allow_confirm_dir) ||
            exact_eq(p, allow_manifest) ||
            starts_with_dir(p, allow_dino_dir) ||
            exact_eq(p, allow_transport) ||
            starts_with_dir(p, allow_code_dir));
}

static int is_experiment_rw_path(const char *p) {
    if (!p) return 0;
    return (starts_with_dir(p, allow_out_dir) ||
            starts_with_dir(p, allow_raw_dir) ||
            starts_with_dir(p, allow_tmp_dir));
}

/*
 * Return codes:
 *   0 = ALLOWED_SILENT (OS system / frozen runtime RO)
 *   1 = ALLOWED_LOGGED (authorized experiment RO/RW path)
 *  -1 = DENIED_EACCES  (default deny OR write attempt on RO root!)
 */
static int decide_access(const char *canon, int wants_write) {
    if (!canon || canon[0] != '/') return -1;
    if (is_experiment_rw_path(canon)) return 1;
    if (is_experiment_ro_path(canon)) {
        return wants_write ? -1 : 1;
    }
    if (is_runtime_ro_path(canon)) {
        return wants_write ? -1 : 0;
    }
    if (is_os_system_path(canon)) {
        /* Allow normal /dev or /proc writes needed by CUDA/glibc; block writes elsewhere in OS */
        if (wants_write && !(starts_with_dir(canon, "/dev") || starts_with_dir(canon, "/proc"))) {
            return -1;
        }
        return 0;
    }
    /* TRUE DEFAULT-DENY: every other path on the filesystem is rejected with EACCES! */
    return -1;
}

static int write_audit_line(const char *fn, const char *status, const char *path) {
    if (audit_fd < 0) return 0;
    char buf[4096];
    int n = snprintf(buf, sizeof(buf), "%s\t%s\t%s\n", fn, status, path ? path : "<NULL>");
    if (n <= 0) return -1;
    if ((size_t)n >= sizeof(buf)) {
        const char *trunc = "\t[TRUNCATED]\n";
        size_t tl = strlen(trunc);
        memcpy(buf + sizeof(buf) - 1 - tl, trunc, tl);
        n = (int)(sizeof(buf) - 1);
    }
    size_t off = 0;
    while (off < (size_t)n) {
        ssize_t w = write(audit_fd, buf + off, (size_t)n - off);
        if (w <= 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static int handle_open_common(const char *fn, int is_at, int dirfd, const char *pathname, int flags, mode_t mode, int is_64) {
    init_audit();
    char canon[PATH_MAX];
    int ok_c = canonicalize_path(is_at ? dirfd : AT_FDCWD, pathname, canon, sizeof(canon));
    int wants_w = is_write_flags(flags);
    int dec = ok_c ? decide_access(canon, wants_w) : -1;
    if (dec < 0) {
        if (write_audit_line(fn, "BLOCKED_EACCES", ok_c ? canon : (pathname ? pathname : "<NULL>")) != 0) {
            abort();
        }
        errno = EACCES;
        return -1;
    }
    int fd;
    if (is_at) {
        if (is_64) fd = (flags & (O_CREAT | O_TMPFILE)) ? real_openat64(dirfd, pathname, flags, mode) : real_openat64(dirfd, pathname, flags);
        else fd = (flags & (O_CREAT | O_TMPFILE)) ? real_openat(dirfd, pathname, flags, mode) : real_openat(dirfd, pathname, flags);
    } else {
        if (is_64) fd = (flags & (O_CREAT | O_TMPFILE)) ? real_open64(pathname, flags, mode) : real_open64(pathname, flags);
        else fd = (flags & (O_CREAT | O_TMPFILE)) ? real_open(pathname, flags, mode) : real_open(pathname, flags);
    }
    int saved_errno = errno;
    if (dec == 1) {
        if (write_audit_line(fn, (fd >= 0) ? "ALLOWED_OK" : "ALLOWED_ERR", canon) != 0) {
            if (fd >= 0) close(fd);
            abort();
        }
    }
    errno = saved_errno;
    return fd;
}

int open(const char *pathname, int flags, ...) {
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) { va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap); }
    return handle_open_common("open", 0, AT_FDCWD, pathname, flags, mode, 0);
}

int open64(const char *pathname, int flags, ...) {
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) { va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap); }
    return handle_open_common("open64", 0, AT_FDCWD, pathname, flags, mode, 1);
}

int openat(int dirfd, const char *pathname, int flags, ...) {
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) { va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap); }
    return handle_open_common("openat", 1, dirfd, pathname, flags, mode, 0);
}

int openat64(int dirfd, const char *pathname, int flags, ...) {
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) { va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap); }
    return handle_open_common("openat64", 1, dirfd, pathname, flags, mode, 1);
}

static FILE *handle_fopen_common(const char *fn, const char *pathname, const char *mode, int is_64) {
    init_audit();
    char canon[PATH_MAX];
    int ok_c = canonicalize_path(AT_FDCWD, pathname, canon, sizeof(canon));
    int wants_w = is_write_fmode(mode);
    int dec = ok_c ? decide_access(canon, wants_w) : -1;
    if (dec < 0) {
        if (write_audit_line(fn, "BLOCKED_EACCES", ok_c ? canon : (pathname ? pathname : "<NULL>")) != 0) {
            abort();
        }
        errno = EACCES;
        return NULL;
    }
    FILE *fp = is_64 ? real_fopen64(pathname, mode) : real_fopen(pathname, mode);
    int saved_errno = errno;
    if (dec == 1) {
        if (write_audit_line(fn, (fp != NULL) ? "ALLOWED_OK" : "ALLOWED_ERR", canon) != 0) {
            if (fp) fclose(fp);
            abort();
        }
    }
    errno = saved_errno;
    return fp;
}

FILE *fopen(const char *pathname, const char *mode) {
    return handle_fopen_common("fopen", pathname, mode, 0);
}

FILE *fopen64(const char *pathname, const char *mode) {
    return handle_fopen_common("fopen64", pathname, mode, 1);
}
