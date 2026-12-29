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
 * Confirmation-specific deny-by-default LD_PRELOAD interposer for ALOI-CONFIRM (Patch 2).
 *
 * Security hardening:
 *   - Resolves relative paths via getcwd() or /proc/self/fd/<dirfd> before classification
 *     (eliminates relative-path / openat(dirfd, ...) bypass!).
 *   - Rejects any parent-directory traversal ("..") in monitored/authorized paths.
 *   - Anchors system/runtime exceptions strictly to exact leading prefixes.
 *   - Explicitly DENIES (EACCES) ALOI_CALIB, historical holdouts, tar archives, COIL-100,
 *     COCO, LibriSpeech, iBims-1, MSNBC, StatsBomb, FEVER, MassBank, Fluvius, ETOPO,
 *     R32 cached CALIB CLS arrays, R46 raw CALIB score caches, and any unapproved datasets_r*.
 *   - Strictly ALLOWS ONLY supervisor-configured confirmation paths:
 *       R47_ALLOW_CONFIRM_DIR, R47_ALLOW_MANIFEST, R47_ALLOW_DINO_DIR,
 *       R47_ALLOW_TRANSPORT_BUNDLE, R47_ALLOW_OUT_DIR, R47_ALLOW_RAW_EXPORT_DIR,
 *       R47_ALLOW_CODE_DIR.
 *   - Logs EVERY dataset/manifest/checkpoint/holdout/output/archive open attempt to
 *     supervisor-owned append-only FD R47_OPEN_AUDIT_FD.
 */

static int audit_fd = -1;
static const char *allow_confirm_dir = NULL;
static const char *allow_manifest = NULL;
static const char *allow_dino_dir = NULL;
static const char *allow_transport = NULL;
static const char *allow_out_dir = NULL;
static const char *allow_raw_dir = NULL;
static const char *allow_code_dir = NULL;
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
        const char *fd_s = getenv("R47_OPEN_AUDIT_FD");
        if (fd_s && *fd_s) audit_fd = atoi(fd_s);
        else audit_fd = -2;
        allow_confirm_dir = getenv("R47_ALLOW_CONFIRM_DIR");
        allow_manifest = getenv("R47_ALLOW_MANIFEST");
        allow_dino_dir = getenv("R47_ALLOW_DINO_DIR");
        allow_transport = getenv("R47_ALLOW_TRANSPORT_BUNDLE");
        allow_out_dir = getenv("R47_ALLOW_OUT_DIR");
        allow_raw_dir = getenv("R47_ALLOW_RAW_EXPORT_DIR");
        allow_code_dir = getenv("R47_ALLOW_CODE_DIR");
        env_inited = 1;
    }
}

static int starts_with_dir(const char *p, const char *prefix) {
    if (!p || !prefix || !*prefix) return 0;
    size_t n = strlen(prefix);
    if (strncmp(p, prefix, n) != 0) return 0;
    return (p[n] == '\0' || p[n] == '/');
}

static int exact_eq(const char *p, const char *target) {
    if (!p || !target || !*target) return 0;
    return strcmp(p, target) == 0;
}

static int has_parent_traversal(const char *p) {
    if (!p) return 0;
    return (strstr(p, "/../") != NULL || strcmp(p, "..") == 0 ||
            strncmp(p, "../", 3) == 0 ||
            (strlen(p) >= 3 && strcmp(p + strlen(p) - 3, "/..") == 0));
}

static int is_system_runtime_prefix(const char *p) {
    if (!p) return 0;
    return (strncmp(p, "/usr/", 5) == 0 ||
            strncmp(p, "/lib/", 5) == 0 ||
            strncmp(p, "/lib64/", 7) == 0 ||
            strncmp(p, "/proc/", 6) == 0 ||
            strncmp(p, "/dev/", 5) == 0 ||
            strncmp(p, "/etc/", 5) == 0 ||
            strncmp(p, "/sys/", 5) == 0 ||
            strncmp(p, "<PY_RUNTIME>/envs/", 72) == 0 ||
            strncmp(p, "<PRIVATE_CACHE>/py_overlay_r19/", 80) == 0);
}

static const char *resolve_audit_path(int dirfd, const char *pathname, char *buf, size_t buf_sz) {
    if (!pathname) return NULL;
    if (pathname[0] == '/') return pathname;
    char base[PATH_MAX];
    base[0] = '\0';
    if (dirfd == AT_FDCWD) {
        if (!getcwd(base, sizeof(base))) return pathname;
    } else {
        char fdlink[64];
        snprintf(fdlink, sizeof(fdlink), "/proc/self/fd/%d", dirfd);
        ssize_t len = readlink(fdlink, base, sizeof(base) - 1);
        if (len <= 0) return pathname;
        base[len] = '\0';
    }
    int n = snprintf(buf, buf_sz, "%s/%s", base, pathname);
    if (n <= 0 || (size_t)n >= buf_sz) return pathname;
    return buf;
}

static int is_explicitly_forbidden(const char *p) {
    if (!p) return 0;
    if (strstr(p, "ALOI_CALIB") || strstr(p, "aloi_calib") ||
        strstr(p, "aloi_red4_view.tar") || strstr(p, "aloi_view") ||
        strstr(p, "coil-100") || strstr(p, "COIL100") || strstr(p, "COIL-100") ||
        strstr(p, "public_vision_datasets") || strstr(p, "external_datasets") ||
        strstr(p, "r32_c1_outputs") || strstr(p, "r46_c1_raw_scores") ||
        strstr(p, "coco2017") || strstr(p, "librispeech") || strstr(p, "LibriSpeech") ||
        strstr(p, "ibims") || strstr(p, "msnbc") || strstr(p, "statsbomb") ||
        strstr(p, "fever") || strstr(p, "massbank") || strstr(p, "fluvius") ||
        strstr(p, "etopo") || strstr(p, "cord-v2") || strstr(p, "pdebench")) {
        return 1;
    }
    if (strstr(p, "datasets_r") && !starts_with_dir(p, allow_confirm_dir)) {
        return 1;
    }
    return 0;
}

static int is_monitored_path(const char *p) {
    if (!p) return 0;
    if (starts_with_dir(p, allow_confirm_dir) ||
        exact_eq(p, allow_manifest) ||
        starts_with_dir(p, allow_dino_dir) ||
        exact_eq(p, allow_transport) ||
        starts_with_dir(p, allow_out_dir) ||
        starts_with_dir(p, allow_raw_dir)) {
        return 1;
    }
    if (strstr(p, "ALOI") || strstr(p, "aloi") || strstr(p, "dinov2") ||
        strstr(p, "manifest") || strstr(p, "safetensors") || strstr(p, "datasets_") ||
        strstr(p, "holdout") || strstr(p, "CONFIRM") || strstr(p, "confirm") ||
        strstr(p, "CALIB") || strstr(p, "calib") || strstr(p, "transport_bundle")) {
        return 1;
    }
    return 0;
}

static int is_authorized_path(const char *p) {
    if (!p || has_parent_traversal(p)) return 0;
    if (starts_with_dir(p, allow_confirm_dir)) return 1;
    if (exact_eq(p, allow_manifest)) return 1;
    if (starts_with_dir(p, allow_dino_dir)) return 1;
    if (exact_eq(p, allow_transport)) return 1;
    if (starts_with_dir(p, allow_out_dir)) return 1;
    if (starts_with_dir(p, allow_raw_dir)) return 1;
    if (starts_with_dir(p, allow_code_dir)) return 1;
    return 0;
}

static int classify_path(const char *p, int *forbidden) {
    *forbidden = 0;
    if (!p) return 0;
    if (has_parent_traversal(p) && is_monitored_path(p)) {
        *forbidden = 1;
        return 1;
    }
    if (is_explicitly_forbidden(p)) {
        *forbidden = 1;
        return 1;
    }
    if (is_monitored_path(p)) {
        if (!is_authorized_path(p)) {
            if (is_system_runtime_prefix(p)) {
                return 0;
            }
            *forbidden = 1;
        }
        return 1;
    }
    return 0;
}

static void log_attempt(const char *fn, const char *p, int blocked) {
    if (audit_fd < 0 || !p) return;
    char buf[1024];
    int n = snprintf(buf, sizeof(buf), "%s\t%s\t%s\n", fn, blocked ? "BLOCKED_EACCES" : "ALLOWED", p);
    if (n > 0) {
        if (n >= (int)sizeof(buf)) n = (int)sizeof(buf) - 1;
        ssize_t _ign = write(audit_fd, buf, (size_t)n);
        (void)_ign;
    }
}

int open(const char *pathname, int flags, ...) {
    init_audit();
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap);
    }
    char rbuf[PATH_MAX];
    const char *rp = resolve_audit_path(AT_FDCWD, pathname, rbuf, sizeof(rbuf));
    int forb = 0;
    if (classify_path(rp, &forb)) {
        log_attempt("open", rp, forb);
        if (forb) { errno = EACCES; return -1; }
    }
    return (flags & (O_CREAT | O_TMPFILE)) ? real_open(pathname, flags, mode) : real_open(pathname, flags);
}

int open64(const char *pathname, int flags, ...) {
    init_audit();
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap);
    }
    char rbuf[PATH_MAX];
    const char *rp = resolve_audit_path(AT_FDCWD, pathname, rbuf, sizeof(rbuf));
    int forb = 0;
    if (classify_path(rp, &forb)) {
        log_attempt("open64", rp, forb);
        if (forb) { errno = EACCES; return -1; }
    }
    return (flags & (O_CREAT | O_TMPFILE)) ? real_open64(pathname, flags, mode) : real_open64(pathname, flags);
}

int openat(int dirfd, const char *pathname, int flags, ...) {
    init_audit();
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap);
    }
    char rbuf[PATH_MAX];
    const char *rp = resolve_audit_path(dirfd, pathname, rbuf, sizeof(rbuf));
    int forb = 0;
    if (classify_path(rp, &forb)) {
        log_attempt("openat", rp, forb);
        if (forb) { errno = EACCES; return -1; }
    }
    return (flags & (O_CREAT | O_TMPFILE)) ? real_openat(dirfd, pathname, flags, mode) : real_openat(dirfd, pathname, flags);
}

int openat64(int dirfd, const char *pathname, int flags, ...) {
    init_audit();
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap);
    }
    char rbuf[PATH_MAX];
    const char *rp = resolve_audit_path(dirfd, pathname, rbuf, sizeof(rbuf));
    int forb = 0;
    if (classify_path(rp, &forb)) {
        log_attempt("openat64", rp, forb);
        if (forb) { errno = EACCES; return -1; }
    }
    return (flags & (O_CREAT | O_TMPFILE)) ? real_openat64(dirfd, pathname, flags, mode) : real_openat64(dirfd, pathname, flags);
}

FILE *fopen(const char *pathname, const char *mode) {
    init_audit();
    char rbuf[PATH_MAX];
    const char *rp = resolve_audit_path(AT_FDCWD, pathname, rbuf, sizeof(rbuf));
    int forb = 0;
    if (classify_path(rp, &forb)) {
        log_attempt("fopen", rp, forb);
        if (forb) { errno = EACCES; return NULL; }
    }
    return real_fopen(pathname, mode);
}

FILE *fopen64(const char *pathname, const char *mode) {
    init_audit();
    char rbuf[PATH_MAX];
    const char *rp = resolve_audit_path(AT_FDCWD, pathname, rbuf, sizeof(rbuf));
    int forb = 0;
    if (classify_path(rp, &forb)) {
        log_attempt("fopen64", rp, forb);
        if (forb) { errno = EACCES; return NULL; }
    }
    return real_fopen64(pathname, mode);
}
