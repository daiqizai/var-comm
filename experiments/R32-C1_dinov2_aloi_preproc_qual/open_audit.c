#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int audit_fd = -1;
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
    if (audit_fd == -1) {
        const char *fd_s = getenv("R32_OPEN_AUDIT_FD");
        if (fd_s && *fd_s) audit_fd = atoi(fd_s);
        else audit_fd = -2;
    }
}

static int classify_path(const char *p, int *forbidden) {
    *forbidden = 0;
    if (!p) return 0;
    /* Hard deny any forbidden dataset/holdout/archive/confirm path */
    if (strstr(p, "ALOI_CONFIRM") || strstr(p, "aloi_confirm") ||
        strstr(p, "aloi_red4_view.tar") || strstr(p, "aloi_view/parts") ||
        strstr(p, "coil-100") || strstr(p, "COIL100") || strstr(p, "COIL-100") ||
        strstr(p, "public_vision_datasets") || strstr(p, "external_datasets") ||
        strstr(p, "datasets_r6") || strstr(p, "datasets_r7") || strstr(p, "datasets_r8") ||
        strstr(p, "datasets_r9") || strstr(p, "datasets_r14") || strstr(p, "datasets_r15") ||
        strstr(p, "datasets_r16") || strstr(p, "datasets_r17") || strstr(p, "datasets_r18") ||
        strstr(p, "datasets_r19") || strstr(p, "datasets_r20") || strstr(p, "datasets_r21") ||
        strstr(p, "datasets_r22") || strstr(p, "datasets_r23") || strstr(p, "datasets_r24") ||
        strstr(p, "datasets_r26") || strstr(p, "datasets_r27") || strstr(p, "datasets_r29") ||
        strstr(p, "datasets_r30") || strstr(p, "datasets_r32")) {
        *forbidden = 1;
        return 1;
    }
    /* Log all data, manifest, checkpoint, and experiment artifact opens */
    if (strstr(p, "ALOI") || strstr(p, "aloi") || strstr(p, "dinov2") ||
        strstr(p, "manifest") || strstr(p, "safetensors") || strstr(p, "datasets_") ||
        strstr(p, "holdout") || strstr(p, "CONFIRM") || strstr(p, "confirm")) {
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
    int forb = 0;
    if (classify_path(pathname, &forb)) {
        log_attempt("open", pathname, forb);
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
    int forb = 0;
    if (classify_path(pathname, &forb)) {
        log_attempt("open64", pathname, forb);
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
    int forb = 0;
    if (classify_path(pathname, &forb)) {
        log_attempt("openat", pathname, forb);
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
    int forb = 0;
    if (classify_path(pathname, &forb)) {
        log_attempt("openat64", pathname, forb);
        if (forb) { errno = EACCES; return -1; }
    }
    return (flags & (O_CREAT | O_TMPFILE)) ? real_openat64(dirfd, pathname, flags, mode) : real_openat64(dirfd, pathname, flags);
}

FILE *fopen(const char *pathname, const char *mode) {
    init_audit();
    int forb = 0;
    if (classify_path(pathname, &forb)) {
        log_attempt("fopen", pathname, forb);
        if (forb) { errno = EACCES; return NULL; }
    }
    return real_fopen(pathname, mode);
}

FILE *fopen64(const char *pathname, const char *mode) {
    init_audit();
    int forb = 0;
    if (classify_path(pathname, &forb)) {
        log_attempt("fopen64", pathname, forb);
        if (forb) { errno = EACCES; return NULL; }
    }
    return real_fopen64(pathname, mode);
}
