#define _GNU_SOURCE
/*
 * R49-QUAL3 True Default-Deny Allowlist Open Interposer (`open_audit_confirm_v3.c`)
 * Permanently closes P0-02, P0-03, P0-19:
 *   1. FAIL-CLOSED audit FD: missing, non-numeric, negative, or invalid R49_OPEN_AUDIT_FD -> abort()!
 *      Write error / short write to audit FD -> abort()!
 *   2. Exact Linux O_TMPFILE write-flag check: `(flags & O_TMPFILE) == O_TMPFILE` (does NOT collide
 *      with O_DIRECTORY 0200000 -> ordinary RO directory reads succeed cleanly!).
 *   3. Filesystem-faithful path canonicalization: resolves dirfd/cwd + existing targets OR nearest
 *      existing ancestor via `realpath()` BEFORE checking allowlist (NO lexical `..` collapse before
 *      symlink resolution -> classifier target matches kernel resolution!). Rejects any `..` in the
 *      unresolved tail.
 *   4. True default-deny allowlist: ONLY OS RO prefixes, 3 frozen runtime RO roots, 5 RO experiment
 *      inputs, child's isolated RW `R49_ALLOW_OUT_DIR` (`child_artifacts/`), RW `R49_ALLOW_RAW_EXPORT_DIR`,
 *      and RW `R49_ALLOW_TMP_DIR`. Supervisor custody dir (`supervisor_custody/`) is OUTSIDE child allowlist
 *      -> child gets EACCES if it ever tries to read or write supervisor logs/receipts!
 *   5. 4,096-byte audit buffer with explicit `[TRUNCATED]` marker and post-syscall `ALLOWED_OK`/`ALLOWED_ERR`.
 */
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

typedef int (*open_fn_t)(const char *, int, ...);
typedef int (*openat_fn_t)(int, const char *, int, ...);
typedef FILE *(*fopen_fn_t)(const char *, const char *);

static open_fn_t real_open = NULL;
static open_fn_t real_open64 = NULL;
static openat_fn_t real_openat = NULL;
static openat_fn_t real_openat64 = NULL;
static fopen_fn_t real_fopen = NULL;
static fopen_fn_t real_fopen64 = NULL;

static int g_audit_fd = -1;
static int g_audit_ready = 0;

static char g_allow_confirm[PATH_MAX];
static char g_allow_manifest[PATH_MAX];
static char g_allow_dino[PATH_MAX];
static char g_allow_transport[PATH_MAX];
static char g_allow_code[PATH_MAX];
static char g_allow_out[PATH_MAX];
static char g_allow_raw[PATH_MAX];
static char g_allow_tmp[PATH_MAX];
static char g_allow_rt_envs[PATH_MAX];
static char g_allow_rt_assets[PATH_MAX];
static char g_allow_rt_overlay[PATH_MAX];

static __thread int g_in_hook = 0;

static void init_syms_once(void) {
    if (!real_open)     real_open     = (open_fn_t)dlsym(RTLD_NEXT, "open");
    if (!real_open64)   real_open64   = (open_fn_t)dlsym(RTLD_NEXT, "open64");
    if (!real_openat)   real_openat   = (openat_fn_t)dlsym(RTLD_NEXT, "openat");
    if (!real_openat64) real_openat64 = (openat_fn_t)dlsym(RTLD_NEXT, "openat64");
    if (!real_fopen)    real_fopen    = (fopen_fn_t)dlsym(RTLD_NEXT, "fopen");
    if (!real_fopen64)  real_fopen64  = (fopen_fn_t)dlsym(RTLD_NEXT, "fopen64");
}

static void load_canon_env(const char *name, char out[PATH_MAX]) {
    out[0] = '\0';
    const char *v = getenv(name);
    if (!v || !v[0]) return;
    char tmp[PATH_MAX];
    if (realpath(v, tmp)) {
        snprintf(out, PATH_MAX, "%s", tmp);
    } else {
        snprintf(out, PATH_MAX, "%s", v);
    }
    size_t len = strlen(out);
    while (len > 1 && out[len - 1] == '/') {
        out[--len] = '\0';
    }
}

static void init_config_once(void) {
    if (g_audit_ready) return;
    init_syms_once();
    const char *fd_s = getenv("R49_OPEN_AUDIT_FD");
    if (!fd_s || !fd_s[0]) {
        /* Fail-closed: mandatory audit channel cannot be omitted! (P0-03 FIXED) */
        abort();
    }
    char *endp = NULL;
    long fd_v = strtol(fd_s, &endp, 10);
    if (!endp || *endp != '\0' || fd_v < 0 || fd_v > 1048576) {
        abort();
    }
    if (fcntl((int)fd_v, F_GETFD) < 0) {
        abort();
    }
    g_audit_fd = (int)fd_v;
    load_canon_env("R49_ALLOW_CONFIRM_DIR", g_allow_confirm);
    load_canon_env("R49_ALLOW_MANIFEST", g_allow_manifest);
    load_canon_env("R49_ALLOW_DINO_DIR", g_allow_dino);
    load_canon_env("R49_ALLOW_TRANSPORT_BUNDLE", g_allow_transport);
    load_canon_env("R49_ALLOW_CODE_DIR", g_allow_code);
    load_canon_env("R49_ALLOW_OUT_DIR", g_allow_out);
    load_canon_env("R49_ALLOW_RAW_EXPORT_DIR", g_allow_raw);
    load_canon_env("R49_ALLOW_TMP_DIR", g_allow_tmp);
    load_canon_env("R49_ALLOW_RT_ENVS", g_allow_rt_envs);
    load_canon_env("R49_ALLOW_RT_ASSETS", g_allow_rt_assets);
    load_canon_env("R49_ALLOW_RT_OVERLAY", g_allow_rt_overlay);
    g_audit_ready = 1;
}

__attribute__((constructor))
static void open_audit_v3_ctor(void) {
    g_in_hook = 1;
    init_config_once();
    g_in_hook = 0;
}

static bool has_write_intent_flags(int flags) {
    int acc = flags & O_ACCMODE;
    if (acc == O_WRONLY || acc == O_RDWR) return true;
    if (flags & (O_CREAT | O_TRUNC | O_APPEND)) return true;
#ifdef O_TMPFILE
    /* Exact Linux check: O_TMPFILE includes O_DIRECTORY bit, so require ALL bits! */
    if ((flags & O_TMPFILE) == O_TMPFILE) return true;
#endif
    return false;
}

static bool has_write_intent_mode(const char *mode) {
    if (!mode) return false;
    return (strchr(mode, 'w') != NULL || strchr(mode, 'a') != NULL || strchr(mode, '+') != NULL);
}

static bool is_under_dir(const char *path, const char *dir) {
    if (!dir || !dir[0] || !path || !path[0]) return false;
    size_t n = strlen(dir);
    if (strncmp(path, dir, n) != 0) return false;
    return (path[n] == '\0' || path[n] == '/');
}

static bool is_exact_file(const char *path, const char *target) {
    if (!target || !target[0] || !path || !path[0]) return false;
    return strcmp(path, target) == 0;
}

static bool has_dotdot_segment(const char *p) {
    const char *s = p;
    while (*s) {
        while (*s == '/') s++;
        if (!*s) break;
        const char *e = s;
        while (*e && *e != '/') e++;
        if ((e - s) == 2 && s[0] == '.' && s[1] == '.') return true;
        s = e;
    }
    return false;
}

/*
 * Filesystem-faithful canonicalization (P0-03 FIXED!):
 *   1. Build raw absolute path from dirfd/cwd + raw input WITHOUT collapsing `..` lexically first!
 *   2. Attempt `realpath(abs_raw)` directly (resolves all symlinks + `..` identically to kernel!).
 *   3. If target does not yet exist (e.g., O_CREAT), walk parent prefixes from longest to shortest
 *      until an existing ancestor resolves via `realpath()`, reject any `..` in the non-existent tail,
 *      and join resolved ancestor + clean tail.
 */
static bool canonicalize_for_policy(int dirfd, const char *raw, char out[PATH_MAX]) {
    if (!raw || !raw[0]) return false;
    char abs_raw[PATH_MAX * 2];
    if (raw[0] == '/') {
        if (strlen(raw) >= sizeof(abs_raw)) return false;
        strcpy(abs_raw, raw);
    } else {
        char base[PATH_MAX];
        if (dirfd == AT_FDCWD) {
            if (!getcwd(base, sizeof(base))) return false;
        } else {
            char fdlink[64];
            snprintf(fdlink, sizeof(fdlink), "/proc/self/fd/%d", dirfd);
            ssize_t n = readlink(fdlink, base, sizeof(base) - 1);
            if (n <= 0 || n >= (ssize_t)sizeof(base)) return false;
            base[n] = '\0';
        }
        int wn = snprintf(abs_raw, sizeof(abs_raw), "%s/%s", base, raw);
        if (wn <= 0 || (size_t)wn >= sizeof(abs_raw)) return false;
    }

    /* Try exact kernel realpath first (handles symlinks + .. identically to open!) */
    if (realpath(abs_raw, out) != NULL) {
        return true;
    }

    /* Non-existent target (e.g. O_CREAT): peel trailing components until existing ancestor found */
    char probe[PATH_MAX * 2];
    snprintf(probe, sizeof(probe), "%s", abs_raw);
    size_t plen = strlen(probe);
    while (plen > 1 && probe[plen - 1] == '/') {
        probe[--plen] = '\0';
    }

    char *slash = strrchr(probe, '/');
    while (slash && slash > probe) {
        *slash = '\0';
        const char *tail = abs_raw + (slash - probe) + 1;
        char anc[PATH_MAX];
        if (realpath(probe, anc) != NULL) {
            if (has_dotdot_segment(tail)) {
                return false;
            }
            /* Strip redundant leading slashes / dot segments in tail */
            char clean_tail[PATH_MAX];
            size_t ct = 0;
            const char *s = tail;
            while (*s) {
                while (*s == '/') s++;
                if (!*s) break;
                const char *e = s;
                while (*e && *e != '/') e++;
                size_t seg = (size_t)(e - s);
                if (seg == 1 && s[0] == '.') {
                    s = e;
                    continue;
                }
                if (ct + 1 + seg >= sizeof(clean_tail)) return false;
                if (ct > 0) clean_tail[ct++] = '/';
                memcpy(clean_tail + ct, s, seg);
                ct += seg;
                s = e;
            }
            clean_tail[ct] = '\0';
            int wn = (ct == 0)
                ? snprintf(out, PATH_MAX, "%s", anc)
                : (strcmp(anc, "/") == 0
                    ? snprintf(out, PATH_MAX, "/%s", clean_tail)
                    : snprintf(out, PATH_MAX, "%s/%s", anc, clean_tail));
            return (wn > 0 && wn < PATH_MAX);
        }
        slash = strrchr(probe, '/');
    }
    return false;
}

/* Return values: 0 = BLOCKED, 1 = ALLOWED_SILENT (OS/frozen runtime), 2 = ALLOWED_LOGGED (experiment) */
static int classify_policy(const char *canon, bool is_write) {
    if (!canon || canon[0] != '/') return 0;

    /* 1. Experiment RW roots (strictly child_artifacts, raw_export, attempt_tmp; NEVER supervisor_custody!) */
    if (is_under_dir(canon, g_allow_out) || is_under_dir(canon, g_allow_raw) || is_under_dir(canon, g_allow_tmp)) {
        return 2;
    }

    /* 2. Experiment RO roots (confirm_dir, manifest exact, dino_dir, transport exact, code_dir) */
    if (is_under_dir(canon, g_allow_confirm) ||
        is_exact_file(canon, g_allow_manifest) ||
        is_under_dir(canon, g_allow_dino) ||
        is_exact_file(canon, g_allow_transport) ||
        is_under_dir(canon, g_allow_code)) {
        return is_write ? 0 : 2;
    }

    /* 3. Frozen Python/HF/Torch runtime RO roots */
    if (is_under_dir(canon, g_allow_rt_envs) ||
        is_under_dir(canon, g_allow_rt_assets) ||
        is_under_dir(canon, g_allow_rt_overlay)) {
        return is_write ? 0 : 1;
    }

    /* 4. OS system prefixes */
    if (strncmp(canon, "/dev/", 5) == 0 || strcmp(canon, "/dev") == 0) {
        return 1; /* /dev/null, /dev/urandom, /dev/nvidia* require RW */
    }
    if (strncmp(canon, "/proc/self/", 11) == 0 || strncmp(canon, "/proc/thread-self/", 18) == 0) {
        return 1;
    }
    static const char *ro_sys[] = {
        "/usr/", "/lib/", "/lib64/", "/etc/", "/proc/", "/sys/", "/run/", "/var/run/", NULL
    };
    for (int i = 0; ro_sys[i] != NULL; i++) {
        size_t n = strlen(ro_sys[i]);
        if (strncmp(canon, ro_sys[i], n) == 0 || (strlen(canon) == n - 1 && strncmp(canon, ro_sys[i], n - 1) == 0)) {
            return is_write ? 0 : 1;
        }
    }
    /* Root directory itself "/" for path traversal stat/opendir RO only */
    if (strcmp(canon, "/") == 0) {
        return is_write ? 0 : 1;
    }

    /* 5. TRUE DEFAULT DENY */
    return 0;
}

static void write_audit_line(const char *fn, const char *status, const char *path) {
    if (g_audit_fd < 0) abort();
    char buf[4096];
    const char *p = path ? path : "<NULL>";
    int n = snprintf(buf, sizeof(buf), "%s\t%s\t%s\n", fn, status, p);
    if (n < 0) abort();
    if ((size_t)n >= sizeof(buf)) {
        static const char trunc[] = "[TRUNCATED]\n";
        size_t tlen = sizeof(trunc) - 1;
        memcpy(buf + sizeof(buf) - tlen - 1, trunc, tlen);
        buf[sizeof(buf) - 1] = '\0';
        n = (int)(sizeof(buf) - 1);
    }
    size_t off = 0;
    while (off < (size_t)n) {
        ssize_t w = write(g_audit_fd, buf + off, (size_t)n - off);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            abort();
        }
        off += (size_t)w;
    }
}

static int do_open_common(const char *fn, open_fn_t real_fn, const char *path, int flags, mode_t mode) {
    init_syms_once();
    if (g_in_hook) return real_fn(path, flags, mode);
    g_in_hook = 1;
    init_config_once();
    char canon[PATH_MAX];
    bool ok_c = canonicalize_for_policy(AT_FDCWD, path, canon);
    bool is_w = has_write_intent_flags(flags);
    int cls = ok_c ? classify_policy(canon, is_w) : 0;
    if (cls == 0) {
        write_audit_line(fn, "BLOCKED_EACCES", ok_c ? canon : (path ? path : "<NULL>"));
        g_in_hook = 0;
        errno = EACCES;
        return -1;
    }
    /* Execute syscall on the verified canonical path (eliminates path-vs-resolved divergence!) */
    int fd = real_fn(canon, flags, mode);
    int saved = errno;
    if (cls == 2) {
        write_audit_line(fn, (fd >= 0) ? "ALLOWED_OK" : "ALLOWED_ERR", canon);
    }
    g_in_hook = 0;
    errno = saved;
    return fd;
}

static int do_openat_common(const char *fn, openat_fn_t real_fn, int dirfd, const char *path, int flags, mode_t mode) {
    init_syms_once();
    if (g_in_hook) return real_fn(dirfd, path, flags, mode);
    g_in_hook = 1;
    init_config_once();
    char canon[PATH_MAX];
    bool ok_c = canonicalize_for_policy(dirfd, path, canon);
    bool is_w = has_write_intent_flags(flags);
    int cls = ok_c ? classify_policy(canon, is_w) : 0;
    if (cls == 0) {
        write_audit_line(fn, "BLOCKED_EACCES", ok_c ? canon : (path ? path : "<NULL>"));
        g_in_hook = 0;
        errno = EACCES;
        return -1;
    }
    int fd = real_fn(AT_FDCWD, canon, flags, mode);
    int saved = errno;
    if (cls == 2) {
        write_audit_line(fn, (fd >= 0) ? "ALLOWED_OK" : "ALLOWED_ERR", canon);
    }
    g_in_hook = 0;
    errno = saved;
    return fd;
}

static FILE *do_fopen_common(const char *fn, fopen_fn_t real_fn, const char *path, const char *mode) {
    init_syms_once();
    if (g_in_hook) return real_fn(path, mode);
    g_in_hook = 1;
    init_config_once();
    char canon[PATH_MAX];
    bool ok_c = canonicalize_for_policy(AT_FDCWD, path, canon);
    bool is_w = has_write_intent_mode(mode);
    int cls = ok_c ? classify_policy(canon, is_w) : 0;
    if (cls == 0) {
        write_audit_line(fn, "BLOCKED_EACCES", ok_c ? canon : (path ? path : "<NULL>"));
        g_in_hook = 0;
        errno = EACCES;
        return NULL;
    }
    FILE *fp = real_fn(canon, mode);
    int saved = errno;
    if (cls == 2) {
        write_audit_line(fn, (fp != NULL) ? "ALLOWED_OK" : "ALLOWED_ERR", canon);
    }
    g_in_hook = 0;
    errno = saved;
    return fp;
}

int open(const char *path, int flags, ...) {
    mode_t mode = 0;
    if (flags & O_CREAT
#ifdef O_TMPFILE
        || ((flags & O_TMPFILE) == O_TMPFILE)
#endif
    ) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    return do_open_common("open", real_open ? real_open : (open_fn_t)dlsym(RTLD_NEXT, "open"), path, flags, mode);
}

int open64(const char *path, int flags, ...) {
    mode_t mode = 0;
    if (flags & O_CREAT
#ifdef O_TMPFILE
        || ((flags & O_TMPFILE) == O_TMPFILE)
#endif
    ) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    return do_open_common("open64", real_open64 ? real_open64 : (open_fn_t)dlsym(RTLD_NEXT, "open64"), path, flags, mode);
}

int openat(int dirfd, const char *path, int flags, ...) {
    mode_t mode = 0;
    if (flags & O_CREAT
#ifdef O_TMPFILE
        || ((flags & O_TMPFILE) == O_TMPFILE)
#endif
    ) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    return do_openat_common("openat", real_openat ? real_openat : (openat_fn_t)dlsym(RTLD_NEXT, "openat"), dirfd, path, flags, mode);
}

int openat64(int dirfd, const char *path, int flags, ...) {
    mode_t mode = 0;
    if (flags & O_CREAT
#ifdef O_TMPFILE
        || ((flags & O_TMPFILE) == O_TMPFILE)
#endif
    ) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    return do_openat_common("openat64", real_openat64 ? real_openat64 : (openat_fn_t)dlsym(RTLD_NEXT, "openat64"), dirfd, path, flags, mode);
}

FILE *fopen(const char *path, const char *mode) {
    return do_fopen_common("fopen", real_fopen ? real_fopen : (fopen_fn_t)dlsym(RTLD_NEXT, "fopen"), path, mode);
}

FILE *fopen64(const char *path, const char *mode) {
    return do_fopen_common("fopen64", real_fopen64 ? real_fopen64 : (fopen_fn_t)dlsym(RTLD_NEXT, "fopen64"), path, mode);
}
