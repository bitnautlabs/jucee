#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "ds4_dflash_proof.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/event.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { PROOF_LINE_BYTES = 4096, PROOF_EVENT_LIMIT = 16383, PROOF_REQUEST_BYTES = 128, PROOF_ID_BYTES = 32 };

bool ds4_restore_diag_ready;
__thread bool ds4_restore_diag_bound;
__thread uint64_t ds4_restore_diag_restore_id;
__thread uint64_t ds4_restore_diag_epoch;
static __thread bool reserved;
static __thread char request[PROOF_REQUEST_BYTES * 6 + 1];
static __thread int slot;

static pthread_once_t init_once = PTHREAD_ONCE_INIT;
static bool init_ok;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int proof_fd = -1;
static int owned_run_dir = -1;
static pid_t launch_parent;
static long pid;
static char run_id[PROOF_ID_BYTES + 1];
static unsigned admitted, written, bound_count;
static uint64_t next_epoch;

static size_t hex_prefix(const char *s) {
    return strspn(s, "0123456789abcdef");
}

static const char *private_run_root(const char *path, const char *id) {
    static const char base[] = "/.jucee/restore-check/";
    static const char generations[] = "/generations/";
    const size_t tail = sizeof(base) - 1 + PROOF_ID_BYTES + sizeof(generations) - 1 +
                        PROOF_ID_BYTES + 1 + PROOF_ID_BYTES;
    if (!path || path[0] != '/') return NULL;
    size_t n = strnlen(path, PATH_MAX);
    if (n <= tail || n == PATH_MAX) return NULL;
    const char *base_start = path + n - tail;
    const char *check = base_start + sizeof(base) - 1;
    const char *generation = check + PROOF_ID_BYTES + sizeof(generations) - 1;
    if (memcmp(base_start, base, sizeof(base) - 1) ||
        memcmp(check + PROOF_ID_BYTES, generations, sizeof(generations) - 1) ||
        hex_prefix(check) != PROOF_ID_BYTES || memcmp(generation, id, PROOF_ID_BYTES) ||
        generation[PROOF_ID_BYTES] != '/' || strcmp(generation + PROOF_ID_BYTES + 1, id))
        return NULL;
    return base_start + sizeof("/.jucee/") - 1;
}

static int open_private_run(const char *path, const char *id) {
    const char *private_root = private_run_root(path, id);
    if (!private_root) return -1;
    int dir = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir < 0) return -1;
    do {
        const char *part = ++path;
        path = strchr(part, '/');
        size_t n = path ? (size_t)(path - part) : strlen(part);
        if (!n || n > NAME_MAX || (n == 1 && part[0] == '.') ||
            (n == 2 && part[0] == '.' && part[1] == '.')) {
            close(dir);
            return -1;
        }
        char name[NAME_MAX + 1];
        memcpy(name, part, n);
        name[n] = '\0';
        int next = openat(dir, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        close(dir);
        if (next < 0) return -1;
        dir = next;
        if (part >= private_root) {
            struct stat st;
            if (fstat(dir, &st) != 0 || st.st_uid != geteuid() || (st.st_mode & 0777) != 0700) {
                close(dir);
                return -1;
            }
        }
    } while (path);

    return dir;
}

static void *watch_parent_exit(void *arg) {
    int queue = (int)(intptr_t)arg;
    struct kevent event;
    while (kevent(queue, NULL, 0, &event, 1, NULL) < 0 && errno == EINTR) {}
    _exit(EXIT_FAILURE);
}

static bool arm_parent_watch(pid_t parent) {
    if (parent <= 1 || getppid() != parent) return false;
    int queue = kqueue();
    if (queue < 0) return false;
    struct kevent change, receipt;
    const struct timespec immediate = {0};
    EV_SET(&change, (uintptr_t)parent, EVFILT_PROC, EV_ADD | EV_ONESHOT | EV_RECEIPT, NOTE_EXIT, 0, NULL);
    if (fcntl(queue, F_SETFD, FD_CLOEXEC) == 0 &&
        kevent(queue, &change, 1, &receipt, 1, &immediate) == 1 &&
        (receipt.flags & EV_ERROR) && receipt.data == 0 &&
        receipt.ident == (uintptr_t)parent && receipt.filter == EVFILT_PROC &&
        getppid() == parent && kevent(queue, NULL, 0, &receipt, 1, &immediate) == 0) {
        pthread_t monitor;
        if (pthread_create(&monitor, NULL, watch_parent_exit, (void *)(intptr_t)queue) == 0)
            return true;
    }
    close(queue);
    return false;
}

static pid_t expected_parent(const char *text) {
    if (!text || text[0] < '1' || text[0] > '9') return -1;
    char *end;
    errno = 0;
    long n = strtol(text, &end, 10);
    return !errno && !*end && n > 1 && n <= INT_MAX ? (pid_t)n : -1;
}

static void setup(void) {
    const char *id = getenv("DS4_RESTORE_DIAG_RUN_ID");
    const char *path = getenv("DS4_RESTORE_DIAG_DIR");
    const char *parent = getenv("DS4_RESTORE_DIAG_PARENT_PID");
    if (!id && !path && !parent) {
        init_ok = true;
        return;
    }
    if (id && strnlen(id, sizeof(run_id)) == PROOF_ID_BYTES &&
        hex_prefix(id) == PROOF_ID_BYTES) {
        int dir = open_private_run(path, id);
        if (dir >= 0) {
            launch_parent = expected_parent(parent);
            if (!arm_parent_watch(launch_parent)) {
                close(dir);
                fputs("ds4: cannot watch parent of run-owned restore proof\n", stderr);
                return;
            }
            memcpy(run_id, id, sizeof(run_id));
            __atomic_store_n(&owned_run_dir, dir, __ATOMIC_RELEASE);
            char name[64];
            pid = (long)getpid();
            snprintf(name, sizeof(name), "restore-proof-%ld.jsonl", pid);
            int fd = openat(dir, name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (fd >= 0 && fchmod(fd, 0600) == 0) {
                pthread_mutex_lock(&lock);
                proof_fd = fd;
                __atomic_store_n(&ds4_restore_diag_ready, true, __ATOMIC_RELEASE);
                pthread_mutex_unlock(&lock);
                init_ok = true;
                return;
            }
            if (fd >= 0) close(fd);
        }
    }
    fputs("ds4: cannot create run-owned restore proof\n", stderr);
}

bool ds4_restore_diag_init(void) {
    return pthread_once(&init_once, setup) == 0 && init_ok;
}

bool ds4_restore_diag_owned_launch(void) {
    return __atomic_load_n(&owned_run_dir, __ATOMIC_ACQUIRE) >= 0;
}

bool ds4_restore_diag_route_request(const char *request_id) {
    return ds4_restore_diag_owned_launch() && request_id &&
           strncmp(request_id, run_id, PROOF_ID_BYTES) == 0 &&
           strcmp(request_id + PROOF_ID_BYTES, "-route") == 0;
}

FILE *ds4_restore_diag_stage_open(void) {
    int dir = __atomic_load_n(&owned_run_dir, __ATOMIC_RELAXED);
    if (dir < 0) {
        errno = ENOENT;
        return NULL;
    }
    static const char hex[] = "0123456789abcdef";
    char name[sizeof("restore-stage-") + 32] = "restore-stage-";
    char *suffix = name + sizeof("restore-stage-") - 1;
    unsigned char random[16];
    arc4random_buf(random, sizeof(random));
    for (size_t i = 0; i < sizeof(random); i++) {
        suffix[2 * i] = hex[random[i] >> 4];
        suffix[2 * i + 1] = hex[random[i] & 15];
    }
    int fd;
    do fd = openat(dir, name, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    while (fd < 0 && errno == EINTR);
    if (fd < 0) return NULL;
    int rc;
    do rc = unlinkat(dir, name, 0); while (rc < 0 && errno == EINTR);
    FILE *stream = rc == 0 ? fdopen(fd, "w+b") : NULL;
    if (!stream) {
        int saved = errno;
        close(fd);
        errno = saved;
    }
    return stream;
}

static bool write_line(const char *p, size_t n) {
    while (n) {
        ssize_t count = write(proof_fd, p, n);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return false;
        p += count;
        n -= (size_t)count;
    }
    written++;
    return true;
}

static void close_proof(void) {
    __atomic_store_n(&ds4_restore_diag_ready, false, __ATOMIC_RELAXED);
    close(proof_fd);
    proof_fd = -1;
}

static bool sync_evidence(void) {
    int rc;
    do rc = fsync(proof_fd); while (rc < 0 && errno == EINTR);
    return rc == 0;
}

static void stop(const char *reason) {
    if (proof_fd < 0) return;
    char line[256];
    int len = snprintf(line, sizeof(line),
                       "{\"run_id\":\"%s\",\"pid\":%ld,\"seq\":%u,\"kind\":\"proof_incomplete\",\"reason\":\"%s\"}\n",
                       run_id, pid, written + 1, reason);
    if (len > 0 && (size_t)len < sizeof(line)) (void)write_line(line, (size_t)len);
    close_proof();
    fprintf(stderr, "ds4: incomplete restore proof (%s)\n", reason);
}

bool ds4_restore_diag_seal(void) {
    if (!ds4_restore_diag_enabled()) return false;
    bool sealed = false;
    pthread_mutex_lock(&lock);
    if (proof_fd >= 0) {
        if (bound_count || !written || admitted != written) {
            stop("unpaired_seal");
        } else if (!sync_evidence()) {
            stop("sync");
        } else if (getppid() != launch_parent) {
            close_proof();
        } else {
            char line[128];
            int len = snprintf(line, sizeof(line),
                               "{\"run_id\":\"%s\",\"pid\":%ld,\"seq\":%u,\"kind\":\"proof_sealed\"}\n",
                               run_id, pid, written + 1);
            sealed = len > 0 && (size_t)len < sizeof(line) && write_line(line, (size_t)len);
            if (sealed) close_proof();
            else stop("seal_write");
        }
    }
    pthread_mutex_unlock(&lock);
    return sealed;
}

void ds4_restore_diag_fail(void) {
    reserved = false;
    pthread_mutex_lock(&lock);
    stop("capture");
    pthread_mutex_unlock(&lock);
}

bool ds4_restore_diag_bind(const char *id, int request_slot) {
    if (!ds4_restore_diag_enabled()) return false;
    if (!id || request_slot < 0 || strnlen(id, PROOF_REQUEST_BYTES + 1) > PROOF_REQUEST_BYTES ||
        strncmp(id, run_id, PROOF_ID_BYTES) || id[PROOF_ID_BYTES] != '-' || !id[PROOF_ID_BYTES + 1])
        return false;
    for (const unsigned char *p = (const unsigned char *)id + PROOF_ID_BYTES + 1; *p; p++)
        if (*p >= 0x80) return false;
    if (ds4_restore_diag_bound || reserved) {
        ds4_restore_diag_fail();
        return false;
    }
    char *out = request;
    for (const unsigned char *p = (const unsigned char *)id; *p; p++) {
        if (*p == '"' || *p == '\\') *out++ = '\\';
        if (*p < 0x20) {
            static const char hex[] = "0123456789abcdef";
            memcpy(out, "\\u00", 4);
            out[4] = hex[*p >> 4];
            out[5] = hex[*p & 15];
            out += 6;
        } else {
            *out++ = (char)*p;
        }
    }
    *out = '\0';
    pthread_mutex_lock(&lock);
    if (proof_fd < 0) {
        pthread_mutex_unlock(&lock);
        return false;
    }
    slot = request_slot;
    ds4_restore_diag_restore_id = 0;
    ds4_restore_diag_epoch = ++next_epoch;
    bound_count++;
    ds4_restore_diag_bound = true;
    pthread_mutex_unlock(&lock);
    return true;
}

void ds4_restore_diag_unbind(void) {
    if (reserved) ds4_restore_diag_fail();
    if (!ds4_restore_diag_bound) return;
    pthread_mutex_lock(&lock);
    bound_count--;
    ds4_restore_diag_bound = false;
    ds4_restore_diag_restore_id = 0;
    ds4_restore_diag_epoch = 0;
    pthread_mutex_unlock(&lock);
}

bool ds4_restore_diag_admit(void) {
    if (!ds4_restore_diag_enabled()) return false;
    bool ok = false;
    pthread_mutex_lock(&lock);
    if (proof_fd >= 0) {
        if (reserved) {
            reserved = false;
            stop("unpaired_admit");
        } else if (admitted == PROOF_EVENT_LIMIT) {
            stop("overflow");
        } else {
            admitted++;
            reserved = true;
            ok = true;
        }
    }
    pthread_mutex_unlock(&lock);
    return ok;
}

static void emit(const char *fmt, va_list args) {
    pthread_mutex_lock(&lock);
    if (proof_fd >= 0) {
        if (!reserved) {
            stop("unpaired_emit");
        } else {
            char line[PROOF_LINE_BYTES];
            int head = ds4_restore_diag_bound ?
                snprintf(line, sizeof(line),
                         "{\"run_id\":\"%s\",\"pid\":%ld,\"seq\":%u,\"request\":\"%s\",\"slot\":%d,",
                         run_id, pid, written + 1, request, slot) :
                snprintf(line, sizeof(line), "{\"run_id\":\"%s\",\"pid\":%ld,\"seq\":%u,",
                         run_id, pid, written + 1);
            if (head < 0 || (size_t)head >= sizeof(line) - 2) {
                stop("record_size");
            } else {
                size_t room = sizeof(line) - (size_t)head - 1;
                int body = vsnprintf(line + head, room, fmt, args);
                if (body <= 0 || (size_t)body >= room ||
                    memchr(line + head, '\n', (size_t)body) ||
                    memchr(line + head, '\r', (size_t)body) ||
                    memchr(line + head, '\0', (size_t)body)) {
                    stop("invalid_record");
                } else {
                    size_t len = (size_t)head + (size_t)body;
                    line[len++] = '}';
                    line[len++] = '\n';
                    if (!write_line(line, len)) stop("write");
                }
            }
        }
    }
    reserved = false;
    pthread_mutex_unlock(&lock);
}

void ds4_restore_diag_emit(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    emit(fmt, args);
    va_end(args);
}

void ds4_restore_diag_note(const char *fmt, ...) {
    if (!ds4_restore_diag_admit()) return;
    va_list args;
    va_start(args, fmt);
    emit(fmt, args);
    va_end(args);
}
