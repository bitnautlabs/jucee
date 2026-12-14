#define _DARWIN_C_SOURCE

#include <arpa/inet.h>
#include <dirent.h>
#include <dlfcn.h>
#include <libproc.h>
#include <dns_sd.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/vm_statistics.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <SystemConfiguration/SystemConfiguration.h>
#include <netinet/in.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <net/if_media.h>
#include <CommonCrypto/CommonDigest.h>
#include <CommonCrypto/CommonHMAC.h>
#include <Security/Security.h>
#include <pwd.h>
#include <net/if_mib.h>
#include <net/route.h>
#include <net/if_dl.h>
#include <net/if_var.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <regex.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <limits.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "common.h"
#include "engine.h"
#include "gguf.h"
#include "registry.h"
#include "json.h"
#include "planner.h"

#include "util.h"

#include "access.h"

#include "cluster.h"

#include "launch.h"

#include "relay.h"

#include "settings.h"

#include "supervisor.h"

pthread_mutex_t g_log_mu = PTHREAD_MUTEX_INITIALIZER;

static FILE * g_log_fp = NULL;

volatile int g_log_fd = -1;

volatile long g_log_utc_offset;

static const char *const kStateFiles[] = {
    "models.ini",
    "engine.ini",
    "nodes.json",
    "node.json",
    "hf_token",
};

long g_run_offset = 0;

#define PROBE_CONNECT_MS 2000

#define LOAD_HOLD_RETRY_SECONDS 240

void buf_reserve(buf *b, size_t extra);
void buf_puts(buf *b, const char *s);
void buf_append(buf *b, const char *s, size_t n);
void buf_printf(buf *b, const char *fmt, ...);
void buf_putc_write(buf *b, char c);
void json_escape(buf *b, const char *s);
void buf_free(buf *b);
void buf_clear(buf *b);
bool tmp_path_for(const char *path, char *tmp, size_t cap);
bool write_file_atomic_mode(const char *path, const char *text, size_t len, mode_t mode);
bool write_file_atomic(const char *path, const char *text, size_t len);
void close_extra_fds_except(int keep);
void close_extra_fds(void);
FILE *spawn_reader(char *const *argv, pid_t *pid_out);
void reader_close(FILE *p, pid_t pid);
bool log_rotated_path(char *out, size_t cap);
static void log_rotate(void);
static FILE *log_handle(void);
void log_line(const char *fmt, ...);
const char *home_dir(void);
void path_join(char *out, size_t cap, const char *a, const char *b);
void state_dir(char *out, size_t cap);
void state_updates_dir(char *out, size_t cap);
void state_file(const char *dir, const char *name, char *out, size_t cap);
static bool state_copy_one(const char *from, const char *to);
void state_dir_ensure(void);
bool role_is_slice(const char *role);
bool placement_can_slice(const placement *pl);
bool placement_can_stream_slice(const placement *pl);
double now_sec(void);
int json_bool(const char *body, const char *key);
const char *json_next_true(const char *from, const char *key);
void json_field(const char *body, const char *key, char *out, size_t cap);
static void json_value_text(const char *at, char *out, size_t cap);
void json_top_field(const char *body, const char *key, char *out, size_t cap);
int json_top_bool(const char *body, const char *key);
unsigned jv_uint(const jv *o, const char *key);
double jv_real(const jv *o, const char *key);
void jv_text(const jv *o, const char *key, char *out, size_t cap);
bool file_value_escapes(const char *path);
void buf_put_travelling_settings(buf *b, const reg_entry *e);
bool path_under(const char *file, const char *dir);
int name_cmp(const void *a, const void *b);
bool log_offset_value(const char *query, long *out);
bool log_gen_value(const char *query, char *out, size_t cap);
void log_file_open(log_file *lf, const char *path);
void log_file_close(log_file *lf);
void log_keep_whole_lines(buf *text, size_t window);
static void sha256_hex(const void *data, size_t len, char hex[65]);
static bool response_proven(const char *nonce, const char *proof, const char *body, size_t len);
bool http_get_within(const char *host, int port, const char *path,
                            char *out, size_t cap, int answer_ms);
bool http_get_direct(const char *host, int port, unsigned ifindex, const char *path,
                            char *out, size_t cap, int answer_ms);
bool http_get_body(const char *host, int port, const char *path,
                          char *out, size_t cap);
const char *base_name(const char *path);
void removed_path(char *out, size_t cap);
int str_ptr_cmp(const void *a, const void *b);
int entry_ptr_cmp(const void *a, const void *b);
bool json_object_whole(const char *s);
long long human_bytes(const char *text);
long long open_file_bytes(pid_t pid, long long *cache_out);
bool file_sha256(const char *path, char *out, size_t cap);
int free_port(int *held_fd);
const char *json_value_end(const char *p);
const char *json_top_value(const char *body, const char *key, const char **name_at);
char *json_top_raw(const char *body, const char *key);
char *json_without(const char *body, const char *key);
void respond_cookie(int fd, int status, const char *cookie, const char *json);
void port_file(char *out, size_t cap);
void port_holder(int port, char *out, size_t cap);
bool port_held_elsewhere(int port, char *holder, size_t cap);
bool port_free_here(int port, char *holder, size_t cap);
void *port_restart_main(void *arg);
bool local_addr_for(const char *host, int port, char *out, size_t cap);
bool file_lock_held(int fd);
bool state_serving(const char *state);
bool state_has_engine(const char *state);
bool json_top_has(const char *body, size_t blen, const char *key);
void query_value(const char *query, const char *key, char *out, size_t cap);
void query_decode(const char *in, char *out, size_t cap);
bool file_wanted(const char *want, const char *name);
void url_escape_name(buf *b, const char *s);
int json_strings(const char *body, const char *key, char out[][64], int max);
bool file_has_gguf(const char *path);
static char *json_document_at(const char *text);
jv *json_object_with(const char *text, const char *key, const char *value, char **held);
bool bytes_of_hex(const char *h, uint8_t *out, size_t n);
void console_version(char *out, size_t cap);
bool read_file(const char *path, buf *out);
size_t send_all(int fd, const void *data, size_t len);
void respond_with(int fd, int status, const char *ctype, const void *body, size_t len,
                         const char *extra);
void respond(int fd, int status, const char *ctype, const void *body, size_t len);
void respond_json(int fd, int status, buf *b);
void respond_error(int fd, int status, const char *type, const char *message);
void respond_held(int fd, const char *message);
void free_request_body(char **p);
const char *bench_self_ip(void);

void buf_reserve(buf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->len + extra + 1) cap *= 2;
    char *next = realloc(b->ptr, cap);
    if (!next) abort();
    b->ptr = next;
    b->cap = cap;
}

void buf_puts(buf *b, const char *s) {
    size_t n = strlen(s);
    buf_reserve(b, n);
    memcpy(b->ptr + b->len, s, n);
    b->len += n;
    b->ptr[b->len] = '\0';
}

void buf_append(buf *b, const char *s, size_t n) {
    buf_reserve(b, n);
    memcpy(b->ptr + b->len, s, n);
    b->len += n;
    b->ptr[b->len] = '\0';
}

void buf_printf(buf *b, const char *fmt, ...) {
    va_list ap, again;
    va_start(ap, fmt);
    va_copy(again, ap);
    const int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(again);
        return;
    }
    buf_reserve(b, (size_t)n);
    vsnprintf(b->ptr + b->len, (size_t)n + 1, fmt, again);
    va_end(again);
    b->len += (size_t)n;
}

void buf_putc_write(buf *b, char c) {
    buf_reserve(b, 1);
    b->ptr[b->len++] = c;
    b->ptr[b->len] = '\0';
}

void json_escape(buf *b, const char *s) {
    buf_puts(b, "\"");
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        switch (*p) {
            case '"': buf_puts(b, "\\\""); break;
            case '\\': buf_puts(b, "\\\\"); break;
            case '\n': buf_puts(b, "\\n"); break;
            case '\r': buf_puts(b, "\\r"); break;
            case '\t': buf_puts(b, "\\t"); break;
            default:
                if (*p < 0x20) buf_printf(b, "\\u%04x", *p);
                else buf_putc_write(b, *p);
        }
    }
    buf_puts(b, "\"");
}

void buf_free(buf *b) {
    free(b->ptr);
    b->ptr = NULL;
    b->len = b->cap = 0;
}

void buf_clear(buf *b) {
    b->len = 0;
    if (b->ptr) b->ptr[0] = '\0';
}

bool tmp_path_for(const char *path, char *tmp, size_t cap) {
    static _Atomic unsigned long seq = 0;
    const unsigned long id = atomic_fetch_add_explicit(&seq, 1, memory_order_relaxed) + 1;
    const int n = snprintf(tmp, cap, "%s.tmp.%ld.%lu", path, (long)getpid(), id);
    return n > 0 && (size_t)n < cap;
}

bool write_file_atomic_mode(const char *path, const char *text, size_t len, mode_t mode) {
    char tmp[MAX_PATH_LEN + 48];
    if (!tmp_path_for(path, tmp, sizeof(tmp))) return false;
    int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL, mode);
    if (fd < 0) return false;
    size_t at = 0;
    while (at < len) {
        const ssize_t n = write(fd, text + at, len - at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { close(fd); unlink(tmp); return false; }
        at += (size_t)n;
    }
    if (fsync(fd) != 0 || close(fd) != 0) { unlink(tmp); return false; }
    if (rename(tmp, path) != 0) { unlink(tmp); return false; }
    return true;
}

bool write_file_atomic(const char *path, const char *text, size_t len) {
    return write_file_atomic_mode(path, text, len, 0666);
}

void close_extra_fds_except(int keep) {
    const int max = getdtablesize();
    for (int fd = 3; fd < max; fd++)
        if (fd != keep) close(fd);
}

void close_extra_fds(void) { close_extra_fds_except(-1); }

FILE *spawn_reader(char *const *argv, pid_t *pid_out) {
    int fds[2];
    if (pipe(fds) != 0) return NULL;
    fflush(stdout);
    const pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); return NULL; }
    if (pid == 0) {
        dup2(fds[1], STDOUT_FILENO);
        const int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) dup2(devnull, STDERR_FILENO);
        close(fds[0]);
        close(fds[1]);
        close_extra_fds();
        execv(argv[0], argv);
        _exit(127);
    }
    close(fds[1]);
    *pid_out = pid;
    return fdopen(fds[0], "r");
}

void reader_close(FILE *p, pid_t pid) {
    if (p) fclose(p);
    if (pid > 0) {
        int status = 0;
        waitpid(pid, &status, 0);
    }
}

bool log_rotated_path(char *out, size_t cap) {
    const int n = snprintf(out, cap, "%s.1", g_cfg.log_path);
    return n > 0 && (size_t)n < cap;
}

static void log_rotate(void) {
    if (!g_log_fp || !g_cfg.log_path[0]) return;
    struct stat st;
    if (fstat(fileno(g_log_fp), &st) != 0 || st.st_size < g_cfg.log_rotate_bytes) return;
    fclose(g_log_fp);
    g_log_fp = NULL;
    g_log_fd = -1;
    char old[MAX_PATH_LEN + 4];
    if (log_rotated_path(old, sizeof(old))) (void)rename(g_cfg.log_path, old);
    g_run_offset = 0;
}

static FILE *log_handle(void) {
    log_rotate();
    if (!g_log_fp && g_cfg.log_path[0]) {
        g_log_fp = fopen(g_cfg.log_path, "a");
        if (g_log_fp) {
            setvbuf(g_log_fp, NULL, _IOLBF, 0);
            g_log_fd = fileno(g_log_fp);
        }
    }
    return g_log_fp;
}

void log_line(const char *fmt, ...) {
    char msg[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    g_log_utc_offset = tm.tm_gmtoff;
    char line[2304];
    snprintf(line, sizeof(line), "%02d:%02d:%02d " SUP_NAME ": %s\n",
             tm.tm_hour, tm.tm_min, tm.tm_sec, msg);

    pthread_mutex_lock(&g_log_mu);
    fputs(line, stdout);
    fflush(stdout);
    FILE *f = log_handle();
    if (f) {
        fputs(line, f);
        fflush(f);
    }
    pthread_mutex_unlock(&g_log_mu);
}

const char *home_dir(void) {
    const char *home = getenv("HOME");
    return (home && home[0]) ? home : ".";
}

void path_join(char *out, size_t cap, const char *a, const char *b) {
    snprintf(out, cap, "%s/%s", a, b);
}

void state_dir(char *out, size_t cap) {
    path_join(out, cap, home_dir(), STATE_DIR_NAME);
}

void state_updates_dir(char *out, size_t cap) {
    snprintf(out, cap, "%s/%s/updates", home_dir(), STATE_DIR_NAME);
}

void state_file(const char *dir, const char *name, char *out, size_t cap) {
    path_join(out, cap, dir, name);
}

static bool state_copy_one(const char *from, const char *to) {
    const int src = open(from, O_RDONLY);
    if (src < 0) return false;
    struct stat st;
    if (fstat(src, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(src);
        return false;
    }
    const int dst = open(to, O_WRONLY | O_CREAT | O_EXCL, (mode_t)(st.st_mode & 07777));
    if (dst < 0) {
        close(src);
        return false;
    }
    char bytes[65536];
    ssize_t n = 0;
    bool ok = true;
    while ((n = read(src, bytes, sizeof(bytes))) > 0) {
        ssize_t at = 0;
        while (at < n) {
            const ssize_t w = write(dst, bytes + at, (size_t)(n - at));
            if (w <= 0) { ok = false; break; }
            at += w;
        }
        if (!ok) break;
    }
    if (n < 0) ok = false;
    close(src);
    if (close(dst) != 0) ok = false;
    if (!ok) unlink(to);
    return ok;
}

void state_dir_ensure(void) {
    char dir[MAX_PATH_LEN], previous[MAX_PATH_LEN];
    state_dir(dir, sizeof(dir));
    path_join(previous, sizeof(previous), home_dir(), STATE_DIR_PREVIOUS);
    const bool fresh = mkdir(dir, 0755) == 0;
    if (!fresh) {
        if (errno != EEXIST)
            fprintf(stderr, "supervisor: cannot create %s: %s\n", dir, strerror(errno));
        return;
    }
    int copied = 0;
    for (size_t i = 0; i < sizeof(kStateFiles) / sizeof(kStateFiles[0]); i++) {
        char from[MAX_PATH_LEN], to[MAX_PATH_LEN];
        state_file(previous, kStateFiles[i], from, sizeof(from));
        state_file(dir, kStateFiles[i], to, sizeof(to));
        if (state_copy_one(from, to)) copied++;
    }
    if (copied)
        log_line("home: %s made, %d file%s copied from %s", dir, copied,
                 copied == 1 ? "" : "s", previous);
}

bool role_is_slice(const char *role) {
    return role && (strcmp(role, "worker") == 0 || strcmp(role, "helper") == 0);
}

bool placement_can_slice(const placement *pl) {
    if (!pl) return false;
    if (role_is_slice(pl->role)) return true;
    if (strcmp(pl->role, "coordinator") != 0) return false;
    if (pl->tensor) return pl->worker_count > 0 || atoi(pl->tp_workers) >= 2;
    return pl->layers[0] && strcmp(pl->layers, "0:output") != 0;
}

bool placement_can_stream_slice(const placement *pl) {
    if (!pl || pl->tensor || pl->helper[0]) return false;
    if (!pl->layers[0] || strcmp(pl->layers, "0:output") == 0) return false;
    if (strcmp(pl->role, "worker") == 0) return true;
    if (strcmp(pl->role, "coordinator") != 0) return false;
    for (int i = 0; i < pl->worker_count; i++)
        if (pl->workers[i].helper) return false;
    return true;
}

double now_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec / 1e6;
}

int json_bool(const char *body, const char *key) {
    char v[16];
    json_field(body, key, v, sizeof(v));
    return !strcmp(v, "true") ? 1 : !strcmp(v, "false") ? 0 : -1;
}

const char *json_next_true(const char *from, const char *key) {
    char needle[64];
    snprintf(needle, sizeof(needle), "\"%s\"", key);
    for (const char *p = from ? strstr(from, needle) : NULL; p; p = strstr(p + 1, needle)) {
        const char *at = p + strlen(needle);
        while (*at == ' ' || *at == '\t') at++;
        if (*at != ':') continue;
        at++;
        while (*at == ' ' || *at == '\t') at++;
        if (!strncmp(at, "true", 4)) return p;
    }
    return NULL;
}

void json_field(const char *body, const char *key, char *out, size_t cap) {
    out[0] = '\0';
    if (!body) return;
    char needle[64];
    snprintf(needle, sizeof(needle), "\"%s\"", key);
    const char *at = NULL;
    for (const char *p = strstr(body, needle); p; ) {
        const char *after = p + strlen(needle);
        const char *colon = after;
        while (*colon == ' ' || *colon == '\t') colon++;
        if (*colon == ':') { at = colon + 1; break; }
        p = strstr(p + strlen(needle), needle);
    }
    if (!at) return;
    json_value_text(at, out, cap);
}

static void json_value_text(const char *at, char *out, size_t cap) {
    out[0] = '\0';
    while (*at == ' ' || *at == '\t') at++;
    if (*at == '"') {
        at++;
        size_t j = 0;
        while (*at && j + 1 < cap) {
            if (*at == '\\' && at[1]) {
                at++;
                switch (*at) {
                case 'n': out[j++] = '\n'; break;
                case 't': out[j++] = '\t'; break;
                case 'r': out[j++] = '\r'; break;
                case 'b': out[j++] = '\b'; break;
                case 'f': out[j++] = '\f'; break;
                case 'u': {
                    unsigned code = 0;
                    int digits = 0;
                    for (; digits < 4 && at[1 + digits]; digits++) {
                        const char c = at[1 + digits];
                        const int v = (c >= '0' && c <= '9') ? c - '0'
                                    : (c >= 'a' && c <= 'f') ? c - 'a' + 10
                                    : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
                        if (v < 0) break;
                        code = code * 16u + (unsigned)v;
                    }
                    if (digits == 4 && code > 0 && j + 4 < cap) {
                        at += 4;
                        if (code < 0x80) out[j++] = (char)code;
                        else if (code < 0x800) {
                            out[j++] = (char)(0xC0 | (code >> 6));
                            out[j++] = (char)(0x80 | (code & 0x3F));
                        } else {
                            out[j++] = (char)(0xE0 | (code >> 12));
                            out[j++] = (char)(0x80 | ((code >> 6) & 0x3F));
                            out[j++] = (char)(0x80 | (code & 0x3F));
                        }
                    } else {
                        out[j++] = *at;
                    }
                    break;
                }
                default: out[j++] = *at; break;
                }
                at++;
                continue;
            }
            if (*at == '"') break;
            out[j++] = *at++;
        }
        out[j] = '\0';
    } else {
        size_t j = 0;
        while (*at && *at != ',' && *at != '}' && j + 1 < cap) out[j++] = *at++;
        while (j > 0 && (out[j - 1] == ' ' || out[j - 1] == '\n')) out[--j] = '\0';
        out[j] = '\0';
    }
}

void json_top_field(const char *body, const char *key, char *out, size_t cap) {
    out[0] = '\0';
    const char *v = body ? json_top_value(body, key, NULL) : NULL;
    if (v) json_value_text(v, out, cap);
}

int json_top_bool(const char *body, const char *key) {
    char v[16];
    json_top_field(body, key, v, sizeof(v));
    return !strcmp(v, "true") ? 1 : !strcmp(v, "false") ? 0 : -1;
}

unsigned jv_uint(const jv *o, const char *key) {
    return (unsigned)jv_num(jv_get(o, key), 0.0);
}

double jv_real(const jv *o, const char *key) { return jv_num(jv_get(o, key), 0.0); }

void jv_text(const jv *o, const char *key, char *out, size_t cap) {
    if (!out || !cap) return;
    const char *s = jv_str(jv_get(o, key));
    snprintf(out, cap, "%s", s ? s : "");
}

bool file_value_escapes(const char *path) {
    const char *p = path ? path : "";
    while (*p) {
        const char *end = strchr(p, '/');
        size_t n = end ? (size_t)(end - p) : strlen(p);
        if (n == 2 && strncmp(p, "..", 2) == 0) return true;
        if (!end) break;
        p = end + 1;
    }
    return false;
}

void buf_put_travelling_settings(buf *b, const reg_entry *e) {
    buf_printf(b, ",\"ctx\":%d", atoi(registry_value(e, "ctx")));
    buf_puts(b, ",\"settings\":{");
    bool first = true;
    for (int k = 0; k < SETTING_COUNT; k++) {
        const setting_def *d = &g_settings[k];
        if (k < 2 || !setting_travels(d)) continue;
        const char *v = registry_value(e, d->key);
        if (!v[0]) continue;
        char num[64];
        if (d->kind == SET_SAMPLING || d->kind == SET_SAMPLING_COUNT) {
            sampling_canonical(v, d->kind == SET_SAMPLING_COUNT, num, sizeof(num));
            if (!num[0]) continue;
            v = num;
        }
        if (!first) buf_putc_write(b, ',');
        first = false;
        buf_printf(b, "\"%s\":", d->body);
        if (d->kind == SET_BOOL) buf_puts(b, setting_is_off(v) ? "false" : "true");
        else if (d->kind == SET_NUM || d->kind == SET_TTL) buf_printf(b, "%d", atoi(v));
        else if (d->kind == SET_SAMPLING || d->kind == SET_SAMPLING_COUNT)
            buf_puts(b, v);
        else if (d->kind == SET_FILE) {
            const char *base = strrchr(v, '/');
            json_escape(b, base ? base + 1 : v);
        } else json_escape(b, v);
    }
    buf_puts(b, "}");
}

bool path_under(const char *file, const char *dir) {
    const size_t n = strlen(dir);
    return dir[0] && strncmp(file, dir, n) == 0 && file[n] == '/';
}

int name_cmp(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

bool log_offset_value(const char *query, long *out) {
    char text[24];
    query_value(query, "from", text, sizeof(text));
    if (!text[0]) {
        *out = LOG_TAIL;
        return true;
    }
    char *end = NULL;
    errno = 0;
    const long long v = strtoll(text, &end, 10);
    if (errno || !end || *end || v < 0 || text[0] < '0' || text[0] > '9') return false;
    *out = (long)v;
    return true;
}

bool log_gen_value(const char *query, char *out, size_t cap) {
    query_value(query, "gen", out, cap);
    for (const char *c = out; *c; c++)
        if (*c < '0' || *c > '9') return false;
    return true;
}

void log_file_open(log_file *lf, const char *path) {
    memset(lf, 0, sizeof(*lf));
    snprintf(lf->path, sizeof(lf->path), "%s", path);
    lf->f = fopen(path, "r");
    struct stat st;
    if (lf->f && fstat(fileno(lf->f), &st) == 0) {
        lf->size = (long)st.st_size;
        snprintf(lf->gen, sizeof(lf->gen), "%llu", (unsigned long long)st.st_ino);
    }
}

void log_file_close(log_file *lf) {
    if (lf->f) fclose(lf->f);
    lf->f = NULL;
}

void log_keep_whole_lines(buf *text, size_t window) {
    if (!text->ptr || text->len == 0 || text->ptr[text->len - 1] == '\n') return;
    const char *nl = strrchr(text->ptr, '\n');
    if (nl) {
        text->len = (size_t)(nl - text->ptr) + 1;
        text->ptr[text->len] = '\0';
    } else if (text->len < window) {
        text->len = 0;
        text->ptr[0] = '\0';
    }
}

static void sha256_hex(const void *data, size_t len, char hex[65]) {
    uint8_t d[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data ? data : "", (CC_LONG)len, d);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) snprintf(hex + 2 * i, 3, "%02x", d[i]);
}

static bool response_proven(const char *nonce, const char *proof, const char *body, size_t len) {
    if (!nonce[0] || strlen(proof) != 64) return false;
    char sha[65], data[128], want[65];
    sha256_hex(body, len, sha);
    snprintf(data, sizeof(data), "%s\n%s", nonce, sha);
    if (!cluster_mac_hex("jucee proof v1\n", data, want)) return false;
    return timingsafe_bcmp(want, proof, 64) == 0;
}

bool http_response_proven(const char *nonce, const char *headers, const char *separator, size_t body_len) {
    if (!separator) return false;
    char proof[65] = "";
    for (const char *h = strstr(headers, "\r\n"); h && h < separator; h = strstr(h + 2, "\r\n")) {
        if (strncasecmp(h + 2, "X-Jucee-Proof: v1 ", 18) != 0) continue;
        sscanf(h + 20, "%64[0-9a-f]", proof);
        break;
    }
    return response_proven(nonce, proof, separator + 4, body_len);
}

static bool http_get_fd(int fd, const char *host, int port, const char *path,
                        char *out, size_t cap, int answer_ms) {
    if (fd < 0) return false;
    if (answer_ms > 0) {
        struct timeval io = {answer_ms / 1000, (answer_ms % 1000) * 1000};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &io, sizeof(io));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &io, sizeof(io));
    }

    buf req = {0};
    buf_printf(&req, "GET %s HTTP/1.0\r\nHost: %s:%d\r\n", path, host, port);
    cluster_sign(&req, "GET", path, "", 0);
    char sent_nonce[33];
    snprintf(sent_nonce, sizeof(sent_nonce), "%s", t_sign_nonce);
    buf_puts(&req, "Connection: close\r\n\r\n");
    send_all(fd, req.ptr, req.len);
    buf_free(&req);
    size_t used = 0;
    for (;;) {
        ssize_t n = recv(fd, out + used, cap - 1 - used, 0);
        if (n <= 0) break;
        used += (size_t)n;
        if (used + 1 >= cap) break;
    }
    close(fd);
    out[used] = '\0';
    const char *body = strstr(out, "\r\n\r\n");
    if (!body || strncmp(out, "HTTP/1.0 200", 12) != 0) {
        if (strncmp(out, "HTTP/1.1 200", 12) != 0) return false;
    }
    if (body) {
        const size_t length = strlen(body + 4);
        t_get_proven = http_response_proven(sent_nonce, out, body, length);
        memmove(out, body + 4, length + 1);
    }
    return true;
}

bool http_get_within(const char *host, int port, const char *path,
                            char *out, size_t cap, int answer_ms) {
    t_get_proven = false;
    return http_get_fd(connect_within(host, port, PROBE_CONNECT_MS),
                       host, port, path, out, cap, answer_ms);
}

bool http_get_direct(const char *host, int port, unsigned ifindex, const char *path,
                            char *out, size_t cap, int answer_ms) {
    t_get_proven = false;
    return http_get_fd(connect_raw(host, port, ifindex, PROBE_CONNECT_MS),
                       host, port, path, out, cap, answer_ms);
}

bool http_get_body(const char *host, int port, const char *path,
                          char *out, size_t cap) {
    return http_get_within(host, port, path, out, cap, 0);
}

const char *base_name(const char *path) {
    const char *slash = path ? strrchr(path, '/') : NULL;
    return slash ? slash + 1 : (path ? path : "");
}

void removed_path(char *out, size_t cap) {
    snprintf(out, cap, "%s", g_cfg.registry);
    char *dot = strrchr(out, '.');
    char *slash = strrchr(out, '/');
    if (dot && (!slash || dot > slash)) *dot = '\0';
    const size_t used = strlen(out);
    snprintf(out + used, cap > used ? cap - used : 0, "-removed.ini");
}

int str_ptr_cmp(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

int entry_ptr_cmp(const void *a, const void *b) {
    const reg_entry *x = *(const reg_entry *const *)a, *y = *(const reg_entry *const *)b;
    return strcmp(x->id ? x->id : "", y->id ? y->id : "");
}

bool json_object_whole(const char *s) {
    if (!s || s[0] != '{') return false;
    int depth = 0;
    bool in_string = false, escaped = false;
    for (const char *p = s; *p; p++) {
        if (in_string) {
            if (escaped) escaped = false;
            else if (*p == '\\') escaped = true;
            else if (*p == '"') in_string = false;
            continue;
        }
        if (*p == '"') in_string = true;
        else if (*p == '{') depth++;
        else if (*p == '}') {
            depth--;
            if (depth < 0) return false;
            if (depth == 0) {
                for (const char *t = p + 1; *t; t++)
                    if (*t != ' ' && *t != '\t' && *t != '\r' && *t != '\n') return false;
                return true;
            }
        }
    }
    return false;
}

long long human_bytes(const char *text) {
    if (!text || !*text) return 0;
    char *end = NULL;
    const double value = strtod(text, &end);
    if (end == text || value <= 0) return 0;
    while (*end == ' ') end++;
    double unit = 0;
    if (!strncasecmp(end, "KiB", 3)) unit = 1024.0;
    else if (!strncasecmp(end, "MiB", 3)) unit = 1024.0 * 1024;
    else if (!strncasecmp(end, "GiB", 3)) unit = 1024.0 * 1024 * 1024;
    else if (!strncasecmp(end, "TiB", 3)) unit = 1024.0 * 1024 * 1024 * 1024;
    else if (!strncasecmp(end, "KB", 2)) unit = 1000.0;
    else if (!strncasecmp(end, "MB", 2)) unit = 1000.0 * 1000;
    else if (!strncasecmp(end, "GB", 2)) unit = 1000.0 * 1000 * 1000;
    else if (!strncasecmp(end, "TB", 2)) unit = 1000.0 * 1000 * 1000 * 1000;
    else if (!strncasecmp(end, "B", 1)) unit = 1.0;
    if (unit <= 0) return 0;
    return (long long)(value * unit);
}

long long open_file_bytes(pid_t pid, long long *cache_out) {
    if (cache_out) *cache_out = 0;
    const int need = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, NULL, 0);
    if (need <= 0) return 0;
    struct proc_fdinfo *fds = malloc((size_t)need);
    if (!fds) return 0;
    const char *root = models_root();
    const size_t root_len = strlen(root);
    const int got = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, fds, need);
    long long best = 0;
    long long best_cache = 0;
    for (int i = 0; i < got / (int)sizeof(struct proc_fdinfo); i++) {
        if (fds[i].proc_fdtype != PROX_FDTYPE_VNODE) continue;
        struct vnode_fdinfowithpath info;
        if (proc_pidfdinfo(pid, fds[i].proc_fd, PROC_PIDFDVNODEPATHINFO,
                           &info, sizeof(info)) <= 0) continue;
        if ((info.pfi.fi_openflags & (O_WRONLY | O_RDWR)) == 0) continue;
        info.pvip.vip_path[sizeof(info.pvip.vip_path) - 1] = '\0';
        if (root_len == 0
            || strncmp(info.pvip.vip_path, root, root_len) != 0
            || info.pvip.vip_path[root_len] != '/') continue;
        struct stat st;
        if (stat(info.pvip.vip_path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (st.st_size > best) best = st.st_size;
        const char *rel = info.pvip.vip_path + root_len + 1;
        if (strncmp(rel, ".cache/", 7) == 0 && st.st_size > best_cache) best_cache = st.st_size;
    }
    free(fds);
    if (cache_out) *cache_out = best_cache;
    return best;
}

bool file_sha256(const char *path, char *out, size_t cap) {
    out[0] = '\0';
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    unsigned char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) CC_SHA256_Update(&ctx, buf, (CC_LONG)n);
    const bool ok = ferror(f) == 0;
    fclose(f);
    if (!ok) return false;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    if (cap < CC_SHA256_DIGEST_LENGTH * 2 + 1) return false;
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++)
        snprintf(out + i * 2, 3, "%02x", digest[i]);
    return true;
}

int free_port(int *held_fd) {
    if (held_fd) *held_fd = -1;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return 0;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    int port = 0;
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
        socklen_t len = sizeof(addr);
        if (getsockname(fd, (struct sockaddr *)&addr, &len) == 0)
            port = ntohs(addr.sin_port);
    }
    if (port > 0 && held_fd) {
        *held_fd = fd;
        return port;
    }
    close(fd);
    return port;
}

const char *json_value_end(const char *p) {
    if (!p) return NULL;
    if (*p == '"') {
        for (p++; *p; p++) {
            if (*p == '\\' && p[1]) { p++; continue; }
            if (*p == '"') return p + 1;
        }
        return NULL;
    }
    if (*p != '{' && *p != '[') {
        while (*p && *p != ',' && *p != '}' && *p != ']') p++;
        return p;
    }
    int depth = 0;
    bool in_string = false, escaped = false;
    for (; *p; p++) {
        if (in_string) {
            if (escaped) escaped = false;
            else if (*p == '\\') escaped = true;
            else if (*p == '"') in_string = false;
            continue;
        }
        if (*p == '"') in_string = true;
        else if (*p == '{' || *p == '[') depth++;
        else if (*p == '}' || *p == ']') {
            if (--depth == 0) return p + 1;
            if (depth < 0) return NULL;
        }
    }
    return NULL;
}

const char *json_top_value(const char *body, const char *key, const char **name_at) {
    const char *p = body;
    while (p && isspace((unsigned char)*p)) p++;
    if (!p || *p != '{') return NULL;
    p++;
    const size_t klen = strlen(key);
    for (;;) {
        while (isspace((unsigned char)*p) || *p == ',') p++;
        if (*p != '"') return NULL;
        const char *name = p;
        const char *name_end = json_value_end(p);
        if (!name_end) return NULL;
        p = name_end;
        while (isspace((unsigned char)*p)) p++;
        if (*p != ':') return NULL;
        p++;
        while (isspace((unsigned char)*p)) p++;
        const char *value = p;
        const char *value_end = json_value_end(value);
        if (!value_end) return NULL;
        if ((size_t)(name_end - name) == klen + 2 && strncmp(name + 1, key, klen) == 0) {
            if (name_at) *name_at = name;
            return value;
        }
        p = value_end;
    }
}

char *json_top_raw(const char *body, const char *key) {
    const char *v = json_top_value(body, key, NULL);
    const char *end = v ? json_value_end(v) : NULL;
    if (!end) return NULL;
    char *out = malloc((size_t)(end - v) + 1);
    if (!out) return NULL;
    memcpy(out, v, (size_t)(end - v));
    out[end - v] = '\0';
    return out;
}

char *json_without(const char *body, const char *key) {
    const char *name = NULL;
    const char *v = json_top_value(body, key, &name);
    const char *end = v ? json_value_end(v) : NULL;
    if (!end) return strdup(body ? body : "");
    const char *cut_from = name, *cut_to = end;
    const char *after = end;
    while (isspace((unsigned char)*after)) after++;
    if (*after == ',') cut_to = after + 1;
    else {
        const char *before = name;
        while (before > body && isspace((unsigned char)before[-1])) before--;
        if (before > body && before[-1] == ',') cut_from = before - 1;
    }
    const size_t head = (size_t)(cut_from - body);
    const size_t tail = strlen(cut_to);
    char *out = malloc(head + tail + 1);
    if (!out) return strdup(body);
    memcpy(out, body, head);
    memcpy(out + head, cut_to, tail + 1);
    return out;
}

void respond_cookie(int fd, int status, const char *cookie, const char *json) {
    char head[768];
    const int n = snprintf(head, sizeof(head),
                           "HTTP/1.0 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
                           "Cache-Control: no-store\r\nSet-Cookie: %s\r\nConnection: close\r\n\r\n",
                           status, status == 200 ? "OK" : "Error", strlen(json), cookie);
    send_all(fd, head, (size_t)n);
    send_all(fd, json, strlen(json));
}

void port_file(char *out, size_t cap) {
    const char *at = strrchr(g_cfg.registry, '/');
    if (at) snprintf(out, cap, "%.*s/port", (int)(at - g_cfg.registry), g_cfg.registry);
    else snprintf(out, cap, "port");
}

void port_holder(int port, char *out, size_t cap) {
    out[0] = '\0';
    char cmd[160];
    snprintf(cmd, sizeof(cmd), "/usr/sbin/lsof -w -nP -iTCP:%d -sTCP:LISTEN -Fpc 2>/dev/null", port);
    FILE *f = popen(cmd, "r");
    if (!f) return;
    char line[256], name[128] = "";
    long pid = 0;
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\n")] = '\0';
        if (line[0] == 'p' && !pid) pid = atol(line + 1);
        else if (line[0] == 'c' && !name[0]) snprintf(name, sizeof(name), "%s", line + 1);
    }
    pclose(f);
    if (pid > 0) snprintf(out, cap, "%s (pid %ld)", name[0] ? name : "a process", pid);
}

bool port_held_elsewhere(int port, char *holder, size_t cap) {
    holder[0] = '\0';
    bool refused = false;
    for (int v6 = 0; v6 < 2 && !refused; v6++) {
        const int fd = socket(v6 ? AF_INET6 : AF_INET, SOCK_STREAM, 0);
        if (fd < 0) continue;
        int r;
        if (v6) {
            int one = 1;
            setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &one, sizeof(one));
            struct sockaddr_in6 a;
            memset(&a, 0, sizeof(a));
            a.sin6_family = AF_INET6;
            a.sin6_port = htons((uint16_t)port);
            a.sin6_addr = in6addr_any;
            r = bind(fd, (struct sockaddr *)&a, sizeof(a));
        } else {
            struct sockaddr_in a;
            memset(&a, 0, sizeof(a));
            a.sin_family = AF_INET;
            a.sin_port = htons((uint16_t)port);
            a.sin_addr.s_addr = INADDR_ANY;
            r = bind(fd, (struct sockaddr *)&a, sizeof(a));
        }
        refused = r != 0 && errno == EADDRINUSE;
        close(fd);
    }
    if (!refused) return false;
    port_holder(port, holder, cap);
    return holder[0] != '\0';
}

bool port_free_here(int port, char *holder, size_t cap) {
    holder[0] = '\0';
    if (port == g_cfg.port) return true;
    return !port_held_elsewhere(port, holder, cap);
}

void *port_restart_main(void *arg) {
    (void)arg;
    sleep(1);
    log_line("port: stopping, for the app to start this supervisor on the cluster's new port");
    exit(0);
}

bool local_addr_for(const char *host, int port, char *out, size_t cap) {
    char ip[64];
    if (port <= 0 || !resolve_v4(host, ip, sizeof(ip))) return false;
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return false;
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, ip, &sa.sin_addr);
    bool ok = false;
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) == 0) {
        struct sockaddr_in me;
        socklen_t len = sizeof(me);
        if (getsockname(fd, (struct sockaddr *)&me, &len) == 0) {
            char text[INET_ADDRSTRLEN] = "";
            inet_ntop(AF_INET, &me.sin_addr, text, sizeof(text));
            if (text[0]) {
                snprintf(out, cap, "%s", text);
                ok = true;
            }
        }
    }
    close(fd);
    return ok;
}

bool file_lock_held(int fd) {
    struct flock probe = { .l_start = 0, .l_len = 0, .l_type = F_RDLCK, .l_whence = SEEK_SET };
    return fcntl(fd, F_GETLK, &probe) == 0 && probe.l_type != F_UNLCK;
}

bool state_serving(const char *state) {
    return run_state_up(run_state_from_name(state));
}

bool state_has_engine(const char *state) {
    const run_state theirs = run_state_from_name(state);
    return run_state_up(theirs) || theirs == RUN_STOPPING;
}

bool json_top_has(const char *body, size_t blen, const char *key) {
    const size_t klen = strlen(key);
    int depth = 0;
    for (size_t i = 0; i < blen; i++) {
        const char c = body[i];
        if (c == '{' || c == '[') { depth++; continue; }
        if (c == '}' || c == ']') { depth--; continue; }
        if (c != '"') continue;
        const size_t start = ++i;
        while (i < blen && body[i] != '"') {
            if (body[i] == '\\') i++;
            i++;
        }
        if (i >= blen) return false;
        if (depth != 1 || i - start != klen || memcmp(body + start, key, klen) != 0) continue;
        size_t j = i + 1;
        while (j < blen && isspace((unsigned char)body[j])) j++;
        if (j < blen && body[j] == ':') return true;
    }
    return false;
}

void query_value(const char *query, const char *key, char *out, size_t cap) {
    if (out && cap) out[0] = '\0';
    if (!query || !key || !key[0] || !out || cap < 2) return;
    const size_t klen = strlen(key);
    for (const char *at = query; at && *at; ) {
        const char *next = strchr(at, '&');
        const size_t len = next ? (size_t)(next - at) : strlen(at);
        if (len > klen && strncmp(at, key, klen) == 0 && at[klen] == '=') {
            size_t n = len - klen - 1;
            if (n >= cap) n = cap - 1;
            memcpy(out, at + klen + 1, n);
            out[n] = '\0';
            return;
        }
        if (!next) break;
        at = next + 1;
    }
}

void query_decode(const char *in, char *out, size_t cap) {
    size_t j = 0;
    if (!out || cap == 0) return;
    for (size_t i = 0; in && in[i] && j + 1 < cap; i++) {
        if (in[i] == '%' && in[i + 1] && in[i + 2]) {
            char hex[3] = { in[i + 1], in[i + 2], '\0' };
            char *end = NULL;
            long value = strtol(hex, &end, 16);
            if (end && *end == '\0') { out[j++] = (char)value; i += 2; continue; }
        }
        out[j++] = in[i] == '+' ? ' ' : in[i];
    }
    out[j] = '\0';
}

bool file_wanted(const char *want, const char *name) {
    if (!want[0]) return false;
    if (strcmp(want, "1") == 0 || strcmp(want, "true") == 0) return true;
    for (const char *at = want; *at; ) {
        const char *next = strchr(at, ',');
        const size_t len = next ? (size_t)(next - at) : strlen(at);
        char token[256], decoded[256];
        size_t n = len < sizeof(token) ? len : sizeof(token) - 1;
        memcpy(token, at, n);
        token[n] = '\0';
        query_decode(token, decoded, sizeof(decoded));
        if (strcmp(decoded, name) == 0) return true;
        if (!next) break;
        at = next + 1;
    }
    return false;
}

void url_escape_name(buf *b, const char *s) {
    static const char *hex = "0123456789ABCDEF";
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        const unsigned char c = *p;
        const bool plain = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
                        || (c >= '0' && c <= '9')
                        || c == '-' || c == '.' || c == '_' || c == '~';
        if (plain) buf_putc_write(b, (char)c);
        else {
            buf_putc_write(b, '%');
            buf_putc_write(b, hex[c >> 4]);
            buf_putc_write(b, hex[c & 0xf]);
        }
    }
}

int json_strings(const char *body, const char *key, char out[][64], int max) {
    if (!body) return 0;
    char needle[64];
    snprintf(needle, sizeof(needle), "\"%s\"", key);
    const char *at = NULL;
    for (const char *p = strstr(body, needle); p; p = strstr(p + 1, needle)) {
        const char *c = p + strlen(needle);
        while (*c == ' ' || *c == '\t') c++;
        if (*c != ':') continue;
        c++;
        while (*c == ' ' || *c == '\t') c++;
        if (*c == '[') { at = c + 1; break; }
    }
    int n = 0;
    while (at && *at && *at != ']' && n < max) {
        if (*at != '"') { at++; continue; }
        at++;
        size_t j = 0;
        while (*at && *at != '"' && j + 1 < 64) out[n][j++] = *at++;
        out[n][j] = '\0';
        if (*at != '"') break;
        at++;
        if (j) n++;
    }
    return n;
}

bool file_has_gguf(const char *path) {
    char magic[4] = "";
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    const bool ok = pread(fd, magic, sizeof(magic), 0) == (ssize_t)sizeof(magic) &&
                    memcmp(magic, "GGUF", 4) == 0;
    close(fd);
    return ok;
}

static char *json_document_at(const char *text) {
    const char *start = text ? strchr(text, '{') : NULL;
    if (!start) return NULL;
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (const char *c = start; *c; c++) {
        if (in_string) {
            if (escaped) escaped = false;
            else if (*c == '\\') escaped = true;
            else if (*c == '"') in_string = false;
            continue;
        }
        if (*c == '"') { in_string = true; continue; }
        if (*c == '{') depth++;
        if (*c != '}') continue;
        depth--;
        if (depth != 0) continue;
        const size_t len = (size_t)(c - start) + 1;
        char *copy = malloc(len + 1);
        if (!copy) return NULL;
        memcpy(copy, start, len);
        copy[len] = '\0';
        return copy;
    }
    return NULL;
}

jv *json_object_with(const char *text, const char *key, const char *value, char **held) {
    *held = json_document_at(text);
    if (!*held) return NULL;
    jv *doc = jv_parse(*held);
    if (!doc) { free(*held); *held = NULL; return NULL; }
    const jv *field = key ? jv_get(doc, key) : NULL;
    const bool match = value ? (jv_is_str(field) && !strcmp(jv_str(field), value)) : field != NULL;
    if (key && !match) {
        jv_free(doc);
        free(*held);
        *held = NULL;
        return NULL;
    }
    return doc;
}

bool bytes_of_hex(const char *h, uint8_t *out, size_t n) {
    if (strlen(h) != 2 * n) return false;
    for (size_t i = 0; i < n; i++) {
        unsigned v;
        if (!isxdigit((unsigned char)h[2 * i]) || !isxdigit((unsigned char)h[2 * i + 1]) ||
            sscanf(h + 2 * i, "%2x", &v) != 1) return false;
        out[i] = (uint8_t)v;
    }
    return true;
}

void console_version(char *out, size_t cap) {
    uint64_t h = 1469598103934665603ULL;
    const char *names[] = {"index.html", "app.js", "styles.css"};
    for (size_t i = 0; i < 3; i++) {
        char path[MAX_PATH_LEN];
        path_join(path, sizeof(path), g_cfg.console_dir, names[i]);
        FILE *f = fopen(path, "rb");
        if (!f) continue;
        unsigned char chunk[8192];
        size_t n;
        while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0)
            for (size_t j = 0; j < n; j++) {
                h ^= chunk[j];
                h *= 1099511628211ULL;
            }
        fclose(f);
    }
    snprintf(out, cap, "%016llx-%s", (unsigned long long)h, SUP_VERSION);
}

bool read_file(const char *path, buf *out) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    unsigned char chunk[8192];
    size_t n;
    while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
        buf_reserve(out, n);
        memcpy(out->ptr + out->len, chunk, n);
        out->len += n;
        out->ptr[out->len] = '\0';
    }
    fclose(f);
    return true;
}

size_t send_all(int fd, const void *data, size_t len) {
    const char *p = data;
    size_t left = len;
    while (left > 0) {
        ssize_t n = send(fd, p, left, 0);
        if (n <= 0) return len - left;
        p += n;
        left -= (size_t)n;
    }
    return len;
}

static void respond_with_proof(int fd, int status, const char *ctype, const void *body, size_t len,
                               const char *extra, bool prove) {
    char head[2048];
    const char *reason = status == 200 ? "OK" : status == 404 ? "Not Found"
                       : status == 501 ? "Not Implemented" : "Error";
    char allow[300] = "";
    if (request_origin[0] && origin_on_this_network(request_origin))
        snprintf(allow, sizeof(allow), "Access-Control-Allow-Origin: %s\r\n", request_origin);
    char proof[100] = "";
    if (request_proof_nonce[0] && prove) {
        char sha[65], data[128], mac[65];
        sha256_hex(body, len, sha);
        snprintf(data, sizeof(data), "%s\n%s", request_proof_nonce, sha);
        if (cluster_mac_hex("jucee proof v1\n", data, mac))
            snprintf(proof, sizeof(proof), "X-Jucee-Proof: v1 %s\r\n", mac);
    }
    int n = snprintf(head, sizeof(head),
                     "HTTP/1.0 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
                     "Cache-Control: no-store\r\n%s%s%s"
                     "Connection: close\r\n\r\n",
                     status, reason, ctype, len, allow, proof, extra ? extra : "");
    send_all(fd, head, (size_t)n);
    if (len) send_all(fd, body, len);
}

void respond_with(int fd, int status, const char *ctype, const void *body, size_t len,
                  const char *extra) {
    respond_with_proof(fd, status, ctype, body, len, extra, status == 200);
}

void respond(int fd, int status, const char *ctype, const void *body, size_t len) {
    respond_with(fd, status, ctype, body, len, NULL);
}

void respond_json(int fd, int status, buf *b) {
    respond(fd, status, "application/json", b->ptr ? b->ptr : "", b->len);
}

void respond_json_proven(int fd, int status, buf *b) {
    respond_with_proof(fd, status, "application/json", b->ptr ? b->ptr : "", b->len, NULL, true);
}

void respond_error(int fd, int status, const char *type, const char *message) {
    buf b = {0};
    buf_puts(&b, "{\"error\":{\"type\":");
    json_escape(&b, type);
    buf_puts(&b, ",\"code\":");
    json_escape(&b, type);
    buf_puts(&b, ",\"message\":");
    json_escape(&b, message);
    buf_puts(&b, "}}");
    respond_json(fd, status, &b);
    buf_free(&b);
}

void respond_held(int fd, const char *message) {
    char holder[128] = "";
    time_t until = 0;
    pthread_mutex_lock(&g_load_hold_mu);
    until = g_load_hold_until;
    snprintf(holder, sizeof(holder), "%s", g_load_hold_by);
    pthread_mutex_unlock(&g_load_hold_mu);
    const long left = until > time(NULL) ? (long)(until - time(NULL)) : 0;
    buf b = {0};
    buf_puts(&b, "{\"error\":{\"type\":\"load_held\",\"code\":\"load_held\",\"message\":");
    json_escape(&b, message);
    buf_puts(&b, ",\"held_by\":");
    json_escape(&b, holder[0] ? holder : "a queue job");
    buf_printf(&b, ",\"until\":%lld,\"retry_after\":%d}}", (long long)until,
               left > 0 && left < LOAD_HOLD_RETRY_SECONDS ? (int)left : LOAD_HOLD_RETRY_SECONDS);
    char extra[64];
    snprintf(extra, sizeof(extra), "Retry-After: %d\r\n", LOAD_HOLD_RETRY_SECONDS);
    respond_with(fd, 503, "application/json", b.ptr ? b.ptr : "", b.len, extra);
    buf_free(&b);
}

void free_request_body(char **p) {
    free(*p);
    *p = NULL;
}

const char *bench_self_ip(void) {
    return strcmp(g_cfg.host, "0.0.0.0") == 0 || !g_cfg.host[0] ? "127.0.0.1" : g_cfg.host;
}
