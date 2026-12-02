#define _DARWIN_C_SOURCE
#define __STDC_WANT_LIB_EXT1__ 1

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <libproc.h>
#include <math.h>
#include <stdio.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "access.h"
#include "cluster.h"
#include "launch.h"
#include "planner.h"
#include "relay.h"
#include "restore.h"
#include "settings.h"
#include "status.h"
#include "supervisor.h"
#include "update.h"
#include "util.h"

#define RESTORE_CTX 8192
#define RESTORE_TRACE_MAX (64u << 20)
#define RESTORE_DISK_RESERVE (3ull << 30)
#define RESTORE_INFERENCE_MAX (128u << 10)
#define RESTORE_MARK_MAX (2u * MAX_PATH_LEN + 1024u)
static const char pending_mark[] = ".pending";

static pthread_mutex_t restore_mu = PTHREAD_MUTEX_INITIALIZER;
static struct stat self_at_start;
static void recover_occupancy(void);

void restore_identify_supervisor(void) {
    const char *self = _dyld_get_image_name(0);
    if (self) (void)stat(self, &self_at_start);
    recover_occupancy();
}

static bool restore_cluster_keyed(void) {
    uint8_t key[32];
    const bool keyed = cluster_key(key);
    memset_s(key, sizeof(key), 0, sizeof(key));
    return keyed;
}

static bool restore_authorized(int fd) {
    if (peer_is_loopback(fd))
        return (g_app_token[0] && strlen(request_app_token) == 64 &&
                timingsafe_bcmp(request_app_token, g_app_token, 64) == 0) || c2_bearer_ok();
    if (restore_cluster_keyed()) return c2_bearer_ok();
    char key[API_KEY_MAX + 1];
    const bool keyed = api_key_read(key);
    memset_s(key, sizeof(key), 0, sizeof(key));
    return keyed ? c2_bearer_ok() : true;
}

static bool restore_id(const char *text) {
    return strlen(text) == 32 && strspn(text, "0123456789abcdef") == 32;
}

static bool full_string(const jv *value) {
    return jv_is_str(value) && strlen(value->s) == (size_t)value->len;
}

static bool nonzero_hex_word(const jv *value) {
    return full_string(value) && value->len == 16 && strspn(value->s, "0123456789abcdef") == 16 &&
        strcmp(value->s, "0000000000000000");
}

static pid_t parse_pid(const char *text, size_t len) {
    if (!len || len > 10 || text[0] == '0') return 0;
    long pid = 0;
    for (size_t i = 0; i < len; i++) {
        if (text[i] < '0' || text[i] > '9') return 0;
        pid = pid * 10 + (text[i] - '0');
    }
    return pid <= INT_MAX ? (pid_t)pid : 0;
}

static int private_dir(int parent, const char *name, bool create) {
    if (create && mkdirat(parent, name, 0700) != 0 && errno != EEXIST) return -1;
    int fd = openat(parent, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st, enclosing;
    if (fstat(fd, &st) == 0 && fstat(parent, &enclosing) == 0 && st.st_dev == enclosing.st_dev &&
        st.st_uid == geteuid() && (st.st_mode & 07777) == 0700) return fd;
    close(fd);
    errno = EPERM;
    return -1;
}

static int actual_app_dir(void) {
    char home[MAX_PATH_LEN];
    if (home_dir()[0] != '/' || !realpath(home_dir(), home)) return -1;
    int dir = open(home, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dir < 0) return -1;
    int app = openat(dir, STATE_DIR_NAME, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    close(dir);
    if (app < 0) return -1;
    struct stat st;
    if (fstat(app, &st) == 0 && st.st_uid == geteuid() && !(st.st_mode & 0022)) return app;
    close(app);
    errno = EPERM;
    return -1;
}

static bool create_mark(int dir, const char *name, const char *data, size_t len);
static bool read_mark(int dir, const char *name, char *data, size_t len);
static bool exists(int dir, const char *name);

static int session_dir(int app, const char *id, bool create) {
    const int root = private_dir(app, "restore-check", create);
    if (root < 0) return -1;
    bool fresh = false;
    if (create) {
        fresh = mkdirat(root, id, 0700) == 0;
        if (!fresh && errno != EEXIST) { const int err = errno; close(root); errno = err; return -1; }
    }
    int session = private_dir(root, id, false);
    if (session >= 0 && !(fresh ? create_mark(session, "owner", NULL, 0) : read_mark(session, "owner", NULL, 0))) {
        close(session);
        session = -1;
        errno = EPERM;
    }
    const int err = errno;
    close(root);
    errno = err;
    return session;
}

static int generation_dir(int session, const char *id, bool create) {
    const int root = private_dir(session, "generations", create);
    if (root < 0) return -1;
    const int gen = private_dir(root, id, create);
    const int err = errno;
    close(root);
    errno = err;
    return gen;
}

static bool exists(int dir, const char *name) {
    struct stat st;
    return fstatat(dir, name, &st, AT_SYMLINK_NOFOLLOW) == 0 || errno != ENOENT;
}

static bool pending_safe(int dir, const struct stat *st) {
    struct stat parent;
    return fstat(dir, &parent) == 0 && st->st_dev == parent.st_dev && st->st_uid == geteuid() &&
           S_ISREG(st->st_mode) && st->st_nlink == 1 && (st->st_mode & 07777) == 0600 &&
           st->st_size >= 0 && st->st_size <= RESTORE_MARK_MAX;
}

static bool create_mark(int dir, const char *name, const char *data, size_t len) {
    if (exists(dir, name)) { errno = EEXIST; return false; }
    struct stat stale;
    if (len && fstatat(dir, pending_mark, &stale, AT_SYMLINK_NOFOLLOW) == 0 &&
        (!pending_safe(dir, &stale) || unlinkat(dir, pending_mark, 0) != 0)) return false;
    const char *stage = len ? pending_mark : name;
    const int fd = openat(dir, stage, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    const bool wrote = (len == 0 || write(fd, data, len) == (ssize_t)len) && fsync(fd) == 0;
    const bool closed = close(fd) == 0;
    if (wrote && closed && (!len || renameatx_np(dir, stage, dir, name, RENAME_EXCL) == 0)) return true;
    const int err = errno;
    (void)unlinkat(dir, stage, 0);
    errno = err;
    return false;
}

static bool read_mark(int dir, const char *name, char *data, size_t len) {
    const int fd = openat(dir, name, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    const bool ok = fstat(fd, &st) == 0 && pending_safe(dir, &st) &&
                    st.st_size == (off_t)len && (!len || read(fd, data, len) == (ssize_t)len);
    close(fd);
    return ok;
}

static bool fence_mark(int dir, const char *name) {
    return create_mark(dir, name, NULL, 0) || (errno == EEXIST && read_mark(dir, name, NULL, 0));
}

static bool authorized_mark(int dir, const char *name, bool publish) {
    char word;
    return (publish && create_mark(dir, name, "1", 1)) ||
        (read_mark(dir, name, &word, 1) && word == '1');
}

enum { RESULT_DISCARDABLE = 'D', RESULT_FROZEN = 'F' };
static char generation_result(int dir) {
    char value;
    return read_mark(dir, "result", &value, 1) &&
        (value == RESULT_DISCARDABLE || value == RESULT_FROZEN) ? value : 0;
}

typedef struct { uint64_t sec, usec; } rank_birth;
typedef struct { char check[33], generation[33]; } occupancy_receipt;
typedef struct {
    pid_t pid;
    bool ready, exited, status_closed;
    int wait_status;
    int status_fd;
    uint64_t drain_deadline;
    char registration_tag[17];
    char code[48], message[192];
} local_rank;
static struct {
    occupancy_receipt owner;
    char model[128], phase[8];
    char lead_id[32], worker_id[32];
    char peer[128], build[3][65], route_generation[17];
    int stages, count, http_port, peer_port;
    bool lead, recovered, failed, freezing, finalized, weights_invalid;
    int weights[2], generation_fd;
    struct stat admitted[2];
    char invalid_record[384];
    bool invalid_record_stored;
    unsigned requests;
    local_rank ranks[2];
} active;

static bool process_birth(pid_t pid, rank_birth *born) {
    struct proc_bsdinfo info;
    if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, (int)sizeof(info)) != (int)sizeof(info)) return false;
    born->sec = info.pbi_start_tvsec;
    born->usec = info.pbi_start_tvusec;
    return true;
}

static bool read_birth(int trace, const char *name, rank_birth *born) {
    return read_mark(trace, name, (char *)born, sizeof(*born)) && born->sec && born->usec < 1000000;
}

static void read_recovered_owner(int root) {
    active.recovered = active.failed = true;
    if (root < 0 || !read_mark(root, "active", (char *)&active.owner, sizeof(active.owner)) ||
        active.owner.check[32] || active.owner.generation[32] ||
        !restore_id(active.owner.check) || !restore_id(active.owner.generation) ||
        !strcmp(active.owner.check, active.owner.generation))
        memset(&active.owner, 0, sizeof(active.owner));
}

static bool matching(const char *check, const char *generation) {
    return !strcmp(check, active.owner.check) && (!generation || !strcmp(generation, active.owner.generation));
}

static void reap_local(local_rank *rank) {
    if (rank->pid <= 0 || rank->exited) return;
    if (waitpid(rank->pid, &rank->wait_status, WNOHANG) == rank->pid) {
        rank->exited = true;
        rank->drain_deadline = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + 5ull * 1000000000;
    }
}

static bool generation_gone(int gen, const char *generation) {
    const int trace = private_dir(gen, generation, false);
    if (trace < 0) return errno == ENOENT;
    DIR *entries = fdopendir(trace);
    if (!entries) { close(trace); return false; }
    bool gone = true;
    while (gone) {
        errno = 0;
        const struct dirent *entry = readdir(entries);
        if (!entry) { gone = errno == 0; break; }
        if (strncmp(entry->d_name, "rank-", 5)) continue;
        const pid_t pid = parse_pid(entry->d_name + 5, strlen(entry->d_name + 5));
        rank_birth then, now;
        if (!pid || !read_birth(trace, entry->d_name, &then)) gone = false;
        else if (process_birth(pid, &now)) gone = then.sec != now.sec || then.usec != now.usec;
        else gone = kill(pid, 0) < 0 && errno == ESRCH;
    }
    closedir(entries);
    return gone;
}

static void recover_occupancy(void) {
    const int app = actual_app_dir();
    if (app < 0) return;
    const int root = private_dir(app, "restore-check", false);
    const bool reserved = root >= 0 ? exists(root, "active") : errno != ENOENT;
    close(app);
    if (reserved && engine_proof_claim()) read_recovered_owner(root);
    if (root >= 0) close(root);
}

static uint64_t free_bytes(int dir) {
    struct statvfs vol;
    return fstatvfs(dir, &vol) == 0 ? (uint64_t)vol.f_bavail * (uint64_t)vol.f_frsize : 0;
}

static bool same_executable(const struct stat *a, const struct stat *b) {
    return a->st_ino == b->st_ino && a->st_dev == b->st_dev && a->st_size == b->st_size &&
           a->st_ctimespec.tv_sec == b->st_ctimespec.tv_sec && a->st_ctimespec.tv_nsec == b->st_ctimespec.tv_nsec &&
           a->st_mtimespec.tv_sec == b->st_mtimespec.tv_sec && a->st_mtimespec.tv_nsec == b->st_mtimespec.tv_nsec;
}

static bool active_weights_unchanged(void) {
    if (active.recovered || active.finalized) return false;
    if (active.weights_invalid) {
        if (!active.invalid_record_stored && active.invalid_record[0])
            active.invalid_record_stored = create_mark(active.generation_fd, "weights-invalid", active.invalid_record,
                                                       strlen(active.invalid_record));
        return false;
    }
    for (int i = 0; i < 2; i++) {
        struct stat now;
        const bool read = fstat(active.weights[i], &now) == 0;
        if (read && same_executable(&active.admitted[i], &now)) continue;
        active.weights_invalid = active.failed = true;
        const char *which = i ? "DFlash companion" : "Muse target";
        const char *reason = read ? "file identity, size or timestamps changed" : "file identity could not be checked";
        char *record = active.invalid_record;
        const size_t cap = sizeof(active.invalid_record);
        int len = snprintf(record, cap, "%s: %s\n", which, reason);
        if (read && len > 0 && (size_t)len < cap)
            len += snprintf(record + len, cap - (size_t)len,
                            "Observed dev=%llu ino=%llu size=%lld ctime=%lld.%09ld mtime=%lld.%09ld\n",
                            (unsigned long long)now.st_dev, (unsigned long long)now.st_ino, (long long)now.st_size,
                            (long long)now.st_ctimespec.tv_sec, now.st_ctimespec.tv_nsec,
                            (long long)now.st_mtimespec.tv_sec, now.st_mtimespec.tv_nsec);
        if (len > 0 && (size_t)len < cap)
            active.invalid_record_stored = create_mark(active.generation_fd, "weights-invalid", record, (size_t)len);
        for (int n = 0; n < active.count; n++) {
            local_rank *rank = &active.ranks[n];
            snprintf(rank->code, sizeof(rank->code), "weights-changed");
            snprintf(rank->message, sizeof(rank->message), "%s: %s.", which, reason);
        }
        return false;
    }
    return true;
}

static const char *const build_keys[] = {"supervisorSha256", "serverSha256", "workerSha256"};

static bool build_read(char out[3][65], struct stat *program, int rank_program) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static struct { struct stat stat; char hash[65]; } cache[3];
    const char *paths[] = { _dyld_get_image_name(0),
        g_cfg.self_cmd[0] ? g_cfg.self_cmd : g_engine, g_engine_cli };
    bool ok = true;
    pthread_mutex_lock(&mu);
    for (int i = 0; i < 3; i++) {
        struct stat before, after;
        const char *path = paths[i];
        if (!path || stat(path, &before) != 0 || !S_ISREG(before.st_mode) ||
            (i == 0 && !same_executable(&before, &self_at_start))) { ok = false; break; }
        if (!cache[i].hash[0] || !same_executable(&before, &cache[i].stat)) {
            cache[i].hash[0] = '\0';
            if (!file_sha256(path, out[i], 65) || stat(path, &after) != 0 ||
                !same_executable(&before, &after)) { ok = false; break; }
            cache[i].stat = before;
            memcpy(cache[i].hash, out[i], 65);
        } else {
            memcpy(out[i], cache[i].hash, 65);
        }
        if (program && i == rank_program) *program = before;
    }
    pthread_mutex_unlock(&mu);
    return ok;
}

static void build_put(buf *b, const char hashes[3][65]) {
    buf_putc_write(b, '{');
    for (int i = 0; i < 3; i++) {
        if (i) buf_putc_write(b, ',');
        json_escape(b, build_keys[i]);
        buf_putc_write(b, ':');
        json_escape(b, hashes[i]);
    }
    buf_putc_write(b, '}');
}

static const char *restore_held(bool claimed) {
    if (!claimed) {
        const char *held = machine_holds_install();
        if (held) return held;
    }
    pthread_mutex_lock(&g_bench.mu);
    const bool benching = g_bench.active;
    pthread_mutex_unlock(&g_bench.mu);
    if (benching) return "a benchmark is running";
    if (answers_in_flight() > 0 || sends_in_flight() > 0) return "a request or peer transfer is active";
    pthread_mutex_lock(&g_pull.mu);
    const bool pull = g_pull.active || g_pull.staged;
    pthread_mutex_unlock(&g_pull.mu);
    char dir[MAX_PATH_LEN], manifest[MAX_PATH_LEN];
    state_updates_dir(dir, sizeof(dir));
    path_join(manifest, sizeof(manifest), dir, "Jucee.app.json");
    if (pull || access(manifest, F_OK) == 0) return "a transfer or install is pending";
    pthread_mutex_lock(&g_dl.mu);
    const bool download = g_dl.active || g_dl.queue_n > 0;
    pthread_mutex_unlock(&g_dl.mu);
    if (download) return "a download is queued or active";
    pthread_mutex_lock(&g_reload_mu);
    const bool reloading = g_reload_owner != 0;
    pthread_mutex_unlock(&g_reload_mu);
    return reloading ? "the user's model is reloading" : NULL;
}

static const muse_restore_span restore_cuts[2][3] = {
    {{0, 59}, {60, MUSE_RESTORE_LAYERS - 1}},
    {{0, 59}, {60, 60}, {61, MUSE_RESTORE_LAYERS - 1}},
};

static const muse_restore_span *local_spans(bool lead, int stages) {
    return restore_cuts[stages - 2] + (lead ? 0 : 1);
}

static void rank_layers(muse_restore_span span, char out[32]) {
    if (span.last == MUSE_RESTORE_LAYERS - 1) snprintf(out, 32, "%d:output", span.first);
    else snprintf(out, 32, "%d:%d", span.first, span.last);
}

static void string_field(buf *b, const char *key, const char *value) {
    buf_printf(b, ",\"%s\":", key);
    json_escape(b, value);
}

static bool rank_failed(const local_rank *rank) {
    return rank->status_closed || rank->code[0];
}

static void stop_rank_reader(const local_rank *rank) {
    if (rank->status_fd >= 0 && !rank->status_closed) (void)shutdown(rank->status_fd, SHUT_RD);
}

static bool rank_draining(local_rank *rank) {
    if (!rank->exited || rank_failed(rank)) return false;
    if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < rank->drain_deadline) return true;
    snprintf(rank->code, sizeof(rank->code), "status-drain-timeout");
    snprintf(rank->message, sizeof(rank->message), "The exiting rank did not finish its status stream.");
    stop_rank_reader(rank);
    return false;
}

static void rank_put(buf *b, const char *role, const char *layers, const local_rank *rank, bool own_check, bool ready) {
    const bool failed = rank_failed(rank);
    buf_puts(b, "{\"runId\":"); json_escape(b, active.owner.generation);
    string_field(b, "role", role);
    string_field(b, "layers", layers);
    string_field(b, "state", run_state_name(failed ? RUN_FAILED : ready && !rank->exited ? RUN_READY : RUN_STARTING));
    buf_printf(b, ",\"processId\":%d", rank->exited ? 0 : (int)rank->pid);
    if (own_check && ready && !rank->exited && !failed && rank->registration_tag[0])
        string_field(b, "registrationTag", rank->registration_tag);
    if (failed && own_check) {
        buf_puts(b, ",\"failure\":{\"code\":");
        json_escape(b, rank->code[0] ? rank->code : rank->exited ? "engine-exit" : "status-closed");
        string_field(b, "message", rank->message[0] ? rank->message :
                     rank->exited ? "The private rank exited." : "The rank's status channel closed.");
        buf_puts(b, ",\"exitCode\":");
        if (rank->exited && WIFEXITED(rank->wait_status)) buf_printf(b, "%d", WEXITSTATUS(rank->wait_status));
        else buf_puts(b, "null");
        buf_puts(b, ",\"signal\":");
        if (rank->exited && WIFSIGNALED(rank->wait_status)) buf_printf(b, "%d", WTERMSIG(rank->wait_status));
        else buf_puts(b, "null");
        buf_putc_write(b, '}');
    }
    buf_putc_write(b, '}');
}

static bool trace_sealed(int session, const char *generation, pid_t pid);
static int worker_registration(int session, const char *generation, pid_t pid, muse_restore_span span, char tag[17]);

typedef struct {
    occupancy_receipt owner;
    pid_t pid;
    int port, peer_port, stages;
    char peer[128], lead_id[32], worker_id[32], model[128], phase[8], build[3][65];
} coordinator_claim;

static bool coordinator_live(const char *check, const char *generation) {
    if (!matching(check, generation) || !active.lead || active.count != 1 ||
        active.failed || active.freezing || active.finalized) return false;
    local_rank *rank = &active.ranks[0];
    reap_local(rank);
    return rank->pid > 0 && !rank->exited && !rank_failed(rank) && active_weights_unchanged();
}

static coordinator_claim coordinator_snapshot(const char *check, const char *generation) {
    coordinator_claim claim = {0};
    if (!coordinator_live(check, generation)) return claim;
    claim.owner = active.owner;
    claim.pid = active.ranks[0].pid;
    claim.port = active.http_port;
    claim.peer_port = active.peer_port;
    claim.stages = active.stages;
    memcpy(claim.peer, active.peer, sizeof(claim.peer));
    memcpy(claim.lead_id, active.lead_id, sizeof(claim.lead_id));
    memcpy(claim.worker_id, active.worker_id, sizeof(claim.worker_id));
    memcpy(claim.model, active.model, sizeof(claim.model));
    memcpy(claim.phase, active.phase, sizeof(claim.phase));
    memcpy(claim.build, active.build, sizeof(claim.build));
    return claim;
}

static bool field_equals(const jv *doc, const char *key, const char *expected) {
    const jv *value = jv_get(doc, key);
    return full_string(value) && !strcmp(value->s, expected);
}

static bool cohort_registrations(const coordinator_claim *claim, char tags[2][17]) {
    char path[80], reply[4096];
    snprintf(path, sizeof(path), RESTORE_PATH "%s", claim->owner.check);
    if (!http_get_within(claim->peer, claim->peer_port, path, reply, sizeof(reply), 2000) ||
        (restore_cluster_keyed() && !t_get_proven))
        return false;
    jv *doc = jv_parse(reply);
    const jv *build = jv_get(doc, "build"), *ranks = jv_get(doc, "localRanks");
    bool valid = field_equals(doc, "nodeId", claim->worker_id) && field_equals(doc, "role", "worker") &&
        field_equals(doc, "coordinatorId", claim->lead_id) && field_equals(doc, "workerId", claim->worker_id) &&
        field_equals(doc, "restoreCheck", claim->owner.check) && field_equals(doc, "runId", claim->owner.generation) &&
        field_equals(doc, "modelId", claim->model) && field_equals(doc, "phase", claim->phase) &&
        field_equals(doc, "thermalState", "nominal") && field_equals(doc, "state", "ready") &&
        jv_num(jv_get(doc, "stages"), 0) == claim->stages && jv_is_false(jv_get(doc, "drainingStatus")) &&
        jv_is_arr(ranks) && jv_len(ranks) == claim->stages - 1;
    for (int i = 0; valid && i < 3; i++) valid = field_equals(build, build_keys[i], claim->build[i]);
    const double primary = jv_num(jv_get(doc, "processId"), 0);
    for (int i = 0; valid && i < claim->stages - 1; i++) {
        const jv *rank = jv_at(ranks, i), *tag = jv_get(rank, "registrationTag");
        const double pid = jv_num(jv_get(rank, "processId"), 0);
        char layers[32];
        rank_layers(local_spans(false, claim->stages)[i], layers);
        valid = field_equals(rank, "runId", claim->owner.generation) && field_equals(rank, "role", "worker") &&
            field_equals(rank, "layers", layers) && field_equals(rank, "state", "ready") &&
            pid > 0 && pid <= INT_MAX && floor(pid) == pid && (i ? pid != primary : pid == primary) &&
            nonzero_hex_word(tag) && (!i || strcmp(tags[0], tag->s));
        if (valid) memcpy(tags[i], tag->s, 17);
    }
    jv_free(doc);
    return valid;
}

static jv *native_route(const coordinator_claim *claim) {
    const int fd = connect_within("127.0.0.1", claim->port, 500);
    if (fd < 0) return NULL;
    struct timeval io = {0, 500000};
    const int on = 1;
    char req[192], response[8192];
    const int len = snprintf(req, sizeof(req), "GET /v1/models HTTP/1.0\r\nHost: 127.0.0.1:%d\r\n"
                            "X-Request-Id: %s-route\r\nConnection: close\r\n\r\n",
                            claim->port, claim->owner.generation);
    size_t used = 0;
    bool complete = false;
    if (!setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on)) &&
        !setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &io, sizeof(io)) &&
        !setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &io, sizeof(io)) &&
        send_all(fd, req, (size_t)len) == (size_t)len) {
        const uint64_t until = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + 500000000;
        while (used < sizeof(response) - 1 && clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < until) {
            const ssize_t n = recv(fd, response + used, sizeof(response) - 1 - used, 0);
            if (n <= 0) {
                complete = n == 0;
                break;
            }
            used += (size_t)n;
        }
    }
    close(fd);
    if (!complete || memchr(response, '\0', used)) return NULL;
    response[used] = '\0';
    if (strncmp(response, "HTTP/1.0 200 ", 13) && strncmp(response, "HTTP/1.1 200 ", 13)) return NULL;
    char *body = strstr(response, "\r\n\r\n");
    return body ? jv_parse(body + 4) : NULL;
}

typedef enum { COHORT_UNAVAILABLE, COHORT_BUSY, COHORT_READY } cohort_state;

static cohort_state native_cohort(const coordinator_claim *claim, const char tags[2][17], char route_generation[17]) {
    jv *doc = native_route(claim);
    const jv *route = jv_get(doc, "restoreRoute"), *generation = jv_get(route, "routeGeneration");
    const jv *ranks = jv_get(route, "ranks"), *busy = jv_get(route, "busy"), *complete = jv_get(route, "complete");
    const bool owned = field_equals(route, "runId", claim->owner.generation) &&
        jv_num(jv_get(route, "processId"), 0) == claim->pid && jv_is_arr(ranks);
    const bool pending = owned && jv_is_true(busy) && jv_is_false(complete) && jv_len(ranks) == 0 &&
        field_equals(route, "routeGeneration", "0000000000000000");
    bool valid = owned && jv_is_false(busy) && jv_is_true(complete) && nonzero_hex_word(generation) &&
        jv_len(ranks) == claim->stages - 1;
    for (int i = 0; valid && i < claim->stages - 1; i++) {
        const jv *rank = jv_at(ranks, i), *output = jv_get(rank, "hasOutput");
        const muse_restore_span span = local_spans(false, claim->stages)[i];
        valid = jv_num(jv_get(rank, "firstLayer"), -1) == span.first &&
            jv_num(jv_get(rank, "lastLayer"), -1) == span.last &&
            (i == claim->stages - 2 ? jv_is_true(output) : jv_is_false(output)) &&
            field_equals(rank, "registrationTag", tags[i]);
    }
    if (valid) memcpy(route_generation, generation->s, 17);
    jv_free(doc);
    return valid ? COHORT_READY : pending ? COHORT_BUSY : COHORT_UNAVAILABLE;
}

static bool current_cohort(const coordinator_claim *claim, char route_generation[17], bool wait_busy) {
    char tags[2][17];
    if (!claim->pid || !cohort_registrations(claim, tags)) return false;
    const int probes = wait_busy ? 4 : 1;
    for (int i = 0; i < probes; i++) {
        if (i) usleep(50000);
        const cohort_state state = native_cohort(claim, tags, route_generation);
        if (state != COHORT_BUSY) return state == COHORT_READY;
    }
    return false;
}

static bool confirm_cohort(const coordinator_claim *claim, const char route_generation[17]) {
    if (!coordinator_live(claim->owner.check, claim->owner.generation) || active.ranks[0].pid != claim->pid ||
        (active.route_generation[0] && strcmp(active.route_generation, route_generation))) return false;
    memcpy(active.route_generation, route_generation, 17);
    return true;
}

static void status_put(buf *b, int volume, int session, const char *check, bool fenced, bool probe) {
    buf_puts(b, "{\"nodeId\":"); json_escape(b, g_node.node_id);
    buf_puts(b, ",\"thermalState\":"); json_escape(b, restore_thermal_state());
    buf_printf(b, ",\"diskFreeBytes\":%llu,\"idle\":%s", (unsigned long long)free_bytes(volume),
               restore_held(false) ? "false" : "true");
    if (fenced) buf_puts(b, ",\"fenced\":true");
    else {
        char hashes[3][65] = {{0}};
        buf_puts(b, ",\"build\":");
        if (build_read(hashes, NULL, 0)) build_put(b, hashes); else buf_puts(b, "null");
    }
    pthread_mutex_lock(&restore_mu);
    bool coordinator_ready = false;
    if (probe && !active.requests) {
        const coordinator_claim claim = coordinator_snapshot(check, NULL);
        if (claim.pid) {
            pthread_mutex_unlock(&restore_mu);
            char route_generation[17];
            const bool routed = current_cohort(&claim, route_generation, false);
            pthread_mutex_lock(&restore_mu);
            coordinator_ready = routed && !active.requests && confirm_cohort(&claim, route_generation);
        }
    }
    const bool owned = active.owner.check[0] != '\0';
    const bool own_check = owned && matching(check, NULL);
    const char *role = owned && !active.recovered ? (active.lead ? "coordinator" : "worker") : "";
    run_state state;
    pid_t pid;
    char ordinary[48] = "";
    bool draining = false;
    if (owned) {
        if (own_check && !active.recovered) (void)active_weights_unchanged();
        const int expected = active.lead ? 1 : active.stages - 1;
        bool ready = active.count > 0 && active.count == expected;
        for (int i = 0; i < active.count; i++) {
            local_rank *rank = &active.ranks[i];
            reap_local(rank);
            draining |= rank_draining(rank);
            if (own_check && !active.lead && !rank->ready && !rank->exited && !rank_failed(rank)) {
                const int registered = worker_registration(session, active.owner.generation, rank->pid,
                    local_spans(false, active.stages)[i], rank->registration_tag);
                rank->ready = registered > 0;
                if (registered < 0) {
                    snprintf(rank->code, sizeof(rank->code), "bad-registration");
                    snprintf(rank->message, sizeof(rank->message), "The first registration receipt did not match this rank.");
                }
            }
            ready = ready && (active.lead ? coordinator_ready : rank->ready) && !rank->exited && !rank_failed(rank);
            active.failed |= rank_failed(rank);
        }
        state = active.failed ? RUN_FAILED : ready && !active.freezing ? RUN_READY : RUN_STARTING;
        pid = active.freezing || active.ranks[0].exited ? 0 : active.ranks[0].pid;
    } else {
        pthread_mutex_lock(&g_instance_mu);
        state = g_instance.state;
        pid = g_child_pid;
        snprintf(ordinary, sizeof(ordinary), "%s", g_instance.run_id);
        pthread_mutex_unlock(&g_instance_mu);
    }
    buf_puts(b, ",\"restoreCheck\":"); json_escape(b, active.owner.check);
    buf_puts(b, ",\"phase\":"); json_escape(b, active.phase);
    buf_puts(b, ",\"runId\":"); json_escape(b, owned ? active.owner.generation : ordinary);
    buf_puts(b, ",\"state\":"); json_escape(b, run_state_name(state));
    buf_puts(b, ",\"modelId\":"); json_escape(b, active.model);
    string_field(b, "coordinatorId", active.lead_id);
    string_field(b, "workerId", active.worker_id);
    string_field(b, "role", role);
    buf_printf(b, ",\"drainingStatus\":%s", state == RUN_STARTING && draining ? "true" : "false");
    buf_printf(b, ",\"stages\":%d,\"processId\":%d,\"sealed\":%s,\"localRanks\":[", active.stages, (int)pid,
               own_check && active.lead && state == RUN_READY && pid > 0 &&
               trace_sealed(session, active.owner.generation, pid) ? "true" : "false");
    for (int i = 0; owned && i < active.count; i++) {
        if (i) buf_putc_write(b, ',');
        const local_rank *r = &active.ranks[i];
        char layers[32];
        rank_layers(local_spans(active.lead, active.stages)[i], layers);
        rank_put(b, role, layers, r, own_check, active.lead ? coordinator_ready : r->ready);
    }
    pthread_mutex_unlock(&restore_mu);
    buf_puts(b, "]}");
}

static bool token(const char *s, size_t limit, const char *punct) {
    const size_t n = strlen(s);
    if (!n || n >= limit) return false;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        if (!isalnum(*p) && !strchr(punct, *p)) return false;
    return true;
}

typedef struct {
    const char *lead_id, *worker_id, *model, *phase, *generation;
    int stages, count;
    bool lead;
    char peer[128];
    int peer_port;
    char model_path[MAX_PATH_LEN], draft_path[MAX_PATH_LEN];
    struct stat model_stat, draft_stat, program_stat;
    int weights[2];
    char program[MAX_PATH_LEN];
    double need[2];
} restore_plan;

static bool plan_read(const jv *request, restore_plan *p, const char *check) {
    p->lead_id = jv_s(jv_get(request, "coordinatorId"));
    p->worker_id = jv_s(jv_get(request, "workerId"));
    p->model = jv_s(jv_get(request, "modelId"));
    p->phase = jv_s(jv_get(request, "phase"));
    p->generation = jv_s(jv_get(request, "launchId"));
    const double stages = jv_num(jv_get(request, "stages"), 0);
    static const char *const names[] = {"nodeId", "coordinatorId", "workerId", "modelId", "phase", "launchId"};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
        if (!full_string(jv_get(request, names[i]))) return false;
    if (!jv_is_obj(request) || jv_len(request) != 8 || !g_node.identity_persisted ||
        strcmp(jv_s(jv_get(request, "nodeId")), g_node.node_id) ||
        !token(p->lead_id, 32, "-_") || !token(p->worker_id, 32, "-_") || !strcmp(p->lead_id, p->worker_id) ||
        !token(p->model, 128, "-_.") || !restore_id(p->generation) || !strcmp(check, p->generation) ||
        (strcmp(p->phase, "fresh") && strcmp(p->phase, "dirty") && strcmp(p->phase, "clean")) ||
        (stages != 2 && stages != 3)) return false;
    p->lead = !strcmp(p->lead_id, g_node.node_id);
    if (!p->lead && strcmp(p->worker_id, g_node.node_id)) return false;
    p->stages = (int)stages;
    p->count = p->lead ? 1 : p->stages - 1;
    return peer_endpoint(p->lead ? p->worker_id : p->lead_id, p->peer, sizeof(p->peer), &p->peer_port) &&
           token(p->peer, sizeof(p->peer), ".-");
}
static bool peer_identity(const restore_plan *p, const char *check, const char hashes[3][65], bool bind_run) {
    char path[80], reply[4096];
    snprintf(path, sizeof(path), RESTORE_PATH "%s", check);
    if (!http_get_within(p->peer, p->peer_port, path, reply, sizeof(reply), 3000) ||
        (restore_cluster_keyed() && !t_get_proven)) return false;
    jv *doc = jv_parse(reply);
    const jv *build = jv_get(doc, "build");
    bool match = !strcmp(jv_s(jv_get(doc, "nodeId")), p->lead ? p->worker_id : p->lead_id) &&
        !strcmp(jv_s(jv_get(doc, "thermalState")), "nominal");
    for (int i = 0; match && i < 3; i++) match = !strcmp(jv_s(jv_get(build, build_keys[i])), hashes[i]);
    if (bind_run) {
        match = match && !strcmp(jv_s(jv_get(doc, "restoreCheck")), check) &&
            !strcmp(jv_s(jv_get(doc, "runId")), p->generation) &&
            !strcmp(jv_s(jv_get(doc, "modelId")), p->model) &&
            !strcmp(jv_s(jv_get(doc, "phase")), p->phase) &&
            !strcmp(jv_s(jv_get(doc, "role")), "coordinator") &&
            !strcmp(jv_s(jv_get(doc, "coordinatorId")), p->lead_id) &&
            !strcmp(jv_s(jv_get(doc, "workerId")), p->worker_id) &&
            jv_is_false(jv_get(doc, "drainingStatus")) &&
            jv_num(jv_get(doc, "processId"), 0) > 0 &&
            jv_num(jv_get(doc, "stages"), 0) == p->stages &&
            run_state_up(run_state_from_name(jv_s(jv_get(doc, "state"))));
    } else {
        match = match && jv_is_true(jv_get(doc, "idle")) && !strcmp(jv_s(jv_get(doc, "state")), "off");
    }
    jv_free(doc);
    return match;
}

static bool open_weights(const char *path, int *fd, struct stat *identity, gguf_header *g) {
    if (!path[0] || slice_present(path)) return false;
    *fd = open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
    if (*fd < 0 || fstat(*fd, identity) != 0 || !S_ISREG(identity->st_mode)) return false;
    gguf_proof_read(*fd, g);
    struct stat after;
    return g->readable && fstat(*fd, &after) == 0 && same_executable(identity, &after);
}

static int64_t gguf_shape_value(const gguf_header *hdr, const char *key) {
    for (uint32_t i = 0; i < hdr->shape_count; i++)
        if (!strcmp(hdr->shape[i].key, key)) return hdr->shape[i].value;
    return 0;
}

static bool muse_companion(const gguf_header *target, const gguf_header *draft) {
    const int64_t width = gguf_shape_value(target, "muse-spark.embedding_length");
    const int64_t vocab = gguf_shape_value(draft, "dflash2.vocab_size");
    if (strcmp(target->arch, "muse-spark") || strcmp(draft->arch, "dflash2") ||
        target->block_count != MUSE_RESTORE_LAYERS || width <= 0 || vocab <= 0 ||
        gguf_shape_value(draft, "dflash2.target_embedding_length") != width || (uint64_t)vocab != target->token_count ||
        gguf_shape_value(draft, "dflash2.target_layer_count") != target->block_count) return false;
    static const int64_t capture_layers[] = {3, 19, 31, 47, 59};
    for (uint32_t i = 0; i < draft->shape_array_count; i++) {
        const __typeof__(draft->shape_array[0]) *a = &draft->shape_array[i];
        if (!strcmp(a->key, "dflash2.target_layer_ids"))
            return a->count == sizeof(capture_layers) / sizeof(capture_layers[0]) &&
                memcmp(a->value, capture_layers, sizeof(capture_layers)) == 0;
    }
    return false;
}

static uint64_t stage_ceiling(int count) {
    return rank_memory_ceiling(count, 0) & ~((1ull << 20) - 1);
}

static bool incompatible_environment(void) {
    const char *dump = getenv("DS4_DFLASH_DUMP"), *keep = getenv("DS4_DFLASH_FORCE_KEEP");
    return getenv("DS4_MTP_SPEC_DISABLE") != NULL || (dump && *dump) || (keep && atoi(keep) >= 1);
}

static int admit_local(restore_plan *p, int volume, char *why, size_t cap) {
    const char *held = restore_held(false);
    if (held) { snprintf(why, cap, "Cannot start the proof: %s.", held); return 409; }
    if (incompatible_environment()) {
        snprintf(why, cap, "Inherited speculation disable, dump or force-keep settings conflict with the proof.");
        return 409;
    }
    const char *thermal = restore_thermal_state();
    if (strcmp(thermal, "nominal")) {
        snprintf(why, cap, "The host's thermal state is %s; the proof requires nominal.", thermal);
        return 409;
    }
    if (free_bytes(volume) < RESTORE_DISK_RESERVE) {
        snprintf(why, cap, "The app's private restore volume has less than 3 GiB free.");
        return 409;
    }
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const reg_entry *e = registry_get(&reg, p->model);
    char model[MAX_PATH_LEN] = "", draft[MAX_PATH_LEN] = "";
    if (e && kv(e, "model")[0]) entry_file_path(kv(e, "model"), model, sizeof(model));
    if (e && kv(e, "mtp_model")[0]) entry_file_path(kv(e, "mtp_model"), draft, sizeof(draft));
    registry_free(&reg);
    gguf_header target, drafter;
    if (!model[0] || !draft[0] || slice_present(model) || slice_present(draft) ||
        !realpath(model, p->model_path) || !realpath(draft, p->draft_path) ||
        !open_weights(p->model_path, &p->weights[0], &p->model_stat, &target) ||
        !open_weights(p->draft_path, &p->weights[1], &p->draft_stat, &drafter)) {
        snprintf(why, cap, "Both complete local model and DFlash files are required; nothing is transferred.");
        return 404;
    }
    if (!muse_companion(&target, &drafter)) {
        snprintf(why, cap, "The fixed cuts require the matching 62-layer Muse DFlash2 companion and its exact capture layers.");
        return 409;
    }
    buf b = {0};
    gguf_json(&b, &target);
    jv *model_json = jv_parse(b.ptr ? b.ptr : "");
    buf_clear(&b);
    gguf_json(&b, &drafter);
    jv *draft_json = jv_parse(b.ptr ? b.ptr : "");
    buf_free(&b);
    const muse_restore_span *spans = local_spans(p->lead, p->stages);
    const bool measured = planner_muse_restore_bytes(model_json, draft_json, RESTORE_CTX, p->lead, spans, p->count, p->need);
    jv_free(model_json);
    jv_free(draft_json);
    if (!measured) {
        snprintf(why, cap, "Complete layer and DFlash measurements are required for this fixed cut.");
        return 409;
    }
    const uint64_t ceiling = stage_ceiling(p->count);
    double total = 0;
    for (int i = 0; i < p->count; i++) {
        total += p->need[i];
        if (!(p->need[i] > 0) || !isfinite(total) || p->need[i] > (double)ceiling) {
            char layers[32];
            rank_layers(spans[i], layers);
            snprintf(why, cap, "Stage %s exceeds its memory ceiling (weights, graph, KV and DFlash).", layers);
            return 409;
        }
    }
    if (total > (double)memory_guard_available_now()) {
        snprintf(why, cap, "The local rank set exceeds the aggregate live memory budget.");
        return 409;
    }
    return 200;
}

static bool predecessor_frozen(int session, const char *phase) {
    char generation[33] = "";
    if (!read_mark(session, phase, generation, 32) || !restore_id(generation)) return false;
    const int gen = generation_dir(session, generation, false);
    if (gen < 0) return false;
    const bool stopped = read_mark(gen, "stopped", NULL, 0) && generation_result(gen) == RESULT_FROZEN;
    close(gen);
    return stopped;
}

static void weight_identity_put(buf *b, const char *path, const struct stat *s) {
    json_escape(b, path);
    buf_printf(b, ":%llu:%llu:%llu:%lld:%ld:%lld:%ld\n", (unsigned long long)s->st_dev,
               (unsigned long long)s->st_ino, (unsigned long long)s->st_size,
               (long long)s->st_ctimespec.tv_sec, s->st_ctimespec.tv_nsec,
               (long long)s->st_mtimespec.tv_sec, s->st_mtimespec.tv_nsec);
}

static bool session_layout(int session, const restore_plan *p, const char hashes[3][65], bool write_it) {
    buf layout = {0};
    buf_printf(&layout, "%s\n%s\n%s\n%d\n", p->lead_id, p->worker_id, p->model, p->stages);
    build_put(&layout, hashes);
    buf_putc_write(&layout, '\n');
    weight_identity_put(&layout, p->model_path, &p->model_stat);
    weight_identity_put(&layout, p->draft_path, &p->draft_stat);
    bool same = false;
    if (write_it && !strcmp(p->phase, "fresh")) same = create_mark(session, "layout", layout.ptr, layout.len);
    else {
        char *prev = malloc(layout.len);
        same = prev && read_mark(session, "layout", prev, layout.len) && !memcmp(prev, layout.ptr, layout.len);
        free(prev);
    }
    buf_free(&layout);
    return same;
}

static bool launch_files_unchanged(const restore_plan *p) {
    char path[MAX_PATH_LEN], model[MAX_PATH_LEN] = "", draft[MAX_PATH_LEN] = "";
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const reg_entry *e = registry_get(&reg, p->model);
    if (e && kv(e, "model")[0]) entry_file_path(kv(e, "model"), model, sizeof(model));
    if (e && kv(e, "mtp_model")[0]) entry_file_path(kv(e, "mtp_model"), draft, sizeof(draft));
    registry_free(&reg);
    struct stat st;
    return !slice_present(model) && !slice_present(draft) &&
           realpath(model, path) && !strcmp(path, p->model_path) && stat(path, &st) == 0 &&
           same_executable(&p->model_stat, &st) && !slice_present(path) &&
           fstat(p->weights[0], &st) == 0 && same_executable(&p->model_stat, &st) &&
           realpath(draft, path) && !strcmp(path, p->draft_path) && stat(path, &st) == 0 &&
           same_executable(&p->draft_stat, &st) && !slice_present(path) &&
           fstat(p->weights[1], &st) == 0 && same_executable(&p->draft_stat, &st) &&
           stat(p->program, &st) == 0 && same_executable(&p->program_stat, &st);
}

typedef struct { int fd, rank; pid_t pid; occupancy_receipt owner; } status_reader;

static void rank_status(void *ctx, const char *frame) {
    const status_reader *reader = ctx;
    jv *doc = jv_parse(frame);
    if (jv_num(jv_get(doc, "v"), 0) == 1 && field_equals(doc, "t", "failed")) {
        pthread_mutex_lock(&restore_mu);
        if (matching(reader->owner.check, reader->owner.generation) && active.ranks[reader->rank].pid == reader->pid) {
            local_rank *rank = &active.ranks[reader->rank];
            if (!active.weights_invalid && !rank->code[0]) {
                const char *code = jv_s(jv_get(doc, "code"));
                snprintf(rank->code, sizeof(rank->code), "%s",
                         token(code, sizeof(rank->code), "-_") ? code : "engine-rejected");
                const jv *said = jv_get(doc, "said");
                if (full_string(said)) {
                    for (size_t i = 0; i < sizeof(rank->message) - 1 && said->s[i]; i++) {
                        const unsigned char ch = said->s[i];
                        rank->message[i] = ch >= ' ' && ch <= '~' ? (char)ch : ' ';
                    }
                } else {
                    const double need = jv_num(jv_get(doc, "needsGiB"), -1);
                    const double allowed = jv_num(jv_get(doc, "allowsGiB"), -1);
                    if (need >= 0 && allowed >= 0 && need <= 1e6 && allowed <= 1e6)
                        snprintf(rank->message, sizeof(rank->message), "Needs %.2f GiB; allowed %.2f GiB.", need, allowed);
                }
                active.failed = true;
            }
        }
        pthread_mutex_unlock(&restore_mu);
    }
    jv_free(doc);
}

static void *read_rank_status(void *ctx) {
    status_reader *reader = ctx;
    engine_status_frames(reader->fd, rank_status, reader);
    pthread_mutex_lock(&restore_mu);
    if (matching(reader->owner.check, reader->owner.generation) && active.ranks[reader->rank].pid == reader->pid) {
        active.ranks[reader->rank].status_fd = -1;
        active.ranks[reader->rank].status_closed = true;
        reap_local(&active.ranks[reader->rank]);
        active.failed = true;
    }
    close(reader->fd);
    pthread_mutex_unlock(&restore_mu);
    free(reader);
    return NULL;
}

static bool launch_rank(const restore_plan *p, int n, int trace, const char *trace_path, const char *cache,
                        int held_port, bool *draining, char *why, size_t cap) {
    double commitment = 0;
    for (int i = 0; i < p->count; i++) {
        if (i >= n) commitment += p->need[i];
        else {
            reap_local(&active.ranks[i]);
            if (active.ranks[i].exited) {
                *draining = true;
                return false;
            }
            const long long resident = process_phys_footprint(active.ranks[i].pid);
            commitment += fmax(0, p->need[i] - (resident > 0 ? (double)resident : 0));
        }
    }
    const uint64_t ceiling = stage_ceiling(p->count);
    if (!(commitment <= (double)memory_guard_available_now()) ||
        p->need[n] > (double)ceiling || strcmp(restore_thermal_state(), "nominal") ||
        !launch_files_unchanged(p) || restore_held(true)) {
        snprintf(why, cap, "Local weights, thermal pressure, or remaining stage budget changed before fork.");
        return false;
    }
    char layers[32];
    rank_layers(local_spans(p->lead, p->stages)[n], layers);
    char port[16], coord[160], parent[16], lock[MAX_PATH_LEN];
    snprintf(port, sizeof(port), "%d", active.http_port);
    snprintf(coord, sizeof(coord), "%s 9911", p->peer);
    snprintf(parent, sizeof(parent), "%d", (int)getpid());
    if (snprintf(lock, sizeof(lock), "%s/engine-lock-%d", trace_path, n) >= (int)sizeof(lock)) return false;
    engine_launch el = {
        .model_path = "/dev/fd/4", .ctx = "8192", .port = port,
        .role = p->lead ? "coordinator" : "worker", .layers = layers,
        .listen = p->lead ? "0.0.0.0 9911" : n == 0 ? "0.0.0.0 9913" : "0.0.0.0 9915",
        .coordinator = p->lead ? "" : coord, .transport = "tcp", .arch = "muse-spark",
        .beside = !p->lead, .memory_ceiling_bytes = ceiling,
        .restore_check = true, .restore_cache = cache, .restore_draft = "/dev/fd/5",
    };
    char run_token[65] = "";
    if (restore_cluster_keyed() && !cluster_run_token(active.owner.generation, run_token)) return false;
    const char *names[] = {"DS4_RESTORE_DIAG_RUN_ID", "DS4_RESTORE_DIAG_DIR", "DS4_RESTORE_DIAG_PARENT_PID",
        "DS4_SPEC_WINDOW_DEPTH", "DS4_SPEC_WINDOW_PLAIN", "DS4_SPEC_WINDOW_COPY", "DS4_SPEC_WINDOW_SPARE",
        "DS4_MTP_SPEC_DISABLE", "DS4_DFLASH_DUMP", "DS4_DFLASH_FORCE_KEEP", "DS4_LOCK_FILE", "DS4_STATUS_FD", "DS4_TP_TOKEN"};
    const char *values[] = {active.owner.generation, trace_path, parent, "4", "0", "0", "0",
                            NULL, NULL, NULL, lock, "3", run_token[0] ? run_token : NULL};
    char **envp = engine_envp_build(names, values, (int)(sizeof(names) / sizeof(names[0])));
    argv_list cmd = {0};
    argv_add(&cmd, p->program);
    engine_command_line(&cmd, &el);
    snprintf(why, cap, "The private stage could not be started and receipted.");
    int socket_fds[2] = {-1, -1}, gate[2] = {-1, -1};
    int output = open("/dev/null", O_WRONLY | O_CLOEXEC);
    bool ok = false;
    if (envp && output >= 0 && socketpair(AF_UNIX, SOCK_STREAM, 0, socket_fds) == 0 && pipe(gate) == 0 &&
        fcntl(gate[0], F_SETFD, FD_CLOEXEC) == 0 && fcntl(gate[1], F_SETFD, FD_CLOEXEC) == 0 &&
        fcntl(socket_fds[0], F_SETFD, FD_CLOEXEC) == 0 && fcntl(socket_fds[1], F_SETFD, FD_CLOEXEC) == 0) {
        const pid_t pid = fork();
        if (pid == 0) {
            close(gate[1]);
            char release;
            ssize_t got;
            do got = read(gate[0], &release, 1); while (got < 0 && errno == EINTR);
            if (got != 1 || release != '1') _exit(125);
            if (held_port >= 0) close(held_port);
            umask(0077);
            engine_exec_proof_child(p->program, &cmd, envp, output, socket_fds[0], p->weights);
        }
        if (pid > 0) {
            active.ranks[n].pid = pid;
            active.ranks[n].status_fd = -1;
            active.count = n + 1;
            char name[32];
            snprintf(name, sizeof(name), "rank-%d", (int)pid);
            rank_birth born;
            if (process_birth(pid, &born) && create_mark(trace, name, (const char *)&born, sizeof(born))) {
                status_reader *reader = malloc(sizeof(*reader));
                if (reader) {
                    *reader = (status_reader){socket_fds[1], n, pid, active.owner};
                    pthread_t thread;
                    if (pthread_create(&thread, NULL, read_rank_status, reader) == 0) {
                        pthread_detach(thread);
                        active.ranks[n].status_fd = socket_fds[1];
                        socket_fds[1] = -1;
                        ok = write(gate[1], "1", 1) == 1;
                    } else free(reader);
                }
            }
            if (!ok && socket_fds[1] >= 0) {
                local_rank *rank = &active.ranks[n];
                rank->status_closed = true;
                snprintf(rank->code, sizeof(rank->code), "rank-handoff");
                snprintf(rank->message, sizeof(rank->message), "The private rank could not receive its startup receipt.");
            }
        }
    }
    for (int k = 0; k < 2; k++) {
        if (gate[k] >= 0) close(gate[k]);
        if (socket_fds[k] >= 0) close(socket_fds[k]);
    }
    if (output >= 0) close(output);
    argv_free(&cmd);
    engine_envp_free(envp);
    return ok;
}

static int start_or_prepare(int app, int session, int volume, const char *check, const char *body,
                            bool prepare, buf *out, char *why, size_t cap) {
    int status = 409;
    jv *request = jv_parse(body);
    restore_plan plan = {.weights = {-1, -1}};
    if (!plan_read(request, &plan, check)) {
        snprintf(why, cap, "Use the two known cluster members, fixed stages (2 or 3), model, phase and generation.");
        status = 400;
        goto done;
    }
    char hashes[3][65] = {{0}};
    const jv *build = jv_get(request, "build");
    const char *program = plan.lead ? (g_cfg.self_cmd[0] ? g_cfg.self_cmd : g_engine) : g_engine_cli;
    if (!realpath(program, plan.program) || stat(plan.program, &plan.program_stat) != 0) goto done;
    struct stat verified;
    if (!build_read(hashes, &verified, plan.lead ? 1 : 2) ||
        !same_executable(&plan.program_stat, &verified) || jv_len(build) != 3) goto done;
    for (int i = 0; i < 3; i++) if (!full_string(jv_get(build, build_keys[i])) ||
        strcmp(hashes[i], jv_s(jv_get(build, build_keys[i])))) {
        snprintf(why, cap, "The installed %s does not match the reviewed build.", build_keys[i]);
        goto done;
    }
    status = admit_local(&plan, volume, why, cap);
    if (status != 200) goto done;
    status = 409;
    const char *previous = !strcmp(plan.phase, "dirty") ? "fresh" : "dirty";
    if ((session >= 0 && (exists(session, "closed") || exists(session, plan.phase))) ||
        (strcmp(plan.phase, "fresh") && (session < 0 || !session_layout(session, &plan, hashes, false) ||
                                         !predecessor_frozen(session, previous)))) {
        snprintf(why, cap, "The next phase requires frozen predecessor evidence and matching pinned files and layout.");
        goto done;
    }
    if (!peer_identity(&plan, check, hashes, !prepare && !plan.lead)) {
        snprintf(why, cap, "The authenticated other Mac is not nominal or does not own the expected generation.");
        goto done;
    }
    if (prepare) { status = 200; buf_puts(out, "{\"admitted\":true"); }
    else {
        pthread_mutex_lock(&restore_mu);
        if (!engine_proof_claim()) {
            snprintf(why, cap, "Another engine start or generation owns this machine.");
        } else {
            const int root = private_dir(app, "restore-check", true);
            const int own_session = root < 0 ? -1 : session_dir(app, check, true);
            int gen = own_session < 0 ? -1 : generation_dir(own_session, plan.generation, true);
            bool recorded = false;
            if (gen >= 0 && !exists(own_session, "closed") && !exists(gen, "fenced") &&
                !restore_held(true) && create_mark(gen, "claimed", NULL, 0) &&
                session_layout(own_session, &plan, hashes, true) &&
                create_mark(own_session, plan.phase, plan.generation, 32)) {
                occupancy_receipt owner = {0};
                snprintf(owner.check, sizeof(owner.check), "%s", check);
                snprintf(owner.generation, sizeof(owner.generation), "%s", plan.generation);
                recorded = create_mark(root, "active", (const char *)&owner, sizeof(owner));
                if (recorded) {
                    active.owner = owner;
                    snprintf(active.phase, sizeof(active.phase), "%s", plan.phase);
                    snprintf(active.model, sizeof(active.model), "%s", plan.model);
                    snprintf(active.lead_id, sizeof(active.lead_id), "%s", plan.lead_id);
                    snprintf(active.worker_id, sizeof(active.worker_id), "%s", plan.worker_id);
                    snprintf(active.peer, sizeof(active.peer), "%s", plan.peer);
                    active.peer_port = plan.peer_port;
                    memcpy(active.build, hashes, sizeof(active.build));
                    active.stages = plan.stages;
                    active.lead = plan.lead;
                    const int trace = private_dir(gen, plan.generation, true);
                    const bool clean = !strcmp(plan.phase, "clean");
                    const int disk = !plan.lead ? -1 : private_dir(own_session,
                        !strcmp(plan.phase, "fresh") ? "baseline" : "cache", !clean);
                    char trace_path[MAX_PATH_LEN], cache[MAX_PATH_LEN] = "";
                    int held = -1;
                    if (plan.lead) active.http_port = free_port(&held);
                    bool started = trace >= 0 && fcntl(trace, F_GETPATH, trace_path) == 0 &&
                        free_bytes(trace) >= RESTORE_DISK_RESERVE && (!plan.lead ||
                        (disk >= 0 && active.http_port > 0 && fcntl(disk, F_GETPATH, cache) == 0 &&
                         free_bytes(disk) >= RESTORE_DISK_RESERVE));
                    bool draining = false;
                    for (int i = 0; started && i < plan.count; i++)
                        started = launch_rank(&plan, i, trace, trace_path, cache, held, &draining, why, cap);
                    if (trace >= 0) close(trace);
                    if (disk >= 0) close(disk);
                    if (held >= 0) close(held);
                    active.weights[0] = plan.weights[0]; active.admitted[0] = plan.model_stat;
                    active.weights[1] = plan.weights[1]; active.admitted[1] = plan.draft_stat;
                    active.generation_fd = gen;
                    plan.weights[0] = plan.weights[1] = gen = -1;
                    active.failed = !started && !draining;
                    if (started || draining) { status = 202; buf_puts(out, "{\"accepted\":true"); }
                }
            }
            if (!recorded && root >= 0 && exists(root, "active")) {
                read_recovered_owner(root);
                recorded = true;
            }
            if (gen >= 0) close(gen);
            if (own_session >= 0) close(own_session);
            if (root >= 0) close(root);
            if (!recorded) engine_proof_release();
        }
        pthread_mutex_unlock(&restore_mu);
    }
    if (status == 200 || status == 202) {
        string_field(out, "nodeId", g_node.node_id);
        string_field(out, "runId", plan.generation);
        buf_putc_write(out, '}');
    }
done:
    for (int i = 0; i < 2; i++) if (plan.weights[i] >= 0) close(plan.weights[i]);
    jv_free(request);
    return status;
}

static bool stop_children(void) {
    for (int i = 0; i < active.count; i++) {
        reap_local(&active.ranks[i]);
        if (!active.ranks[i].exited) (void)kill(active.ranks[i].pid, SIGTERM);
    }
    for (int tick = 0; tick < 120; tick++) {
        bool done = true;
        for (int i = 0; i < active.count; i++) {
            reap_local(&active.ranks[i]);
            if (active.ranks[i].exited) continue;
            done = false;
            if (tick == 100) (void)kill(active.ranks[i].pid, SIGKILL);
        }
        if (done) return true;
        usleep(100000);
    }
    return false;
}

static void finalize_generation(int gen, int session, const char *generation, bool stopped) {
    if (active.recovered || active.finalized) return;
    const bool valid = active_weights_unchanged();
    active.finalized = true;
    if (!valid || !stopped) return;

    const int expected = active.lead ? 1 : active.stages - 1;
    bool sealed = active.count == expected;
    for (int i = 0; sealed && i < expected; i++)
        sealed = trace_sealed(session, generation, active.ranks[i].pid);
    const char disposition = sealed ? RESULT_FROZEN : RESULT_DISCARDABLE;
    (void)create_mark(gen, "result", &disposition, 1);
}

static int fence_generation(int app, const char *check, const char *body) {
    jv *request = jv_parse(body);
    const char *generation = jv_s(jv_get(request, "launchId"));
    int status = 400;
    if (jv_len(request) == 2 && full_string(jv_get(request, "nodeId")) && full_string(jv_get(request, "launchId")) &&
        !strcmp(jv_s(jv_get(request, "nodeId")), g_node.node_id) && restore_id(generation) && strcmp(generation, check)) {
        pthread_mutex_lock(&restore_mu);
        const int session = active.recovered && !active.owner.check[0] ? -1 : session_dir(app, check, true);
        status = 409;
        if (session >= 0) {
            if (authorized_mark(session, "closed", false)) status = 200;
            else {
                const int gen = generation_dir(session, generation, true);
                if (gen >= 0) {
                    const bool ours = matching(check, generation);
                    const bool claimed = read_mark(gen, "claimed", NULL, 0);
                    const bool fenced = claimed || fence_mark(gen, "fenced");
                    if (ours) active.freezing = true;
                    const bool local_stopped = !ours || active.recovered || stop_children();
                    if (fenced && local_stopped && (!ours || !active.requests) && generation_gone(gen, generation)) {
                        const bool stopped = fence_mark(gen, "stopped");
                        if (ours) finalize_generation(gen, session, generation, stopped);
                        if (!ours) status = 200;
                        else {
                            const int root = private_dir(app, "restore-check", false);
                            occupancy_receipt receipt;
                            if (root >= 0 && read_mark(root, "active", (char *)&receipt, sizeof(receipt)) &&
                                !memcmp(&receipt, &active.owner, sizeof(receipt)) && unlinkat(root, "active", 0) == 0) {
                                if (!active.recovered)
                                    for (int i = 0; i < active.count; i++) stop_rank_reader(&active.ranks[i]);
                                if (!active.recovered) {
                                    close(active.weights[0]); close(active.weights[1]); close(active.generation_fd);
                                }
                                memset(&active, 0, sizeof(active));
                                engine_proof_release();
                                status = 200;
                            }
                            if (root >= 0) close(root);
                        }
                    }
                }
                if (gen >= 0) close(gen);
            }
            close(session);
        }
        pthread_mutex_unlock(&restore_mu);
    }
    jv_free(request);
    return status;
}

typedef enum { FILE_SESSION, FILE_GENERATIONS, FILE_GENERATION, FILE_TRACE, FILE_CACHE } file_area;

static bool digits(const char *s, size_t n) {
    return n > 0 && strspn(s, "0123456789") >= n;
}

static bool artifact_name(file_area area, const char *name) {
    if (area == FILE_SESSION)
        return !strcmp(name, "layout") || !strcmp(name, "fresh") || !strcmp(name, "dirty") || !strcmp(name, "clean");
    if (area == FILE_GENERATION)
        return !strcmp(name, "claimed") || !strcmp(name, "fenced") || !strcmp(name, "stopped") ||
            !strcmp(name, "result");
    if (area == FILE_TRACE) {
        if (!strncmp(name, "rank-", 5)) return parse_pid(name + 5, strlen(name + 5)) != 0;
        if (!strcmp(name, "engine-lock-0") || !strcmp(name, "engine-lock-1")) return true;
        if (!strncmp(name, "restore-stage-", 14)) return restore_id(name + 14);
        if (strncmp(name, "restore-proof-", 14)) return false;
        const char *suffix = strchr(name + 14, '.');
        return suffix && !strcmp(suffix, ".jsonl") && parse_pid(name + 14, (size_t)(suffix - name - 14)) != 0;
    }
    static const char hex[] = "0123456789abcdef";
    if (area != FILE_CACHE || strspn(name, hex) != 40) return false;
    const char *suffix = name + 40;
    if (*suffix == '-' && strspn(suffix + 1, hex) == 40) suffix += 41;
    if (!strncmp(suffix, ".kv.tmp.", 8)) return digits(suffix + 8, strlen(suffix + 8));
    return !strcmp(suffix, ".kv");
}

static bool empty_private(int dir, file_area area, const char *generation, dev_t device) {
    const int scan_fd = dup(dir);
    if (scan_fd < 0) return false;
    DIR *stream = fdopendir(scan_fd);
    if (!stream) { close(scan_fd); return false; }
    bool ok = true;
    for (;;) {
        errno = 0;
        const struct dirent *entry = readdir(stream);
        if (!entry) { ok = errno == 0; break; }
        const char *name = entry->d_name;
        if (!strcmp(name, ".") || !strcmp(name, "..") ||
            (area == FILE_SESSION && (!strcmp(name, "closed") || !strcmp(name, "owner")))) continue;
        struct stat st;
        if (fstatat(dir, name, &st, AT_SYMLINK_NOFOLLOW) != 0 || st.st_uid != geteuid() ||
            st.st_dev != device) { ok = false; break; }
        if (S_ISDIR(st.st_mode)) {
            file_area child;
            if (area == FILE_SESSION && !strcmp(name, "generations")) child = FILE_GENERATIONS;
            else if (area == FILE_SESSION && (!strcmp(name, "cache") || !strcmp(name, "baseline"))) child = FILE_CACHE;
            else if (area == FILE_GENERATIONS && restore_id(name)) child = FILE_GENERATION;
            else if (area == FILE_GENERATION && !strcmp(name, generation)) child = FILE_TRACE;
            else { ok = false; break; }
            const int sub = private_dir(dir, name, false);
            if (sub < 0) { ok = false; break; }
            ok = empty_private(sub, child, child == FILE_GENERATION ? name : generation, device);
            close(sub);
            if (!ok || unlinkat(dir, name, AT_REMOVEDIR) != 0) { ok = false; break; }
        } else if ((!strcmp(name, pending_mark)
                       ? area == FILE_GENERATIONS || area == FILE_CACHE || !pending_safe(dir, &st)
                       : !S_ISREG(st.st_mode) || st.st_nlink != 1 || (st.st_mode & 07777) != 0600 ||
                         !artifact_name(area, name)) ||
                   (area == FILE_TRACE && !strncmp(name, "restore-stage-", 14) && st.st_size != 0) ||
                   unlinkat(dir, name, 0) != 0) { ok = false; break; }
    }
    closedir(stream);
    return ok;
}

static bool session_discardable(int session) {
    const int root = private_dir(session, "generations", false);
    if (root < 0) return errno == ENOENT;
    DIR *entries = fdopendir(root);
    if (!entries) { close(root); return false; }
    bool allowed = false;
    for (;;) {
        errno = 0;
        const struct dirent *entry = readdir(entries);
        if (!entry) { allowed = errno == 0; break; }
        const char *id = entry->d_name;
        if (!strcmp(id, ".") || !strcmp(id, "..")) continue;
        if (!restore_id(id)) break;
        const int gen = private_dir(root, id, false);
        if (gen < 0) break;
        const bool was_claimed = exists(gen, "claimed") || exists(gen, id);
        const bool disposable = !was_claimed ||
            (read_mark(gen, "stopped", NULL, 0) && generation_result(gen));
        close(gen);
        if (!disposable) break;
    }
    closedir(entries);
    return allowed;
}

static int purge_session(int app, const char *check, const char *body) {
    jv *request = jv_parse(body);
    const jv *node_id = jv_get(request, "nodeId");
    const bool expected = jv_len(request) == 1 && full_string(node_id) && !strcmp(node_id->s, g_node.node_id);
    jv_free(request);
    if (!expected) return 400;
    pthread_mutex_lock(&restore_mu);
    const bool owned_here = matching(check, NULL);
    int status = 409;
    if (!owned_here && (!active.recovered || active.owner.check[0])) {
        const int session = session_dir(app, check, true);
        if (session >= 0) {
            struct stat st;
            if (fstat(session, &st) == 0 &&
                (authorized_mark(session, "closed", false) ||
                 (session_discardable(session) && authorized_mark(session, "closed", true))) &&
                empty_private(session, FILE_SESSION, "", st.st_dev)) status = 200;
            close(session);
        }
    }
    pthread_mutex_unlock(&restore_mu);
    return status;
}

static const char *query_generation(const char *query) {
    static const char prefix[] = "launchId=";
    return !strncmp(query, prefix, sizeof(prefix) - 1) && restore_id(query + sizeof(prefix) - 1)
        ? query + sizeof(prefix) - 1 : NULL;
}

static int trace_open(int session, const char *generation, pid_t pid, bool frozen, struct stat *st) {
    if (session < 0) return -1;
    const int gen = generation_dir(session, generation, false);
    if (gen < 0) return -1;
    const bool readable = frozen ?
        read_mark(gen, "stopped", NULL, 0) && generation_result(gen) == RESULT_FROZEN :
        !exists(gen, "weights-invalid");
    const int trace = readable ? private_dir(gen, generation, false) : -1;
    close(gen);
    if (trace < 0) return -1;
    char name[48];
    snprintf(name, sizeof(name), "rank-%d", (int)pid);
    rank_birth born;
    int fd = -1;
    if (read_birth(trace, name, &born)) {
        snprintf(name, sizeof(name), "restore-proof-%d.jsonl", (int)pid);
        fd = openat(trace, name, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
    }
    struct stat dir;
    const bool valid = fd >= 0 && fstat(trace, &dir) == 0 && fstat(fd, st) == 0 &&
        S_ISREG(st->st_mode) && st->st_dev == dir.st_dev && st->st_uid == geteuid() &&
        st->st_nlink == 1 && (st->st_mode & 07777) == 0600 &&
        st->st_size > 0 && st->st_size <= RESTORE_TRACE_MAX;
    close(trace);
    if (valid) return fd;
    if (fd >= 0) close(fd);
    return -1;
}

static int worker_registration(int session, const char *generation, pid_t pid, muse_restore_span span, char tag_out[17]) {
    struct stat st;
    const int fd = trace_open(session, generation, pid, false, &st);
    if (fd < 0) return 0;
    char line[512];
    const ssize_t n = pread(fd, line, sizeof(line), 0);
    close(fd);
    if (n <= 0) return 0;
    char *newline = memchr(line, '\n', (size_t)n);
    if (!newline) return n == (ssize_t)sizeof(line) ? -1 : 0;
    if (memchr(line, '\0', (size_t)(newline - line))) return -1;
    *newline = '\0';
    jv *row = jv_parse(line);
    const jv *kind = jv_get(row, "kind"), *run = jv_get(row, "run_id"), *tag = jv_get(row, "registrationTag");
    const bool valid = jv_len(row) == 7 && full_string(kind) && !strcmp(kind->s, "workerRegister") &&
        full_string(run) && !strcmp(run->s, generation) && jv_num(jv_get(row, "pid"), 0) == pid &&
        jv_num(jv_get(row, "seq"), 0) == 1 && jv_num(jv_get(row, "firstLayer"), -1) == span.first &&
        jv_num(jv_get(row, "lastLayer"), -1) == span.last && nonzero_hex_word(tag);
    if (valid) memcpy(tag_out, tag->s, 17);
    jv_free(row);
    return valid ? 1 : -1;
}

static bool terminal_seal(int fd, off_t size, const char *generation, pid_t pid) {
    char tail[512];
    const size_t len = size < (off_t)sizeof(tail) ? (size_t)size : sizeof(tail);
    if (pread(fd, tail, len, size - (off_t)len) != (ssize_t)len || tail[len - 1] != '\n' ||
        memchr(tail, '\0', len)) return false;
    tail[len - 1] = '\0';
    const char *last = strrchr(tail, '\n');
    if (!last && (off_t)len != size) return false;
    jv *event = jv_parse(last ? last + 1 : tail);
    const double seq = jv_num(jv_get(event, "seq"), 0);
    const bool valid = jv_is_obj(event) && jv_len(event) == 4 &&
        full_string(jv_get(event, "kind")) && full_string(jv_get(event, "run_id")) &&
        !strcmp(jv_s(jv_get(event, "kind")), "proof_sealed") && !strcmp(jv_s(jv_get(event, "run_id")), generation) &&
        jv_num(jv_get(event, "pid"), 0) == pid && seq >= 1 && seq <= 16384 && floor(seq) == seq;
    jv_free(event);
    return valid;
}

static bool trace_sealed(int session, const char *generation, pid_t pid) {
    struct stat st;
    const int fd = trace_open(session, generation, pid, false, &st);
    if (fd < 0) return false;
    const bool sealed = terminal_seal(fd, st.st_size, generation, pid);
    close(fd);
    return sealed;
}

static int trace_read(int session, const char *query, const char *pid, buf *out) {
    const char *generation = query_generation(query);
    const pid_t number = parse_pid(pid, strlen(pid));
    if (!generation || !number) return 400;
    struct stat st;
    const int fd = trace_open(session, generation, number, true, &st);
    if (fd < 0) return 404;
    int status = 409;
    if (terminal_seal(fd, st.st_size, generation, number)) {
        char *text = malloc((size_t)st.st_size + 1);
        if (text) {
            ssize_t at = 0;
            while (at < st.st_size) {
                const ssize_t got = read(fd, text + at, (size_t)(st.st_size - at));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) break;
                at += got;
            }
            if (at == st.st_size && text[at - 1] == '\n' && !memchr(text, '\0', (size_t)at)) {
                text[at] = '\0';
                buf_puts(out, "{\"trace\":");
                json_escape(out, text);
                buf_putc_write(out, '}');
                status = 200;
            }
            free(text);
        }
    }
    close(fd);
    return status;
}

static bool inference_body(const jv *request, bool chat) {
    if (!jv_is_obj(request) || jv_len(request) != (chat ? 11 : 4) ||
        !full_string(jv_get(request, "model")) || !jv_is_false(jv_get(request, "thinking"))) return false;
    const jv *messages = jv_get(request, "messages");
    if (!jv_is_arr(messages) || jv_len(messages) < 1 || jv_len(messages) > 3) return false;
    for (int i = 0; i < jv_len(messages); i++) {
        const jv *message = jv_at(messages, i), *role = jv_get(message, "role");
        if (!jv_is_obj(message) || jv_len(message) != 2 || !full_string(role) ||
            strcmp(role->s, i == 1 ? "assistant" : "user") ||
            !full_string(jv_get(message, "content"))) return false;
    }
    const double output = jv_num(jv_get(request, "max_tokens"), -1);
    if (!chat) return output == 0;
    const double temperature = jv_num(jv_get(request, "temperature"), -1);
    const double seed = jv_num(jv_get(request, "seed"), -1);
    const jv *cache = jv_get(request, "prompt_cache");
    return (output == 0 || output == 32) && (temperature == 0 || temperature == 0.5) &&
        seed == 24681357 &&
        jv_num(jv_get(request, "top_p"), -1) == 1 && jv_num(jv_get(request, "min_p"), -1) == 0 &&
        jv_num(jv_get(request, "top_k"), -1) == 0 && jv_is_false(jv_get(request, "stream")) &&
        (jv_is_true(cache) || jv_is_false(cache));
}

static bool relay_owned(int fd, const char *check, const char *query, const char *body,
                        size_t len, bool chat, int *status) {
    const char *generation = query_generation(query);
    jv *request = jv_parse(body);
    if (!generation || strncmp(request_id, generation, 32) || request_id[32] != '-' ||
        !token(request_id + 33, sizeof(request_id) - 33, "-") || !inference_body(request, chat)) {
        *status = 400;
        jv_free(request);
        return false;
    }
    *status = 409;
    pthread_mutex_lock(&restore_mu);
    const coordinator_claim claim = !active.requests && !strcmp(jv_s(jv_get(request, "model")), active.model)
        ? coordinator_snapshot(check, generation) : (coordinator_claim){0};
    pthread_mutex_unlock(&restore_mu);
    char route_generation[17];
    const int engine = !strcmp(restore_thermal_state(), "nominal") && current_cohort(&claim, route_generation, true)
        ? connect_within("127.0.0.1", claim.port, 500) : -1;
    pthread_mutex_lock(&restore_mu);
    const bool accepted = engine >= 0 && !active.requests && !strcmp(restore_thermal_state(), "nominal") &&
        confirm_cohort(&claim, route_generation);
    if (accepted) active.requests++;
    pthread_mutex_unlock(&restore_mu);
    jv_free(request);
    if (!accepted) {
        if (engine >= 0) close(engine);
        return false;
    }
    relay_proof_engine(fd, engine, claim.port, chat ? "/v1/chat/completions" : "/v1/tokenize", body, len);
    pthread_mutex_lock(&restore_mu);
    (void)active_weights_unchanged();
    active.requests--;
    pthread_mutex_unlock(&restore_mu);
    return true;
}

bool restore_answer(int fd, const char *method, const char *path, const char *query, const char *body, size_t blen) {
    char check[33];
    const char *tail = strchr(path, '/');
    size_t len = tail ? (size_t)(tail - path) : strlen(path);
    if (len != 32) { respond_error(fd, 400, "restore_id", "Give the restore session's ID."); return false; }
    memcpy(check, path, 32);
    check[32] = '\0';
    if (!restore_id(check)) { respond_error(fd, 400, "restore_id", "Give the restore session's ID."); return false; }
    const bool status_only = !tail && !query[0] && !blen && !strcmp(method, "GET");
    bool signed_peer = status_only && request_proof_nonce[0];
    if (status_only && !signed_peer && peer_is_loopback(fd) && request_signature[0]) {
        char target[80], why[256];
        snprintf(target, sizeof(target), RESTORE_PATH "%s", check);
        signed_peer = cluster_verify(method, target, body, blen, why, sizeof(why)) == 0;
        if (signed_peer) sscanf(request_signature, "v1 %*s %32[0-9a-f]", request_proof_nonce);
    }
    if (!g_cfg.allow_control || (!signed_peer && !restore_authorized(fd))) {
        respond_error(fd, 403, "restore_control", "Restore checks require authenticated app control.");
        return false;
    }
    const bool chat = tail && !strcmp(tail, "/chat");
    const bool inference = tail && !strcmp(method, "POST") && (chat || !strcmp(tail, "/tokenize"));
    if (blen > (inference ? RESTORE_INFERENCE_MAX : 8192)) {
        respond_error(fd, 413, "restore_request", "Restore request is too large.");
        return false;
    }
    if (memchr(body, '\0', blen)) {
        respond_error(fd, 400, "restore_request", "Invalid restore request.");
        return false;
    }
    if (inference) {
        int status;
        if (relay_owned(fd, check, query, body, blen, chat, &status)) return true;
        respond_error(fd, status, "restore_refused", "The owned coordinator did not accept this request.");
        return false;
    }
    const int app = actual_app_dir();
    if (app < 0) { respond_error(fd, 409, "restore_volume", "The app's private home is not available."); return false; }
    pthread_mutex_lock(&restore_mu);
    const int session = session_dir(app, check, false);
    const int session_error = errno;
    pthread_mutex_unlock(&restore_mu);
    if (session < 0 && session_error != ENOENT) {
        close(app);
        respond_error(fd, 409, "restore_volume", "The restore session is not a verified private directory with its ownership receipt.");
        return false;
    }
    const int volume = session >= 0 ? session : app;
    buf reply = {0};
    char why[512] = "This restore operation was refused.";
    int status = 405;
    if (status_only) {
        status_put(&reply, volume, session, check, false, !signed_peer);
        status = 200;
    } else if (!query[0] && !strcmp(method, "POST") && (!tail || !strcmp(tail, "/prepare"))) {
        status = start_or_prepare(app, session, volume, check, body, tail != NULL, &reply, why, sizeof(why));
    } else if (!query[0] && !strcmp(method, "DELETE") && !tail) {
        status = fence_generation(app, check, body);
        if (status == 200) status_put(&reply, volume, session, check, true, false);
        else snprintf(why, sizeof(why), "This generation was not confirmed stopped and fenced.");
    } else if (!query[0] && !strcmp(method, "DELETE") && tail && !strcmp(tail, "/files")) {
        status = purge_session(app, check, body);
        if (status == 200) buf_puts(&reply, "{\"purged\":true}");
        else snprintf(why, sizeof(why), "The scratch was not purged; verify fencing and retain invalid-generation evidence.");
    } else if (!blen && !strcmp(method, "GET") && tail && !strncmp(tail, "/trace/", 7)) {
        status = trace_read(session, query, tail + 7, &reply);
        if (status != 200) snprintf(why, sizeof(why), "The rank's stopped, sealed trace is not available.");
    }
    if (status == 200 || status == 202) respond_json(fd, status, &reply);
    else respond_error(fd, status, "restore_refused", why);
    buf_free(&reply);
    if (session >= 0) close(session);
    close(app);
    return false;
}
