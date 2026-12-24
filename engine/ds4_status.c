#include "ds4_status.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define DS4_STATUS_FRAME_MAX 4096
#define DS4_STATUS_PEERS_MAX 8
#define DS4_STATUS_NAME_MAX 64

typedef struct {
    char name[DS4_STATUS_NAME_MAX];
    ds4_status_state state;
} ds4_status_peer_row;

static pthread_mutex_t g_status_mu = PTHREAD_MUTEX_INITIALIZER;

static struct {
    int fd;
    ds4_status_kind kind;
    ds4_status_state state;
    ds4_status_peer_row peers[DS4_STATUS_PEERS_MAX];
    int peer_count;
    ds4_status_counts counts;
    uint64_t dropped;
    uint8_t parked[DS4_STATUS_FRAME_MAX];
    size_t parked_len;
    bool broken;
    bool hold_serving;
    bool serving_deferred;
    char coordinator[64];
    bool decode_leader;
    bool pipe_link;
    bool pipe_link_rdma;
    unsigned pipe_link_cables;
} g_status = { .fd = -1, .kind = DS4_STATUS_KIND_SINGLE, .state = DS4_STATUS_LOADING };

static const char *const k_kind_names[DS4_STATUS_KIND_COUNT] = {
    "single", "coordinator", "worker", "stage", "tp-leader", "tp-worker", "tp-rank",
    "helper-leader", "helper",
};

static const char *const k_state_names[DS4_STATUS_COUNT] = {
    "loading", "routing", "connecting", "authenticating", "awaiting_ranks", "binding",
    "dialing", "linked", "bound", "listening", "seated", "serving", "serving_alone",
    "leader_finished", "stopping", "exited", "failed",
};

const char *ds4_status_kind_name(ds4_status_kind kind) {
    if (kind < 0 || kind >= DS4_STATUS_KIND_COUNT) return "unknown";
    return k_kind_names[kind];
}

const char *ds4_status_state_name(ds4_status_state state) {
    if (state < 0 || state >= DS4_STATUS_COUNT) return "unknown";
    return k_state_names[state];
}

ds4_status_kind ds4_status_kind_of(void) {
    pthread_mutex_lock(&g_status_mu);
    const ds4_status_kind kind = g_status.kind;
    pthread_mutex_unlock(&g_status_mu);
    return kind;
}

ds4_status_state ds4_status_current(void) {
    pthread_mutex_lock(&g_status_mu);
    const ds4_status_state state = g_status.state;
    pthread_mutex_unlock(&g_status_mu);
    return state;
}

static bool terminal(ds4_status_state state) {
    return state == DS4_STATUS_EXITED || state == DS4_STATUS_FAILED;
}

static bool serving_state(ds4_status_state state) {
    return state == DS4_STATUS_SERVING || state == DS4_STATUS_SERVING_ALONE ||
           state == DS4_STATUS_SEATED;
}

static bool move_allowed(ds4_status_kind kind, ds4_status_state from, ds4_status_state to) {
    if (terminal(from)) return false;
    if (to == DS4_STATUS_FAILED) return true;
    if (to == DS4_STATUS_STOPPING) return serving_state(from) || from == DS4_STATUS_LOADING ||
                                           from == DS4_STATUS_ROUTING || from == DS4_STATUS_CONNECTING ||
                                           from == DS4_STATUS_AUTHENTICATING ||
                                           from == DS4_STATUS_AWAITING_RANKS || from == DS4_STATUS_BINDING ||
                                           from == DS4_STATUS_DIALING || from == DS4_STATUS_LINKED ||
                                           from == DS4_STATUS_BOUND || from == DS4_STATUS_LISTENING ||
                                           from == DS4_STATUS_LEADER_FINISHED;
    if (from == DS4_STATUS_STOPPING) return to == DS4_STATUS_EXITED;
    switch (kind) {
    case DS4_STATUS_KIND_SINGLE:
        return (from == DS4_STATUS_LOADING && to == DS4_STATUS_SERVING);
    case DS4_STATUS_KIND_COORDINATOR:
        return (from == DS4_STATUS_LOADING && to == DS4_STATUS_ROUTING) ||
               (from == DS4_STATUS_ROUTING && to == DS4_STATUS_SERVING) ||
               (from == DS4_STATUS_SERVING && to == DS4_STATUS_ROUTING);
    case DS4_STATUS_KIND_WORKER:
    case DS4_STATUS_KIND_STAGE:
        return (from == DS4_STATUS_LOADING && to == DS4_STATUS_CONNECTING) ||
               (from == DS4_STATUS_CONNECTING && to == DS4_STATUS_AUTHENTICATING) ||
               (from == DS4_STATUS_AUTHENTICATING && to == DS4_STATUS_CONNECTING) ||
               (from == DS4_STATUS_AUTHENTICATING && to == DS4_STATUS_SERVING) ||
               (from == DS4_STATUS_SERVING && to == DS4_STATUS_CONNECTING);
    case DS4_STATUS_KIND_TP_LEADER:
        return (from == DS4_STATUS_LOADING && to == DS4_STATUS_AWAITING_RANKS) ||
               (from == DS4_STATUS_AWAITING_RANKS && to == DS4_STATUS_BINDING) ||
               (from == DS4_STATUS_BINDING && to == DS4_STATUS_SERVING) ||
               (from == DS4_STATUS_SERVING && to == DS4_STATUS_SERVING_ALONE);
    case DS4_STATUS_KIND_TP_WORKER:
    case DS4_STATUS_KIND_TP_RANK:
        return (from == DS4_STATUS_LOADING && to == DS4_STATUS_DIALING) ||
               (from == DS4_STATUS_DIALING && to == DS4_STATUS_LINKED) ||
               (from == DS4_STATUS_LINKED && to == DS4_STATUS_BOUND) ||
               (from == DS4_STATUS_BOUND && to == DS4_STATUS_SERVING) ||
               (from == DS4_STATUS_SERVING && to == DS4_STATUS_LEADER_FINISHED) ||
               (from == DS4_STATUS_LEADER_FINISHED && to == DS4_STATUS_EXITED);
    case DS4_STATUS_KIND_HELPER_LEADER:
        return (from == DS4_STATUS_LOADING && to == DS4_STATUS_CONNECTING) ||
               (from == DS4_STATUS_CONNECTING && to == DS4_STATUS_SERVING) ||
               (from == DS4_STATUS_CONNECTING && to == DS4_STATUS_SERVING_ALONE) ||
               (from == DS4_STATUS_SERVING && to == DS4_STATUS_SERVING_ALONE);
    case DS4_STATUS_KIND_HELPER:
        return (from == DS4_STATUS_LOADING && to == DS4_STATUS_LISTENING) ||
               (from == DS4_STATUS_LISTENING && to == DS4_STATUS_SEATED) ||
               (from == DS4_STATUS_SEATED && to == DS4_STATUS_LISTENING);
    default:
        return false;
    }
}

static size_t frame(uint8_t *out, size_t cap, const char *json) {
    size_t len = strlen(json);
    if (len + 4 > cap) return 0;
    out[0] = (uint8_t)(len >> 24);
    out[1] = (uint8_t)(len >> 16);
    out[2] = (uint8_t)(len >> 8);
    out[3] = (uint8_t)len;
    memcpy(out + 4, json, len);
    return len + 4;
}

static bool write_frame(const uint8_t *buf, size_t len) {
    while (len > 0) {
        ssize_t n = write(g_status.fd, buf, len);
        if (n > 0) {
            buf += n;
            len -= (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return false;
        g_status.broken = true;
        return false;
    }
    return true;
}

static void flush_parked(void) {
    if (g_status.parked_len == 0) return;
    if (!write_frame(g_status.parked, g_status.parked_len)) {
        if (g_status.broken) g_status.parked_len = 0;
        return;
    }
    g_status.parked_len = 0;
}

static void emit(const char *json, bool keep) {
    if (g_status.fd < 0 || g_status.broken) return;
    flush_parked();
    if (g_status.broken) return;
    uint8_t buf[DS4_STATUS_FRAME_MAX];
    size_t len = frame(buf, sizeof buf, json);
    if (len == 0) {
        g_status.dropped++;
        return;
    }
    if (write_frame(buf, len)) return;
    if (g_status.broken) return;
    if (keep && g_status.parked_len == 0) {
        memcpy(g_status.parked, buf, len);
        g_status.parked_len = len;
    } else {
        g_status.dropped++;
    }
}

static size_t escape(char *out, size_t cap, const char *text) {
    size_t used = 0;
    for (const char *p = text; p && *p; p++) {
        if (*p == '"' || *p == '\\') {
            if (used + 2 >= cap) break;
            out[used++] = '\\';
            out[used++] = *p;
        } else if ((unsigned char)*p < 0x20) {
            if (used + 6 >= cap) break;
            used += (size_t)snprintf(out + used, cap - used, "\\u%04x", (unsigned char)*p);
        } else {
            if (used + 1 >= cap) break;
            out[used++] = *p;
        }
    }
    out[used] = '\0';
    return used;
}

static void state_json(char *out, size_t cap) {
    char peers[512];
    size_t used = 0;
    peers[0] = '\0';
    for (int i = 0; i < g_status.peer_count; i++) {
        char name[DS4_STATUS_NAME_MAX * 2];
        escape(name, sizeof name, g_status.peers[i].name);
        used += (size_t)snprintf(peers + used, sizeof peers - used, "%s{\"name\":\"%s\",\"state\":\"%s\"}",
                                 i ? "," : "", name, ds4_status_state_name(g_status.peers[i].state));
        if (used >= sizeof peers) break;
    }
    char coordinator[96] = "";
    if (g_status.coordinator[0]) {
        char safe[sizeof g_status.coordinator * 2];
        escape(safe, sizeof safe, g_status.coordinator);
        snprintf(coordinator, sizeof coordinator, ",\"coordinator\":\"%s\"", safe);
    }
    char link[96] = "";
    if (g_status.pipe_link)
        snprintf(link, sizeof link, ",\"pipelineLink\":{\"rdma\":%s,\"cables\":%u}",
                 g_status.pipe_link_rdma ? "true" : "false", g_status.pipe_link_cables);
    snprintf(out, cap,
             "{\"v\":1,\"t\":\"state\",\"kind\":\"%s\",\"state\":\"%s\",\"peers\":[%s],"
             "\"work\":%llu,\"prefillRows\":%llu,\"decodeTokens\":%llu,\"dropped\":%llu,"
             "\"decodeLeader\":%s%s%s}",
             ds4_status_kind_name(g_status.kind), ds4_status_state_name(g_status.state), peers,
             (unsigned long long)g_status.counts.work, (unsigned long long)g_status.counts.prefill_rows,
             (unsigned long long)g_status.counts.decode_tokens, (unsigned long long)g_status.dropped,
             g_status.decode_leader ? "true" : "false", coordinator, link);
}

static void emit_state(void) {
    char json[1024];
    state_json(json, sizeof json);
    emit(json, true);
}

static void status_close_locked(void) {
    if (g_status.fd >= 0) close(g_status.fd);
    g_status.fd = -1;
    g_status.parked_len = 0;
    g_status.broken = false;
    g_status.hold_serving = false;
    g_status.serving_deferred = false;
    g_status.peer_count = 0;
    g_status.dropped = 0;
}

static bool status_move_locked(ds4_status_state to) {
    if (g_status.hold_serving && to == DS4_STATUS_SERVING) {
        const bool ok = move_allowed(g_status.kind, g_status.state, to) ||
            (g_status.kind == DS4_STATUS_KIND_COORDINATOR &&
             g_status.state == DS4_STATUS_LOADING &&
             move_allowed(g_status.kind, DS4_STATUS_ROUTING, to));
        if (ok) {
            g_status.serving_deferred = true;
            return true;
        }
        fprintf(stderr, "status: %s cannot move from %s to %s\n", ds4_status_kind_name(g_status.kind),
                ds4_status_state_name(g_status.state), ds4_status_state_name(to));
        return false;
    }
    if (to == g_status.state) {
        if (g_status.hold_serving) g_status.serving_deferred = false;
        return true;
    }
    if (!move_allowed(g_status.kind, g_status.state, to)) {
        fprintf(stderr, "status: %s cannot move from %s to %s\n", ds4_status_kind_name(g_status.kind),
                ds4_status_state_name(g_status.state), ds4_status_state_name(to));
        return false;
    }
    if (g_status.hold_serving) g_status.serving_deferred = false;
    g_status.state = to;
    emit_state();
    return true;
}

void ds4_status_attach(int fd, ds4_status_kind kind) {
    pthread_mutex_lock(&g_status_mu);
    status_close_locked();
    g_status.fd = fd;
    g_status.kind = kind;
    g_status.state = DS4_STATUS_LOADING;
    if (fd >= 0) {
        int flags = fcntl(fd, F_GETFL, 0);
        if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
    }
    emit_state();
    pthread_mutex_unlock(&g_status_mu);
}

static void status_at_exit(void) {
    pthread_mutex_lock(&g_status_mu);
    if (g_status.fd >= 0 &&
        g_status.state != DS4_STATUS_EXITED &&
        g_status.state != DS4_STATUS_FAILED) {
        if (g_status.state != DS4_STATUS_STOPPING)
            status_move_locked(DS4_STATUS_STOPPING);
        status_move_locked(DS4_STATUS_EXITED);
    }
    pthread_mutex_unlock(&g_status_mu);
}

static bool g_status_exit_hooked = false;

void ds4_status_open(ds4_status_kind kind) {
    const char *text = getenv("DS4_STATUS_FD");
    if (!text || !text[0]) {
        ds4_status_attach(-1, kind);
    } else {
        int fd = atoi(text);
        ds4_status_attach(fd > 2 ? fd : -1, kind);
    }
    pthread_mutex_lock(&g_status_mu);
    const bool hook = g_status.fd >= 0 && !g_status_exit_hooked;
    if (hook) g_status_exit_hooked = true;
    pthread_mutex_unlock(&g_status_mu);
    if (hook) atexit(status_at_exit);
}

void ds4_status_close(void) {
    pthread_mutex_lock(&g_status_mu);
    status_close_locked();
    pthread_mutex_unlock(&g_status_mu);
}

void ds4_status_hold_serving(bool hold) {
    pthread_mutex_lock(&g_status_mu);
    g_status.hold_serving = hold;
    if (hold) {
        g_status.serving_deferred = false;
        pthread_mutex_unlock(&g_status_mu);
        return;
    }
    const bool deferred = g_status.serving_deferred;
    g_status.serving_deferred = false;
    if (g_status.kind == DS4_STATUS_KIND_COORDINATOR && g_status.state == DS4_STATUS_LOADING)
        status_move_locked(DS4_STATUS_ROUTING);
    if (deferred) status_move_locked(DS4_STATUS_SERVING);
    pthread_mutex_unlock(&g_status_mu);
}

bool ds4_status_attached(void) {
    pthread_mutex_lock(&g_status_mu);
    const bool attached = g_status.fd >= 0;
    pthread_mutex_unlock(&g_status_mu);
    return attached;
}

void ds4_status_coordinator(const char *addr) {
    pthread_mutex_lock(&g_status_mu);
    snprintf(g_status.coordinator, sizeof g_status.coordinator, "%s", addr ? addr : "");
    emit_state();
    pthread_mutex_unlock(&g_status_mu);
}

void ds4_status_pipeline_link(bool rdma, unsigned cables) {
    pthread_mutex_lock(&g_status_mu);
    g_status.pipe_link = true;
    g_status.pipe_link_rdma = rdma;
    g_status.pipe_link_cables = cables;
    emit_state();
    pthread_mutex_unlock(&g_status_mu);
}

void ds4_status_decode_leader(void) {
    pthread_mutex_lock(&g_status_mu);
    if (!g_status.decode_leader) {
        g_status.decode_leader = true;
        emit_state();
    }
    pthread_mutex_unlock(&g_status_mu);
}

bool ds4_status_move(ds4_status_state to) {
    pthread_mutex_lock(&g_status_mu);
    const bool ok = status_move_locked(to);
    pthread_mutex_unlock(&g_status_mu);
    return ok;
}

bool ds4_status_peer(const char *name, ds4_status_state to) {
    if (!name || !name[0]) return false;
    pthread_mutex_lock(&g_status_mu);
    int slot = -1;
    for (int i = 0; i < g_status.peer_count; i++)
        if (strcmp(g_status.peers[i].name, name) == 0) slot = i;
    if (slot < 0) {
        if (g_status.peer_count >= DS4_STATUS_PEERS_MAX) {
            pthread_mutex_unlock(&g_status_mu);
            return false;
        }
        slot = g_status.peer_count++;
        snprintf(g_status.peers[slot].name, sizeof g_status.peers[slot].name, "%s", name);
        g_status.peers[slot].state = DS4_STATUS_LOADING;
    }
    if (g_status.peers[slot].state == to) {
        pthread_mutex_unlock(&g_status_mu);
        return true;
    }
    g_status.peers[slot].state = to;
    emit_state();
    pthread_mutex_unlock(&g_status_mu);
    return true;
}

void ds4_status_progress(uint64_t work, uint64_t prefill_rows, uint64_t decode_tokens) {
    pthread_mutex_lock(&g_status_mu);
    g_status.counts.work = work;
    g_status.counts.prefill_rows = prefill_rows;
    g_status.counts.decode_tokens = decode_tokens;
    char json[256];
    snprintf(json, sizeof json, "{\"v\":1,\"t\":\"progress\",\"work\":%llu,\"prefillRows\":%llu,\"decodeTokens\":%llu}",
             (unsigned long long)work, (unsigned long long)prefill_rows, (unsigned long long)decode_tokens);
    emit(json, false);
    pthread_mutex_unlock(&g_status_mu);
}

bool ds4_status_failed(const char *code, const char *said) {
    char code_esc[256];
    char said_esc[1024];
    escape(code_esc, sizeof code_esc, code ? code : "");
    escape(said_esc, sizeof said_esc, said ? said : "");
    char json[1600];
    snprintf(json, sizeof json, "{\"v\":1,\"t\":\"failed\",\"code\":\"%s\",\"said\":\"%s\"}", code_esc, said_esc);
    pthread_mutex_lock(&g_status_mu);
    g_status.serving_deferred = false;
    g_status.state = DS4_STATUS_FAILED;
    emit(json, true);
    pthread_mutex_unlock(&g_status_mu);
    return true;
}

bool ds4_status_refused(const char *code, double needs_gib, double allows_gib) {
    char code_esc[64];
    escape(code_esc, sizeof code_esc, code ? code : "");
    char json[256];
    snprintf(json, sizeof json, "{\"v\":1,\"t\":\"failed\",\"code\":\"%s\",\"needsGiB\":%.2f,\"allowsGiB\":%.2f}",
             code_esc, needs_gib, allows_gib);
    pthread_mutex_lock(&g_status_mu);
    g_status.serving_deferred = false;
    g_status.state = DS4_STATUS_FAILED;
    emit(json, true);
    pthread_mutex_unlock(&g_status_mu);
    return true;
}

void ds4_status_event(const char *json) {
    if (!json || !json[0]) return;
    pthread_mutex_lock(&g_status_mu);
    emit(json, true);
    pthread_mutex_unlock(&g_status_mu);
}
static void json_add(ds4_json *j, const char *key, const char *value) {
    if (!j || !j->out || j->used >= j->cap) return;
    char esc[1024];
    escape(esc, sizeof esc, value ? value : "");
    const int n = snprintf(j->out + j->used, j->cap - j->used, ",\"%s\":\"%s\"", key, esc);
    if (n > 0) j->used += (size_t)n < j->cap - j->used ? (size_t)n : j->cap - j->used - 1;
}

void ds4_json_init(ds4_json *j, char *out, size_t cap, const char *type, const char *shape) {
    if (!j) return;
    j->out = out;
    j->cap = cap;
    j->used = 0;
    if (!out || !cap) return;
    const int n = snprintf(out, cap, "{\"v\":1,\"t\":\"%s\"%s%s%s", type ? type : "",
                           shape ? ",\"shape\":\"" : "", shape ? shape : "", shape ? "\"" : "");
    j->used = n > 0 && (size_t)n < cap ? (size_t)n : 0;
}

void ds4_json_uint(ds4_json *j, const char *key, unsigned long long v) {
    if (!j || !j->out || j->used >= j->cap) return;
    const int n = snprintf(j->out + j->used, j->cap - j->used, ",\"%s\":%llu", key, v);
    if (n > 0) j->used += (size_t)n < j->cap - j->used ? (size_t)n : j->cap - j->used - 1;
}

void ds4_json_double(ds4_json *j, const char *key, double v) {
    if (!j || !j->out || j->used >= j->cap) return;
    const int n = snprintf(j->out + j->used, j->cap - j->used, ",\"%s\":%.6f", key, v);
    if (n > 0) j->used += (size_t)n < j->cap - j->used ? (size_t)n : j->cap - j->used - 1;
}

void ds4_json_text(ds4_json *j, const char *key, const char *v) { json_add(j, key, v); }
void ds4_json_triple(ds4_json *j, const char *key, unsigned long long a, unsigned long long b, double c) {
    if (!j || !j->out || j->used >= j->cap) return;
    const int n = snprintf(j->out + j->used, j->cap - j->used, ",\"%s\":[%llu,%llu,%.6f]", key, a, b, c);
    if (n > 0) j->used += (size_t)n < j->cap - j->used ? (size_t)n : j->cap - j->used - 1;
}

void ds4_json_send(ds4_json *j) {
    if (!j || !j->out || !j->used || j->used + 2 >= j->cap) return;
    j->out[j->used++] = '}';
    j->out[j->used] = '\0';
    ds4_status_event(j->out);
}
static bool contains(const char *hay, size_t n, const char *needle) {
    size_t len = strlen(needle);
    for (size_t i = 0; i + len <= n; i++)
        if (memcmp(hay + i, needle, len) == 0) return true;
    return false;
}

void ds4_status_poll(void) {
    pthread_mutex_lock(&g_status_mu);
    if (g_status.fd < 0 || g_status.broken) {
        pthread_mutex_unlock(&g_status_mu);
        return;
    }
    flush_parked();
    char ask[4096];
    ssize_t n = read(g_status.fd, ask, sizeof ask - 1);
    if (n <= 0) {
        if (n == 0) g_status.broken = true;
        pthread_mutex_unlock(&g_status_mu);
        return;
    }
    if (contains(ask, (size_t)n, "\"snapshot\"")) emit_state();
    pthread_mutex_unlock(&g_status_mu);
}
