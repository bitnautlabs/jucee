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

#include "relay.h"

#include "cluster.h"

#include "launch.h"

#include "metrics.h"

#include "plan.h"

#include "settings.h"

#include "status.h"

#include "supervisor.h"

#include "util.h"

char g_leader_hosts[256];

int g_leader_port;

#define LOAD_HOLD_MAX_SECONDS 21600

#define LOAD_HOLD_IDLE_SECONDS 300

pthread_mutex_t g_load_hold_mu = PTHREAD_MUTEX_INITIALIZER;

time_t g_load_hold_until;

char g_load_hold_by[128];

static int g_load_hold_idle;

pthread_mutex_t g_reload_mu = PTHREAD_MUTEX_INITIALIZER;

bool g_reload_armed = false;

uint64_t g_reload_generation;
uint64_t g_reload_owner;

char g_reload_body[16384] = "";

char g_reload_model[128] = "";

double g_reload_at = 0;

char g_reload_served[RELOAD_SERVED_MAX][RELOAD_SERVED_ID];

int g_reload_served_count = 0;

static unsigned long long g_request_seq;

typedef enum { RELAY_PROTO_OPENAI, RELAY_PROTO_ANTHROPIC, RELAY_PROTO_RESPONSES } relay_proto;

#define LOADS_MAX 8

typedef struct {
    char model[128];
    char node[64];
    char run[48];
    char host[256];
    int port;
    bool here;
    time_t since;
} load_started;

static pthread_mutex_t g_loads_mu = PTHREAD_MUTEX_INITIALIZER;

static load_started g_loads[LOADS_MAX];

static pthread_mutex_t g_load_decide_mu = PTHREAD_MUTEX_INITIALIZER;

typedef enum { LOAD_NONE, LOAD_HERE, LOAD_THERE, LOAD_REFUSED } load_outcome;

typedef struct {
    char model[128];
    char node[64];
    char run[48];
    char host[256];
    int port;
    char why[1024];
    bool held;
} load_result;

static void load_hold_path(char *out, size_t cap);
time_t load_hold_until(char *by, size_t by_cap);
int load_hold_waiting_idle(void);
static void load_hold_said(char *out, size_t cap, const char *by, bool waiting);
static bool load_hold_keep(time_t until, const char *by, int waiting_idle);
void load_hold_load(void);
const char *models_root(void);
void payload_no_model(buf *b);
static relay_proto relay_proto_of(const char *path);
static void relay_cut_off(int cfd, int pid, const char *peer_name, bool answered,
                          relay_proto proto, const char *cause, size_t relayed_bytes,
                          double elapsed_s);
static bool relay_stream_terminal(const char *chunk, size_t n, const char *seam);
static void relay_stream_watch(int cfd, int fd, int pid, const char *peer_name,
                               bool head_sent, relay_proto proto);
static void relay_stream_pid(int cfd, int fd, int pid, relay_proto proto);
static void relay_stream(int cfd, int fd, relay_proto proto);
static void relay_engine_send(int fd, int port, const char *method, const char *path,
                              const char *ctype, const char *body, size_t blen);
void relay_page_body(int cfd, int fd, const char *head);
static bool models_next_entry(const char **at, char *entry, size_t cap);
int models_ids(const char *body, char ids[][RELOAD_SERVED_ID], int max);
static bool load_started_find(const char *model, load_started *out);
static void load_started_note(const char *model, const char *node, const char *host, int port, bool here, const char *run);
static bool load_hold_on(const char *machine, char *by, size_t by_cap, bool *waiting);
static bool load_displace(const jv *answer, const char *model, char *why, size_t cap);
static bool load_launch(const jv *answer, const char *model, load_result *r);
static jv *load_plan(const char *json);
static void load_started_clear(const char *model, const char *run);
static bool load_wait_ready(const load_result *result, char *why, size_t cap);
static load_outcome request_load(const char *asked, load_result *r);
void relay_or_reload(int cfd, const char *method, const char *path,
                            const char *ctype, const char *body, size_t blen,
                            bool routed);
void relay(int cfd, const char *method, const char *path,
                  const char *ctype, const char *body, size_t blen,
                  int no_model_status);
void relay_peer(int cfd, const char *method, const char *path, const char *ctype,
                       const char *body, size_t blen, const char *host, int port);
int load_hold_put(const char *body, time_t *until, char *why, size_t why_cap);
int load_hold_clear(char *why, size_t why_cap);
static void v1_own_name(const char *own, char *out, size_t cap);
void v1_label(const char *id, const char *header_name, char *out, size_t cap);
static void v1_engine_row(buf *b, const char *entry);
static void models_merge(buf *b, const char *body, bool *first,
                         char known[][V1_MODELS_ID], int *known_count);
bool models_own_fetch(char *body, size_t cap);
bool v1_component_arch(const char *arch);
bool v1_running_model(const char *model, char *mode, size_t mode_cap);
static bool v1_resolve(const char *asked, char *reg, size_t cap);
static void models_registry_rows(buf *b, bool *first);
void answer_v1_models(int fd, const char *query);

static void load_hold_path(char *out, size_t cap) {
    char dir[MAX_PATH_LEN];
    state_dir(dir, sizeof(dir));
    state_file(dir, "load-hold", out, cap);
}

time_t load_hold_until(char *by, size_t by_cap) {
    pthread_mutex_lock(&g_load_hold_mu);
    const time_t until = g_load_hold_until > time(NULL) ? g_load_hold_until : 0;
    if (by) snprintf(by, by_cap, "%s", until ? g_load_hold_by : "");
    pthread_mutex_unlock(&g_load_hold_mu);
    return until;
}

int load_hold_waiting_idle(void) {
    pthread_mutex_lock(&g_load_hold_mu);
    const int idle = g_load_hold_until > time(NULL) ? g_load_hold_idle : 0;
    pthread_mutex_unlock(&g_load_hold_mu);
    return idle;
}

static void load_hold_said(char *out, size_t cap, const char *by, bool waiting) {
    const char *who = by && by[0] ? by : "a queue job";
    if (waiting) snprintf(out, cap, "The machines are held for %s, which waits for them.", who);
    else snprintf(out, cap, "The machines are held by %s until its job ends.", who);
}

static bool load_hold_keep(time_t until, const char *by, int waiting_idle) {
    char path[MAX_PATH_LEN];
    load_hold_path(path, sizeof(path));
    if (until) {
        char tmp[MAX_PATH_LEN + 8];
        snprintf(tmp, sizeof(tmp), "%s.tmp", path);
        FILE *f = fopen(tmp, "w");
        if (!f) return false;
        fprintf(f, "%lld\n%s\n%d\n", (long long)until, by ? by : "", waiting_idle);
        fclose(f);
        if (rename(tmp, path) != 0) return false;
    } else if (unlink(path) != 0 && errno != ENOENT) {
        return false;
    }
    pthread_mutex_lock(&g_load_hold_mu);
    g_load_hold_until = until;
    snprintf(g_load_hold_by, sizeof(g_load_hold_by), "%s", until && by ? by : "");
    g_load_hold_idle = until ? waiting_idle : 0;
    pthread_mutex_unlock(&g_load_hold_mu);
    return true;
}

void load_hold_load(void) {
    char path[MAX_PATH_LEN];
    load_hold_path(path, sizeof(path));
    FILE *f = fopen(path, "r");
    if (!f) return;
    long long until = 0;
    char by[128] = "";
    int idle = 0;
    char line[160];
    if (fgets(line, sizeof(line), f)) until = strtoll(line, NULL, 10);
    if (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\n")] = '\0';
        snprintf(by, sizeof(by), "%s", line);
    }
    if (fgets(line, sizeof(line), f)) idle = atoi(line);
    fclose(f);
    const time_t now = time(NULL);
    if (until <= (long long)now || until > (long long)now + LOAD_HOLD_MAX_SECONDS) {
        unlink(path);
        return;
    }
    pthread_mutex_lock(&g_load_hold_mu);
    g_load_hold_until = (time_t)until;
    snprintf(g_load_hold_by, sizeof(g_load_hold_by), "%s", by);
    g_load_hold_idle = idle > 0 && idle <= LOAD_HOLD_MAX_SECONDS ? idle : 0;
    pthread_mutex_unlock(&g_load_hold_mu);
    log_line("load hold: the machines are held %s %s until %lld, by a hold given before this process started",
             g_load_hold_idle ? "for" : "by", by[0] ? by : "a queue job", (long long)until);
}

const char *models_root(void) {
    static char root[MAX_PATH_LEN];
    static bool asked = false;
    if (!asked) {
        asked = true;
        if (g_cfg.models_dir[0] && !realpath(g_cfg.models_dir, root))
            snprintf(root, sizeof(root), "%s", g_cfg.models_dir);
    }
    return root;
}

void payload_no_model(buf *b) {
    buf_puts(b, "{\"error\":{\"type\":\"no_model\",\"code\":\"no_model\","
                "\"message\":\"no model is running\",\"state\":\"off\"}}");
}

static relay_proto relay_proto_of(const char *path) {
    if (path && strstr(path, "/v1/messages")) return RELAY_PROTO_ANTHROPIC;
    if (path && strstr(path, "/v1/responses")) return RELAY_PROTO_RESPONSES;
    return RELAY_PROTO_OPENAI;
}

static void relay_cause_from_errno(int err, char *out, size_t cap) {
    if (err == ECONNRESET) snprintf(out, cap, "reset");
    else if (err == ETIMEDOUT) snprintf(out, cap, "timeout");
    else if (err == EHOSTUNREACH || err == ENETUNREACH || err == ENETDOWN) snprintf(out, cap, "route");
    else snprintf(out, cap, "errno=%d", err);
}

static bool sockaddr_ip_text(const struct sockaddr *sa, char *out, size_t cap) {
    if (!sa || !cap) return false;
    out[0] = '\0';
    if (sa->sa_family == AF_INET) {
        const struct sockaddr_in *in = (const struct sockaddr_in *)sa;
        return inet_ntop(AF_INET, &in->sin_addr, out, (socklen_t)cap) != NULL;
    }
    if (sa->sa_family == AF_INET6) {
        const struct sockaddr_in6 *in6 = (const struct sockaddr_in6 *)sa;
        return inet_ntop(AF_INET6, &in6->sin6_addr, out, (socklen_t)cap) != NULL;
    }
    return false;
}

static bool sockaddr_same_ip(const struct sockaddr *a, const struct sockaddr *b) {
    if (!a || !b || a->sa_family != b->sa_family) return false;
    if (a->sa_family == AF_INET) {
        const struct sockaddr_in *ia = (const struct sockaddr_in *)a;
        const struct sockaddr_in *ib = (const struct sockaddr_in *)b;
        return ia->sin_addr.s_addr == ib->sin_addr.s_addr;
    }
    if (a->sa_family == AF_INET6) {
        const struct sockaddr_in6 *ia = (const struct sockaddr_in6 *)a;
        const struct sockaddr_in6 *ib = (const struct sockaddr_in6 *)b;
        return memcmp(&ia->sin6_addr, &ib->sin6_addr, sizeof(ia->sin6_addr)) == 0;
    }
    return false;
}

typedef struct {
    char target[160];
    char route[256];
} relay_route_seen;

static pthread_mutex_t g_relay_route_mu = PTHREAD_MUTEX_INITIALIZER;
static relay_route_seen g_relay_routes[PEER_MAX];
static int g_relay_route_count = 0;
static int g_relay_route_next = 0;

static void relay_log_peer_route(int fd, const char *host, int port) {
    struct sockaddr_storage local_ss, peer_ss;
    socklen_t local_len = sizeof(local_ss), peer_len = sizeof(peer_ss);
    char local_ip[INET6_ADDRSTRLEN] = "";
    char peer_ip[INET6_ADDRSTRLEN] = "";
    const bool have_local = getsockname(fd, (struct sockaddr *)&local_ss, &local_len) == 0 &&
        sockaddr_ip_text((const struct sockaddr *)&local_ss, local_ip, sizeof(local_ip));
    if (getpeername(fd, (struct sockaddr *)&peer_ss, &peer_len) != 0 ||
        !sockaddr_ip_text((const struct sockaddr *)&peer_ss, peer_ip, sizeof(peer_ip))) {
        snprintf(peer_ip, sizeof(peer_ip), "%s", host && host[0] ? host : "?");
    }
    char ifname[IF_NAMESIZE] = "";
    const char *kind = NULL;
    if (have_local) {
        struct ifaddrs *ifs = NULL;
        if (getifaddrs(&ifs) == 0) {
            for (struct ifaddrs *ifa = ifs; ifa; ifa = ifa->ifa_next) {
                if (!sockaddr_same_ip((const struct sockaddr *)&local_ss, ifa->ifa_addr)) continue;
                snprintf(ifname, sizeof(ifname), "%s", ifa->ifa_name);
                if (ifa->ifa_flags & IFF_LOOPBACK) {
                    kind = "loopback";
                } else {
                    const int media_fd = socket(AF_INET, SOCK_DGRAM, 0);
                    kind = iface_media_kind(media_fd, ifa->ifa_name);
                    if (media_fd >= 0) close(media_fd);
                    if (kind) {
                        unsigned long long driver_rate = 0;
                        bool thunderbolt = false;
                        iface_driver_facts(ifa->ifa_name, &driver_rate, &thunderbolt);
                        if (thunderbolt) kind = "thunderbolt";
                    }
                }
                break;
            }
            freeifaddrs(ifs);
        }
    }
    char target[160], route[256];
    snprintf(target, sizeof(target), "%s:%d", host && host[0] ? host : peer_ip, port);
    snprintf(route, sizeof(route), "%s on %s (%s) -> %s:%d",
             local_ip[0] ? local_ip : "?",
             ifname[0] ? ifname : "?",
             kind && kind[0] ? kind : "unknown",
             peer_ip, port);
    bool changed = false;
    pthread_mutex_lock(&g_relay_route_mu);
    int slot = -1;
    for (int i = 0; i < g_relay_route_count; i++) {
        if (strcmp(g_relay_routes[i].target, target) == 0) { slot = i; break; }
    }
    if (slot < 0) {
        if (g_relay_route_count < PEER_MAX) {
            slot = g_relay_route_count++;
        } else {
            slot = g_relay_route_next;
            g_relay_route_next = (g_relay_route_next + 1) % PEER_MAX;
        }
        snprintf(g_relay_routes[slot].target, sizeof(g_relay_routes[slot].target), "%s", target);
        snprintf(g_relay_routes[slot].route, sizeof(g_relay_routes[slot].route), "%s", route);
        changed = true;
    } else if (strcmp(g_relay_routes[slot].route, route) != 0) {
        snprintf(g_relay_routes[slot].route, sizeof(g_relay_routes[slot].route), "%s", route);
        changed = true;
    }
    pthread_mutex_unlock(&g_relay_route_mu);
    if (changed) log_line("relay: %s via %s", target, route);
}

static void relay_cut_off(int cfd, int pid, const char *peer_name, bool answered,
                          relay_proto proto, const char *cause, size_t relayed_bytes,
                          double elapsed_s) {
    char reason[sizeof(g_instance.last_error)] = "";
    if (pid > 0) {
        for (int i = 0; i < 10 && !reason[0]; i++) {
            pthread_mutex_lock(&g_instance_mu);
            if (g_instance.state == RUN_FAILED && g_instance.last_error[0])
                snprintf(reason, sizeof(reason), "%s", g_instance.last_error);
            else if (g_instance.failover_lost[0])
                snprintf(reason, sizeof(reason), "The model moved off %s.", g_instance.failover_lost);
            pthread_mutex_unlock(&g_instance_mu);
            if (!reason[0]) usleep(100000);
        }
        if (!reason[0]) snprintf(reason, sizeof(reason), "The model stopped.");
    } else {
        snprintf(reason, sizeof(reason), "%s stopped answering",
                 peer_name && peer_name[0] ? peer_name : "the machine serving the model");
    }
    char message[sizeof(reason) + 48];
    snprintf(message, sizeof(message), "%s; the answer was cut off", reason);
    if (!answered) {
        respond_error(cfd, 502, "run_lost", message);
        log_line("relay: %s (cause=%s, bytes=%zu, elapsed=%.2fs)",
                 message, cause && cause[0] ? cause : "unknown", relayed_bytes, elapsed_s);
        return;
    }
    buf ev = {0};
    if (proto == RELAY_PROTO_ANTHROPIC) {
        buf_puts(&ev, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":");
        json_escape(&ev, message);
        buf_puts(&ev, "}}\n\n");
    } else if (proto == RELAY_PROTO_RESPONSES) {
        buf_puts(&ev, "data: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":");
        json_escape(&ev, message);
        buf_puts(&ev, "}}}\n\n");
    } else {
        buf_puts(&ev, "data: {\"error\":{\"message\":");
        json_escape(&ev, message);
        buf_puts(&ev, ",\"type\":\"run_lost\"}}\n\ndata: [DONE]\n\n");
    }
    send_all(cfd, ev.ptr, ev.len);
    buf_free(&ev);
    log_line("relay: %s (cause=%s, bytes=%zu, elapsed=%.2fs)",
             message, cause && cause[0] ? cause : "unknown", relayed_bytes, elapsed_s);
}

static bool relay_stream_terminal(const char *chunk, size_t n, const char *seam) {
    static const char *const needles[] = {
        "[DONE]",
        "event: message_stop",
        "\"type\":\"message_stop\"",
        "\"type\":\"response.completed\"",
        "\"type\":\"response.incomplete\"",
        "\"type\":\"response.failed\"",
    };
    for (size_t i = 0; i < sizeof(needles) / sizeof(needles[0]); i++) {
        const size_t len = strlen(needles[i]);
        if (n >= len && memmem(chunk, n, needles[i], len) != NULL) return true;
        if (seam && strstr(seam, needles[i]) != NULL) return true;
    }
    return false;
}

static void relay_stream_watch(int cfd, int fd, int pid, const char *peer_name,
                               bool head_sent, relay_proto proto) {
    double cap = g_cfg.stream_idle_seconds > 0 ? g_cfg.stream_idle_seconds : 1800;
    const double started = now_sec();
    double last_moved = started;
    char chunk[16384];
    char head[1024] = "";
    size_t head_len = head_sent ? 1 : 0;
    size_t relayed_bytes = 0;
    char cause[32] = "eof";
    bool head_done = head_sent, events = false, finished = false;
    char tail[40] = "";
    bool client_gone = false;
    for (;;) {
        fd_set readable;
        FD_ZERO(&readable);
        FD_SET(fd, &readable);
        FD_SET(cfd, &readable);
        struct timeval wait = {1, 0};
        int ready = select((fd > cfd ? fd : cfd) + 1, &readable, NULL, NULL, &wait);
        if (ready < 0) {
            if (errno == EINTR) continue;
            snprintf(cause, sizeof(cause), "select");
            break;
        }
        if (ready > 0 && FD_ISSET(cfd, &readable)) {
            char discard[256];
            const ssize_t got = recv(cfd, discard, sizeof(discard), MSG_DONTWAIT);
            if (got == 0 || (got < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK)) {
                client_gone = true;
                break;
            }
            if (!FD_ISSET(fd, &readable)) continue;
        }
        if (ready == 0) {
            if (pid > 0 && kill(pid, 0) != 0 && errno == ESRCH) {
                snprintf(cause, sizeof(cause), "exited");
                break;
            }
            const double spoken = pid < 0 ? 0 : engine_last_heard();
            double moved = last_moved > spoken ? last_moved : spoken;
            if (now_sec() - moved > cap) {
                snprintf(cause, sizeof(cause), "idle");
                log_line("the engine has said nothing for %.0f s; ending the relayed answer", cap);
                break;
            }
            continue;
        }
        ssize_t n = recv(fd, chunk, sizeof(chunk), 0);
        if (n == 0) {
            snprintf(cause, sizeof(cause), "eof");
            break;
        }
        if (n < 0) {
            if (errno == EINTR) continue;
            relay_cause_from_errno(errno, cause, sizeof(cause));
            break;
        }
        last_moved = now_sec();
        if (!head_done) {
            const size_t room = sizeof(head) - 1 - head_len;
            const size_t take = (size_t)n < room ? (size_t)n : room;
            memcpy(head + head_len, chunk, take);
            head_len += take;
            head[head_len] = '\0';
            if (strstr(head, "\r\n\r\n") || head_len + 1 >= sizeof(head)) {
                head_done = true;
                events = strcasestr(head, "text/event-stream") != NULL;
            }
        }
        if (events && !finished) {
            char seam[sizeof(tail) * 2];
            const size_t lead = (size_t)n < sizeof(tail) - 1 ? (size_t)n : sizeof(tail) - 1;
            snprintf(seam, sizeof(seam), "%s%.*s", tail, (int)lead, chunk);
            if (relay_stream_terminal(chunk, (size_t)n, seam)) finished = true;
            if ((size_t)n >= sizeof(tail) - 1) {
                memcpy(tail, chunk + n - (sizeof(tail) - 1), sizeof(tail) - 1);
                tail[sizeof(tail) - 1] = '\0';
            } else {
                const size_t prev = strlen(tail);
                const size_t total = prev + (size_t)n;
                const size_t drop = total > sizeof(tail) - 1 ? total - (sizeof(tail) - 1) : 0;
                const size_t keep = prev - drop;
                if (drop && keep) memmove(tail, tail + drop, keep);
                memcpy(tail + keep, chunk, (size_t)n);
                tail[keep + (size_t)n] = '\0';
            }
        }
        if (send_all(cfd, chunk, (size_t)n) < (size_t)n) { client_gone = true; break; }
        relayed_bytes += (size_t)n;
    }
    if (client_gone) {
        log_line("relay: the client closed the request; the engine's answer is stopped");
        close(fd);
        close(cfd);
        return;
    }
    bool gone = false;
    if (head_len == 0) {
        if (pid > 0) {
            for (int i = 0; i < 5 && !gone; i++) {
                gone = kill(pid, 0) != 0 && errno == ESRCH;
                if (!gone) usleep(100000);
            }
        } else {
            gone = true;
        }
    }
    if ((events && !finished) || gone) {
        relay_cut_off(cfd, pid, peer_name, head_len > 0, proto, cause,
                      relayed_bytes, now_sec() - started);
    }
    close(fd);
    close(cfd);
}

static void relay_stream_pid(int cfd, int fd, int pid, relay_proto proto) {
    relay_stream_watch(cfd, fd, pid, NULL, false, proto);
}

static void relay_stream(int cfd, int fd, relay_proto proto) {
    int pid = 0;
    pthread_mutex_lock(&g_instance_mu);
    pid = (int)g_instance.pid;
    pthread_mutex_unlock(&g_instance_mu);
    relay_stream_pid(cfd, fd, pid, proto);
}

void relay_page_body(int cfd, int fd, const char *head) {
    send_all(cfd, head, strlen(head));
    int pid = 0;
    pthread_mutex_lock(&g_instance_mu);
    pid = (int)g_instance.pid;
    pthread_mutex_unlock(&g_instance_mu);
    relay_stream_watch(cfd, fd, pid, NULL, true, RELAY_PROTO_OPENAI);
}

static bool models_next_entry(const char **at, char *entry, size_t cap) {
    const char *p = *at;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == ',') p++;
    if (*p != '{') return false;
    const char *start = p;
    int depth = 0;
    bool in_string = false, escaped = false;
    const char *end = NULL;
    for (; *p; p++) {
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
            if (depth == 0) { end = p; break; }
            if (depth < 0) return false;
        }
    }
    if (!end) return false;
    const size_t len = (size_t)(end - start) + 1;
    if (len >= cap) return false;
    memcpy(entry, start, len);
    entry[len] = '\0';
    *at = end + 1;
    return true;
}

int models_ids(const char *body, char ids[][RELOAD_SERVED_ID], int max) {
    int count = 0;
    const char *at = body ? strstr(body, "\"data\":") : NULL;
    if (!at || !(at = strchr(at, '['))) return 0;
    at++;
    char entry[2048];
    while (count < max && models_next_entry(&at, entry, sizeof(entry))) {
        char id[RELOAD_SERVED_ID] = "";
        json_field(entry, "id", id, sizeof(id));
        if (!id[0]) break;
        bool repeat = false;
        for (int i = 0; i < count && !repeat; i++)
            if (strcmp(ids[i], id) == 0) repeat = true;
        if (!repeat) snprintf(ids[count++], RELOAD_SERVED_ID, "%s", id);
    }
    return count;
}

static bool load_started_find(const char *model, load_started *out) {
    bool found = false;
    pthread_mutex_lock(&g_loads_mu);
    for (int i = 0; i < LOADS_MAX && !found; i++) {
        if (!g_loads[i].model[0] || strcmp(g_loads[i].model, model) != 0) continue;
        if (time(NULL) - g_loads[i].since > g_cfg.ready_timeout) { g_loads[i].model[0] = '\0'; continue; }
        *out = g_loads[i];
        found = true;
    }
    pthread_mutex_unlock(&g_loads_mu);
    return found;
}

static void load_started_note(const char *model, const char *node, const char *host, int port, bool here, const char *run) {
    pthread_mutex_lock(&g_loads_mu);
    int at = 0;
    for (int i = 0; i < LOADS_MAX; i++) {
        if (g_loads[i].model[0] && strcmp(g_loads[i].model, model) == 0) { at = i; break; }
        if (g_loads[i].since < g_loads[at].since) at = i;
    }
    load_started *l = &g_loads[at];
    snprintf(l->model, sizeof(l->model), "%s", model);
    snprintf(l->node, sizeof(l->node), "%s", node ? node : "");
    snprintf(l->run, sizeof(l->run), "%s", run);
    snprintf(l->host, sizeof(l->host), "%s", host ? host : "");
    l->port = port;
    l->here = here;
    l->since = time(NULL);
    pthread_mutex_unlock(&g_loads_mu);
}

static bool load_hold_on(const char *machine, char *by, size_t by_cap, bool *waiting) {
    if (strcmp(machine, g_node.node_id) == 0) {
        *waiting = load_hold_waiting_idle() != 0;
        return load_hold_until(by, by_cap) != 0;
    }
    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    bool held = false;
    for (int i = 0; snap && i < peerc && !held; i++) {
        const peer *p = &snap[i];
        if (strcmp(p->node_id, machine) != 0 || !p->answered || p->offline) continue;
        jv *sup = jv_parse(p->supervisor);
        const long long until = jv_num(jv_get(sup, "loadHeldUntil"), 0);
        if (until > (long long)time(NULL)) {
            held = true;
            snprintf(by, by_cap, "%s", jv_s(jv_get(sup, "loadHeldBy")));
            *waiting = json_bool(p->supervisor, "loadHeldWaiting") == 1;
        }
        jv_free(sup);
    }
    free(snap);
    return held;
}

static bool load_displace(const jv *answer, const char *model, char *why, size_t cap) {
    const jv *nodes = jv_path(answer, "plan.per");
    char stop[KNOWN_MACHINES_MAX][64];
    int nstop = 0;
    for (int i = 0; i < jv_len(nodes) && nstop < KNOWN_MACHINES_MAX; i++) {
        const char *node = jv_str(jv_get(jv_at(nodes, i), "id"));
        if (!node) continue;
        machine_inst mi;
        if (!machine_instance(node, &mi) || !state_serving(mi.state)) continue;
        if (mi.bench) {
            char name[128];
            machine_name(node, name, sizeof(name));
            snprintf(why, cap, "The machine %s is running a benchmark. A request does not stop a benchmark.", name);
            return false;
        }
        char target[64];
        snprintf(target, sizeof(target), "%s", node);
        if (role_is_slice(mi.role) && mi.run_id[0]) {
            int peerc = 0;
            peer *snap = peers_snapshot(&peerc);
            for (int k = -1; k < peerc; k++) {
                const char *other = k < 0 ? g_node.node_id : (snap ? snap[k].node_id : "");
                if (!other[0] || !strcmp(other, node)) continue;
                machine_inst oi;
                if (machine_instance(other, &oi) && state_serving(oi.state) && !strcmp(oi.run_id, mi.run_id)
                    && !role_is_slice(oi.role)) {
                    snprintf(target, sizeof(target), "%s", other);
                    break;
                }
            }
            free(snap);
        }
        bool seen = false;
        for (int k = 0; k < nstop && !seen; k++) seen = !strcmp(stop[k], target);
        if (!seen) snprintf(stop[nstop++], 64, "%s", target);
    }
    for (int i = 0; i < nstop; i++) {
        const time_t until = time(NULL) + g_cfg.ready_timeout;
        char name[128];
        machine_name(stop[i], name, sizeof(name));
        for (;;) {
            machine_inst mi;
            if (!machine_instance(stop[i], &mi) || !state_serving(mi.state) || mi.in_flight == 0) break;
            if (time(NULL) >= until) {
                snprintf(why, cap, "A model on %s is still answering, so %s cannot take its place yet",
                         name, model);
                return false;
            }
            usleep(250000);
        }
        char host[256];
        int port = 0;
        bool self = false;
        if (!machine_address(stop[i], host, sizeof(host), &port, &self)) continue;
        log_line("load: stopping the run on %s so a request can load %s", name, model);
        char reason[256];
        snprintf(reason, sizeof(reason), "{\"by\":\"a request loading %s\"}", model);
        buf reply = {0};
        peer_send("DELETE", host, port, "/instance", reason, &reply);
        buf_free(&reply);
    }
    const time_t until = time(NULL) + 120;
    for (int i = 0; i < jv_len(nodes); i++) {
        const char *node = jv_str(jv_get(jv_at(nodes, i), "id"));
        if (!node) continue;
        for (;;) {
            machine_inst mi;
            if (!machine_instance(node, &mi) || !state_has_engine(mi.state)) break;
            if (time(NULL) >= until) {
                char name[128];
                machine_name(node, name, sizeof(name));
                snprintf(why, cap, "The machine %s did not stop, so %s cannot take its place", name, model);
                return false;
            }
            usleep(250000);
        }
    }
    return true;
}

static bool load_launch(const jv *answer, const char *model, load_result *r) {
    const char *leader = jv_s(jv_get(answer, "leader"));
    if (!leader[0]) { snprintf(r->why, sizeof(r->why), "The plan names no machine to lead."); return false; }
    char host[256] = "";
    int port = 0;
    bool self = false;
    if (!machine_address(leader, host, sizeof(host), &port, &self)) {
        snprintf(r->why, sizeof(r->why), "%s is not answering, so nothing can be started on it.", leader);
        return false;
    }
    buf launch = {0};
    buf_puts(&launch, "{\"modelId\":");
    json_escape(&launch, model);
    const jv *body = jv_get(answer, "body");
    for (int i = 0; i < jv_len(body) && jv_is_obj(body); i++) {
        buf_puts(&launch, ",");
        json_escape(&launch, body->keys[i]);
        buf_puts(&launch, ":");
        jb v = {0};
        jb_value(&v, &body->kids[i]);
        buf_puts(&launch, v.p ? v.p : "null");
        jb_free(&v);
    }
    const jv *failover = jv_get(answer, "failover");
    if (jv_is_arr(failover)) {
        jb v = {0};
        jb_value(&v, failover);
        buf_puts(&launch, ",\"failover\":");
        buf_puts(&launch, v.p ? v.p : "[]");
        jb_free(&v);
    }
    buf_puts(&launch, "}");
    const jv *sender = jv_get(answer, "weightsSender");
    buf reply = {0};
    int status;
    if (jv_is_obj(sender) || !self) {
        buf via = {0};
        buf_puts(&via, "{\"host\":");
        json_escape(&via, self ? "" : host);
        buf_printf(&via, ",\"port\":%d", self ? 0 : port);
        if (jv_is_obj(sender)) {
            char vh[256] = "";
            int vp = 0;
            bool vs = false;
            if (!machine_address(jv_s(jv_get(sender, "id")), vh, sizeof(vh), &vp, &vs)) {
                snprintf(vh, sizeof(vh), "%s", jv_s(jv_get(sender, "host")));
                vp = (int)jv_num(jv_get(sender, "port"), 0);
            }
            buf_puts(&via, ",\"viaHost\":");
            json_escape(&via, vh);
            buf_printf(&via, ",\"viaPort\":%d", vp);
        }
        buf_puts(&via, ",");
        buf_puts(&via, launch.ptr + 1);
        status = peer_post(bench_self_ip(), g_cfg.port, "/cluster/launch", via.ptr, &reply);
        buf_free(&via);
    } else {
        char why[512] = "";
        status = instance_launch_automatic(launch.ptr, 0, &reply, why, sizeof(why));
        if (status != 202) snprintf(r->why, sizeof(r->why), "%s", why);
        else json_top_field(reply.ptr, "runId", r->run, sizeof(r->run));
    }
    buf_free(&launch);
    if (status != 202) {
        if (!r->why[0] && reply.ptr) json_field(reply.ptr, "message", r->why, sizeof(r->why));
        if (!r->why[0]) snprintf(r->why, sizeof(r->why), "The machine that should lead did not accept the run.");
        buf_free(&reply);
        return false;
    }
    buf_free(&reply);
    snprintf(r->node, sizeof(r->node), "%s", leader);
    snprintf(r->host, sizeof(r->host), "%s", host);
    r->port = port;
    load_started_note(model, leader, host, port, self, r->run);
    return true;
}

static jv *load_plan(const char *json) {
    bool bad = false;
    char *text = plan_for(json, &bad);
    jv *a = text ? jv_parse(text) : NULL;
    free(text);
    return a;
}

static void load_started_clear(const char *model, const char *run) {
    pthread_mutex_lock(&g_loads_mu);
    for (int i = 0; i < LOADS_MAX; i++)
        if (g_loads[i].model[0] && !strcmp(g_loads[i].model, model) && !strcmp(g_loads[i].run, run))
            g_loads[i].model[0] = '\0';
    pthread_mutex_unlock(&g_loads_mu);
}

char *strip_top_keys(const char *json, const char *const *keys, size_t nkeys) {
    char *cur = strdup(json ? json : "");
    for (size_t i = 0; cur && i < nkeys; i++) {
        while (cur && json_top_value(cur, keys[i], NULL)) {
            char *next = json_without(cur, keys[i]);
            free(cur);
            cur = next;
        }
    }
    return cur;
}

static bool reload_wait_restored(const char *model, const char *prior_run, int prior_pull,
                                 char *why, size_t cap) {
    time_t start_wait = time(NULL);
    time_t until = start_wait + g_cfg.ready_timeout;
    bool seen = false, pull_seen = false, ok = false;
    machine_inst mi;
    memset(&mi, 0, sizeof(mi));
    for (;;) {
        bool pulling = false, pull_failed = false;
        char pull_err[512] = "";
        pthread_mutex_lock(&g_pull.mu);
        pulling = g_pull.active && !g_pull.app;
        if (pulling) pull_seen = true;
        if ((pull_seen || g_pull.generation != prior_pull) && !g_pull.active && strcmp(g_pull.stage, "failed") == 0) {
            pull_failed = true;
            snprintf(pull_err, sizeof(pull_err), "%s", g_pull.error);
        }
        pthread_mutex_unlock(&g_pull.mu);
        if (pulling) {
            start_wait = time(NULL);
            until = start_wait + g_cfg.ready_timeout;
        } else if (pull_failed) {
            snprintf(why, cap, "%s", pull_err[0] ? pull_err : "The model layers could not be restored.");
            return false;
        }
        if (machine_instance(g_node.node_id, &mi)) {
            const bool same = !strcmp(mi.model, model);
            const run_state theirs = run_state_from_name(mi.state);
            const bool stale_failed = theirs == RUN_FAILED && prior_run[0] && strcmp(mi.run_id, prior_run) == 0;
            if (theirs == RUN_READY && same) { ok = true; break; }
            if (theirs == RUN_STARTING && same) seen = true;
            if (!stale_failed && (theirs == RUN_FAILED || (seen && theirs == RUN_OFF))) break;
            if (seen && state_serving(mi.state) && !same) break;
        }
        const time_t now = time(NULL);
        if (!pulling && (now >= until || (!seen && now - start_wait > 120))) break;
        usleep(250000);
    }
    if (ok) return true;
    if (mi.last_error[0]) snprintf(why, cap, "%s", mi.last_error);
    else snprintf(why, cap, "%s did not start on this machine.", model);
    return false;
}

static bool load_wait_ready(const load_result *result, char *why, size_t cap) {
    const char *node = result->node, *model = result->model, *run = result->run;
    const time_t began = time(NULL), until = began + g_cfg.ready_timeout;
    bool seen = false, ok = false;
    machine_inst mi;
    memset(&mi, 0, sizeof(mi));
    for (;;) {
        if (machine_instance(node, &mi)) {
            if (run[0] && strcmp(mi.run_id, run) != 0) {
                mi.last_error[0] = '\0';
                break;
            }
            const bool same = !strcmp(mi.model, model);
            const run_state theirs = run_state_from_name(mi.state);
            if (theirs == RUN_READY && same) { ok = true; break; }
            if (theirs == RUN_STARTING && same) seen = true;
            if (theirs == RUN_FAILED || (seen && theirs == RUN_OFF)) break;
            if (seen && state_serving(mi.state) && !same) break;
        }
        if (time(NULL) >= until || (!seen && time(NULL) - began > 120)) break;
        usleep(250000);
    }
    load_started_clear(model, run);
    if (ok) return true;
    char name[128];
    machine_name(node, name, sizeof(name));
    if (mi.last_error[0]) snprintf(why, cap, "%s", mi.last_error);
    else if (state_serving(mi.state) && strcmp(mi.model, model) != 0)
        snprintf(why, cap, "%s is running %s instead.", name, mi.model);
    else snprintf(why, cap, "%s did not start on %s.", model, name);
    return false;
}

static load_outcome request_load(const char *asked, load_result *r) {
    memset(r, 0, sizeof(*r));
    char model[128] = "", blend[128] = "", blend_mode[16] = "";
    {
        registry reg;
        registry_load(&reg, g_cfg.registry);
        const reg_entry *e = registry_get(&reg, asked);
        if (e && blend_entry_p(e)) {
            snprintf(blend, sizeof(blend), "%s", asked);
            snprintf(model, sizeof(model), "%s", registry_value(e, "blend"));
            snprintf(blend_mode, sizeof(blend_mode), "%s", registry_value(e, "mode"));
        } else if (e) {
            snprintf(model, sizeof(model), "%s", asked);
        }
        registry_free(&reg);
    }
    known_run known;
    const bool has_known = known_run_find(model[0] ? model : asked, &known);
    if (!model[0] && has_known) snprintf(model, sizeof(model), "%s", known.model);
    if (!model[0]) return LOAD_NONE;
    snprintf(r->model, sizeof(r->model), "%s", model);

    pthread_mutex_lock(&g_load_decide_mu);
    peers_supervisor_now();
    {
        char want[256] = "";
        registry reg;
        registry_load(&reg, g_cfg.registry);
        const reg_entry *me = registry_get(&reg, model);
        if (me) snprintf(want, sizeof(want), "%s", base_name(kv(me, "model")));
        char here_model[128] = "", here_state[16] = "", here_role[32] = "";
        pthread_mutex_lock(&g_instance_mu);
        snprintf(here_model, sizeof(here_model), "%s", g_instance.model_id);
        snprintf(here_state, sizeof(here_state), "%s", run_state_name(g_instance.state));
        snprintf(here_role, sizeof(here_role), "%s", g_instance.role);
        pthread_mutex_unlock(&g_instance_mu);
        bool found = false;
        if (want[0] && !role_is_slice(here_role)
            && state_serving(here_state)) {
            const reg_entry *he = registry_get(&reg, here_model);
            if (he && !strcmp(base_name(kv(he, "model")), want)) {
                snprintf(r->model, sizeof(r->model), "%s", here_model);
                snprintf(r->node, sizeof(r->node), "%s", g_node.node_id);
                found = true;
            }
        }
        int peerc = 0;
        peer *snap = found || !want[0] ? NULL : peers_snapshot(&peerc);
        for (int i = 0; snap && i < peerc && !found; i++) {
            const peer *p = &snap[i];
            if (!p->answered || p->offline || !p->supervisor[0] || p->port <= 0) continue;
            jv *sup = jv_parse(p->supervisor);
            const jv *inst = jv_get(sup, "instance");
            const char *st = jv_s(jv_get(inst, "state")), *mid = jv_s(jv_get(inst, "modelId"));
            if (state_serving(st)
                && !role_is_slice(jv_s(jv_get(inst, "role")))) {
                const reg_entry *pe = registry_get(&reg, mid);
                if (pe && !strcmp(base_name(kv(pe, "model")), want)) {
                    snprintf(r->model, sizeof(r->model), "%s", mid);
                    snprintf(r->node, sizeof(r->node), "%s", p->node_id);
                    snprintf(r->host, sizeof(r->host), "%s", p->ip[0] ? p->ip : p->host);
                    r->port = p->port;
                    found = true;
                }
            }
            jv_free(sup);
        }
        free(snap);
        registry_free(&reg);
        if (found) {
            pthread_mutex_unlock(&g_load_decide_mu);
            char name[128];
            machine_name(r->node, name, sizeof(name));
            log_line("load: a request naming %s goes to %s on %s, which %s; nothing is stopped for it",
                     asked, r->model, name,
                     strcmp(r->model, model) == 0 ? "serves it" : "loads the same weights");
            return strcmp(r->node, g_node.node_id) == 0 ? LOAD_HERE : LOAD_THERE;
        }
    }
    {
        int peerc = 0;
        peer *snap = peers_snapshot(&peerc);
        for (int i = 0; snap && i < peerc; i++) {
            const peer *p = &snap[i];
            if (!p->answered || p->offline || !p->supervisor[0] || p->port <= 0) continue;
            jv *sup = jv_parse(p->supervisor);
            const jv *inst = jv_get(sup, "instance");
            const bool loading = run_state_from_name(jv_s(jv_get(inst, "state"))) == RUN_STARTING
                && !strcmp(jv_s(jv_get(inst, "modelId")), model)
                && !role_is_slice(jv_s(jv_get(inst, "role")));
            jv_free(sup);
            if (!loading) continue;
            load_started_note(model, p->node_id, p->ip[0] ? p->ip : p->host, p->port, false, "");
            break;
        }
        free(snap);
    }
    load_started started;
    if (load_started_find(model, &started)) {
        pthread_mutex_unlock(&g_load_decide_mu);
        snprintf(r->node, sizeof(r->node), "%s", started.node);
        snprintf(r->run, sizeof(r->run), "%s", started.run);
        snprintf(r->host, sizeof(r->host), "%s", started.host);
        r->port = started.port;
        return started.here ? LOAD_HERE : LOAD_THERE;
    }
    char holder[128] = "";
    if (load_hold_until(holder, sizeof(holder))) {
        const bool waiting = load_hold_waiting_idle() != 0;
        char said[256];
        load_hold_said(said, sizeof(said), holder, waiting);
        snprintf(r->why, sizeof(r->why), "%s %s", said,
                 waiting ? "No model can load here until that job has run."
                         : "A queue job is running here, so no model can load until it is done.");
        r->held = true;
        pthread_mutex_unlock(&g_load_decide_mu);
        log_line("load: a request naming %s does not load it: %s", asked, r->why);
        return LOAD_REFUSED;
    }
    buf q = {0};
    jv *chosen = NULL;
    bool displace = false;
    char why[1024] = "";
    for (int attempt = 0; attempt < 3 && !chosen; attempt++) {
        buf_clear(&q);
        buf_puts(&q, "{\"failover\":true,\"model\":");
        json_escape(&q, model);
        if (blend[0]) {
            if (attempt == 0) continue;
            buf_puts(&q, ",\"blend\":");
            json_escape(&q, blend);
            buf_puts(&q, ",\"placement\":");
            json_escape(&q, blend_mode);
            if (attempt == 2) buf_puts(&q, ",\"displace\":true");
        } else if (attempt == 0) {
            if (!has_known) continue;
            buf_puts(&q, ",\"placement\":");
            json_escape(&q, known.mode);
            buf_puts(&q, ",\"node\":");
            json_escape(&q, known.machines[0]);
            buf_puts(&q, ",\"leaderPicked\":true,\"free\":true,\"members\":[");
            for (int i = 0; i < known.count; i++) { if (i) buf_puts(&q, ","); json_escape(&q, known.machines[i]); }
            buf_puts(&q, "]");
        } else {
            buf_puts(&q, attempt == 1 ? ",\"free\":true,\"pick\":true" : ",\"displace\":true,\"pick\":true");
        }
        buf_puts(&q, "}");
        jv *a = load_plan(q.ptr);
        if (a && attempt == 0 && !blend[0] && jv_len(jv_path(a, "plan.nodes")) != known.count) {
            jv_free(a);
            continue;
        }
        if (plan_runs(a)) {
            chosen = a;
            displace = attempt == 2;
        } else {
            why[0] = '\0';
            if (a) plan_why(a, why, sizeof(why));
            jv_free(a);
        }
    }
    buf_free(&q);
    load_outcome out = LOAD_REFUSED;
    char held_by[128] = "", held_on[128] = "";
    bool held_waiting = false;
    if (chosen) {
        const jv *nodes = jv_path(chosen, "plan.nodes");
        for (int i = 0; i < jv_len(nodes); i++) {
            const char *m = jv_s(jv_at(nodes, i));
            if (m && m[0] && load_hold_on(m, held_by, sizeof(held_by), &held_waiting)) {
                snprintf(held_on, sizeof(held_on), "%s", m);
                break;
            }
        }
    }
    if (!chosen) {
        snprintf(r->why, sizeof(r->why), "%s", why[0] ? why : "The plan for this model could not be made.");
    } else if (held_on[0]) {
        char name[128], said[256];
        machine_name(held_on, name, sizeof(name));
        load_hold_said(said, sizeof(said), held_by, held_waiting);
        snprintf(r->why, sizeof(r->why), "%s The plan puts this load on %s, one of them.", said, name);
        r->held = true;
    } else if (displace && !load_displace(chosen, model, r->why, sizeof(r->why))) {
        out = LOAD_REFUSED;
    } else if (!load_launch(chosen, model, r)) {
        out = LOAD_REFUSED;
    } else {
        const bool here = !strcmp(r->node, g_node.node_id);
        char name[128];
        machine_name(r->node, name, sizeof(name));
        log_line("load: a request naming %s loads %s, led by %s (%s)%s", asked, model, name,
                 jv_s(jv_get(chosen, "placement")),
                 displace ? ", in place of the runs that were in its way" : "");
        out = here ? LOAD_HERE : LOAD_THERE;
    }
    if (out == LOAD_REFUSED) log_line("load: a request naming %s does not load it: %s", asked, r->why);
    jv_free(chosen);
    pthread_mutex_unlock(&g_load_decide_mu);
    return out;
}

static bool reload_unclaimed(uint64_t observed) {
    pthread_mutex_lock(&g_reload_mu);
    const bool current = g_reload_generation == observed;
    pthread_mutex_unlock(&g_reload_mu);
    return current;
}

static void respond_model_not_found(int cfd, const char *path, const char *asked) {
    char msg[256];
    snprintf(msg, sizeof(msg), "Model '%s' was not found.", asked);
    buf b = {0};
    if (relay_proto_of(path) == RELAY_PROTO_ANTHROPIC) {
        buf_puts(&b, "{\"type\":\"error\",\"error\":{\"type\":\"not_found_error\","
                     "\"code\":\"model_not_found\",\"message\":");
        json_escape(&b, msg);
        buf_puts(&b, "}}");
    } else {
        buf_puts(&b, "{\"error\":{\"type\":\"invalid_request_error\","
                     "\"code\":\"model_not_found\",\"param\":\"model\",\"message\":");
        json_escape(&b, msg);
        buf_puts(&b, "}}");
    }
    respond_json(cfd, 404, &b);
    buf_free(&b);
}

void relay_or_reload(int cfd, const char *method, const char *path,
                            const char *ctype, const char *body, size_t blen,
                            bool routed) {
    run_state state = RUN_OFF;
    char loaded[sizeof(g_reload_model)] = "";
    char starting_run[sizeof(g_instance.run_id)] = "";
    bool worker = false;
    run_state_once_stopped();
    pthread_mutex_lock(&g_instance_mu);
    state = g_instance.state;
    snprintf(loaded, sizeof(loaded), "%s", g_instance.model_id);
    if (state == RUN_STARTING) snprintf(starting_run, sizeof(starting_run), "%s", g_instance.run_id);
    worker = g_instance.role[0] && strcmp(g_instance.role, "coordinator") != 0;
    pthread_mutex_unlock(&g_instance_mu);
    const bool idle = !run_state_up(state);

    char asked[sizeof(g_reload_model)] = "";
    if (strcmp(method, "POST") == 0) json_top_field(body, "model", asked, sizeof(asked));
    if (strcmp(asked, "null") == 0) asked[0] = '\0';
    if (!asked[0] && strcmp(method, "POST") == 0 && body) {
        const char *at = strstr(body, "\"model\":null");
        char name[sizeof(g_reload_model)] = "";
        pthread_mutex_lock(&g_reload_mu);
        snprintf(name, sizeof(name), "%s", g_reload_model);
        pthread_mutex_unlock(&g_reload_mu);
        if (at && name[0]) {
            buf nb = {0};
            buf_append(&nb, body, (size_t)(at - body));
            buf_puts(&nb, "\"model\":");
            json_escape(&nb, name);
            const size_t skip = (size_t)(at - body) + strlen("\"model\":null");
            buf_append(&nb, body + skip, blen - skip);
            log_line("relay: a request naming no model is read as %s", name);
            relay_or_reload(cfd, method, path, ctype, nb.ptr, nb.len, routed);
            buf_free(&nb);
            return;
        }
    }
    {
        char reg[128] = "";
        if (asked[0] && v1_resolve(asked, reg, sizeof(reg)) && strcmp(reg, asked) != 0) {
            char token[sizeof(asked) + 2];
            snprintf(token, sizeof(token), "\"%s\"", asked);
            const char *key = strstr(body, "\"model\"");
            const char *at = key ? strstr(key, token) : NULL;
            if (at) {
                buf nb = {0};
                buf_append(&nb, body, (size_t)(at - body));
                json_escape(&nb, reg);
                const size_t skip = (size_t)(at - body) + strlen(token);
                buf_append(&nb, body + skip, blen - skip);
                log_line("relay: a request naming \"%s\" is read as %s", asked, reg);
                relay_or_reload(cfd, method, path, ctype, nb.ptr, nb.len, routed);
                buf_free(&nb);
                return;
            }
        }
    }

    if (!routed && asked[0] && !(!idle && !worker && serving_name_matches(asked, loaded))) {
        char node[64] = "", name[128] = "", host[256] = "";
        int port = 0;
        if (peer_serving(asked, node, sizeof(node), name, sizeof(name),
                         host, sizeof(host), &port)) {
            char routed_path[1024];
            snprintf(routed_path, sizeof(routed_path), "%s?machine=%s", path, node);
            log_line("relay: a request naming %s goes to %s, which is serving it",
                     asked, name);
            relay_peer(cfd, method, routed_path, ctype, body, blen, host, port);
            return;
        }
        pthread_mutex_lock(&g_reload_mu);
        const bool here = g_cfg.allow_control && g_reload_model[0]
            && reload_name_matches(asked) && (g_reload_armed || g_reload_owner);
        const bool about_to_start = here && g_reload_armed && !g_reload_owner;
        const double here_at = g_reload_at;
        const uint64_t observed = g_reload_generation;
        char here_model[sizeof(g_reload_model)];
        snprintf(here_model, sizeof(here_model), "%s", g_reload_model);
        pthread_mutex_unlock(&g_reload_mu);
        double there_at = 0;
        if ((!here || about_to_start) &&
            peer_remembering(asked, node, sizeof(node), name, sizeof(name), host, sizeof(host), &port, &there_at) &&
            (here ? there_at > here_at && reload_superseded(observed, here_model, name) : reload_unclaimed(observed))) {
            char routed_path[1024];
            snprintf(routed_path, sizeof(routed_path), "%s?machine=%s", path, node);
            log_line("relay: a request naming %s goes to %s, which remembers it "
                     "and brings it back", asked, name);
            relay_peer(cfd, method, routed_path, ctype, body, blen, host, port);
            return;
        }
    }

    bool start = false, wait = false;
    char *replay = NULL;
    char model[sizeof(g_reload_model)] = "";
    char run[sizeof(g_instance.run_id)] = "";
    char held_by[128] = "";
    const bool held = load_hold_until(held_by, sizeof(held_by)) != 0;
    pthread_mutex_lock(&g_reload_mu);
    const bool mine = g_reload_model[0]
        && (asked[0] ? reload_name_matches(asked)
                     : (!loaded[0] || strcmp(loaded, g_reload_model) == 0));
    bool consumed = false;
    if (mine && idle && g_reload_armed && !g_reload_owner && held) {
        char kept[sizeof(g_reload_model)];
        snprintf(kept, sizeof(kept), "%s", g_reload_model);
        pthread_mutex_unlock(&g_reload_mu);
        char said[256], why[512];
        load_hold_said(said, sizeof(said), held_by, load_hold_waiting_idle() != 0);
        log_line("reload: %s is not brought back: %s", kept, said);
        snprintf(why, sizeof(why), "%s %s comes back with the next request after that.", said, kept);
        respond_held(cfd, why);
        close(cfd);
        return;
    }
    if (mine && idle && g_reload_armed && !g_reload_owner) {
        replay = strdup(g_reload_body);
        if (replay) {
            g_reload_armed = false;
            g_reload_owner = ++g_reload_generation;
            start = true;
            consumed = true;
        }
    }
    const uint64_t replay_owner = mine ? g_reload_owner : 0;
    if (replay_owner) snprintf(model, sizeof(model), "%s", g_reload_model);
    wait = replay_owner != 0;
    pthread_mutex_unlock(&g_reload_mu);
    if (!wait && asked[0] && state == RUN_STARTING && serving_name_matches(asked, loaded)) {
        wait = true;
        snprintf(model, sizeof(model), "%s", loaded);
        snprintf(run, sizeof(run), "%s", starting_run);
    }
    if (consumed) reload_record_write();

    if (!wait && !routed && strcmp(method, "POST") == 0 && asked[0] && g_cfg.allow_control
        && !(!idle && serving_name_matches(asked, loaded))) {
        load_result lr;
        const load_outcome lo = request_load(asked, &lr);
        if (lo == LOAD_REFUSED) {
            if (lr.held) respond_held(cfd, lr.why);
            else respond_error(cfd, 503, "model_not_loadable", lr.why);
            close(cfd);
            return;
        }
        if (lo == LOAD_HERE || lo == LOAD_THERE) {
            char why_failed[512];
            if (!load_wait_ready(&lr, why_failed, sizeof(why_failed))) {
                respond_error(cfd, 502, "load_failed", why_failed);
                close(cfd);
                return;
            }
            if (lo == LOAD_HERE) {
                relay(cfd, method, path, ctype, body, blen, 502);
                return;
            }
            char routed_path[1024];
            snprintf(routed_path, sizeof(routed_path), "%s?machine=%s", path, lr.node);
            relay_peer(cfd, method, routed_path, ctype, body, blen, lr.host, lr.port);
            return;
        }
    }

    if (!wait) {
        if (!idle && !routed && strcmp(method, "POST") == 0 && asked[0] &&
            !serving_name_matches(asked, loaded)) {
            log_line("relay: refused a request naming %s: not served here (running %s)",
                     asked, loaded[0] ? loaded : "another model");
            respond_model_not_found(cfd, path, asked);
            close(cfd);
            return;
        }
        if (idle && strcmp(method, "POST") == 0) {
            char lead[256] = "";
            int lead_port = 0;
            pthread_mutex_lock(&g_reload_mu);
            snprintf(lead, sizeof(lead), "%s", g_leader_hosts);
            lead_port = g_leader_port;
            pthread_mutex_unlock(&g_reload_mu);
            if (lead[0] && lead_port > 0) {
                char chosen[128] = "", first[128] = "";
                const char *p = lead;
                while (*p) {
                    char item[128] = "";
                    size_t k = 0;
                    while (*p && *p != ',' && k + 1 < sizeof(item)) item[k++] = *p++;
                    item[k] = '\0';
                    if (*p == ',') p++;
                    if (!item[0]) continue;
                    if (!first[0]) snprintf(first, sizeof(first), "%s", item);
                    if (strncmp(item, "169.254.", 8) != 0) {
                        snprintf(chosen, sizeof(chosen), "%s", item);
                        break;
                    }
                }
                relay_peer(cfd, method, path, ctype, body, blen,
                           chosen[0] ? chosen : first, lead_port);
                return;
            }
            pthread_mutex_lock(&g_reload_mu);
            const bool remembered = g_reload_model[0] != '\0';
            const bool armed = g_reload_armed;
            const bool running = g_reload_owner != 0;
            const bool named = remembered && (!asked[0] || reload_name_matches(asked));
            char kept[sizeof(g_reload_model)] = "";
            snprintf(kept, sizeof(kept), "%s", g_reload_model);
            pthread_mutex_unlock(&g_reload_mu);
            if (!remembered)
                log_line("no model is running for a request naming %s: nothing "
                         "was served here that a request could bring back", asked);
            else if (!named)
                log_line("no model is running for a request naming %s: the launch "
                         "remembered here is %s, which is not the name that was asked",
                         asked, kept);
            else if (running)
                log_line("no model is running for a request naming %s: a request "
                         "is already bringing %s back", asked, kept);
            else if (!armed) {
                char said[512] = "";
                pthread_mutex_lock(&g_instance_mu);
                snprintf(said, sizeof(said), "%s", g_instance.last_error);
                pthread_mutex_unlock(&g_instance_mu);
                log_line("no model is running for a request naming %s: an earlier "
                         "ask for %s did not bring it back (%s); the next request "
                         "tries again", asked, kept,
                         said[0] ? said : "the launch did not come up");
            } else
                log_line("no model is running for a request naming %s: this "
                         "machine is read-only and starts nothing", asked);
        }
        pthread_mutex_lock(&g_instance_mu);
        bool handed_on = g_instance.state == RUN_STARTING &&
                         g_instance.failover_lost[0] != '\0';
        if (handed_on) snprintf(run, sizeof(run), "%s", g_instance.run_id);
        pthread_mutex_unlock(&g_instance_mu);
        const time_t until = time(NULL) + g_cfg.ready_timeout;
        while (handed_on) {
            pthread_mutex_lock(&g_instance_mu);
            const bool same = strcmp(g_instance.run_id, run) == 0;
            const bool ready = same && g_instance.state == RUN_READY;
            handed_on = same && g_instance.state == RUN_STARTING;
            char said[512] = "";
            if (same) snprintf(said, sizeof(said), "%s", g_instance.last_error);
            pthread_mutex_unlock(&g_instance_mu);
            if (ready) break;
            if (!handed_on || time(NULL) >= until) {
                respond_error(cfd, 502, "failover_failed",
                              said[0] ? said : "The run that replaced the lost one did not start.");
                close(cfd);
                return;
            }
            usleep(100000);
        }
        relay(cfd, method, path, ctype, body, blen, 502);
        return;
    }

    char why[512] = "";
    if (start) {
        char busy[512] = "";
        if (reload_worker_busy(replay, NULL, busy, sizeof(busy))) {
            free(replay);
            replay = NULL;
            reload_finish(replay_owner, true);
            log_line("reload: %s is not started again: %s", model, busy);
            respond_error(cfd, 503, "reload_waits", busy);
            close(cfd);
            return;
        }
        buf reply = {0};
        const int status = instance_launch_automatic(replay, replay_owner, &reply, why, sizeof(why));
        const bool missing_main = status == 404 && json_top_bool(reply.ptr, "missingMain") == 1;
        const bool whole_main = json_top_bool(reply.ptr, "wholeMain") == 1;
        if (status == 202) json_top_field(reply.ptr, "runId", run, sizeof(run));
        const bool deferred = status == 202 && run[0] &&
            json_top_bool(json_top_value(reply.ptr, "leader", NULL), "downloading") == 1;
        buf_free(&reply);
        if (missing_main && !whole_main) {
            placement *pl = calloc(1, sizeof(*pl));
            bool can_slice = false;
            if (pl) {
                placement_read(replay, pl);
                can_slice = placement_can_slice(pl) &&
                    (!(pl->stream_set && pl->stream) || placement_can_stream_slice(pl));
                free(pl);
            }
            if (can_slice) {
                char via_host[256] = "";
                int via_port = 0;
                buf pq = {0};
                buf_puts(&pq, "{\"model\":");
                json_escape(&pq, model);
                buf_puts(&pq, ",\"placement\":\"single\",\"node\":");
                json_escape(&pq, g_node.node_id);
                buf_puts(&pq, ",\"leaderPicked\":true}");
                jv *pa = load_plan(pq.ptr);
                buf_free(&pq);
                const jv *sender = jv_get(pa, "weightsSender");
                if (jv_is_obj(sender)) {
                    bool vs = false;
                    if (!machine_address(jv_s(jv_get(sender, "id")), via_host, sizeof(via_host), &via_port, &vs)) {
                        snprintf(via_host, sizeof(via_host), "%s", jv_s(jv_get(sender, "host")));
                        via_port = (int)jv_num(jv_get(sender, "port"), 0);
                    }
                }
                jv_free(pa);
                static const char *const drop[] = { "host", "port", "viaHost", "viaPort", "viaRelayed", "allowTopup" };
                char *clean = via_host[0] && via_port > 0 ? strip_top_keys(replay, drop, sizeof(drop) / sizeof(drop[0])) : NULL;
                const char *rest = clean;
                while (rest && isspace((unsigned char)*rest)) rest++;
                if (rest && *rest == '{') {
                    rest++;
                    while (isspace((unsigned char)*rest)) rest++;
                    char prior_run[sizeof(g_instance.run_id)] = "";
                    pthread_mutex_lock(&g_instance_mu);
                    snprintf(prior_run, sizeof(prior_run), "%s", g_instance.run_id);
                    pthread_mutex_unlock(&g_instance_mu);
                    int prior_pull = 0;
                    pthread_mutex_lock(&g_pull.mu);
                    prior_pull = g_pull.generation;
                    pthread_mutex_unlock(&g_pull.mu);
                    buf via = {0};
                    buf_puts(&via, "{\"host\":\"\",\"port\":0,\"viaHost\":");
                    json_escape(&via, via_host);
                    buf_printf(&via, ",\"viaPort\":%d%s%s", via_port, *rest == '}' ? "" : ",", rest);
                    buf vreply = {0};
                    const int vst = peer_post(bench_self_ip(), g_cfg.port, "/cluster/launch", via.ptr, &vreply);
                    buf_free(&via);
                    buf_free(&vreply);
                    if (vst == 202) {
                        free(clean);
                        free(replay);
                        replay = NULL;
                        log_line("reload: %s is restoring its layers via %s:%d because a request asked for it",
                                 model, via_host, via_port);
                        char wait_why[512] = "";
                        const bool ok = reload_wait_restored(model, prior_run, prior_pull, wait_why, sizeof(wait_why));
                        reload_finish(replay_owner, !ok);
                        if (!ok) {
                            bool rearm = false;
                            pthread_mutex_lock(&g_instance_mu);
                            const bool down = !run_state_up(g_instance.state);
                            pthread_mutex_unlock(&g_instance_mu);
                            if (down) {
                                pthread_mutex_lock(&g_reload_mu);
                                if (!g_reload_armed && !g_reload_owner && strcmp(g_reload_model, model) == 0) {
                                    g_reload_armed = true;
                                    rearm = true;
                                }
                                pthread_mutex_unlock(&g_reload_mu);
                            }
                            if (rearm) reload_record_write();
                            respond_error(cfd, 502, "reload_failed", wait_why);
                            close(cfd);
                            return;
                        }
                        relay(cfd, method, path, ctype, body, blen, 502);
                        return;
                    }
                }
                free(clean);
            }
        }
        free(replay);
        replay = NULL;
        if (!deferred) reload_finish(replay_owner, status != 202);
        if (status != 202) {
            log_line("reload: %s did not start again: %s", model, why);
            respond_error(cfd, 502, "reload_refused", why);
            close(cfd);
            return;
        }
        log_line("reload: %s is loading again because a request asked for it", model);
    }

    time_t deadline = time(NULL) + g_cfg.ready_timeout;
    for (;;) {
        pthread_mutex_lock(&g_instance_mu);
        state = g_instance.state;
        const bool same_model = strcmp(g_instance.model_id, model) == 0;
        if (!run[0] && same_model && (state == RUN_STARTING || state == RUN_READY))
            snprintf(run, sizeof(run), "%s", g_instance.run_id);
        const bool same_run = same_model && (!run[0] || strcmp(g_instance.run_id, run) == 0);
        char said[512] = "";
        if (same_run) snprintf(said, sizeof(said), "%s", g_instance.last_error);
        pthread_mutex_unlock(&g_instance_mu);
        if (same_run && state == RUN_READY) break;
        bool coming = same_run && state == RUN_STARTING;
        bool pulling = false;
        pthread_mutex_lock(&g_pull.mu);
        pulling = g_pull.active && !g_pull.app;
        pthread_mutex_unlock(&g_pull.mu);
        if (pulling) {
            coming = true;
            deadline = time(NULL) + g_cfg.ready_timeout;
        }
        bool rearmed = false;
        if (!coming && replay_owner) {
            pthread_mutex_lock(&g_reload_mu);
            if (g_reload_generation == replay_owner) {
                if (!run[0] && g_reload_owner == replay_owner && !run_state_up(state)) coming = true;
                if (!coming && same_run && run[0] && state == RUN_FAILED && !g_reload_armed) {
                    g_reload_armed = true;
                    rearmed = true;
                }
            }
            pthread_mutex_unlock(&g_reload_mu);
        }
        if (rearmed) reload_record_write();
        if (!coming || time(NULL) >= deadline) {
            respond_error(cfd, 502, "reload_failed",
                          said[0] ? said : "The model did not start again.");
            close(cfd);
            return;
        }
        usleep(100000);
    }
    relay(cfd, method, path, ctype, body, blen, 502);
}

void relay(int cfd, const char *method, const char *path,
                  const char *ctype, const char *body, size_t blen,
                  int no_model_status) {
    int port;
    run_state state = RUN_OFF;
    pthread_mutex_lock(&g_instance_mu);
    port = g_instance.port;
    state = g_instance.state;
    pthread_mutex_unlock(&g_instance_mu);

    if (port <= 0 && state == RUN_STARTING) {
        const time_t until = time(NULL) + g_cfg.ready_timeout;
        while (port <= 0 && state == RUN_STARTING && time(NULL) < until) {
            usleep(100000);
            pthread_mutex_lock(&g_instance_mu);
            port = g_instance.port;
            state = g_instance.state;
            pthread_mutex_unlock(&g_instance_mu);
        }
    }

    if (!run_state_up(state)) {
        buf b = {0};
        payload_no_model(&b);
        respond_json(cfd, no_model_status, &b);
        buf_free(&b);
        close(cfd);
        return;
    }
    if (port <= 0) {
        respond_error(cfd, 502, "engine_unreachable", "The model stopped responding before it could answer.");
        close(cfd);
        return;
    }
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    int fd = -1;
    const time_t connect_until = time(NULL) + g_cfg.ready_timeout;
    for (;;) {
        fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            respond_error(cfd, 502, "engine_unreachable", "The machine running the model cannot be reached.");
            close(cfd);
            return;
        }
        addr.sin_port = htons((uint16_t)port);
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) break;
        close(fd);
        fd = -1;
        pthread_mutex_lock(&g_instance_mu);
        const bool starting = g_instance.state == RUN_STARTING;
        const int now_port = g_instance.port;
        pthread_mutex_unlock(&g_instance_mu);
        if (!starting || time(NULL) >= connect_until) {
            respond_error(cfd, 502, "engine_unreachable", "The model stopped responding before it could answer.");
            close(cfd);
            return;
        }
        if (now_port > 0) port = now_port;
        usleep(100000);
    }
    size_t filled_len = 0;
    char *filled = sampling_filled(method, path, body, blen, &filled_len);
    if (filled) { body = filled; blen = filled_len; }
    const bool asks_model = strcmp(method, "POST") == 0 && strncmp(path, "/v1/", 4) == 0;
    const unsigned long long arrival = asks_model ? client_arrive() : 0;
    if (asks_model) answer_begins();
    relay_engine_send(fd, port, method, path, ctype, body, blen);
    free(filled);
    relay_stream(cfd, fd, relay_proto_of(path));
    if (asks_model) answer_ends();
    if (asks_model) client_leave(arrival);
}

static void relay_engine_send(int fd, int port, const char *method, const char *path,
                              const char *ctype, const char *body, size_t blen) {
    buf req = {0};
    const bool asks_model = strcmp(method, "POST") == 0 && strncmp(path, "/v1/", 4) == 0;
    buf_printf(&req, "%s %s HTTP/1.0\r\nHost: 127.0.0.1:%d\r\n", method, path, port);
    if (ctype && ctype[0]) buf_printf(&req, "Content-Type: %s\r\n", ctype);
    if (asks_model) {
        char id[96];
        if (request_id[0]) snprintf(id, sizeof(id), "%s", request_id);
        else snprintf(id, sizeof(id), "jucee-%s-%llu", g_node.node_id,
                      (unsigned long long)__atomic_add_fetch(&g_request_seq, 1, __ATOMIC_RELAXED));
        buf_printf(&req, "X-Request-Id: %s\r\n", id);
        if (request_wants_timings) buf_puts(&req, "X-Jucee-Timings: 1\r\n");
        snprintf(request_id, sizeof(request_id), "%s", id);
    }
    if (blen) buf_printf(&req, "Content-Length: %zu\r\n", blen);
    buf_puts(&req, "Connection: close\r\n\r\n");
    if (blen) {
        buf_reserve(&req, blen);
        memcpy(req.ptr + req.len, body, blen);
        req.len += blen;
        req.ptr[req.len] = '\0';
    }
    send_all(fd, req.ptr, req.len);
    buf_free(&req);
}

void relay_proof_engine(int cfd, int fd, int port, const char *path, const char *body, size_t len) {
    relay_engine_send(fd, port, "POST", path, "application/json", body, len);
    relay_stream_watch(cfd, fd, -1, "the private proof", false, relay_proto_of(path));
}

void relay_peer(int cfd, const char *method, const char *path, const char *ctype,
                       const char *body, size_t blen, const char *host, int port) {
    const int fd = connect_peer_lan(host, port, 4000);
    if (fd < 0) {
        const int err = connect_last_error();
        const int tried = connect_last_tried();
        log_line("relay: connect to %s:%d failed after %d address%s in %.2fs: %s (errno=%d)",
                 host && host[0] ? host : "(none)", port,
                 tried, tried == 1 ? "" : "es",
                 connect_last_elapsed(),
                 err ? strerror(err) : "no address answered", err);
        respond_error(cfd, 502, "machine_unreachable", "That machine is not answering.");
        close(cfd);
        return;
    }
    relay_log_peer_route(fd, host, port);
    buf req = {0};
    buf_printf(&req, "%s %s HTTP/1.0\r\nHost: %s:%d\r\n", method, path, host, port);
    if (ctype && ctype[0]) buf_printf(&req, "Content-Type: %s\r\n", ctype);
    if (request_agent[0]) buf_printf(&req, "User-Agent: %s\r\n", request_agent);
    if (request_client[0]) buf_printf(&req, "X-Jucee-Client: %s\r\n", request_client);
    if (blen) buf_printf(&req, "Content-Length: %zu\r\n", blen);
    cluster_sign(&req, method, path, body, blen);
    buf_puts(&req, "Connection: close\r\n\r\n");
    if (blen) {
        buf_reserve(&req, blen);
        memcpy(req.ptr + req.len, body, blen);
        req.len += blen;
        req.ptr[req.len] = '\0';
    }
    errno = 0;
    const size_t want = req.len;
    const size_t sent = send_all(fd, req.ptr, want);
    const int send_err = errno;
    buf_free(&req);
    if (sent < want) {
        log_line("relay: send to %s:%d failed after %zu of %zu bytes: %s (errno=%d)",
                 host && host[0] ? host : "(none)", port, sent, want,
                 send_err ? strerror(send_err) : "short write", send_err);
        respond_error(cfd, 502, "machine_unreachable", "That machine is not answering.");
        close(fd);
        close(cfd);
        return;
    }
    const bool asks_peer_model = strcmp(method, "POST") == 0 &&
        strncmp(path, "/v1/", 4) == 0;
    if (asks_peer_model) answer_begins();
    socket_watch_peer(fd);
    char who[160] = "";
    peer_label_for(host, port, who, sizeof(who));
    relay_stream_watch(cfd, fd, 0, who, false, relay_proto_of(path));
    if (asks_peer_model) answer_ends();
}

int load_hold_put(const char *body, time_t *until, char *why, size_t why_cap) {
    char *raw = json_top_raw(body, "seconds");
    char *end = NULL;
    const long long seconds = raw && isdigit((unsigned char)raw[0]) ? strtoll(raw, &end, 10) : 0;
    const bool whole = end && *end == '\0';
    free(raw);
    if (!whole || seconds < 1 || seconds > LOAD_HOLD_MAX_SECONDS) {
        snprintf(why, why_cap, "The hold is a whole number of seconds from 1 to %d", LOAD_HOLD_MAX_SECONDS);
        return 400;
    }
    int idle = 0;
    if (json_bool(body, "waiting") == 1) {
        char *idle_raw = json_top_raw(body, "idleSeconds");
        char *idle_end = NULL;
        const long long asked = !idle_raw ? LOAD_HOLD_IDLE_SECONDS
            : isdigit((unsigned char)idle_raw[0]) ? strtoll(idle_raw, &idle_end, 10) : 0;
        const bool idle_whole = !idle_raw || (idle_end && *idle_end == '\0');
        free(idle_raw);
        if (!idle_whole || asked < 1 || asked > LOAD_HOLD_MAX_SECONDS) {
            snprintf(why, why_cap, "idleSeconds is a whole number of seconds from 1 to %d", LOAD_HOLD_MAX_SECONDS);
            return 400;
        }
        idle = (int)asked;
    }
    char by[128] = "", was_by[128] = "";
    json_field(body, "by", by, sizeof(by));
    const bool was = load_hold_until(was_by, sizeof(was_by)) != 0;
    const bool was_waiting = load_hold_waiting_idle() != 0;
    *until = time(NULL) + (time_t)seconds;
    if (!load_hold_keep(*until, by, idle)) {
        snprintf(why, why_cap, "The hold could not be written on this machine.");
        return 500;
    }
    if (was && strcmp(was_by, by) == 0 && was_waiting == (idle != 0)) return 200;
    if (idle)
        log_line("load hold: the machines are held for %s, which waits for them; a run idle for %d s is unloaded, "
                 "and chat requests that would load a model are refused for %lld s",
                 by[0] ? by : "a queue job", idle, seconds);
    else
        log_line("load hold: the machines are held by %s for %lld s; chat requests that would load a model are refused until then",
                 by[0] ? by : "a queue job", seconds);
    return 200;
}

int load_hold_clear(char *why, size_t why_cap) {
    char by[128] = "";
    const bool held = load_hold_until(by, sizeof(by)) != 0;
    if (!load_hold_keep(0, NULL, 0)) {
        snprintf(why, why_cap, "The hold could not be removed from this machine.");
        return 500;
    }
    if (held) log_line("load hold: the hold by %s is released; chat requests load models again",
                       by[0] ? by : "a queue job");
    return 200;
}

static void v1_own_name(const char *own, char *out, size_t cap) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static regex_t re;
    static bool compiled = false, usable = false;
    pthread_mutex_lock(&mu);
    if (!compiled) {
        compiled = true;
        usable = regcomp(&re,
            "(^|[[:space:]_-])(u?d-?)?(iq?[0-9]|q[0-9])[_0-9kx]*|mxfp[0-9]|layers?[ 0-9,-]"
            "|[0-9]{1,3},[[:space:]]*[0-9]{1,3}|gate[ /]|down|a-?proj|s-?exp|experts?"
            "|out([^[:alnum:]_]|$)|imatrix|chat|fixed|support|encoder|linearattention|attention",
            REG_EXTENDED | REG_ICASE) == 0;
    }
    pthread_mutex_unlock(&mu);
    size_t end = strlen(own);
    regmatch_t m;
    if (usable && regexec(&re, own, 1, &m, 0) == 0) end = (size_t)m.rm_so;
    while (end > 0 && (isspace((unsigned char)own[end - 1]) || own[end - 1] == '_' || own[end - 1] == '-')) end--;
    size_t start = 0;
    while (start < end && isspace((unsigned char)own[start])) start++;
    if (end > start) snprintf(out, cap, "%.*s", (int)(end - start), own + start);
    else snprintf(out, cap, "%s", own);
}

void v1_label(const char *id, const char *header_name, char *out, size_t cap) {
    if (!header_name || !header_name[0]) { snprintf(out, cap, "%s", id); return; }
    char name[256];
    v1_own_name(header_name, name, sizeof(name));
    const package_meta *meta = package_for(id);
    if (meta && meta->quant && meta->quant[0]) snprintf(out, cap, "%s %s", name, meta->quant);
    else snprintf(out, cap, "%s", name);
}

static void v1_engine_row(buf *b, const char *entry) {
    char id[V1_MODELS_ID] = "", engine_name[256] = "", header[256] = "", label[320];
    json_field(entry, "id", id, sizeof(id));
    json_field(entry, "name", engine_name, sizeof(engine_name));
    snprintf(header, sizeof(header), "%s", engine_name);
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const reg_entry *m = registry_get(&reg, id);
    if (m && !blend_entry_p(m)) {
        const char *custom = kv(m, "title");
        if (custom[0]) {
            snprintf(label, sizeof(label), "%s", custom);
        } else {
            char path[MAX_PATH_LEN];
            entry_file_path(kv(m, "model"), path, sizeof(path));
            struct stat st;
            gguf_header g;
            memset(&g, 0, sizeof(g));
            if (stat(path, &st) == 0) {
                gguf_read_cached(path, &g);
                if (g.name[0]) snprintf(header, sizeof(header), "%s", g.name);
            }
            v1_label(id, header, label, sizeof(label));
        }
    } else {
        snprintf(label, sizeof(label), "%s", engine_name[0] ? engine_name : id);
    }
    registry_free(&reg);
    char named[400];
    snprintf(named, sizeof(named), "%s (running)", label);
    const char *rest = strchr(entry, '{');
    rest = rest ? rest + 1 : entry;
    const char *old = strstr(rest, "\"name\":\"");
    buf_puts(b, "{\"name\":");
    json_escape(b, named);
    if (!old) {
        while (*rest == ' ') rest++;
        if (*rest != '}') buf_putc_write(b, ',');
        buf_puts(b, rest);
        return;
    }
    const char *v = old + strlen("\"name\":\"");
    while (*v && *v != '"') v += (*v == '\\' && v[1]) ? 2 : 1;
    const char *after = *v ? v + 1 : v;
    const char *before_end = old;
    while (before_end > rest && (before_end[-1] == ' ' || before_end[-1] == ',')) before_end--;
    if (*after == ',') after++;
    bool head = before_end > rest;
    if (head) { buf_putc_write(b, ','); buf_append(b, rest, (size_t)(before_end - rest)); }
    while (*after == ' ') after++;
    if (*after != '}') buf_putc_write(b, ',');
    buf_puts(b, after);
}

static void models_merge(buf *b, const char *body, bool *first,
                         char known[][V1_MODELS_ID], int *known_count) {
    if (!body) return;
    const char *at = strstr(body, "\"data\":");
    if (!at) return;
    at = strchr(at, '[');
    if (!at) return;
    at++;
    char entry[2048];
    while (models_next_entry(&at, entry, sizeof(entry))) {
        char id[V1_MODELS_ID] = "";
        json_field(entry, "id", id, sizeof(id));
        if (!id[0]) break;
        bool repeat = false;
        for (int i = 0; i < *known_count && !repeat; i++)
            if (strcmp(known[i], id) == 0) repeat = true;
        if (repeat) continue;
        if (*known_count >= V1_MODELS_MAX) break;
        snprintf(known[(*known_count)++], V1_MODELS_ID, "%s", id);
        if (!*first) buf_putc_write(b, ',');
        *first = false;
        v1_engine_row(b, entry);
    }
}

bool models_own_fetch(char *body, size_t cap) {
    run_state state = RUN_OFF;
    int port = 0;
    pthread_mutex_lock(&g_instance_mu);
    state = g_instance.state;
    port = g_instance.port;
    pthread_mutex_unlock(&g_instance_mu);
    if (state != RUN_READY || port <= 0) return false;
    return http_get_body("127.0.0.1", port, "/v1/models", body, cap);
}

bool v1_component_arch(const char *arch) {
    char a[64];
    snprintf(a, sizeof(a), "%s", arch ? arch : "");
    for (char *c = a; *c; c++) *c = (char)tolower((unsigned char)*c);
    return !strcmp(a, "clip") || strstr(a, "vision") || !strcmp(a, "dflash2") || !strcmp(a, "dfly2") ||
           !strcmp(a, "deepseek4-dspark") || !strcmp(a, "dspark");
}

bool v1_running_model(const char *model, char *mode, size_t mode_cap) {
    if (mode && mode_cap) mode[0] = '\0';
    if (!model || !model[0]) return false;
    bool on = false;
    pthread_mutex_lock(&g_instance_mu);
    on = !strcmp(g_instance.model_id, model) && !role_is_slice(g_instance.role)
        && (g_instance.state == RUN_READY || g_instance.state == RUN_STARTING);
    if (on && mode)
        snprintf(mode, mode_cap, "%s", g_instance.helper ? "helper"
                 : g_instance.tensor_parallel ? "tensor"
                 : g_instance.role[0] ? "pipeline" : "single");
    pthread_mutex_unlock(&g_instance_mu);
    if (on) return true;
    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    for (int i = 0; snap && i < peerc && !on; i++) {
        const peer *p = &snap[i];
        if (!p->answered || p->offline || !p->supervisor[0]) continue;
        jv *sup = jv_parse(p->supervisor);
        const jv *inst = jv_get(sup, "instance");
        const char *st = jv_s(jv_get(inst, "state"));
        on = !strcmp(jv_s(jv_get(inst, "modelId")), model)
            && !role_is_slice(jv_s(jv_get(inst, "role")))
            && state_serving(st);
        if (on && mode)
            snprintf(mode, mode_cap, "%s", jv_is_true(jv_get(inst, "helper")) ? "helper"
                     : jv_is_true(jv_get(inst, "tensorParallel")) ? "tensor"
                     : jv_s(jv_get(inst, "role"))[0] ? "pipeline" : "single");
        jv_free(sup);
    }
    free(snap);
    return on;
}

static bool v1_resolve(const char *asked, char *reg, size_t cap) {
    if (!asked || !asked[0]) return false;
    char want[V1_MODELS_ID];
    snprintf(want, sizeof(want), "%s", asked);
    const size_t wl = strlen(want), ml = strlen(" (running)"), bl = strlen(", running)");
    if (wl > ml && !strcmp(want + wl - ml, " (running)")) want[wl - ml] = '\0';
    else if (wl > bl && !strcmp(want + wl - bl, ", running)")) snprintf(want + wl - bl, sizeof(want) - (wl - bl), ")");
    v1_row *rows = calloc(V1_MODELS_MAX, sizeof(*rows));
    if (!rows) return false;
    const int n = v1_rows(rows, V1_MODELS_MAX);
    bool found = false;
    for (int i = 0; i < n && !found; i++) {
        if (strcmp(rows[i].base, want) != 0) continue;
        snprintf(reg, cap, "%s", rows[i].reg);
        found = true;
    }
    free(rows);
    return found;
}

static void models_registry_rows(buf *b, bool *first) {
    v1_row *rows = calloc(V1_MODELS_MAX, sizeof(*rows));
    if (!rows) return;
    const int n = v1_rows(rows, V1_MODELS_MAX);
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < n; i++) {
            const bool running = strcmp(rows[i].id, rows[i].base) != 0;
            if (running != (pass == 0)) continue;
            if (!*first) buf_putc_write(b, ',');
            *first = false;
            buf_puts(b, "{\"id\":");
            json_escape(b, rows[i].id);
            buf_puts(b, ",\"object\":\"model\",\"owned_by\":\"jucee\",\"name\":");
            json_escape(b, rows[i].id);
            buf_printf(b, ",\"vision\":%s,\"context_length\":%d,\"top_provider\":{\"context_length\":%d}}",
                       rows[i].vision ? "true" : "false", rows[i].ctx, rows[i].ctx);
        }
    }
    free(rows);
}

void answer_v1_models(int fd, const char *query) {
    char own[8] = "";
    query_value(query, "own", own, sizeof(own));
    const bool own_only = strcmp(own, "1") == 0;
    buf b = {0};
    char known[V1_MODELS_MAX][V1_MODELS_ID];
    int known_count = 0;
    bool first = true;
    buf_puts(&b, "{\"object\":\"list\",\"data\":");
    buf_putc_write(&b, '[');
    if (own_only) {
        char *body = malloc(V1_MODELS_BODY);
        if (body && models_own_fetch(body, V1_MODELS_BODY))
            models_merge(&b, body, &first, known, &known_count);
        free(body);
    } else {
        models_registry_rows(&b, &first);
    }
    buf_puts(&b, "]}");
    respond_json(fd, 200, &b);
    buf_free(&b);
}
