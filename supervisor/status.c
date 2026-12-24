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

#include "status.h"

#include "cluster.h"

#include "launch.h"

#include "update.h"

#include "metrics.h"

#include "pages.h"

#include "relay.h"

#include "settings.h"

#include "supervisor.h"

#include "tensor.h"

#include "util.h"

typedef struct {
    char name[IFNAMSIZ];
    char ipv4[INET_ADDRSTRLEN];
    char ipv6[INET6_ADDRSTRLEN];
    int prefix;
    unsigned long long speed_bps;
    const char *kind;
    bool up;
    bool loopback;
    bool have_v4;
    bool have_v6;
} iface_fact;

pthread_mutex_t g_inventory_mu = PTHREAD_MUTEX_INITIALIZER;

static char * g_ifaces_json = NULL;

static double g_ifaces_at = 0.0;

engine_status g_engine_status[1 + EXTRA_RANK_MAX];

pthread_mutex_t g_engine_status_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct { int slot; int fd; } status_reader_arg;

#define SCAN_MAX 512

static pthread_mutex_t g_rev_mu = PTHREAD_MUTEX_INITIALIZER;

static long long g_rev_clock;

#define CONFLICT_MAX 128

typedef struct {
    char id[256];
    char node[64];
    char name[128];
    char *section;
} reg_conflict;

static reg_conflict g_conflicts[CONFLICT_MAX];

static int g_conflict_count = 0;

static pthread_mutex_t g_conflict_mu = PTHREAD_MUTEX_INITIALIZER;

pthread_mutex_t g_sync_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct { const char *key; char *here; char *there; } sync_diff;

#define SYNC_BODY (1024 * 1024)

typedef struct {
    char node[64];
    char digest[32];
    char *models;
    char *sliced;
    bool proven;
} here_cache;

static here_cache g_here[PEER_MAX];

static int g_here_count = 0;

static pthread_mutex_t g_here_mu = PTHREAD_MUTEX_INITIALIZER;

sup_g_answers g_answers = {.mu = PTHREAD_MUTEX_INITIALIZER};

sup_g_sends g_sends = {.mu = PTHREAD_MUTEX_INITIALIZER};

static pthread_mutex_t g_known_mu = PTHREAD_MUTEX_INITIALIZER;

static known_run g_known[KNOWN_RUNS_MAX];

static int g_known_count = 0;

double engine_last_heard(void);
void instance_json(buf *b);
void payload_node(buf *b);
static void payload_interfaces(buf *b);
void payload_interfaces_cached(buf *b);
static bool engine_status_wanted(void);
static double engine_status_last_at(void);
static bool status_read_exact(int fd, void *buf, size_t len);
static void engine_plan_note(const char *json, const char *type);
static void engine_rate_note(const char *json, const char *type);
static void engine_balance_note(const char *json);
static void engine_link_note(const char *json);
static void engine_batch_note(const char *json, const char *type);
static void engine_status_coordinator_note(const char *addr);
static void engine_status_pipeline_link_note(bool rdma, unsigned cables);
static void engine_status_decode_leader_note(void);
static void engine_status_note(int slot, int fd, const char *json);
static void *engine_status_reader(void *arg);
int engine_status_attach(int slot);
void engine_status_json(buf *b, int slot);
static bool engine_state_fits_run(const char *kind, const char *engine,
                                  bool leader_finished, run_state run);
static void engine_status_disagree_check(int slot);
static void engine_status_ready_move(void);
bool engine_status_says(const char *state);
static void entry_gguf_json(buf *b, const char *path);
void registry_default_drafts(void);
void payload_models(buf *b);
void payload_scan(buf *b);
static void registry_default_vision(void);
void payload_catalog(buf *b);
void payload_logs(buf *b, bool all, long asked_from, const char *asked_gen);
bool sync_key_local(const char *key);
static bool sync_key_file(const char *key);
static long long rev_ms(const char *rev);
static void rev_observe(const char *rev);
static void rev_seed(void);
void rev_now(char *out, size_t cap);
static void rev_of(const reg_entry *e, char *out, size_t cap);
static const char *rev_node(const char *rev);
static int rev_cmp(const char *a, const char *b);
static void sync_put_escaped(buf *b, const char *s);
static void sync_machines_value(const char *v, buf *out);
static char *sync_value(const char *key, const char *v);
static void sync_section(buf *b, const reg_entry *e);
void registry_sync_text(buf *b);
void registry_sync_section(buf *b, const char *id);
void registry_digest(char *out, size_t cap);
static void conflicts_drop_where(const char *id, const char *node);
void conflicts_drop(const char *id);
static void conflicts_add(const char *id, const char *node, const char *name, const reg_entry *theirs);
static int sync_diffs(const reg_entry *mine, const reg_entry *theirs, sync_diff *out, int cap);
static void sync_diffs_free(sync_diff *d, int n);
static bool sync_write(const reg_entry *theirs, const reg_entry *mine, const char *rev);
void tombstone_put(const char *id, const char *rev);
static void tombstone_drop(const char *id);
void registry_stamped(const char *id);
int registry_merge(const char *text, const char *node, const char *name, bool ask);
static void registry_conflicts_json(buf *b, const reg_entry *mine);
int registry_keep(const char *id, const char *node);
void registry_here_json(buf *b);
void here_digest(char *out, size_t cap);
static void here_pull(peer *p);
static bool here_keyed(void);
static void here_holders_json(buf *b, const char *id, char **gguf, const reg_entry *entry, char **dfly, bool keyed);
bool here_header(const char *id, gguf_header *g, uint64_t *file_bytes);
void registry_pull(peer *p);
static void payload_peer_link_union(buf *b);
void payload_peers(buf *b);
int answers_in_flight(void);
int sends_in_flight(void);
static void pipe_link_note_worker(const char *addr);
static void known_runs_path(char *out, size_t cap);
static void known_runs_json_locked(buf *b);
void known_runs_json(buf *b);
static void known_runs_write(void);
static bool known_run_from(const jv *e, known_run *k);
void known_runs_load(void);
static void known_run_commit(const char *model, const char *body);
void known_run_ready(void);
static bool known_run_names(const known_run *k, const char *asked);
bool known_run_find(const char *asked, known_run *out);
int v1_rows(v1_row *rows, int cap);

double engine_last_heard(void) {
    const double reported = engine_status_last_at();
    return reported > g_engine_line_at ? reported : g_engine_line_at;
}

void instance_json(buf *b) {
    const char *install_held = machine_holds_install();
    const unsigned long long resident_bytes = metrics_resident_bytes();
    pthread_mutex_lock(&g_instance_mu);
    double uptime = g_instance.started_at > 0 ? now_sec() - g_instance.started_at : 0.0;
    buf_puts(b, "{\"state\":");
    json_escape(b, run_state_name(g_instance.state));
    buf_puts(b, ",\"modelId\":");
    if (g_instance.model_id[0]) json_escape(b, g_instance.model_id);
    else buf_puts(b, "null");
    buf_puts(b, ",\"runId\":");
    if (g_instance.run_id[0]) json_escape(b, g_instance.run_id);
    else buf_puts(b, "null");
    buf_printf(b, ",\"port\":%d,\"uptimeSeconds\":%.1f,\"lastUptimeSeconds\":%.1f",
               g_instance.port, uptime, g_instance.last_uptime);
    buf_printf(b, ",\"answersInFlight\":%d", answers_in_flight());
    buf_puts(b, ",\"installHeldBy\":");
    if (install_held) json_escape(b, install_held);
    else buf_puts(b, "null");
    char held_by[128];
    const time_t held = load_hold_until(held_by, sizeof(held_by));
    buf_puts(b, ",\"automaticRankLoadHold\":true");
    if (held) {
        buf_printf(b, ",\"loadHeldUntil\":%lld,\"loadHeldBy\":", (long long)held);
        json_escape(b, held_by);
    }
    buf_puts(b, ",\"loading\":{\"percent\":");
    buf_printf(b, "%d", g_instance.state == RUN_READY ? 100 : 0);
    buf_puts(b, ",\"label\":");
    if (g_instance.state == RUN_STARTING
        && g_instance.wait_label[0]) json_escape(b, g_instance.wait_label);
    else buf_puts(b, "null");
    buf_printf(b, ",\"residentBytes\":%llu,\"targetBytes\":0}",
               g_instance.state != RUN_OFF ? resident_bytes : 0ULL);
    buf_puts(b, ",\"waiting\":");
    if (g_instance.state == RUN_STARTING
        && g_instance.wait_name[0]) {
        buf_puts(b, "{\"name\":");
        json_escape(b, g_instance.wait_name);
        buf_puts(b, ",\"layers\":");
        if (g_instance.wait_layers[0]) json_escape(b, g_instance.wait_layers);
        else buf_puts(b, "null");
        buf_puts(b, "}");
    } else buf_puts(b, "null");
    buf_puts(b, ",\"role\":");
    if (g_instance.role[0]) json_escape(b, g_instance.role);
    else buf_puts(b, "null");
    buf_puts(b, ",\"layers\":");
    if (g_instance.layers[0]) json_escape(b, g_instance.layers);
    else buf_puts(b, "null");
    buf_puts(b, ",\"tensorParallel\":");
    buf_puts(b, g_instance.tensor_parallel ? "true" : "false");
    buf_puts(b, ",\"decodeLeader\":");
    buf_puts(b, g_instance.decode_leader ? "true" : "false");
    buf_puts(b, ",\"helper\":");
    buf_puts(b, g_instance.helper ? "true" : "false");
    if (g_instance.state != RUN_OFF && g_instance.model_id[0]) {
        if (g_instance.vision) buf_puts(b, ",\"images\":true");
        else {
            buf_puts(b, ",\"images\":false,\"imagesWhy\":");
            json_escape(b, g_instance.vision_why[0] ? g_instance.vision_why
                        : "This model does not take images");
        }
    }
    buf_puts(b, ",\"watches\":");
    if (g_instance.watches_hosts[0] && g_instance.watches_port > 0) {
        buf_puts(b, "{\"name\":");
        if (g_instance.watches_name[0]) json_escape(b, g_instance.watches_name);
        else buf_puts(b, "null");
        buf_puts(b, ",\"hosts\":");
        json_escape(b, g_instance.watches_hosts);
        buf_printf(b, ",\"port\":%d}", g_instance.watches_port);
    } else buf_puts(b, "null");
    engine_status_json(b, 0);
    extra_ranks_json(b);
    {
        unsigned count = 0, of = 0;
        if (g_instance.tensor_parallel && g_instance.state != RUN_OFF &&
            tp_balance_run_share(g_instance.model_id, &count, &of))
            buf_printf(b, ",\"tpExperts\":{\"count\":%u,\"of\":%u}", count, of);
        if (g_instance.tensor_parallel && g_instance.state != RUN_OFF)
            tp_split_json(b, g_instance.model_id);
    }
    if (g_instance.ctx > 0 && g_instance.state != RUN_OFF)
        buf_printf(b, ",\"ctx\":%d", g_instance.ctx);
    if (g_instance.ran_with[0] && g_instance.state != RUN_OFF)
        buf_printf(b, ",\"ranWith\":%s", g_instance.ran_with);
    if (g_instance.launch[0] && g_instance.state != RUN_OFF)
        buf_printf(b, ",\"launch\":%s", g_instance.launch);
    if (g_instance.launch[0])
        buf_printf(b, ",\"lastLaunch\":%s", g_instance.launch);
    if (g_instance.table_count > 0 && g_instance.state != RUN_OFF) {
        buf_puts(b, ",\"diskTables\":[");
        for (int i = 0; i < g_instance.table_count; i++) {
            buf_puts(b, i ? ",{\"table\":" : "{\"table\":");
            json_escape(b, g_instance.tables[i].what);
            buf_printf(b, ",\"gib\":%.1f,\"read\":", g_instance.tables[i].gib);
            json_escape(b, g_instance.tables[i].read);
            buf_puts(b, "}");
        }
        buf_puts(b, "]");
    }
    buf_printf(b, ",\"processId\":%d,\"exitCode\":null,\"exitSignal\":null",
               g_instance.pid > 0 ? (int)g_instance.pid : 0);
    if (g_instance.pid > 0) {
        const double spoken = engine_last_heard();
        const double heard = spoken > g_instance.started_at ? spoken : g_instance.started_at;
        buf_printf(b, ",\"engineQuietSeconds\":%.0f", heard > 0.0 ? now_sec() - heard : 0.0);
    } else {
        buf_puts(b, ",\"engineQuietSeconds\":null");
    }
    buf_puts(b, ",\"lastError\":");
    if (g_instance.last_error[0]) json_escape(b, g_instance.last_error);
    else buf_puts(b, "null");
    {
        char pull_file[256] = "", pull_error[512] = "";
        pthread_mutex_lock(&g_pull.mu);
        snprintf(pull_file, sizeof(pull_file), "%s", g_pull.file);
        snprintf(pull_error, sizeof(pull_error), "%s", g_pull.error);
        pthread_mutex_unlock(&g_pull.mu);
        if (pull_file[0] || pull_error[0]) {
            buf_puts(b, ",\"pullFile\":");
            if (pull_file[0]) json_escape(b, pull_file); else buf_puts(b, "null");
            buf_puts(b, ",\"pullError\":");
            if (pull_error[0]) json_escape(b, pull_error); else buf_puts(b, "null");
        }
    }
    if (g_instance.state == RUN_FAILED && g_instance.lost_machine[0]) {
        buf_puts(b, ",\"lostMachine\":");
        json_escape(b, g_instance.lost_machine);
    }
    if (g_instance.stopped_run[0]) {
        buf_puts(b, ",\"stoppedRun\":");
        json_escape(b, g_instance.stopped_run);
    }
    if (g_instance.stopped_reason[0]) {
        buf_puts(b, ",\"stoppedReason\":");
        json_escape(b, g_instance.stopped_reason);
    }
    if (g_instance.failover_lost[0] && (g_instance.state == RUN_STARTING ||
                                        g_instance.state == RUN_READY)) {
        buf_puts(b, ",\"failover\":{\"lost\":");
        json_escape(b, g_instance.failover_lost);
        if (g_instance.failover_said[0]) {
            buf_puts(b, ",\"said\":");
            json_escape(b, g_instance.failover_said);
        }
        buf_puts(b, "}");
    }
    if (g_instance.bench_id[0] && g_instance.state != RUN_OFF &&
        g_instance.state != RUN_FAILED) {
        buf_puts(b, ",\"benchmark\":");
        json_escape(b, g_instance.bench_id);
    }
    buf_puts(b, ",\"allowControl\":");
    buf_puts(b, g_cfg.allow_control ? "true" : "false");
    buf_puts(b, ",\"log\":\"\"");
    buf_puts(b, "}");
    pthread_mutex_unlock(&g_instance_mu);
}

void payload_node(buf *b) {
    buf_puts(b, "{\"nodeId\":");
    json_escape(b, g_node.node_id);
    buf_puts(b, ",\"friendlyName\":");
    json_escape(b, g_node.friendly_name);
    buf_puts(b, ",\"modelId\":");
    json_escape(b, g_node.model_id);
    buf_puts(b, ",\"chipId\":");
    json_escape(b, g_node.chip_id);
    if (g_node.product_name[0]) {
        buf_puts(b, ",\"productName\":");
        json_escape(b, g_node.product_name);
    }
    buf_puts(b, ",\"osVersion\":");
    json_escape(b, g_node.os_version);
    if (g_node.gpu_cores > 0) buf_printf(b, ",\"gpuCores\":%d", g_node.gpu_cores);
    if (g_node.mem_bw_gbs > 0.0) buf_printf(b, ",\"memoryBandwidthGBs\":%.1f", g_node.mem_bw_gbs);
    buf_puts(b, ",\"identityPersisted\":");
    buf_puts(b, g_node.identity_persisted ? "true" : "false");
    buf_puts(b, "}");
}

static void payload_interfaces(buf *b) {
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) { buf_puts(b, "[]"); return; }
    const int media_fd = socket(AF_INET, SOCK_DGRAM, 0);
    iface_fact facts[IFACE_MAX];
    int count = 0;
    for (struct ifaddrs *ifa = ifs; ifa; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr) continue;
        const int family = ifa->ifa_addr->sa_family;
        if (family != AF_INET && family != AF_INET6) continue;
        int slot = -1;
        for (int i = 0; i < count; i++) {
            if (strcmp(facts[i].name, ifa->ifa_name) == 0) { slot = i; break; }
        }
        if (slot < 0) {
            if (count >= IFACE_MAX) continue;
            slot = count++;
            memset(&facts[slot], 0, sizeof(facts[slot]));
            snprintf(facts[slot].name, sizeof(facts[slot].name), "%s", ifa->ifa_name);
            facts[slot].prefix = -1;
            facts[slot].speed_bps =
                iface_speed_bps(if_nametoindex(ifa->ifa_name));
            facts[slot].kind = iface_media_kind(media_fd, ifa->ifa_name);
            if (facts[slot].kind) {
                unsigned long long driver_rate = 0;
                bool thunderbolt = false;
                iface_driver_facts(ifa->ifa_name, &driver_rate, &thunderbolt);
                if (thunderbolt) facts[slot].kind = "thunderbolt";
            }
        }
        facts[slot].up = (ifa->ifa_flags & IFF_UP) != 0;
        facts[slot].loopback = (ifa->ifa_flags & IFF_LOOPBACK) != 0;
        if (family == AF_INET && !facts[slot].have_v4) {
            const struct sockaddr_in *in = (const struct sockaddr_in *)ifa->ifa_addr;
            inet_ntop(AF_INET, &in->sin_addr, facts[slot].ipv4,
                      sizeof(facts[slot].ipv4));
            facts[slot].have_v4 = true;
            if (ifa->ifa_netmask && ifa->ifa_netmask->sa_family == AF_INET) {
                uint32_t mask =
                    ((const struct sockaddr_in *)ifa->ifa_netmask)->sin_addr.s_addr;
                int bits = 0;
                while (mask) { bits += (int)(mask & 1u); mask >>= 1; }
                facts[slot].prefix = bits;
            } else {
                facts[slot].prefix = 0;
            }
        } else if (family == AF_INET6 && !facts[slot].have_v6) {
            const struct sockaddr_in6 *in6 =
                (const struct sockaddr_in6 *)ifa->ifa_addr;
            inet_ntop(AF_INET6, &in6->sin6_addr, facts[slot].ipv6,
                      sizeof(facts[slot].ipv6));
            facts[slot].have_v6 = true;
        }
    }
    freeifaddrs(ifs);
    if (media_fd >= 0) close(media_fd);
    buf_puts(b, "[");
    for (int i = 0; i < count; i++) {
        if (i) buf_puts(b, ",");
        const iface_fact *f = &facts[i];
        buf_puts(b, "{\"name\":");
        json_escape(b, f->name);
        buf_puts(b, ",\"ipv4\":");
        if (f->have_v4) json_escape(b, f->ipv4); else buf_puts(b, "null");
        buf_puts(b, ",\"ipv6\":");
        if (f->have_v6) json_escape(b, f->ipv6); else buf_puts(b, "null");
        buf_puts(b, ",\"prefix\":");
        if (f->prefix >= 0) buf_printf(b, "%d", f->prefix); else buf_puts(b, "null");
        buf_puts(b, ",\"up\":");
        buf_puts(b, f->up ? "true" : "false");
        buf_puts(b, ",\"loopback\":");
        buf_puts(b, f->loopback ? "true" : "false");
        buf_puts(b, ",\"speedBps\":");
        if (!f->loopback && f->speed_bps > 0) buf_printf(b, "%llu", f->speed_bps);
        else buf_puts(b, "null");
        buf_puts(b, ",\"kind\":");
        if (f->kind) json_escape(b, f->kind); else buf_puts(b, "null");
        buf_puts(b, "}");
    }
    buf_puts(b, "]");
}

void payload_interfaces_cached(buf *b) {
    const double at = now_sec();
    pthread_mutex_lock(&g_inventory_mu);
    if (!g_ifaces_json || at - g_ifaces_at >= INVENTORY_SECONDS) {
        buf tmp = {0};
        payload_interfaces(&tmp);
        free(g_ifaces_json);
        g_ifaces_json = tmp.ptr;
        g_ifaces_at = at;
    }
    buf_puts(b, g_ifaces_json ? g_ifaces_json : "[]");
    pthread_mutex_unlock(&g_inventory_mu);
}

static bool engine_status_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("DS4_ENGINE_STATUS");
        on = !(v && v[0] && strcmp(v, "0") == 0);
    }
    return on == 1;
}

static double engine_status_last_at(void) {
    double last = 0.0;
    pthread_mutex_lock(&g_engine_status_mu);
    for (int i = 0; i < 1 + EXTRA_RANK_MAX; i++)
        if (g_engine_status[i].seen && g_engine_status[i].at > last) last = g_engine_status[i].at;
    pthread_mutex_unlock(&g_engine_status_mu);
    return last;
}

static bool status_read_exact(int fd, void *buf, size_t len) {
    uint8_t *p = buf;
    while (len > 0) {
        const ssize_t n = read(fd, p, len);
        if (n > 0) { p += n; len -= (size_t)n; continue; }
        if (n < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

static void engine_plan_note(const char *json, const char *type) {
    jv *frame = jv_parse(json);
    if (!frame) return;
    engine_line ev;
    memset(&ev, 0, sizeof ev);
    if (!strcmp(type, "memory")) {
        const double kv = jv_num(jv_get(frame, "kvGiB"), 0.0);
        const double buffers = jv_num(jv_get(frame, "buffersGiB"), 0.0);
        const double resident = jv_num(jv_get(frame, "residentGiB"), 0.0);
        const double ctx = jv_num(jv_get(frame, "ctx"), 0.0);
        if (kv > 0.0 && buffers >= 0.0) {
            ev.plan_seen = true;
            ev.plan_kv_gib = kv;
            ev.plan_buffers_gib = buffers;
        }
        if (ctx > 0.0) {
            ev.ctx_seen = true;
            ev.ctx_size = (int)ctx;
        }
        if (resident > 0.0) {
            ev.resident_seen = true;
            ev.resident_gib = resident;
        }
    } else {
        const char *what = jv_str(jv_get(frame, "what"));
        const char *read = jv_str(jv_get(frame, "read"));
        const double gib = jv_num(jv_get(frame, "gib"), 0.0);
        if (!what || !what[0] || !read || !read[0] || !(gib > 0.0) ||
            strlen(what) >= sizeof ev.table_what || strlen(read) >= sizeof ev.table_read) {
            jv_free(frame);
            return;
        }
        ev.table_seen = true;
        ev.table_gib = gib;
        snprintf(ev.table_what, sizeof ev.table_what, "%s", what);
        snprintf(ev.table_read, sizeof ev.table_read, "%s", read);
    }
    jv_free(frame);
    tp_balance_note(&ev);
    disk_table_note(&ev);
    metrics_note(&ev, metrics_session_now());
}

static void engine_rate_note(const char *json, const char *type) {
    jv *frame = jv_parse(json);
    if (!frame) return;
    engine_line ev;
    memset(&ev, 0, sizeof ev);
    if (!strcmp(type, "stageRates")) {
        const int count = (int)jv_num(jv_get(frame, "count"), 0.0);
        int n = 0;
        for (int i = 0; i < count && n < 16; i++) {
            char key[8];
            snprintf(key, sizeof key, "s%d", i);
            const jv *one = jv_get(frame, key);
            if (!jv_is_arr(one) || jv_len(one) < 3) break;
            const double ms = jv_num(jv_at(one, 2), 0.0);
            if (!(ms > 0.0)) break;
            ev.pipe_rate_start[n] = (unsigned)jv_num(jv_at(one, 0), 0.0);
            ev.pipe_rate_ms[n] = ms;
            n++;
        }
        if (n >= 2) ev.pipe_rate_count = n;
    } else {
        const double chunks = jv_num(jv_get(frame, "chunks"), 0.0);
        const double leader_layers = jv_num(jv_get(frame, "leaderLayers"), 0.0);
        if (chunks > 0.0 && leader_layers > 0.0) {
            ev.helper_seen = true;
            ev.helper_ms = jv_num(jv_get(frame, "helperMs"), 0.0);
            ev.helper_layers = (unsigned)jv_num(jv_get(frame, "helperLayers"), 0.0);
            ev.leader_ms = jv_num(jv_get(frame, "leaderMs"), 0.0);
            ev.leader_layers = (unsigned)leader_layers;
        }
    }
    jv_free(frame);
    stage_rate_note(&ev);
    metrics_note(&ev, metrics_session_now());
}

static void engine_balance_note(const char *json) {
    jv *frame = jv_parse(json);
    if (!frame) return;
    const char *shape = jv_str(jv_get(frame, "shape"));
    engine_line ev;
    memset(&ev, 0, sizeof ev);
    if (shape && !strcmp(shape, "holds")) {
        ev.tp_bal_bind_seen = true;
        ev.tp_bal_rank = jv_uint(frame, "rank");
        ev.tp_bal_world = jv_uint(frame, "world");
        ev.tp_bal_first = jv_uint(frame, "first");
        ev.tp_bal_count = jv_uint(frame, "count");
        ev.tp_bal_n = jv_uint(frame, "n");
        ev.tp_bal_topk = jv_uint(frame, "topk");
        ev.tp_bal_layers = jv_uint(frame, "layers");
        ev.tp_bal_bytes = (double)jv_uint(frame, "bytes");
        ev.tp_bal_gbps = jv_real(frame, "gbps");
        ev.tp_bal_pf_first = jv_uint(frame, "pfFirst");
        ev.tp_bal_pf_count = jv_uint(frame, "pfCount");
        ev.tp_bal_attn_head0 = jv_uint(frame, "attnFirst");
        ev.tp_bal_attn_heads = jv_uint(frame, "attnHeads");
        ev.tp_bal_attn_total = jv_uint(frame, "attnTotal");
        ev.tp_bal_attn_block = jv_uint(frame, "attnBlock");
        if (!ev.tp_bal_attn_total || ev.tp_bal_attn_heads > ev.tp_bal_attn_total)
            ev.tp_bal_attn_head0 = ev.tp_bal_attn_heads = ev.tp_bal_attn_total = ev.tp_bal_attn_block = 0;
        ev.tp_bal_pf_attn_head0 = jv_uint(frame, "pfAttnFirst");
        ev.tp_bal_pf_attn_heads = jv_uint(frame, "pfAttnHeads");
        if (!ev.tp_bal_attn_total || ev.tp_bal_pf_attn_heads > ev.tp_bal_attn_total)
            ev.tp_bal_pf_attn_head0 = ev.tp_bal_pf_attn_heads = 0;
        jv_text(frame, "rowsSwitch", ev.tp_bal_rows_switch, sizeof ev.tp_bal_rows_switch);
        ev.tp_bal_rows_switch_seen = ev.tp_bal_rows_switch[0] != '\0';
        ev.tp_bal_rows_default = jv_uint(frame, "rowsDefault") != 0;
        ev.tp_bal_map_first = jv_uint(frame, "mapFirst");
        ev.tp_bal_map_count = jv_uint(frame, "mapCount");
    } else if (shape && !strcmp(shape, "compute")) {
        ev.tp_bal_compute_seen = true;
        ev.tp_bal_rank = jv_uint(frame, "rank");
        ev.tp_bal_world = jv_uint(frame, "world");
        ev.tp_bal_compute_us = jv_real(frame, "us");
        ev.tp_bal_tokens = jv_real(frame, "tokens");
        ev.tp_bal_attn_us = jv_real(frame, "attnUs");
        ev.tp_bal_ffn_us = jv_real(frame, "ffnUs");
        ev.tp_bal_rows_pass = jv_real(frame, "rowsPass");
    } else if (shape && !strcmp(shape, "prefill")) {
        ev.tp_bal_pf_seen = true;
        ev.tp_bal_rank = jv_uint(frame, "rank");
        ev.tp_bal_world = jv_uint(frame, "world");
        ev.tp_bal_pf_compute_us = jv_real(frame, "us");
        ev.tp_bal_pf_rows = jv_real(frame, "rows");
        ev.tp_bal_pf_attn_us = jv_real(frame, "attnUs");
        ev.tp_bal_pf_ffn_us = jv_real(frame, "ffnUs");
    } else if (shape && !strcmp(shape, "prefillRows")) {
        ev.tp_bal_rows_seen = true;
        ev.tp_bal_rank = jv_uint(frame, "rank");
        ev.tp_bal_world = jv_uint(frame, "world");
        ev.tp_bal_rows_own = jv_uint(frame, "own");
        ev.tp_bal_rows_total = jv_uint(frame, "total");
        ev.tp_bal_rows_tail_min = jv_uint(frame, "tailMin");
        ev.tp_bal_rows_rank_min = jv_uint(frame, "rankMin");
        ev.tp_bal_rows_handoff_ms = jv_real(frame, "handoffMs");
        ev.tp_bal_rows_stage_ms = jv_real(frame, "stageMs");
        ev.tp_bal_rows_expert_ms = jv_real(frame, "expertMs");
        ev.tp_bal_rows_mix_wait_ms = jv_real(frame, "mixWaitMs");
        ev.tp_bal_rows_part_wait_ms = jv_real(frame, "partWaitMs");
        ev.tp_bal_rows_layers = jv_uint(frame, "layers");
        ev.tp_bal_rows_plan_epoch = jv_uint(frame, "planEpoch");
        jv_text(frame, "planWeights", ev.tp_bal_rows_plan_weights, sizeof ev.tp_bal_rows_plan_weights);
        jv_text(frame, "planExperts", ev.tp_bal_rows_plan_experts, sizeof ev.tp_bal_rows_plan_experts);
        ev.tp_bal_rows_plan_seen = ev.tp_bal_rows_plan_epoch != 0 ||
            ev.tp_bal_rows_plan_weights[0] != '\0';
    } else if (shape && !strcmp(shape, "plan")) {
        ev.tp_plan_seen = true;
        ev.tp_plan_rank = jv_uint(frame, "rank");
        ev.tp_plan_world = jv_uint(frame, "world");
        ev.tp_plan_epoch = jv_uint(frame, "epoch");
        jv_text(frame, "weights", ev.tp_plan_weights, sizeof ev.tp_plan_weights);
        jv_text(frame, "experts", ev.tp_plan_experts, sizeof ev.tp_plan_experts);
    } else if (shape && !strcmp(shape, "move")) {
        ev.tp_move_seen = true;
        ev.tp_move_rank = jv_uint(frame, "rank");
        ev.tp_move_world = jv_uint(frame, "world");
        ev.tp_move_epoch = jv_uint(frame, "epoch");
        ev.tp_move_pass = jv_real(frame, "pass");
        jv_text(frame, "experts", ev.tp_move_experts, sizeof ev.tp_move_experts);
        jv_text(frame, "heads", ev.tp_move_heads, sizeof ev.tp_move_heads);
    } else if (shape && !strcmp(shape, "window")) {
        ev.tp_win_seen = true;
        ev.tp_win_rank = jv_uint(frame, "rank");
        ev.tp_win_world = jv_uint(frame, "world");
        ev.tp_win_compute_us = jv_real(frame, "us");
        ev.tp_win_passes = jv_uint(frame, "passes");
        ev.tp_win_attn_us = jv_real(frame, "attnUs");
        ev.tp_win_ffn_us = jv_real(frame, "ffnUs");
        ev.tp_win_rows_pass = jv_real(frame, "rowsPass");
        ev.tp_win_epoch = jv_uint(frame, "epoch");
        jv_text(frame, "experts", ev.tp_win_experts, sizeof ev.tp_win_experts);
        jv_text(frame, "heads", ev.tp_win_heads, sizeof ev.tp_win_heads);
    } else {
        jv_free(frame);
        return;
    }
    jv_free(frame);
    tp_balance_note(&ev);
}

static void engine_link_note(const char *json) {
    jv *frame = jv_parse(json);
    if (!frame) return;
    const char *shape = jv_str(jv_get(frame, "shape"));
    engine_line ev;
    memset(&ev, 0, sizeof ev);
    if (shape && !strcmp(shape, "up")) {
        const char *transport = jv_str(jv_get(frame, "transport"));
        if (!transport || !transport[0] || strlen(transport) >= sizeof ev.tp_transport) {
            jv_free(frame);
            return;
        }
        ev.tp_transport_seen = true;
        snprintf(ev.tp_transport, sizeof ev.tp_transport, "%s", transport);
    } else if (shape && !strcmp(shape, "device")) {
        const char *device = jv_str(jv_get(frame, "device"));
        const char *layer = jv_str(jv_get(frame, "layer"));
        const double gbps = jv_real(frame, "gbps");
        if (!device || !device[0] || strlen(device) >= sizeof ev.tp_device) {
            jv_free(frame);
            return;
        }
        ev.tp_device_seen = true;
        snprintf(ev.tp_device, sizeof ev.tp_device, "%s", device);
        if (layer && layer[0] && gbps > 0.0) {
            ev.tp_link_seen = true;
            snprintf(ev.tp_layer, sizeof ev.tp_layer, "%s", layer);
            ev.tp_gbps = gbps;
        }
    } else if (shape && !strcmp(shape, "cable")) {
        const char *device = jv_str(jv_get(frame, "device"));
        const char *mine = jv_str(jv_get(frame, "mine"));
        if (!device || !device[0] || strlen(device) >= sizeof ev.tp_cable_device) {
            jv_free(frame);
            return;
        }
        ev.tp_cable_seen = true;
        ev.tp_cable_rank = (int)jv_uint(frame, "rank");
        ev.tp_cable_peer_rank = (int)jv_uint(frame, "peerRank");
        ev.tp_cable_index = jv_uint(frame, "cable");
        snprintf(ev.tp_cable_device, sizeof ev.tp_cable_device, "%s", device);
        if (mine) snprintf(ev.tp_cable_mine, sizeof ev.tp_cable_mine, "%s", mine);
        const char *peer = jv_str(jv_get(frame, "peer"));
        if (peer) snprintf(ev.tp_cable_peer, sizeof ev.tp_cable_peer, "%s", peer);
    } else if (shape && !strcmp(shape, "unused")) {
        const char *mine = jv_str(jv_get(frame, "mine"));
        const unsigned found = jv_uint(frame, "found");
        ev.tp_unused_seen = true;
        ev.tp_unused_rank = (int)jv_uint(frame, "rank");
        ev.tp_unused_peer_rank = (int)jv_uint(frame, "peerRank");
        ev.tp_unused_index = found ? -1 : (int)jv_uint(frame, "cable");
        ev.tp_unused_found = found;
        if (found) {
            const unsigned opened = jv_uint(frame, "cable");
            snprintf(ev.tp_unused_why, sizeof ev.tp_unused_why, "This machine is set to use %u cable%s.",
                     opened, opened == 1 ? "" : "s");
        } else if (mine) {
            snprintf(ev.tp_unused_mine, sizeof ev.tp_unused_mine, "%s", mine);
            snprintf(ev.tp_unused_why, sizeof ev.tp_unused_why, "Port %s has nothing connected.", mine);
        }
    } else if (shape && !strcmp(shape, "cable_lost")) {
        const char *device = jv_str(jv_get(frame, "device"));
        const char *mine = jv_str(jv_get(frame, "mine"));
        const char *why = jv_str(jv_get(frame, "why"));
        const char *transport = jv_str(jv_get(frame, "transport"));
        ev.tp_cable_lost_seen = true;
        ev.tp_cable_lost_rank = (int)jv_uint(frame, "rank");
        ev.tp_cable_lost_peer_rank = (int)jv_uint(frame, "peerRank");
        ev.tp_cable_lost_index = jv_get(frame, "cable") ? (int)jv_uint(frame, "cable") : -1;
        if (device) snprintf(ev.tp_cable_lost_device, sizeof ev.tp_cable_lost_device, "%s", device);
        if (mine) snprintf(ev.tp_cable_lost_mine, sizeof ev.tp_cable_lost_mine, "%s", mine);
        snprintf(ev.tp_cable_lost_why, sizeof ev.tp_cable_lost_why, "%s",
                 why && why[0] ? why : "Cable disconnected.");
        if (transport && transport[0] && strlen(transport) < sizeof ev.tp_transport) {
            ev.tp_transport_seen = true;
            snprintf(ev.tp_transport, sizeof ev.tp_transport, "%s", transport);
        }
    } else if (shape && !strcmp(shape, "fallback")) {
        const char *why = jv_str(jv_get(frame, "why"));
        if (!why || !why[0]) {
            jv_free(frame);
            return;
        }
        ev.tp_fallback_seen = true;
        snprintf(ev.tp_fallback, sizeof ev.tp_fallback, "%s", why);
    } else if (shape && !strcmp(shape, "gates")) {
        ev.tp_gates_seen = true;
        ev.tp_gates_tokens = jv_uint(frame, "tokens");
        ev.tp_gates_rank = jv_uint(frame, "rank");
        ev.tp_gates_world = jv_uint(frame, "world");
        ev.tp_gates_count = jv_uint(frame, "gates");
        ev.tp_gates_longest_ms = jv_real(frame, "longestMs");
        ev.tp_gates_layer = jv_uint(frame, "longestLayer");
        ev.tp_gates_gate = jv_uint(frame, "longestGate");
        ev.tp_gates_sum_ms = jv_real(frame, "sumMs");
        ev.tp_gates_span_ms = jv_real(frame, "spanMs");
        ev.tp_gates_bound_ms = jv_uint(frame, "boundMs");
    } else {
        jv_free(frame);
        return;
    }
    jv_free(frame);
    tp_link_note(&ev);
}

static void engine_batch_note(const char *json, const char *type) {
    jv *frame = jv_parse(json);
    if (!frame) return;
    engine_line ev;
    memset(&ev, 0, sizeof ev);
    if (!strcmp(type, "decodeBatch")) {
        const unsigned count = jv_uint(frame, "count");
        if (!count) {
            jv_free(frame);
            return;
        }
        ev.decode_batch_seen = true;
        ev.decode_batch_count = count;
        ev.decode_batch_ok = jv_uint(frame, "ok") != 0;
        ev.decode_batch_all_native = jv_uint(frame, "nativeRows") == count;
        ev.decode_batch_tokens = jv_uint(frame, "tokens");
        ev.decode_batch_ms = jv_num(jv_get(frame, "elapsedMs"), 0.0);
    } else if (!strcmp(type, "sessionBatch")) {
        ev.session_batch_seen = jv_get(frame, "nativeRows") == NULL;
        ev.session_batch_rows = jv_uint(frame, "rows");
        ev.session_batch_prefill_rows = jv_uint(frame, "prefillRows");
    } else if (!strcmp(type, "sessionTurns")) {
        const char *why = jv_str(jv_get(frame, "why"));
        if (!why || !why[0]) {
            jv_free(frame);
            return;
        }
        ev.session_turns_seen = true;
        snprintf(ev.session_turns_why, sizeof ev.session_turns_why, "%s", why);
    } else {
        jv_free(frame);
        return;
    }
    jv_free(frame);
    metrics_note(&ev, metrics_session_now());
}

static void engine_status_coordinator_note(const char *addr) { pipe_link_note_worker(addr); }

static void engine_status_pipeline_link_note(bool rdma, unsigned cables) {
    pthread_mutex_lock(&g_instance_mu);
    g_pipe_link.rdma = rdma;
    g_pipe_link.cables = rdma ? (int)cables : 0;
    pthread_mutex_unlock(&g_instance_mu);
}

static void engine_status_decode_leader_note(void) {
    pthread_mutex_lock(&g_instance_mu);
    g_instance.decode_leader = true;
    pthread_mutex_unlock(&g_instance_mu);
}

static void engine_status_note(int slot, int fd, const char *json) {
    if (fd >= 0) {
        pthread_mutex_lock(&g_engine_status_mu);
        const bool alive = g_engine_status[slot].fd == fd && g_engine_status[slot].running;
        pthread_mutex_unlock(&g_engine_status_mu);
        if (!alive) return;
    }
    jv *frame = jv_parse(json);
    if (!frame) return;
    const char *type_at = jv_str(jv_get(frame, "t"));
    char type[16] = "", kind_at[24] = "", state_at[32] = "", code_at[64] = "", said_at[256] = "";
    char coord_at[128] = "";
    bool has_pipe_link = false, pipe_rdma = false, decode_leader = false;
    unsigned pipe_cables = 0;
    double refused_needs = 0.0, refused_allows = 0.0;
    snprintf(type, sizeof type, "%s", type_at ? type_at : "");
    if (!type[0]) { jv_free(frame); return; }
    uint64_t work = 0, prefill_rows = 0, decode_tokens = 0, dropped = 0;
    if (!strcmp(type, "state")) {
        snprintf(kind_at, sizeof kind_at, "%s", jv_s(jv_get(frame, "kind")) ? jv_s(jv_get(frame, "kind")) : "");
        snprintf(state_at, sizeof state_at, "%s", jv_s(jv_get(frame, "state")) ? jv_s(jv_get(frame, "state")) : "");
        work = (uint64_t)jv_num(jv_get(frame, "work"), 0.0);
        prefill_rows = (uint64_t)jv_num(jv_get(frame, "prefillRows"), 0.0);
        decode_tokens = (uint64_t)jv_num(jv_get(frame, "decodeTokens"), 0.0);
        dropped = (uint64_t)jv_num(jv_get(frame, "dropped"), 0.0);
        const char *coord = jv_s(jv_get(frame, "coordinator"));
        if (coord && coord[0]) snprintf(coord_at, sizeof coord_at, "%s", coord);
        const jv *link = jv_get(frame, "pipelineLink");
        if (jv_is_obj(link)) {
            has_pipe_link = true;
            pipe_rdma = jv_is_true(jv_get(link, "rdma"));
            pipe_cables = (unsigned)jv_num(jv_get(link, "cables"), 0.0);
        }
        decode_leader = jv_is_true(jv_get(frame, "decodeLeader"));
    } else if (!strcmp(type, "failed")) {
        snprintf(code_at, sizeof code_at, "%s", jv_s(jv_get(frame, "code")) ? jv_s(jv_get(frame, "code")) : "");
        snprintf(said_at, sizeof said_at, "%s", jv_s(jv_get(frame, "said")) ? jv_s(jv_get(frame, "said")) : "");
        refused_needs = jv_num(jv_get(frame, "needsGiB"), 0.0);
        refused_allows = jv_num(jv_get(frame, "allowsGiB"), 0.0);
    } else if (!strcmp(type, "progress")) {
        work = (uint64_t)jv_num(jv_get(frame, "work"), 0.0);
        prefill_rows = (uint64_t)jv_num(jv_get(frame, "prefillRows"), 0.0);
        decode_tokens = (uint64_t)jv_num(jv_get(frame, "decodeTokens"), 0.0);
    }
    jv_free(frame);
    pthread_mutex_lock(&g_engine_status_mu);
    engine_status *st = &g_engine_status[slot];
    if (fd >= 0 && (st->fd != fd || !st->running)) {
        pthread_mutex_unlock(&g_engine_status_mu);
        return;
    }
    st->seen = true;
    st->at = now_sec();
    if (!strcmp(type, "state")) {
        snprintf(st->kind, sizeof st->kind, "%s", kind_at);
        snprintf(st->state, sizeof st->state, "%s", state_at);
        st->work = work;
        st->prefill_rows = prefill_rows;
        st->decode_tokens = decode_tokens;
        st->dropped = dropped;
        if (strcmp(st->logged_state, st->state) != 0) {
            snprintf(st->logged_state, sizeof st->logged_state, "%s", st->state);
            char who[48] = "";
            if (slot > 0) {
                if (g_extra[slot - 1].layers[0])
                    snprintf(who, sizeof who, " the stage at layers %s", g_extra[slot - 1].layers);
                else
                    snprintf(who, sizeof who, " rank %d", g_extra[slot - 1].seat);
            }
            char line[192];
            snprintf(line, sizeof line, "engine status%s: %s says %s", who, st->kind, st->state);
            char kind[24] = "";
            char state[32] = "";
            snprintf(kind, sizeof kind, "%s", st->kind);
            snprintf(state, sizeof state, "%s", st->state);
            const bool serving = !strcmp(state, "serving") || !strcmp(state, "serving_alone");
            const bool coord_routing = !strcmp(kind, "coordinator") && !strcmp(state, "routing");
            const bool broke = (!strcmp(state, "connecting") || coord_routing) && st->served_once;
            if (serving) st->served_once = true;
            if (!strcmp(state, "leader_finished")) st->leader_finished = true;
            if (!strcmp(state, "serving_alone")) g_tp_carry_on_at = now_sec();
            pthread_mutex_unlock(&g_engine_status_mu);
            if (coord_at[0]) engine_status_coordinator_note(coord_at);
            if (has_pipe_link) engine_status_pipeline_link_note(pipe_rdma, pipe_cables);
            if (decode_leader) engine_status_decode_leader_note();
            log_line("%s", line);
            engine_status_disagree_check(slot);
            if (slot == 0) {
                engine_status_ready_move();
                if (serving) {
                    if (!strcmp(kind, "worker") || !strcmp(kind, "stage")) g_worker_connected = true;
                    if (!strcmp(kind, "coordinator")) { g_route_reported = true; g_route_complete = true; }
                    g_peer_link_broken_at = 0.0;
                } else if (!strcmp(state, "failed")) {
                    g_tp_world_failed_at = now_sec();
                    g_worker_connected = false;
                } else if (!strcmp(state, "stopping")) {
                    g_engine_persisting = true;
                } else if (broke) {
                    g_peer_link_broken_at = now_sec();
                    if (!strcmp(kind, "worker") || !strcmp(kind, "stage")) g_worker_connected = false;
                    if (coord_routing) {
                        g_route_reported = true;
                        g_route_complete = false;
                    }
                } else if (coord_routing) {
                    g_route_reported = true;
                    g_route_complete = false;
                }
            }
            if (slot > 0 && serving) {
                pthread_mutex_lock(&g_instance_mu);
                if (g_extra[slot - 1].state == RUN_STARTING) g_extra[slot - 1].state = RUN_READY;
                pthread_mutex_unlock(&g_instance_mu);
                log_line("engine status: rank %d reported %s, marking ready", g_extra[slot - 1].seat, state);
            }
            return;
        }
        pthread_mutex_unlock(&g_engine_status_mu);
        if (coord_at[0]) engine_status_coordinator_note(coord_at);
        if (has_pipe_link) engine_status_pipeline_link_note(pipe_rdma, pipe_cables);
        if (decode_leader) engine_status_decode_leader_note();
        return;
    } else if (!strcmp(type, "balance")) {
        pthread_mutex_unlock(&g_engine_status_mu);
        engine_balance_note(json);
        return;
    } else if (!strcmp(type, "link")) {
        pthread_mutex_unlock(&g_engine_status_mu);
        engine_link_note(json);
        return;
    } else if (!strcmp(type, "memory") || !strcmp(type, "table")) {
        pthread_mutex_unlock(&g_engine_status_mu);
        engine_plan_note(json, type);
        return;
    } else if (!strcmp(type, "stageRates") || !strcmp(type, "coprefill")) {
        pthread_mutex_unlock(&g_engine_status_mu);
        engine_rate_note(json, type);
        return;
    } else if (!strcmp(type, "decodeBatch") || !strcmp(type, "sessionBatch") ||
               !strcmp(type, "sessionTurns")) {
        pthread_mutex_unlock(&g_engine_status_mu);
        engine_batch_note(json, type);
        return;
    } else if (!strcmp(type, "progress")) {
        st->work = work;
        st->prefill_rows = prefill_rows;
        st->decode_tokens = decode_tokens;
        const uint64_t rows = st->prefill_rows, tokens = st->decode_tokens;
        pthread_mutex_unlock(&g_engine_status_mu);
        if (slot == 0) metrics_note_engine_progress(work, rows, tokens);
        return;
    } else if (!strcmp(type, "request")) {
        pthread_mutex_unlock(&g_engine_status_mu);
        metrics_note_engine_record(json);
        return;
    } else if (!strcmp(type, "failed")) {
        snprintf(st->failed_code, sizeof st->failed_code, "%s", code_at);
        snprintf(st->failed_said, sizeof st->failed_said, "%s", said_at);
        st->refused_needs_gib = refused_needs;
        st->refused_allows_gib = refused_allows;
        snprintf(st->state, sizeof st->state, "failed");
        char said[sizeof st->failed_said] = "";
        snprintf(said, sizeof said, "%s", st->failed_said);
        pthread_mutex_unlock(&g_engine_status_mu);
        if (slot == 0 && said[0]) {
            pthread_mutex_lock(&g_instance_mu);
            if (g_instance.state == RUN_STARTING || g_instance.state == RUN_READY)
                snprintf(g_instance.last_error, sizeof g_instance.last_error, "%s", said);
            pthread_mutex_unlock(&g_instance_mu);
        }
        return;
    }
    pthread_mutex_unlock(&g_engine_status_mu);
}

void engine_status_frames(int fd, void (*note)(void *, const char *), void *ctx) {
    uint8_t head[4];
    char *msg = NULL;
    size_t cap = 0;
    while (status_read_exact(fd, head, 4)) {
        const size_t len = ((size_t)head[0] << 24) | ((size_t)head[1] << 16) | ((size_t)head[2] << 8) | head[3];
        if (len == 0 || len > 1u << 20) break;
        if (len + 1 > cap) {
            char *grown = realloc(msg, len + 1);
            if (!grown) break;
            msg = grown;
            cap = len + 1;
        }
        if (!status_read_exact(fd, msg, len)) break;
        msg[len] = '\0';
        note(ctx, msg);
    }
    free(msg);
}

static void instance_status_frame(void *ctx, const char *frame) {
    const status_reader_arg *a = ctx;
    engine_status_note(a->slot, a->fd, frame);
}

static void *engine_status_reader(void *arg) {
    status_reader_arg *mine = arg;
    status_reader_arg ctx = *mine;
    free(mine);
    engine_status_frames(ctx.fd, instance_status_frame, &ctx);
    pthread_mutex_lock(&g_engine_status_mu);
    if (g_engine_status[ctx.slot].fd == ctx.fd) {
        g_engine_status[ctx.slot].fd = -1;
        g_engine_status[ctx.slot].running = false;
    }
    pthread_mutex_unlock(&g_engine_status_mu);
    close(ctx.fd);
    return NULL;
}

int engine_status_attach(int slot) {
    if (!engine_status_wanted() || slot < 0 || slot >= 1 + EXTRA_RANK_MAX) return -1;
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return -1;
    status_reader_arg *arg = malloc(sizeof *arg);
    if (!arg) { close(fds[0]); close(fds[1]); return -1; }
    arg->slot = slot;
    arg->fd = fds[1];
    pthread_mutex_lock(&g_engine_status_mu);
    memset(&g_engine_status[slot], 0, sizeof g_engine_status[slot]);
    g_engine_status[slot].fd = fds[1];
    g_engine_status[slot].running = true;
    pthread_mutex_unlock(&g_engine_status_mu);
    pthread_t thread;
    if (pthread_create(&thread, NULL, engine_status_reader, arg) != 0) {
        pthread_mutex_lock(&g_engine_status_mu);
        if (g_engine_status[slot].fd == fds[1]) {
            g_engine_status[slot].fd = -1;
            g_engine_status[slot].running = false;
        }
        pthread_mutex_unlock(&g_engine_status_mu);
        free(arg);
        close(fds[0]);
        close(fds[1]);
        return -1;
    }
    pthread_detach(thread);
    return fds[0];
}

void engine_status_json(buf *b, int slot) {
    pthread_mutex_lock(&g_engine_status_mu);
    const engine_status *st = &g_engine_status[slot];
    if (!st->seen) {
        pthread_mutex_unlock(&g_engine_status_mu);
        return;
    }
    buf_puts(b, ",\"engine\":{\"kind\":");
    json_escape(b, st->kind);
    buf_puts(b, ",\"state\":");
    json_escape(b, st->state);
    buf_printf(b, ",\"work\":%llu,\"prefillRows\":%llu,\"decodeTokens\":%llu,\"dropped\":%llu,\"seconds\":%.1f",
               (unsigned long long)st->work, (unsigned long long)st->prefill_rows,
               (unsigned long long)st->decode_tokens, (unsigned long long)st->dropped, now_sec() - st->at);
    if (st->failed_code[0]) {
        buf_puts(b, ",\"failed\":{\"code\":");
        json_escape(b, st->failed_code);
        buf_puts(b, ",\"said\":");
        json_escape(b, st->failed_said);
        buf_puts(b, "}");
    }
    buf_puts(b, "}");
    pthread_mutex_unlock(&g_engine_status_mu);
}

void engine_status_mark_stopped(int slot) {
    if (slot < 0 || slot >= 1 + EXTRA_RANK_MAX) return;
    pthread_mutex_lock(&g_engine_status_mu);
    engine_status *st = &g_engine_status[slot];
    if (st->seen && strcmp(st->state, "exited") != 0 && strcmp(st->state, "failed") != 0) {
        snprintf(st->state, sizeof st->state, "exited");
        st->at = now_sec();
    }
    const bool was_running = st->running;
    st->running = false;
    if (was_running && st->fd >= 0) shutdown(st->fd, SHUT_RD);
    pthread_mutex_unlock(&g_engine_status_mu);
}

bool engine_status_leader_finished(int slot) {
    if (slot < 0 || slot >= 1 + EXTRA_RANK_MAX) return false;
    pthread_mutex_lock(&g_engine_status_mu);
    const bool done = g_engine_status[slot].leader_finished;
    pthread_mutex_unlock(&g_engine_status_mu);
    return done;
}

static bool engine_state_fits_run(const char *kind, const char *engine, bool leader_finished, run_state run) {
    if (!engine[0]) return true;
    const bool loading = !strcmp(engine, "loading") || !strcmp(engine, "routing") ||
                         !strcmp(engine, "connecting") || !strcmp(engine, "authenticating") ||
                         !strcmp(engine, "awaiting_ranks") || !strcmp(engine, "binding") ||
                         !strcmp(engine, "dialing") || !strcmp(engine, "linked") ||
                         !strcmp(engine, "bound") || !strcmp(engine, "listening") ||
                         !strcmp(engine, "seated");
    const bool serving = !strcmp(engine, "serving") || !strcmp(engine, "serving_alone");
    const bool ending = !strcmp(engine, "stopping") || !strcmp(engine, "exited") ||
                        !strcmp(engine, "failed") || !strcmp(engine, "leader_finished");
    const bool reconnects = !strcmp(kind, "worker") || !strcmp(kind, "stage") ||
                            !strcmp(kind, "tp-rank") || !strcmp(kind, "tp-worker") || !strcmp(kind, "helper");
    const bool tp_peer = !strcmp(kind, "tp-rank") || !strcmp(kind, "tp-worker");
    const bool peer_done = tp_peer && (!strcmp(engine, "leader_finished") ||
                                       (leader_finished && !strcmp(engine, "exited")));
    switch (run) {
    case RUN_OFF: return true;
    case RUN_STARTING: return loading || serving || peer_done;
    case RUN_READY: return serving || (reconnects && loading) || peer_done;
    case RUN_STOPPING: return serving || ending;
    case RUN_FAILED: return ending || serving;
    }
    return true;
}

static void engine_status_disagree_check(int slot) {
    if (slot != 0) return;
    char engine[32] = "";
    char kind[24] = "";
    char logged[32] = "";
    bool leader_finished = false;
    pthread_mutex_lock(&g_engine_status_mu);
    snprintf(engine, sizeof engine, "%s", g_engine_status[slot].state);
    snprintf(kind, sizeof kind, "%s", g_engine_status[slot].kind);
    snprintf(logged, sizeof logged, "%s", g_engine_status[slot].logged_disagree);
    leader_finished = g_engine_status[slot].leader_finished;
    pthread_mutex_unlock(&g_engine_status_mu);
    if (!engine[0] || strcmp(logged, engine) == 0) return;
    pthread_mutex_lock(&g_instance_mu);
    const run_state run = g_instance.state;
    pthread_mutex_unlock(&g_instance_mu);
    if (engine_state_fits_run(kind, engine, leader_finished, run)) return;
    pthread_mutex_lock(&g_engine_status_mu);
    snprintf(g_engine_status[slot].logged_disagree, sizeof g_engine_status[slot].logged_disagree,
             "%s", engine);
    pthread_mutex_unlock(&g_engine_status_mu);
    log_line("engine status mismatch: supervisor says %s, engine says %s", run_state_name(run), engine);
}

static void engine_status_ready_move(void) {
    if (!engine_status_wanted()) return;
    char engine[32] = "", kind[24] = "";
    pthread_mutex_lock(&g_engine_status_mu);
    snprintf(engine, sizeof engine, "%s", g_engine_status[0].state);
    snprintf(kind, sizeof kind, "%s", g_engine_status[0].kind);
    pthread_mutex_unlock(&g_engine_status_mu);
    const bool ready_word = !strcmp(engine, "serving") || !strcmp(engine, "serving_alone") ||
                            !strcmp(engine, "seated");
    if (!ready_word) return;
    const bool route_done = strcmp(kind, "coordinator") == 0;
    pthread_mutex_lock(&g_instance_mu);
    const bool others = g_expected.count > 0 || g_tp_workers.count > 0;
    const bool mine = g_child_pid > 0 && g_instance.state == RUN_STARTING &&
                      (!others || route_done);
    if (mine) run_move(RUN_READY);
    pthread_mutex_unlock(&g_instance_mu);
    if (mine) log_line("engine status: engine reported %s, marking ready", engine);
}

bool engine_status_says(const char *state) {
    char have[32] = "";
    pthread_mutex_lock(&g_engine_status_mu);
    snprintf(have, sizeof have, "%s", g_engine_status[0].state);
    pthread_mutex_unlock(&g_engine_status_mu);
    return strcmp(have, state) == 0;
}

static const char *gguf_json_shape_name(const gguf_header *g, const char *key, size_t al, bool hy4) {
    if (hy4) return gguf_hy4_shape_name(g, key);
    return strncmp(key, g->arch, al) == 0 && key[al] == '.' ? key + al + 1 : NULL;
}

void gguf_json(buf *b, const gguf_header *g) {
    buf_puts(b, "{\"readable\":");
    buf_puts(b, g->readable ? "true" : "false");
    buf_puts(b, ",\"arch\":");
    if (g->arch[0]) json_escape(b, g->arch); else buf_puts(b, "null");
    buf_puts(b, ",\"name\":");
    if (g->name[0]) json_escape(b, g->name); else buf_puts(b, "null");
    {
        static const char *const keys[] = { "temperature", "top_p", "top_k", "min_p" };
        bool any = false;
        for (int k = 0; k < 4; k++) {
            const char *v = engine_recommended_sampling(g->arch, keys[k]);
            if (!v) continue;
            buf_printf(b, "%s\"%s\":%s", any ? "," : ",\"recommended\":{", keys[k], v);
            any = true;
        }
        if (any) buf_putc_write(b, '}');
    }
    buf_printf(b, ",\"blockCount\":%u,\"contextLength\":%u,\"tensorCount\":%llu,"
                  "\"fileBytes\":%llu,\"residentBytes\":%llu,\"diskOnlyBytes\":%llu,"
                  "\"expertBytes\":%llu,\"expertCount\":%u,\"expertType\":%u",
               g->block_count, g->context_length, (unsigned long long)g->tensor_count,
               (unsigned long long)g->file_bytes,
               (unsigned long long)g->resident_bytes,
               (unsigned long long)g->disk_only_bytes,
               (unsigned long long)g->expert_bytes,
               g->expert_count,
               (unsigned)g->expert_type);
    if (g->parameter_count > 0) {
        buf_printf(b, ",\"parameterCount\":%llu,\"activeParameterCount\":%llu",
                   (unsigned long long)g->parameter_count,
                   (unsigned long long)(g->active_parameter_count > 0
                                        ? g->active_parameter_count : g->parameter_count));
    }
    buf_puts(b, ",\"ds4Family\":");
    buf_puts(b, g->ds4_family ? "true" : "false");
    if (g->ergo_attn_bytes && g->ergo_ffn_dense_bytes && g->ergo_ffn_shared_bytes)
        buf_printf(b, ",\"ergoDenseBytes\":[%llu,%llu,%llu]", (unsigned long long)g->ergo_attn_bytes,
                   (unsigned long long)g->ergo_ffn_dense_bytes, (unsigned long long)g->ergo_ffn_shared_bytes);
    if (g->expert_slot_layers) {
        buf_puts(b, ",\"expertSlotBytes\":[");
        for (uint32_t l = 0; l < g->expert_slot_layers; l++)
            buf_printf(b, l ? ",%llu" : "%llu", (unsigned long long)g->expert_slot_bytes[l]);
        buf_puts(b, "]");
    }
    if (g->expert_resident_layers) {
        buf_puts(b, ",\"expertResidentLayers\":[");
        for (uint32_t l = 0; l < g->expert_resident_layers; l++) {
            if (l) buf_putc_write(b, ',');
            buf_puts(b, g->expert_resident[l] ? "true" : "false");
        }
        buf_puts(b, "]");
    }
    if (g->dflash_rms_epsilon > 0 && g->dflash_rms_epsilon <= 1)
        buf_printf(b, ",\"dflashRmsEpsilon\":%.9g", (double)g->dflash_rms_epsilon);
    if (g->dflash_rope_base > 0 && g->dflash_rope_base <= 3.40282347e38)
        buf_printf(b, ",\"dflashRopeBase\":%.9g", (double)g->dflash_rope_base);
    if (g->dspark_stages) {
        buf_printf(b, ",\"dspark\":{\"stages\":%u,\"block\":%u,\"markov\":%u,\"targets\":%u,\"captureLayers\":[",
                   g->dspark_stages, g->dspark_block, g->dspark_markov, g->dspark_targets);
        for (uint32_t l = 0; l < g->dspark_targets; l++)
            buf_printf(b, l ? ",%u" : "%u", g->dspark_capture[l]);
        buf_puts(b, "]}");
    }
    if (g->data_start > 0 && g->file_bytes > g->data_start) {
        const uint64_t page = (uint64_t)getpagesize();
        const uint64_t pages = g->file_bytes / page + (g->file_bytes % page != 0) - g->data_start / page;
        buf_printf(b, ",\"mappedTensorBytes\":%llu,\"tensorBytes\":%llu",
                   (unsigned long long)(pages * page), (unsigned long long)(g->file_bytes - g->data_start));
    }
    if (g->qwen_output_dims[0])
        buf_printf(b, ",\"qwenDraftHead\":[%u,%llu,%llu,%u]", g->qwen_output_type,
                   (unsigned long long)g->qwen_output_dims[0], (unsigned long long)g->qwen_output_dims[1],
                   g->qwen_base_rows);
    if (g->layers_measured) {
        buf_puts(b, ",\"layerBytes\":[");
        for (uint32_t l = 0; l < g->block_count; l++)
            buf_printf(b, l ? ",%llu" : "%llu", (unsigned long long)g->layer_bytes[l]);
        buf_printf(b, "],\"embedBytes\":%llu,\"headBytes\":%llu",
                   (unsigned long long)g->embed_bytes, (unsigned long long)g->head_bytes);
        if (g->embed_head_overlap_known)
            buf_printf(b, ",\"embedHeadOverlapBytes\":%llu", (unsigned long long)g->embed_head_overlap_bytes);
        buf_puts(b, ",\"layerPayloadMin\":[");
        for (uint32_t l = 0; l < g->block_count; l++)
            buf_printf(b, l ? ",%llu" : "%llu", (unsigned long long)g->layer_payload_min[l]);
        buf_printf(b, "],\"embedPayloadBytes\":%llu,\"headPayloadMin\":%llu",
                   (unsigned long long)g->embed_payload_bytes, (unsigned long long)g->head_payload_min);
    }
    if (g->layers_measured || g->stream_measured) {
        buf_puts(b, ",\"layerNarrowBytes\":[");
        for (uint32_t l = 0; l < g->block_count; l++)
            buf_printf(b, l ? ",%llu" : "%llu", (unsigned long long)g->layer_narrow_bytes[l]);
        buf_putc_write(b, ']');
    }
    if (g->stream_measured) {
        const uint64_t *values[] = {g->layer_stream_bytes, g->layer_expert_bytes};
        const char *keys[] = {"layerStreamBytes", "layerExpertSlotBytes"};
        for (size_t k = 0; k < sizeof(values) / sizeof(*values); k++) {
            buf_printf(b, ",\"%s\":[", keys[k]);
            for (uint32_t l = 0; l < g->block_count; l++)
                buf_printf(b, l ? ",%llu" : "%llu", (unsigned long long)values[k][l]);
            buf_putc_write(b, ']');
        }
        buf_printf(b, ",\"streamEmbedBytes\":%llu,\"streamHeadBytes\":%llu,\"streamNextnBytes\":%llu,\"pageBytes\":%d",
                   (unsigned long long)g->stream_embed_bytes, (unsigned long long)g->stream_head_bytes,
                   (unsigned long long)g->stream_nextn_bytes, getpagesize());
        if (g->stream_tied_head) buf_puts(b, ",\"streamTiedHead\":true");
        buf_puts(b, ",\"streamSharedPages\":[");
        for (uint16_t i = 0; i < g->stream_shared_pages; i++) {
            buf_puts(b, i ? ",[" : "[");
            for (uint8_t j = 0; j < g->stream_shared[i].count; j++)
                buf_printf(b, j ? ",%d" : "%d", (int)g->stream_shared[i].group[j]);
            buf_putc_write(b, ']');
        }
        buf_putc_write(b, ']');
    }
    const size_t al = strlen(g->arch);
    const bool hy4 = gguf_arch_is_hy4(g->arch);
    bool first = true;
    for (uint32_t i = 0; al && i < g->shape_count; i++) {
        const char *k = gguf_json_shape_name(g, g->shape[i].key, al, hy4);
        if (!k) continue;
        buf_puts(b, first ? ",\"shape\":{" : ",");
        first = false;
        json_escape(b, k);
        buf_printf(b, ":%lld", (long long)g->shape[i].value);
    }
    for (uint32_t i = 0; al && i < g->shape_array_count; i++) {
        const char *k = gguf_json_shape_name(g, g->shape_array[i].key, al, hy4);
        if (!k) continue;
        buf_puts(b, first ? ",\"shape\":{" : ",");
        first = false;
        json_escape(b, k);
        buf_puts(b, ":[");
        for (uint32_t c = 0; c < g->shape_array[i].count; c++)
            buf_printf(b, c ? ",%lld" : "%lld", (long long)g->shape_array[i].value[c]);
        buf_puts(b, "]");
    }
    if (!first) buf_printf(b, ",\"tokens\":%llu}", (unsigned long long)g->token_count);
    buf_puts(b, ",\"detail\":");
    if (!g->readable && g->detail[0]) json_escape(b, g->detail); else buf_puts(b, "null");
    buf_puts(b, "}");
}

static void entry_gguf_json(buf *b, const char *path) {
    if (!path || !path[0]) { buf_puts(b, "null"); return; }
    gguf_header *g = calloc(1, sizeof(*g));
    if (!g) { buf_puts(b, "null"); return; }
    char where[MAX_PATH_LEN];
    entry_file_path(path, where, sizeof(where));
    gguf_read_cached(where, g);
    gguf_json(b, g);
    free(g);
}

static bool hy4_dfly_configured(const reg_entry *e) {
    return kv(e, "mtp_model")[0] && engine_setting_on(kv(e, "dflash"));
}

typedef enum { HY4_DFLY_UNAVAILABLE, HY4_DFLY_MISSING, HY4_DFLY_READY } hy4_dfly_state;

static hy4_dfly_state hy4_dfly_read(const reg_entry *e, gguf_header *g, uint32_t layers[2]) {
    if (!hy4_dfly_configured(e)) return HY4_DFLY_UNAVAILABLE;
    char where[MAX_PATH_LEN];
    entry_file_path(kv(e, "mtp_model"), where, sizeof(where));
    struct stat st;
    if (stat(where, &st) != 0) {
        if (errno == ENOENT && lstat(where, &st) != 0 && errno == ENOENT) return HY4_DFLY_MISSING;
        return HY4_DFLY_UNAVAILABLE;
    }
    if (!S_ISREG(st.st_mode)) return HY4_DFLY_UNAVAILABLE;
    gguf_read_cached(where, g);
    if (!g->readable || strcmp(g->arch, "dfly2") != 0) return HY4_DFLY_UNAVAILABLE;
    layers[0] = layers[1] = g->shape_array_count;
    for (uint32_t i = 0; i < g->shape_array_count; i++) {
        const char *k = g->shape_array[i].key;
        if (!strcmp(k, "dfly2.target_index_layers")) layers[0] = i;
        if (!strcmp(k, "dfly2.target_kv_layers")) layers[1] = i;
    }
    return layers[0] < g->shape_array_count && layers[1] < g->shape_array_count
        ? HY4_DFLY_READY : HY4_DFLY_UNAVAILABLE;
}

static void hy4_dfly_json(buf *b, const gguf_header *g, const uint32_t layers[2]) {
    static const char *const keys[] = { "target_index_layers", "target_kv_layers" };
    buf_printf(b, ",\"dflyDraft\":{\"fileBytes\":%llu", (unsigned long long)g->file_bytes);
    for (int i = 0; i < 2; i++) {
        buf_printf(b, ",\"%s\":[", keys[i]);
        for (uint32_t j = 0; j < g->shape_array[layers[i]].count; j++)
            buf_printf(b, j ? ",%lld" : "%lld", (long long)g->shape_array[layers[i]].value[j]);
        buf_puts(b, "]");
    }
    buf_puts(b, "}");
}

static bool split_shard_name(const char *name) {
    const char *p = strstr(name, "-of-");
    if (!p || p - name < 5) return false;
    for (int i = 1; i <= 5; i++)
        if (p[-i] < '0' || p[-i] > '9') return false;
    return p[4] >= '0' && p[4] <= '9';
}

static bool tombstone_has_file(const registry *gone, const char *file) {
    if (!gone || !file || !file[0]) return false;
    for (int i = 0; i < gone->count; i++) {
        const char *f = registry_value(&gone->entries[i], "file");
        if (f[0] && strcmp(f, file) == 0) return true;
    }
    return false;
}

int default_context_for_gguf(const gguf_header *g) {
    int ctx = (g && g->context_length > 0) ? (int)g->context_length : SUP_DEFAULT_CONTEXT;
    const int cap = (g && strcmp(g->arch, "muse-spark") == 0) ? 131072 : 262144;
    return ctx > cap ? cap : ctx;
}

void registry_auto_register(void) {
    if (!g_cfg.allow_control || !g_cfg.models_dir[0]) return;
    struct stat reg_st;
    if (stat(g_cfg.registry, &reg_st) == 0 && reg_st.st_size > 0) return;
    struct stat dir_st;
    if (stat(g_cfg.models_dir, &dir_st) != 0) return;

    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static time_t last_mtime = 0;
    static double last_check = 0;
    const double now = now_sec();
    pthread_mutex_lock(&mu);
    const bool skip = last_mtime == dir_st.st_mtime && last_check > 0 && (now - last_check) < 15.0;
    if (!skip) {
        last_mtime = dir_st.st_mtime;
        last_check = now;
    }
    pthread_mutex_unlock(&mu);
    if (skip) return;

    char *names[SCAN_MAX];
    int count = 0;
    DIR *d = opendir(g_cfg.models_dir);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        const char *dot = strrchr(ent->d_name, '.');
        if (!dot || strcasecmp(dot, ".gguf") != 0) continue;
        if (split_shard_name(ent->d_name)) continue;
        if (count >= SCAN_MAX) break;
        names[count] = strdup(ent->d_name);
        if (names[count]) count++;
    }
    closedir(d);
    if (count == 0) return;
    qsort(names, (size_t)count, sizeof(char *), name_cmp);

    pthread_mutex_lock(&g_sync_mu);
    registry reg, gone;
    const bool reg_ok = registry_load(&reg, g_cfg.registry);
    char rpath[MAX_PATH_LEN];
    removed_path(rpath, sizeof(rpath));
    registry_load(&gone, rpath);
    gguf_header *g = calloc(1, sizeof(*g));

    if (reg_ok && g) {
        for (int i = 0; i < count; i++) {
            char path[MAX_PATH_LEN];
            path_join(path, sizeof(path), g_cfg.models_dir, names[i]);
            struct stat st;
            if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) continue;
            if (slice_present(path)) continue;

            bool claimed = false;
            for (int e = 0; e < reg.count && !claimed; e++) {
                const char *m = kv(&reg.entries[e], "model");
                if (m[0] && strcmp(base_name(m), names[i]) == 0) claimed = true;
            }
            if (claimed) continue;

            char id[MAX_PATH_LEN];
            snprintf(id, sizeof(id), "%s", names[i]);
            char *dot = strrchr(id, '.');
            if (dot) *dot = '\0';
            if (!id[0] || registry_get(&reg, id) != NULL) continue;
            if (registry_get(&gone, id) != NULL || tombstone_has_file(&gone, names[i])) continue;

            memset(g, 0, sizeof(*g));
            gguf_read_cached(path, g);
            if (!g->readable || !g->ds4_family) continue;

            char ctx_text[32];
            snprintf(ctx_text, sizeof(ctx_text), "%d", default_context_for_gguf(g));
            reg_pair p_ctx = {(char *)"ctx", ctx_text, NULL};
            reg_pair p_model = {(char *)"model", path, &p_ctx};
            if (registry_put(g_cfg.registry, id, &p_model)) {
                log_line("registry: %s auto-registered from %s", id, names[i]);
                registry_free(&reg);
                registry_load(&reg, g_cfg.registry);
            }
        }
    }

    free(g);
    registry_free(&gone);
    registry_free(&reg);
    pthread_mutex_unlock(&g_sync_mu);
    for (int i = 0; i < count; i++) free(names[i]);
}

void registry_default_drafts(void) {
    registry reg;
    if (!registry_load(&reg, g_cfg.registry)) return;
    gguf_header *gh = calloc(1, sizeof(*gh));
    if (!gh) { registry_free(&reg); return; }
    for (int i = 0; i < reg.count; i++) {
        const reg_entry *e = &reg.entries[i];
        const char *model = registry_value(e, "model");
        if (!model[0]) continue;
        const char *mtp_v = registry_value(e, "mtp");
        const char *mtp_model_v = registry_value(e, "mtp_model");
        const bool dflash_key = registry_value(e, "dflash")[0] != '\0';
        gguf_read_cached(model, gh);
        const bool v41_text = gh->readable && strcmp(gh->arch, "deepseek41") == 0;
        const bool ergo_text = gh->readable && strcmp(gh->arch, "ergo") == 0;
        const bool dspark_arch = gh->readable && (strcmp(gh->arch, "deepseek4") == 0 || ergo_text);
        const bool ds4_text = gh->readable && (strcmp(gh->arch, "deepseek4") == 0 || v41_text);
        const bool glm_text = gh->readable && (strcmp(gh->arch, "glm5-next") == 0 ||
                                               strcmp(gh->arch, "glm-dsa") == 0);
        const bool dflash_arch = glm_text || v41_text ||
            (gh->readable && (strcmp(gh->arch, "muse-spark") == 0 || gguf_arch_is_hy4(gh->arch)));
        const bool mistral5_text = gh->readable && strcmp(gh->arch, "mistral5") == 0;
        const bool mtp_arch = glm_text || mistral5_text || (gh->readable && strcmp(gh->arch, "qwen4exp") == 0);
        const bool names_dflash = mtp_model_v[0] && engine_names_dflash_file(mtp_model_v);
        const bool dflash_misplaced = names_dflash && gh->readable &&
                                      (!dflash_arch || !engine_dflash_file_fits(mtp_model_v, gh->arch));
        const bool dflash_unswitched = names_dflash && !dflash_key && !dflash_misplaced;
        const bool mtp_misplaced = strcmp(mtp_v, "true") == 0 && gh->readable && !mtp_arch && !ds4_text &&
                                   !mistral5_text && (!mtp_model_v[0] || names_dflash);
        const bool names_dspark = mtp_model_v[0] && engine_names_dspark_file(mtp_model_v);
        const char *dspark_v = registry_value(e, "dspark");
        const bool dspark_off = dspark_v[0] && !engine_setting_on(dspark_v);
        const bool dspark_misplaced = (names_dspark || dspark_v[0] != '\0') &&
            gh->readable && !dspark_arch;
        const bool dspark_unswitched =
            !dflash_unswitched && names_dspark && !dspark_misplaced &&
            dspark_v[0] == '\0';
        const bool dspark_replace = dflash_misplaced && dspark_arch && !dspark_off;
        char *dflash = NULL;
        const bool dspark_keep_off = dspark_misplaced && v41_text && dspark_off && !dflash_key;
        const bool can_attach_dflash =
            !dflash_unswitched && !dspark_keep_off && (!dspark_v[0] || dspark_misplaced) &&
            (!mtp_v[0] || strcmp(mtp_v, "true") == 0) &&
            (((!mtp_model_v[0] || (dspark_misplaced && names_dspark)) && !dflash_key) ||
             (dflash_misplaced && (!dflash_key || engine_setting_on(registry_value(e, "dflash")))));
        if (can_attach_dflash && dflash_arch)
            dflash = dflash_beside(model, gh->arch);
        if (!dflash && !dflash_unswitched && !dspark_unswitched && !dspark_misplaced &&
            !dflash_misplaced && !mtp_misplaced &&
            (mtp_v[0] || mtp_model_v[0] ||
             dspark_v[0] || (dflash_key && (dflash_arch || !mtp_arch))))
            continue;
        char *support = (dflash || dflash_unswitched || dspark_unswitched ||
                         dspark_misplaced || (dflash_misplaced && !dspark_replace) ||
                         !dspark_arch) ? NULL :
                        dspark_beside(model, gh->arch);
        const char *self = strrchr(model, '/');
        self = self ? self + 1 : model;
        (void)self;
        const bool builtin_draft = !support && !dflash && !dflash_unswitched &&
            !dspark_unswitched && !dspark_misplaced && mtp_arch;
        if (!support && !builtin_draft && !dflash && !dflash_unswitched &&
            !dspark_unswitched && !dspark_misplaced && !dflash_misplaced && !mtp_misplaced) continue;
        reg_pair head = {NULL, NULL, NULL};
        reg_pair *tail = &head;
        const bool dflash_keep_off = dflash_misplaced && dflash_arch && dflash_key &&
                                     !engine_setting_on(registry_value(e, "dflash"));
        for (const reg_pair *p = e->pairs; p; p = p->next) {
            if (!p->key || !p->key[0]) continue;
            if (dspark_unswitched && strcmp(p->key, "dspark") == 0) continue;
            if (dflash_unswitched && strcmp(p->key, "dflash") == 0) continue;
            if (dspark_misplaced && (strcmp(p->key, "dspark") == 0 ||
                                     (names_dspark && strcmp(p->key, "mtp_model") == 0))) continue;
            if (dflash_misplaced && (strcmp(p->key, "mtp_model") == 0 ||
                                     (!dflash_keep_off && strcmp(p->key, "dflash") == 0) ||
                                     (dspark_replace && strcmp(p->key, "dspark") == 0))) continue;
            if (mtp_misplaced && strcmp(p->key, "mtp") == 0) continue;
            reg_pair *np = calloc(1, sizeof(*np));
            if (!np) continue;
            np->key = (char *)p->key;
            np->value = p->value;
            tail->next = np;
            tail = np;
        }
        const char *add_keys[3]; const char *add_vals[3]; int n_add = 0;
        if (dflash) {
            add_keys[n_add] = "mtp_model"; add_vals[n_add++] = dflash;
            add_keys[n_add] = "dflash";    add_vals[n_add++] = "true";
            if (!mtp_v[0] && mtp_arch) { add_keys[n_add] = "mtp"; add_vals[n_add++] = "true"; }
        } else if (dspark_keep_off) {
            add_keys[n_add] = "dflash"; add_vals[n_add++] = "false";
        } else if (dflash_unswitched) {
            add_keys[n_add] = "dflash"; add_vals[n_add++] = "true";
        } else if (dspark_unswitched) {
            add_keys[n_add] = "dspark"; add_vals[n_add++] = "true";
        } else if (support) {
            add_keys[n_add] = "mtp_model"; add_vals[n_add++] = support;
            add_keys[n_add] = "dspark";    add_vals[n_add++] = "true";
        } else if (dspark_misplaced || dflash_misplaced || mtp_misplaced) {
        } else {
            add_keys[n_add] = "mtp"; add_vals[n_add++] = "true";
        }
        for (int k = 0; k < n_add; k++) {
            reg_pair *added = calloc(1, sizeof(*added));
            if (!added) continue;
            added->key = (char *)add_keys[k]; added->value = (char *)add_vals[k];
            tail->next = added; tail = added;
        }
        registry_put(g_cfg.registry, e->id, head.next);
        for (reg_pair *p = head.next; p;) { reg_pair *n = p->next; free(p); p = n; }
        free(support);
        free(dflash);
    }
    free(gh);
    registry_free(&reg);
}

static bool catalog_item_weights_here(const catalog_item *it, const registry *reg,
                                      slice_manifest *sm, long long *bytes_out) {
    if (bytes_out) *bytes_out = 0;
    if (!it || !it->model[0]) return false;
    char path[MAX_PATH_LEN];
    path_join(path, sizeof(path), g_cfg.models_dir, it->model);
    struct stat st;
    if (stat(path, &st) != 0) return false;
    if (!slice_present(path)) {
        if (bytes_out) *bytes_out = (long long)st.st_size;
        return true;
    }
    if (!split_slice_incomplete(path) && sm && slice_load(path, sm) &&
        slice_identity_is_content(sm->identity)) {
        bool has_data = false, has_staging = false;
        for (int r = 0; r < sm->count; r++) {
            if (strcmp(sm->r[r].label, "staging") == 0) has_staging = true;
            else if (strcmp(sm->r[r].label, "header") != 0) has_data = true;
        }
        bool reg_match = false;
        const char *bn = base_name(path);
        for (int ri = 0; reg && ri < reg->count && !reg_match; ri++) {
            const char *mp = kv(&reg->entries[ri], "model");
            if (mp[0] && (strcmp(mp, path) == 0 || strcmp(base_name(mp), bn) == 0))
                reg_match = true;
        }
        if (has_data && !has_staging && reg_match) {
            if (bytes_out) *bytes_out = (long long)st.st_size;
            return true;
        }
    }
    return false;
}

typedef struct {
    bool available;
    char state[16];
    char target_id[128];
    char current_file[256];
    long long current_bytes;
    bool current_sliced;
    bool current_on_peer;
    char new_file[256];
    long long new_bytes;
    long long join_bytes;
    long long free_bytes;
    long long need_bytes;
    char space_mode[24];
    bool companion_update;
    bool support_update;
} catalog_update_info;

static bool catalog_update_detect(const catalog_item *it, const catalog_item *items, int count,
                                  const registry *reg, const reg_entry *entry,
                                  slice_manifest *sm, catalog_update_info *out) {
    memset(out, 0, sizeof(*out));
    if (!it || !it->runnable || !it->model[0]) return false;
    char retired[16][256];
    const int n_ret = package_replaces_for(it->id, "model", retired, 16);
    if (n_ret <= 0) return false;

    const reg_entry *e = entry ? entry : (reg ? registry_get(reg, it->id) : NULL);
    const char *new_base = base_name(it->model);
    const bool new_here = catalog_item_weights_here(it, reg, sm, NULL);

    if (e) {
        const char *em = base_name(kv(e, "model"));
        if (em[0] && strcmp(em, new_base) == 0 && new_here) return false;
    }

    char cur_file[256] = "";
    long long cur_bytes = 0;
    bool cur_sliced = false;
    bool cur_peer = false;
    bool found_old = false;

    if (e && kv(e, "model")[0] && package_replaces_file(it->id, "model", kv(e, "model"))) {
        snprintf(cur_file, sizeof(cur_file), "%s", base_name(kv(e, "model")));
        char where[MAX_PATH_LEN];
        entry_file_path(kv(e, "model"), where, sizeof(where));
        struct stat st;
        if (stat(where, &st) == 0) {
            if (slice_present(where)) {
                cur_sliced = true;
                cur_bytes = (long long)st.st_blocks * 512LL;
            } else {
                cur_bytes = (long long)st.st_size;
            }
        } else {
            cur_peer = peers_hold_model_whole(e->id);
        }
        found_old = true;
    } else if (!entry) {
        for (int ri = 0; reg && ri < reg->count && !found_old; ri++) {
            const reg_entry *re = &reg->entries[ri];
            if (blend_entry_p(re)) continue;
            const char *rm = kv(re, "model");
            if (!rm[0] || !package_replaces_file(it->id, "model", rm)) continue;
            snprintf(cur_file, sizeof(cur_file), "%s", base_name(rm));
            char where[MAX_PATH_LEN];
            entry_file_path(rm, where, sizeof(where));
            struct stat st;
            if (stat(where, &st) == 0) {
                if (slice_present(where)) {
                    cur_sliced = true;
                    cur_bytes = (long long)st.st_blocks * 512LL;
                } else {
                    cur_bytes = (long long)st.st_size;
                }
            } else {
                cur_peer = peers_hold_model_whole(re->id);
            }
            e = re;
            found_old = true;
        }
        for (int k = 0; k < n_ret && !found_old && !new_here; k++) {
            char where[MAX_PATH_LEN];
            path_join(where, sizeof(where), g_cfg.models_dir, retired[k]);
            struct stat st;
            if (stat(where, &st) != 0) continue;
            snprintf(cur_file, sizeof(cur_file), "%s", retired[k]);
            if (slice_present(where)) {
                cur_sliced = true;
                cur_bytes = (long long)st.st_blocks * 512LL;
            } else {
                cur_bytes = (long long)st.st_size;
            }
            found_old = true;
        }
    }
    if (!found_old) return false;

    const package_meta *meta = package_for(it->id);
    const catalog_item *companion = meta && meta->companion[0] ? catalog_find(items, count, meta->companion) : NULL;
    const catalog_item *support = meta && meta->support[0] ? catalog_find(items, count, meta->support) : NULL;
    const catalog_item *beside[] = { companion, support };

    const bool companion_update = e && companion && companion->model[0] && kv(e, "vision")[0] &&
        strcmp(base_name(kv(e, "vision")), base_name(companion->model)) != 0 &&
        package_replaces_file(it->id, "vision", kv(e, "vision"));
    const bool support_update = e && support && support->model[0] && kv(e, "mtp_model")[0] &&
        strcmp(base_name(kv(e, "mtp_model")), base_name(support->model)) != 0 &&
        package_replaces_file(it->id, "support", kv(e, "mtp_model"));
    bool side_missing = false;
    if (companion_update && companion && companion->model[0]) {
        char cp[MAX_PATH_LEN];
        struct stat cst;
        path_join(cp, sizeof(cp), g_cfg.models_dir, companion->model);
        if (stat(cp, &cst) != 0) side_missing = true;
    }
    if (support_update && support && support->model[0]) {
        char sp[MAX_PATH_LEN];
        struct stat sst;
        path_join(sp, sizeof(sp), g_cfg.models_dir, support->model);
        if (stat(sp, &sst) != 0) side_missing = true;
    }
    const bool can_switch = new_here && !side_missing;

    long long new_bytes = 0;
    long long join_bytes = 0;
    if (!new_here) {
        new_bytes = (meta && meta->file_gib > 0.0)
            ? (long long)(meta->file_gib * 1073741824.0) : human_bytes(it->size);
        join_bytes = (meta && meta->join_gib > 0.0)
            ? (long long)(meta->join_gib * 1073741824.0) : 0;
    }
    for (int p = 0; p < 2; p++) {
        if (!beside[p] || !beside[p]->model[0]) continue;
        char extra[MAX_PATH_LEN];
        path_join(extra, sizeof(extra), g_cfg.models_dir, beside[p]->model);
        struct stat st;
        if (stat(extra, &st) != 0) new_bytes += human_bytes(beside[p]->size);
    }

    bool synthetic = false;
    const unsigned long long raw_free = models_disk_free_here(&synthetic);
    const unsigned long long floor_b = models_disk_floor_here(synthetic);
    const long long free_bytes = raw_free > floor_b ? (long long)(raw_free - floor_b) : 0;
    const long long need_bytes = new_bytes + join_bytes;

    out->available = true;
    snprintf(out->state, sizeof(out->state), "%s", can_switch ? "switch" : "download");
    snprintf(out->target_id, sizeof(out->target_id), "%s", it->id);
    snprintf(out->current_file, sizeof(out->current_file), "%s", cur_file);
    out->current_bytes = cur_bytes;
    out->current_sliced = cur_sliced;
    out->current_on_peer = cur_peer;
    snprintf(out->new_file, sizeof(out->new_file), "%s", new_base);
    out->new_bytes = new_bytes;
    out->join_bytes = join_bytes;
    out->free_bytes = free_bytes;
    out->need_bytes = need_bytes;
    if (can_switch) {
        snprintf(out->space_mode, sizeof(out->space_mode), "alongside");
    } else if (free_bytes >= need_bytes) {
        snprintf(out->space_mode, sizeof(out->space_mode), "alongside");
    } else if (cur_bytes > 0 && free_bytes + cur_bytes >= need_bytes) {
        snprintf(out->space_mode, sizeof(out->space_mode), "replace_first");
    } else {
        snprintf(out->space_mode, sizeof(out->space_mode), "insufficient");
    }
    out->companion_update = companion_update;
    out->support_update = support_update;
    return true;
}

static void catalog_update_json(buf *b, const catalog_update_info *u) {
    if (!u || !u->available) return;
    buf_puts(b, ",\"updateAvailable\":{\"state\":");
    json_escape(b, u->state);
    buf_puts(b, ",\"targetId\":");
    json_escape(b, u->target_id);
    buf_puts(b, ",\"currentFile\":");
    json_escape(b, u->current_file);
    buf_printf(b, ",\"currentBytes\":%lld,\"currentSliced\":%s,\"currentOnPeer\":%s",
               u->current_bytes,
               u->current_sliced ? "true" : "false",
               u->current_on_peer ? "true" : "false");
    buf_puts(b, ",\"newFile\":");
    json_escape(b, u->new_file);
    buf_printf(b, ",\"newBytes\":%lld,\"joinBytes\":%lld,\"freeBytes\":%lld,\"needBytes\":%lld",
               u->new_bytes, u->join_bytes, u->free_bytes, u->need_bytes);
    buf_puts(b, ",\"spaceMode\":");
    json_escape(b, u->space_mode);
    buf_printf(b, ",\"companionUpdate\":%s,\"supportUpdate\":%s}",
               u->companion_update ? "true" : "false",
               u->support_update ? "true" : "false");
}

void payload_models(buf *b) {
    registry_default_drafts();
    registry_default_vision();
    registry reg;
    registry_load(&reg, g_cfg.registry);
    gguf_header *g = calloc(1, sizeof(*g));
    slice_manifest *sm = NULL;
    const bool keyed = here_keyed();
    buf_puts(b, "{\"models\":[");
    for (int i = 0; i < reg.count; i++) {
        const reg_entry *e = &reg.entries[i];
        if (i) buf_puts(b, ",");
        if (blend_entry_p(e)) {
            blend_entry_json(b, e, &reg);
            continue;
        }
        const char *model = kv(e, "model");
        buf_puts(b, "{\"id\":");
        json_escape(b, e->id ? e->id : "");
        buf_puts(b, ",\"model\":");
        json_escape(b, model);
        {
            const int declared = atoi(kv(e, "ctx"));
            buf_printf(b, ",\"ctx\":%d", declared > 0 ? declared : SUP_DEFAULT_CONTEXT);
        }
        pthread_mutex_lock(&g_instance_mu);
        const bool running = e->id && g_instance.model_id[0] &&
                             strcmp(e->id, g_instance.model_id) == 0 &&
                             g_instance.state != RUN_OFF &&
                             g_instance.state != RUN_FAILED;
        pthread_mutex_unlock(&g_instance_mu);
        buf_printf(b, ",\"running\":%s", running ? "true" : "false");
        if (e->id) stage_rate_json(b, e->id);
        for (int k = 2; k < SETTING_COUNT; k++) {
            const setting_def *d = &g_settings[k];
            const char *v = registry_value(e, d->key);
            if (!v[0]) continue;
            char num[64];
            if (d->kind == SET_SAMPLING || d->kind == SET_SAMPLING_COUNT) {
                sampling_canonical(v, d->kind == SET_SAMPLING_COUNT, num, sizeof(num));
                if (!num[0]) continue;
                v = num;
            }
            buf_printf(b, ",\"%s\":", d->body);
            if (d->kind == SET_BOOL) buf_puts(b, setting_is_off(v) ? "false" : "true");
            else if (d->kind == SET_NUM || d->kind == SET_TTL) buf_printf(b, "%d", atoi(v));
            else if (d->kind == SET_SAMPLING || d->kind == SET_SAMPLING_COUNT)
                buf_puts(b, v);
            else json_escape(b, v);
        }
        entry_file files[8];
        const int file_count = entry_files(&reg, e, files, 8);
        buf_puts(b, ",\"files\":[");
        for (int j = 0; j < file_count; j++) {
            if (j) buf_puts(b, ",");
            buf_puts(b, "{\"name\":");
            json_escape(b, files[j].name);
            buf_printf(b, ",\"bytes\":%lld,\"removable\":%s", files[j].bytes,
                       files[j].removable ? "true" : "false");
            if (files[j].why[0]) {
                buf_puts(b, ",\"why\":");
                json_escape(b, files[j].why);
            }
            buf_puts(b, "}");
        }
        buf_puts(b, "]");
        char where[MAX_PATH_LEN];
        struct stat st;
        entry_file_path(model, where, sizeof(where));
        const bool here = model[0] && stat(where, &st) == 0;
        const bool sliced_raw = here && slice_present(where);
        const bool sliced = sliced_raw && !split_slice_incomplete(where);
        buf_printf(b, ",\"onDisk\":%s", here && !sliced_raw ? "true" : "false");
        if (sliced) {
            buf_printf(b, ",\"sliced\":true,\"sliceBytes\":%lld", (long long)st.st_blocks * 512LL);
            if (!sm) sm = calloc(1, sizeof(*sm));
            if (sm && slice_load(where, sm)) {
                buf_printf(b, ",\"slicePinned\":%s", slice_identity_is_content(sm->identity) ? "true" : "false");
                buf sl = {0};
                slice_layers_text(sm, &sl);
                if (sl.ptr && sl.ptr[0]) {
                    buf_puts(b, ",\"sliceLayers\":");
                    json_escape(b, sl.ptr);
                }
                buf_free(&sl);
            }
        }
        registry_conflicts_json(b, e);
        if (kv(e, "name")[0]) {
            buf_puts(b, ",\"name\":");
            json_escape(b, kv(e, "name"));
        }
        if (kv(e, "title")[0]) {
            buf_puts(b, ",\"title\":");
            json_escape(b, kv(e, "title"));
        }
        {
            char arch[64] = "";
            if (here && g) {
                gguf_read_cached(where, g);
                snprintf(arch, sizeof(arch), "%s", g->arch);
                buf_puts(b, ",\"gguf\":");
                gguf_json(b, g);
            }
            uint32_t layers[2];
            const bool can_dfly = g && (!here || gguf_arch_is_hy4(arch) || strcmp(arch, "glm5-next") == 0);
            const hy4_dfly_state local_dfly = can_dfly ? hy4_dfly_read(e, g, layers) : HY4_DFLY_UNAVAILABLE;
            char *theirs = NULL, *dfly = NULL;
            here_holders_json(b, e->id, here ? NULL : &theirs, e, local_dfly == HY4_DFLY_MISSING ? &dfly : NULL, keyed);
            if (!here) {
                buf_puts(b, ",\"gguf\":");
                if (theirs) {
                    buf_puts(b, theirs);
                    json_top_field(theirs, "arch", arch, sizeof(arch));
                } else entry_gguf_json(b, model);
            }
            buf_printf(b, ",\"streamsOffered\":%s,\"pipelineStreamsOffered\":%s",
                       planner_streams_offered(arch) ? "true" : "false",
                       planner_pipeline_streams_offered(arch) ? "true" : "false");
            if (gguf_arch_is_hy4(arch) || strcmp(arch, "glm5-next") == 0) {
                if (local_dfly == HY4_DFLY_READY) hy4_dfly_json(b, g, layers);
                else if (dfly) {
                    buf_puts(b, ",\"dflyDraft\":");
                    buf_puts(b, dfly);
                }
            }
            free(dfly);
            free(theirs);
        }
        if (kv(e, "mtp_model")[0]) {
            buf_puts(b, ",\"drafterGguf\":");
            entry_gguf_json(b, kv(e, "mtp_model"));
        }
        if (kv(e, "vision")[0]) {
            buf_puts(b, ",\"visionGguf\":");
            entry_gguf_json(b, kv(e, "vision"));
        }
        {
            char target_id[128] = "";
            if (model[0] && package_replaced_by("model", model, target_id, sizeof(target_id)) && target_id[0]) {
                int cat_count = 0;
                const catalog_item *cat_items = catalog_lock(&cat_count);
                const catalog_item *cat_it = catalog_find(cat_items, cat_count, target_id);
                if (cat_it) {
                    if (!sm) sm = calloc(1, sizeof(*sm));
                    catalog_update_info upd;
                    if (catalog_update_detect(cat_it, cat_items, cat_count, &reg, e, sm, &upd))
                        catalog_update_json(b, &upd);
                }
                catalog_unlock();
            }
        }
        buf_puts(b, "}");
    }
    buf_puts(b, "],\"registryPath\":");
    json_escape(b, g_cfg.registry);
    buf_puts(b, ",\"modelsDir\":");
    json_escape(b, g_cfg.models_dir);
    buf_puts(b, ",\"canControl\":");
    buf_puts(b, g_cfg.allow_control ? "true" : "false");
    buf_puts(b, ",\"canAdd\":true,\"canDownload\":");
    buf_puts(b, g_cfg.downloader[0] ? "true" : "false");
    buf_puts(b, "}");
    free(sm);
    free(g);
    registry_free(&reg);
}

void payload_scan(buf *b) {
    char *names[SCAN_MAX];
    int count = 0;
    bool more = false;
    DIR *d = opendir(g_cfg.models_dir);
    if (d) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            const char *dot = strrchr(ent->d_name, '.');
            if (!dot || strcasecmp(dot, ".gguf") != 0) continue;
            if (count >= SCAN_MAX) {
                more = true;
                continue;
            }
            names[count] = strdup(ent->d_name);
            if (names[count]) count++;
        }
        closedir(d);
    }
    qsort(names, (size_t)count, sizeof(char *), name_cmp);

    registry reg;
    registry_load(&reg, g_cfg.registry);

    buf_puts(b, "{\"modelsDir\":");
    json_escape(b, g_cfg.models_dir);
    buf_printf(b, ",\"limit\":%d,\"truncated\":%s,\"files\":[", SCAN_MAX,
               more ? "true" : "false");
    bool first = true;
    for (int i = 0; i < count; i++) {
        char path[MAX_PATH_LEN];
        path_join(path, sizeof(path), g_cfg.models_dir, names[i]);
        struct stat st;
        if (stat(path, &st) != 0) continue;
        gguf_header g;
        gguf_read_cached(path, &g);
        const char *registered = NULL;
        for (int e = 0; e < reg.count; e++)
            if (strcmp(kv(&reg.entries[e], "model"), path) == 0)
                registered = reg.entries[e].id;
        if (!first) buf_puts(b, ",");
        first = false;
        buf_puts(b, "{\"file\":");
        json_escape(b, names[i]);
        buf_printf(b, ",\"bytes\":%lld,\"modifiedAt\":%lld,\"registeredId\":",
                   (long long)st.st_size, (long long)st.st_mtime);
        if (registered) json_escape(b, registered); else buf_puts(b, "null");
        {
            char rep_id[128] = "";
            if (package_replaced_by("model", names[i], rep_id, sizeof(rep_id)) && rep_id[0]) {
                buf_puts(b, ",\"replacedBy\":");
                json_escape(b, rep_id);
            }
        }
        buf_puts(b, ",\"gguf\":");
        gguf_json(b, &g);
        buf_puts(b, "}");
    }
    buf_puts(b, "]}");
    for (int i = 0; i < count; i++) free(names[i]);
    registry_free(&reg);
}

static void registry_default_vision(void) {
    registry reg;
    if (!registry_load(&reg, g_cfg.registry)) return;
    int count = 0;
    const catalog_item *items = catalog_lock_with_parked(&count);
    vision_candidate *candidates = NULL;
    int candidates_count = -1;
    for (int i = 0; i < reg.count; i++) {
        const reg_entry *e = &reg.entries[i];
        const char *model = registry_value(e, "model");
        if (!model[0]) continue;
        if (registry_value(e, "vision")[0]) continue;
        const char *self = strrchr(model, '/');
        self = self ? self + 1 : model;
        char *vision = NULL;
        for (int c = 0; c < count && !vision; c++) {
            const package_meta *meta = package_for(items[c].id);
            if (!meta || !meta->companion[0]) continue;
            const char *chself = strrchr(items[c].model, '/');
            chself = chself ? chself + 1 : items[c].model;
            if (strcmp(chself, self) != 0) continue;
            const catalog_item *comp = catalog_find(items, count, meta->companion);
            if (!comp || !comp->model[0]) continue;
            const char *cself = strrchr(comp->model, '/');
            cself = cself ? cself + 1 : comp->model;
            char path[MAX_PATH_LEN];
            path_join(path, sizeof(path), g_cfg.models_dir, cself);
            struct stat st;
            if (stat(path, &st) != 0) continue;
            vision = strdup(cself);
        }
        if (!vision) {
            if (candidates_count < 0) candidates_count = vision_candidates_read(&candidates);
            vision = vision_by_header(model, candidates, candidates_count);
        }
        if (!vision) continue;
        if (!header_admits_vision(model)) { free(vision); continue; }
        reg_pair head = {NULL, NULL, NULL};
        reg_pair *tail = &head;
        for (const reg_pair *p = e->pairs; p; p = p->next) {
            if (!p->key || !p->key[0]) continue;
            reg_pair *np = calloc(1, sizeof(*np));
            if (!np) continue;
            np->key = (char *)p->key;
            np->value = p->value;
            tail->next = np;
            tail = np;
        }
        reg_pair *added = calloc(1, sizeof(*added));
        if (added) {
            added->key = (char *)"vision";
            added->value = vision;
            tail->next = added;
        }
        registry_put(g_cfg.registry, e->id, head.next);
        for (reg_pair *p = head.next; p;) { reg_pair *n = p->next; free(p); p = n; }
        free(vision);
    }
    free(candidates);
    catalog_unlock();
    registry_free(&reg);
}

void payload_catalog(buf *b) {
    if (!g_cfg.downloader[0]) {
        buf_puts(b, "{\"canDownload\":false,\"items\":[],\"error\":\"no downloader\"}");
        return;
    }
    char token[512] = "";
    buf_printf(b, "{\"canDownload\":true,\"hfToken\":%s,\"downloader\":",
               hf_token_read(token, sizeof(token)) ? "true" : "false");
    json_escape(b, g_cfg.downloader);
    buf_puts(b, ",\"directory\":"); json_escape(b, g_cfg.models_dir);
    buf_puts(b, ",\"error\":null,\"items\":[");
    registry reg;
    registry_load(&reg, g_cfg.registry);
    slice_manifest *sm = calloc(1, sizeof(*sm));
    int count = 0;
    const catalog_item *items = catalog_lock(&count);
    for (int i = 0; i < count; i++) {
        const catalog_item *it = &items[i];
        const package_meta *meta = package_for(it->id);
        const catalog_item *companion = meta && meta->companion[0] ? catalog_find(items, count, meta->companion) : NULL;
        const catalog_item *support = meta && meta->support[0] ? catalog_find(items, count, meta->support) : NULL;
        const catalog_item *beside[] = { companion, support };
        char path[MAX_PATH_LEN]; path_join(path, sizeof(path), g_cfg.models_dir, it->model);
        struct stat st;
        bool present = false;
        long long bytes = 0;
        if (it->model[0] && stat(path, &st) == 0) {
            if (!slice_present(path)) {
                present = true;
                bytes = (long long)st.st_size;
            } else if (!split_slice_incomplete(path) && sm && slice_load(path, sm) &&
                       slice_identity_is_content(sm->identity)) {
                bool has_data = false, has_staging = false;
                for (int r = 0; r < sm->count; r++) {
                    if (strcmp(sm->r[r].label, "staging") == 0) has_staging = true;
                    else if (strcmp(sm->r[r].label, "header") != 0) has_data = true;
                }
                bool reg_match = false;
                const char *bn = base_name(path);
                for (int ri = 0; ri < reg.count && !reg_match; ri++) {
                    const char *mp = kv(&reg.entries[ri], "model");
                    if (mp[0] && (strcmp(mp, path) == 0 || strcmp(base_name(mp), bn) == 0))
                        reg_match = true;
                }
                if (has_data && !has_staging && reg_match) {
                    present = true;
                    bytes = (long long)st.st_size;
                }
            }
        }
        const bool weights = present;
        char extras[8192]; snprintf(extras, sizeof(extras), "%s", it->extras);
        char *save = NULL;
        for (char *f = strtok_r(extras, " ", &save); f; f = strtok_r(NULL, " ", &save)) {
            char extra[MAX_PATH_LEN]; path_join(extra, sizeof(extra), g_cfg.models_dir, f);
            if (stat(extra, &st) != 0) present = false;
        }
        long long beside_missing = 0;
        for (int p = 0; p < 2; p++) {
            if (!beside[p]) continue;
            char extra[MAX_PATH_LEN]; path_join(extra, sizeof(extra), g_cfg.models_dir, beside[p]->model);
            if (stat(extra, &st) != 0) { present = false; beside_missing += human_bytes(beside[p]->size); }
        }
        if (i) buf_puts(b, ",");
        buf_puts(b, "{\"id\":"); json_escape(b, it->id);
        buf_puts(b, ",\"label\":"); json_escape(b, it->label);
        buf_puts(b, ",\"size\":"); json_escape(b, it->size);
        buf_puts(b, ",\"repo\":"); json_escape(b, it->repo);
        buf_puts(b, ",\"path\":"); json_escape(b, path);
        buf_printf(b, ",\"runnable\":%s,\"present\":%s,\"weightsPresent\":%s,\"canSplit\":%s,\"bytes\":",
                   it->runnable ? "true" : "false", present ? "true" : "false",
                   weights ? "true" : "false",
                   (it->runnable && split_target_can_split(it->id, NULL)) ? "true" : "false");
        if (present) buf_printf(b, "%lld", bytes); else buf_puts(b, "null");
        if (meta) {
            buf_puts(b, ",\"packageName\":"); json_escape(b, meta->name);
            buf_puts(b, ",\"quant\":"); json_escape(b, meta->quant);
            if (meta->params && meta->params[0]) {
                buf_puts(b, ",\"params\":"); json_escape(b, meta->params);
            }
            buf_puts(b, ",\"memory\":"); json_escape(b, meta->memory);
            int mem_macs = 0, mem_gb = 0;
            if (package_memory_for(it->id, &mem_macs, &mem_gb))
                buf_printf(b, ",\"memoryMacs\":%d,\"memoryGb\":%d", mem_macs, mem_gb);
            buf_puts(b, ",\"ngrams\":"); json_escape(b, meta->ngrams);
            buf_puts(b, ",\"requirements\":"); json_escape(b, meta->requirements);
            buf_printf(b, ",\"context\":%d", meta->context);
            buf_puts(b, ",\"extraArgs\":"); json_escape(b, meta->args);
            if (meta->rank > 0)
                buf_printf(b, ",\"rank\":%d", meta->rank);
            if (meta->rank > 0 || meta->resident_gib > 0.0)
                buf_printf(b, ",\"residentBytes\":%.0f,\"fileBytes\":%.0f,\"joinBytes\":%.0f,"
                              "\"besideMissingBytes\":%lld",
                           meta->resident_gib * 1073741824.0, meta->file_gib * 1073741824.0,
                           meta->join_gib * 1073741824.0, beside_missing);
        }
        if (companion) {
            buf_puts(b, ",\"visionFile\":"); json_escape(b, companion->model);
            buf_puts(b, ",\"visionSize\":"); json_escape(b, companion->size);
            buf_puts(b, ",\"visionId\":"); json_escape(b, companion->id);
        }
        if (support) {
            buf_puts(b, ",\"supportFile\":"); json_escape(b, support->model);
            buf_puts(b, ",\"supportSize\":"); json_escape(b, support->size);
            buf_puts(b, ",\"supportId\":"); json_escape(b, support->id);
        }
        {
            catalog_update_info upd;
            if (catalog_update_detect(it, items, count, &reg, NULL, sm, &upd))
                catalog_update_json(b, &upd);
        }
        buf_puts(b, ",\"files\":[");
        bool first = true;
        if (it->model[0]) { json_escape(b, it->model); first = false; }
        snprintf(extras, sizeof(extras), "%s", it->extras); save = NULL;
        for (char *f = strtok_r(extras, " ", &save); f; f = strtok_r(NULL, " ", &save)) {
            if (!first) buf_puts(b, ",");
            json_escape(b, f); first = false;
        }
        for (int p = 0; p < 2; p++) {
            if (!beside[p] || catalog_has_extra(it, beside[p]->model)) continue;
            if (!first) buf_puts(b, ",");
            json_escape(b, beside[p]->model); first = false;
        }
        buf_puts(b, "]}");
    }
    catalog_unlock();
    free(sm);
    registry_free(&reg);
    buf_puts(b, "]}");
}

void payload_logs(buf *b, bool all, long asked_from, const char *asked_gen) {
    const bool paged = asked_from != LOG_TAIL;
    const bool follows = paged && asked_gen[0];
    log_file current, rotated;
    char rotated_path[MAX_PATH_LEN + 4];
    pthread_mutex_lock(&g_log_mu);
    log_file_open(&current, g_cfg.log_path);
    const bool asks_rotated = follows && strcmp(asked_gen, current.gen) != 0;
    if (asks_rotated && log_rotated_path(rotated_path, sizeof(rotated_path))) log_file_open(&rotated, rotated_path);
    else memset(&rotated, 0, sizeof(rotated));
    const long run_offset = g_run_offset;
    pthread_mutex_unlock(&g_log_mu);
    const bool from_rotated = asks_rotated && rotated.gen[0] && strcmp(asked_gen, rotated.gen) == 0;
    const bool lost = asks_rotated && !from_rotated;
    const log_file *src = from_rotated ? &rotated : &current;

    long size = src->size;
    long run_start = from_rotated ? 0 : run_offset < size ? run_offset : size;
    long start = paged ? 0 : all ? 0 : run_start;
    long from = paged ? (asked_from < size ? asked_from : size)
                      : (size - start) > LOG_WINDOW ? size - LOG_WINDOW : start;
    if (from < start) from = start;
    size_t want = lost ? 0 : (size_t)(size - from);
    if (want > LOG_WINDOW) want = LOG_WINDOW;

    buf text = {0};
    if (src->f && want > 0 && fseek(src->f, from, SEEK_SET) == 0) {
        char chunk[4096];
        size_t n;
        while (text.len < want && (n = fread(chunk, 1, sizeof(chunk), src->f)) > 0) {
            size_t take = n;
            if (take > want - text.len) take = want - text.len;
            buf_reserve(&text, take);
            memcpy(text.ptr + text.len, chunk, take);
            text.len += take;
            text.ptr[text.len] = '\0';
        }
    }
    const bool rotated_read_to_end = from_rotated && from + (long)text.len >= size;
    if (paged && !rotated_read_to_end) log_keep_whole_lines(&text, LOG_WINDOW);
    if (!paged && from > start && text.ptr) {
        const char *nl = strchr(text.ptr, '\n');
        if (nl) {
            size_t drop = (size_t)(nl - text.ptr) + 1;
            memmove(text.ptr, text.ptr + drop, text.len - drop + 1);
            text.len -= drop;
            from += (long)drop;
        }
    }
    const long next = rotated_read_to_end ? 0 : from + (long)text.len;
    const char *next_gen = rotated_read_to_end ? current.gen : lost ? asked_gen : src->gen;
    buf_puts(b, "{\"node\":");
    json_escape(b, g_node.node_id);
    buf_puts(b, ",\"name\":");
    json_escape(b, g_node.friendly_name);
    buf_puts(b, ",\"path\":");
    json_escape(b, src->path);
    buf_printf(b, ",\"bytes\":%ld,\"runOffset\":%ld,\"from\":%ld,\"next\":%ld,"
                  "\"truncated\":%s,\"omittedBytes\":%ld,\"all\":%s,\"gen\":",
               size, run_start, from, next,
               !paged && from > start ? "true" : "false",
               !paged && from > start ? from - start : 0, all ? "true" : "false");
    json_escape(b, src->gen);
    if (follows) {
        buf_puts(b, ",\"nextGen\":");
        json_escape(b, next_gen);
        buf_printf(b, ",\"lost\":%s", lost ? "true" : "false");
    }
    buf_puts(b, ",\"text\":");
    json_escape(b, text.ptr ? text.ptr : "");
    buf_free(&text);
    buf_puts(b, "}");
    log_file_close(&current);
    log_file_close(&rotated);
}

bool sync_key_local(const char *key) {
    static const char *const local[] = {
        "rev",
        "threads", "warm_weights", "ssd_streaming_cache_experts", "ssd_streaming_full_layers",
        "role", "layers", "coordinator", "listen", "transport", "tensor_parallel",
        NULL,
    };
    for (int i = 0; local[i]; i++)
        if (strcmp(key, local[i]) == 0) return true;
    return false;
}

static bool sync_key_file(const char *key) {
    for (int k = 0; k < SETTING_COUNT; k++)
        if (g_settings[k].kind == SET_FILE && strcmp(g_settings[k].key, key) == 0) return true;
    return false;
}

static long long rev_ms(const char *rev) { return rev ? strtoll(rev, NULL, 10) : 0; }

static void rev_observe(const char *rev) {
    const long long ms = rev_ms(rev);
    if (ms <= 0) return;
    pthread_mutex_lock(&g_rev_mu);
    if (ms > g_rev_clock) g_rev_clock = ms;
    pthread_mutex_unlock(&g_rev_mu);
}

static void rev_seed(void) {
    static bool seeded;
    if (seeded) return;
    seeded = true;
    registry reg, gone;
    if (registry_load(&reg, g_cfg.registry)) {
        for (int i = 0; i < reg.count; i++)
            rev_observe(registry_value(&reg.entries[i], "rev"));
    }
    registry_free(&reg);
    char rpath[MAX_PATH_LEN];
    removed_path(rpath, sizeof(rpath));
    if (registry_load(&gone, rpath)) {
        for (int i = 0; i < gone.count; i++)
            rev_observe(registry_value(&gone.entries[i], "removed"));
    }
    registry_free(&gone);
}

void rev_now(char *out, size_t cap) {
    rev_seed();
    struct timeval tv;
    gettimeofday(&tv, NULL);
    long long ms = (long long)tv.tv_sec * 1000LL + (long long)(tv.tv_usec / 1000);
    pthread_mutex_lock(&g_rev_mu);
    if (ms <= g_rev_clock) ms = g_rev_clock + 1;
    g_rev_clock = ms;
    pthread_mutex_unlock(&g_rev_mu);

    snprintf(out, cap, "%lld-%s", ms, g_node.node_id);
}

static void rev_of(const reg_entry *e, char *out, size_t cap) {
    const char *v = registry_value(e, "rev");
    if (v[0]) snprintf(out, cap, "%s", v);
    else snprintf(out, cap, "0-%s", g_node.node_id);
}

static const char *rev_node(const char *rev) {
    const char *dash = rev ? strchr(rev, '-') : NULL;
    return dash ? dash + 1 : "";
}

static int rev_cmp(const char *a, const char *b) {
    rev_observe(a);
    rev_observe(b);
    const long long ma = rev_ms(a), mb = rev_ms(b);
    if (ma != mb) return ma < mb ? -1 : 1;
    return strcmp(rev_node(a), rev_node(b));
}

static void sync_put_escaped(buf *b, const char *s) {
    for (; s && *s; s++) {
        if (*s == '\\') buf_puts(b, "\\\\");
        else if (*s == '\n') buf_puts(b, "\\n");
        else if (*s == '\r') buf_puts(b, "\\r");
        else { char c[2] = {*s, '\0'}; buf_puts(b, c); }
    }
}

static void sync_machines_value(const char *v, buf *out) {
    const char *at = v;
    bool first = true;
    while (at && *at) {
        while (*at == ' ' || *at == ',') at++;
        const char *begin = at;
        while (*at && *at != ',') at++;
        const char *end = at;
        while (end > begin && end[-1] == ' ') end--;
        if (end > begin) {
            if (!first) buf_puts(out, ", ");
            first = false;
            const size_t n = (size_t)(end - begin);
            if (n == strlen("this machine") && strncmp(begin, "this machine", n) == 0) {
                buf_puts(out, g_node.node_id);
            } else {
                char name[256];
                snprintf(name, sizeof(name), "%.*s", (int)(n < sizeof(name) ? n : sizeof(name) - 1), begin);
                buf_puts(out, name);
            }
        }
    }
}

static char *sync_value(const char *key, const char *v) {
    if (sync_key_file(key)) return strdup(base_name(v));
    if (strcmp(key, "machines") == 0) {
        buf b = {0};
        sync_machines_value(v, &b);
        char *out = strdup(b.ptr ? b.ptr : "");
        buf_free(&b);
        return out;
    }
    return strdup(v ? v : "");
}

static void sync_section(buf *b, const reg_entry *e) {
    char rev[96];
    rev_of(e, rev, sizeof(rev));
    buf_puts(b, "[");
    sync_put_escaped(b, e->id);
    buf_puts(b, "]\nrev = ");
    sync_put_escaped(b, rev);
    buf_puts(b, "\n");
    const char *keys[128];
    int n = 0;
    for (const reg_pair *p = e->pairs; p && n < 128; p = p->next) {
        if (!p->key || !p->key[0] || sync_key_local(p->key)) continue;
        bool seen = false;
        for (int i = 0; i < n; i++) if (strcmp(keys[i], p->key) == 0) seen = true;
        if (!seen) keys[n++] = p->key;
    }
    char header_name[sizeof(((gguf_header *)0)->name)] = "";
    if (!registry_value(e, "name")[0] && registry_value(e, "model")[0] && n < 128) {
        char where[MAX_PATH_LEN];
        entry_file_path(registry_value(e, "model"), where, sizeof(where));
        gguf_header g;
        gguf_read_cached(where, &g);
        if (g.readable && g.name[0]) {
            snprintf(header_name, sizeof(header_name), "%s", g.name);
            keys[n++] = "name";
        }
    }
    qsort(keys, (size_t)n, sizeof(keys[0]), str_ptr_cmp);
    for (int i = 0; i < n; i++) {
        const char *v = registry_value(e, keys[i]);
        if (header_name[0] && strcmp(keys[i], "name") == 0) v = header_name;
        if (!v[0] && strcmp(keys[i], "model") != 0) continue;
        char *sv = sync_value(keys[i], v);
        sync_put_escaped(b, keys[i]);
        buf_puts(b, " = ");
        sync_put_escaped(b, sv ? sv : "");
        buf_puts(b, "\n");
        free(sv);
    }
}

void registry_sync_text(buf *b) {
    registry reg, gone;
    registry_load(&reg, g_cfg.registry);
    char rpath[MAX_PATH_LEN];
    removed_path(rpath, sizeof(rpath));
    registry_load(&gone, rpath);
    const reg_entry **order = calloc((size_t)(reg.count + gone.count + 1), sizeof(*order));
    int n = 0;
    for (int i = 0; order && i < reg.count; i++) {
        if (!reg.entries[i].id || !reg.entries[i].id[0]) continue;
        if (registry_get(&reg, reg.entries[i].id) != &reg.entries[i]) continue;
        order[n++] = &reg.entries[i];
    }
    if (order) qsort(order, (size_t)n, sizeof(*order), entry_ptr_cmp);
    for (int i = 0; i < n; i++) sync_section(b, order[i]);
    n = 0;
    for (int i = 0; order && i < gone.count; i++) {
        const reg_entry *t = &gone.entries[i];
        if (!t->id || !t->id[0] || registry_get(&gone, t->id) != t) continue;
        if (registry_get(&reg, t->id)) continue;
        order[n++] = t;
    }
    if (order) qsort(order, (size_t)n, sizeof(*order), entry_ptr_cmp);
    for (int i = 0; i < n; i++) {
        buf_puts(b, "[");
        sync_put_escaped(b, order[i]->id);
        buf_puts(b, "]\nremoved = ");
        sync_put_escaped(b, registry_value(order[i], "removed"));
        buf_puts(b, "\n");
    }
    free(order);
    registry_free(&reg);
    registry_free(&gone);
}

void registry_sync_section(buf *b, const char *id) {
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const reg_entry *e = id && id[0] ? registry_get(&reg, id) : NULL;
    if (e) sync_section(b, e);
    registry_free(&reg);
}

void registry_digest(char *out, size_t cap) {
    buf b = {0};
    registry_sync_text(&b);
    unsigned long long h = 1469598103934665603ULL;
    for (size_t i = 0; i < b.len; i++) {
        h ^= (unsigned char)b.ptr[i];
        h *= 1099511628211ULL;
    }
    buf_free(&b);
    snprintf(out, cap, "%016llx", h);
}

static void conflicts_drop_where(const char *id, const char *node) {
    pthread_mutex_lock(&g_conflict_mu);
    int kept = 0;
    for (int i = 0; i < g_conflict_count; i++) {
        reg_conflict *c = &g_conflicts[i];
        const bool drop = (!id || strcmp(c->id, id) == 0) && (!node || strcmp(c->node, node) == 0);
        if (drop) { free(c->section); c->section = NULL; continue; }
        if (kept != i) g_conflicts[kept] = *c;
        kept++;
    }
    g_conflict_count = kept;
    pthread_mutex_unlock(&g_conflict_mu);
}

void conflicts_drop(const char *id) { conflicts_drop_where(id, NULL); }

static void conflicts_add(const char *id, const char *node, const char *name, const reg_entry *theirs) {
    pthread_mutex_lock(&g_conflict_mu);
    reg_conflict *c = NULL;
    for (int i = 0; i < g_conflict_count && !c; i++)
        if (strcmp(g_conflicts[i].id, id) == 0 && strcmp(g_conflicts[i].node, node) == 0) {
            c = &g_conflicts[i];
            free(c->section);
            c->section = NULL;
        }
    if (!c && g_conflict_count < CONFLICT_MAX) c = &g_conflicts[g_conflict_count++];
    if (c) {
        snprintf(c->id, sizeof(c->id), "%s", id);
        snprintf(c->node, sizeof(c->node), "%s", node);
        snprintf(c->name, sizeof(c->name), "%s", name && name[0] ? name : node);
        buf b = {0};
        sync_section(&b, theirs);
        c->section = b.ptr;
    }
    pthread_mutex_unlock(&g_conflict_mu);
}

static int sync_diffs(const reg_entry *mine, const reg_entry *theirs, sync_diff *out, int cap) {
    int n = 0;
    const reg_entry *both[2] = {mine, theirs};
    for (int side = 0; side < 2; side++) {
        for (const reg_pair *p = both[side]->pairs; p; p = p->next) {
            if (!p->key || !p->key[0] || sync_key_local(p->key)) continue;
            if (strcmp(p->key, "name") == 0) continue;
            bool seen = false;
            for (int i = 0; i < n; i++) if (strcmp(out[i].key, p->key) == 0) seen = true;
            if (seen) continue;
            const char *a = registry_value(mine, p->key), *b = registry_value(theirs, p->key);
            for (int k = 0; k < SETTING_COUNT; k++) {
                if (g_settings[k].kind != SET_BOOL || strcmp(g_settings[k].key, p->key) != 0) continue;
                if (a[0] && setting_is_off(a)) a = "";
                if (b[0] && setting_is_off(b)) b = "";
            }
            char *va = a[0] ? sync_value(p->key, a) : NULL;
            char *vb = b[0] ? sync_value(p->key, b) : NULL;
            const bool same = (!va && !vb) || (va && vb && strcmp(va, vb) == 0);
            if (same || n >= cap) { free(va); free(vb); continue; }
            out[n].key = p->key;
            out[n].here = va;
            out[n].there = vb;
            n++;
        }
    }
    return n;
}

static void sync_diffs_free(sync_diff *d, int n) {
    for (int i = 0; i < n; i++) { free(d[i].here); free(d[i].there); }
}

static bool sync_write(const reg_entry *theirs, const reg_entry *mine, const char *rev) {
    int count = 1;
    for (const reg_pair *p = theirs->pairs; p; p = p->next) count++;
    for (const reg_pair *p = mine ? mine->pairs : NULL; p; p = p->next) count++;
    reg_pair *pairs = calloc((size_t)count, sizeof(reg_pair));
    char **owned = calloc((size_t)count, sizeof(char *));
    if (!pairs || !owned) { free(pairs); free(owned); return false; }
    int n = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (const reg_pair *p = theirs->pairs; p; p = p->next) {
            if (!p->key || !p->key[0] || sync_key_local(p->key)) continue;
            if (strcmp(p->key, "removed") == 0) continue;
            const bool is_model = strcmp(p->key, "model") == 0;
            if ((pass == 0) != is_model) continue;
            bool seen = false;
            for (int i = 0; i < n; i++) if (strcmp(pairs[i].key, p->key) == 0) seen = true;
            if (seen) continue;
            const char *v = registry_value(theirs, p->key);
            char *value = NULL;
            if (sync_key_file(p->key) && v[0]) {
                const char *mine_v = registry_value(mine, p->key);
                if (file_value_escapes(v)) continue;
                if (mine_v[0] && strcmp(base_name(mine_v), base_name(v)) == 0) {
                    value = strdup(mine_v);
                } else {
                    char joined[MAX_PATH_LEN];
                    path_join(joined, sizeof(joined), g_cfg.models_dir, base_name(v));
                    value = strdup(joined);
                }
            } else {
                value = strdup(v);
            }
            owned[n] = value;
            pairs[n].key = p->key;
            pairs[n].value = value;
            n++;
        }
    }
    for (const reg_pair *p = mine ? mine->pairs : NULL; p; p = p->next) {
        if (!p->key || !sync_key_local(p->key) || strcmp(p->key, "rev") == 0) continue;
        bool seen = false;
        for (int i = 0; i < n; i++) if (strcmp(pairs[i].key, p->key) == 0) seen = true;
        if (seen) continue;
        pairs[n].key = p->key;
        pairs[n].value = (char *)registry_value(mine, p->key);
        n++;
    }
    if (rev && rev[0]) {
        pairs[n].key = (char *)"rev";
        pairs[n].value = (char *)rev;
        n++;
    }
    for (int i = 1; i < n; i++) pairs[i - 1].next = &pairs[i];
    const bool ok = n > 0 && registry_put(g_cfg.registry, theirs->id, pairs);
    for (int i = 0; i < count; i++) free(owned[i]);
    free(owned);
    free(pairs);
    return ok;
}

void tombstone_put_file(const char *id, const char *rev, const char *file) {
    char rpath[MAX_PATH_LEN];
    removed_path(rpath, sizeof(rpath));
    if (file && file[0]) {
        reg_pair pf = {(char *)"file", (char *)file, NULL};
        reg_pair pr = {(char *)"removed", (char *)rev, &pf};
        registry_put(rpath, id, &pr);
    } else {
        reg_pair p = {(char *)"removed", (char *)rev, NULL};
        registry_put(rpath, id, &p);
    }
}

void tombstone_put(const char *id, const char *rev) {
    tombstone_put_file(id, rev, NULL);
}

void tombstone_drop_file(const char *file) {
    if (!file || !file[0]) return;
    const char *base = base_name(file);
    if (!base[0]) return;
    char rpath[MAX_PATH_LEN];
    removed_path(rpath, sizeof(rpath));
    registry gone;
    if (!registry_load(&gone, rpath)) return;
    for (int i = 0; i < gone.count; i++) {
        const char *f = registry_value(&gone.entries[i], "file");
        if (f[0] && strcmp(f, base) == 0 && gone.entries[i].id)
            registry_remove(rpath, gone.entries[i].id);
    }
    registry_free(&gone);
}

static void tombstone_drop(const char *id) {
    char rpath[MAX_PATH_LEN];
    removed_path(rpath, sizeof(rpath));
    registry_remove(rpath, id);
}

void registry_stamped(const char *id) {
    tombstone_drop(id);
    conflicts_drop(id);
}

static bool registry_auto_id(const reg_entry *e) {
    const char *id = e && e->id ? e->id : "";
    const char *model = registry_value(e, "model");
    const char *base = model[0] ? base_name(model) : "";
    const size_t n = strlen(base);
    if (!id[0] || n < 6 || strcasecmp(base + n - 5, ".gguf") != 0) return false;
    char rev[96];
    rev_of(e, rev, sizeof(rev));
    return rev_ms(rev) == 0 && strlen(id) == n - 5 && strncmp(id, base, n - 5) == 0;
}

static void registry_drop_auto_duplicates(void) {
    registry reg;
    if (!registry_load(&reg, g_cfg.registry)) return;
    for (int i = 0; i < reg.count; i++) {
        const reg_entry *e = &reg.entries[i];
        if (!e->id || registry_get(&reg, e->id) != e || !registry_auto_id(e)) continue;
        const char *path = registry_value(e, "model");
        bool duplicate = false;
        for (int j = 0; j < reg.count && !duplicate; j++) {
            const reg_entry *other = &reg.entries[j];
            if (i == j || !other->id || registry_get(&reg, other->id) != other) continue;
            if (strcmp(registry_value(other, "model"), path) != 0) continue;
            char other_rev[96];
            rev_of(other, other_rev, sizeof(other_rev));
            duplicate = rev_ms(other_rev) > 0;
        }
        if (duplicate && registry_remove(g_cfg.registry, e->id)) {
            conflicts_drop(e->id);
            log_line("registry: dropped auto-registered duplicate %s", e->id);
        }
    }
    registry_free(&reg);
}

int registry_merge(const char *text, const char *node, const char *name, bool ask) {
    registry in;
    if (!registry_load_text(&in, text)) return 0;
    pthread_mutex_lock(&g_sync_mu);
    registry reg, gone;
    registry_load(&reg, g_cfg.registry);
    char rpath[MAX_PATH_LEN];
    removed_path(rpath, sizeof(rpath));
    registry_load(&gone, rpath);
    if (ask && node && node[0]) conflicts_drop_where(NULL, node);
    int changed = 0;
    for (int i = 0; i < in.count; i++) {
        const reg_entry *t = &in.entries[i];
        if (!t->id || !t->id[0] || registry_get(&in, t->id) != t) continue;
        const reg_entry *mine = registry_get(&reg, t->id);
        const reg_entry *stone = registry_get(&gone, t->id);
        const char *removed = registry_value(t, "removed");
        if (removed[0]) {
            char mrev[96];
            char removed_file[MAX_PATH_LEN] = "";
            if (mine) {
                rev_of(mine, mrev, sizeof(mrev));
                if (rev_cmp(removed, mrev) <= 0) continue;
                snprintf(removed_file, sizeof(removed_file), "%s", base_name(kv(mine, "model")));
                registry_remove(g_cfg.registry, t->id);
                conflicts_drop(t->id);
                log_line("registry: removed %s (deleted on %s)", t->id, name && name[0] ? name : node);
                changed++;
            }
            const char *srev = registry_value(stone, "removed");
            if (!srev[0] || rev_cmp(removed, srev) > 0) tombstone_put_file(t->id, removed, removed_file);
            continue;
        }
        char trev[96];
        const char *tr = registry_value(t, "rev");
        if (tr[0]) snprintf(trev, sizeof(trev), "%s", tr);
        else snprintf(trev, sizeof(trev), "0-%s", node && node[0] ? node : "");
        if (!mine) {
            const char *srev = registry_value(stone, "removed");
            if (srev[0] && rev_cmp(srev, trev) >= 0) continue;
            if (sync_write(t, NULL, trev)) {
                if (srev[0]) tombstone_drop(t->id);
                log_line("registry: updated %s (synced from %s)", t->id, name && name[0] ? name : node);
                changed++;
            }
            continue;
        }
        char mrev[96];
        rev_of(mine, mrev, sizeof(mrev));
        if (rev_ms(trev) == 0 && rev_ms(mrev) == 0 && strcmp(rev_node(trev), rev_node(mrev)) != 0) {
            sync_diff d[64];
            const int nd = sync_diffs(mine, t, d, 64);
            sync_diffs_free(d, nd);
            if (nd && ask) conflicts_add(t->id, node, name, t);
            if (!nd && rev_cmp(trev, mrev) < 0 && sync_write(t, mine, trev)) changed++;
            continue;
        }
        if (rev_cmp(trev, mrev) == 0) {
            if (registry_value(t, "name")[0] && !registry_value(mine, "name")[0]
                && sync_write(t, mine, trev))
                changed++;
            continue;
        }
        if (rev_cmp(trev, mrev) < 0) continue;
        if (sync_write(t, mine, trev)) {
            conflicts_drop(t->id);
            log_line("registry: updated %s (synced from %s)", t->id, name && name[0] ? name : node);
            changed++;
        }
    }
    registry_drop_auto_duplicates();
    pthread_mutex_unlock(&g_sync_mu);
    registry_free(&reg);
    registry_free(&gone);
    registry_free(&in);
    return changed;
}

static void registry_conflicts_json(buf *b, const reg_entry *mine) {
    bool any = false;
    int peerc = 0;
    peer *peers = peers_snapshot(&peerc);
    pthread_mutex_lock(&g_conflict_mu);
    for (int i = 0; i < g_conflict_count; i++) {
        const reg_conflict *c = &g_conflicts[i];
        if (!mine->id || strcmp(c->id, mine->id) != 0 || !c->section) continue;
        bool answering = false;
        for (int j = 0; j < peerc && !answering; j++)
            answering = peers[j].answered && !peers[j].offline && strcmp(peers[j].node_id, c->node) == 0;
        if (!answering) continue;
        registry theirs;
        if (!registry_load_text(&theirs, c->section) || theirs.count < 1) {
            registry_free(&theirs);
            continue;
        }
        sync_diff d[64];
        const int nd = sync_diffs(mine, &theirs.entries[0], d, 64);
        if (nd) {
            buf_puts(b, any ? "," : ",\"conflicts\":[");
            any = true;
            buf_puts(b, "{\"nodeId\":");
            json_escape(b, c->node);
            buf_puts(b, ",\"name\":");
            json_escape(b, c->name);
            buf_puts(b, ",\"differs\":[");
            for (int j = 0; j < nd; j++) {
                const char *shown = d[j].key;
                for (int k = 0; k < SETTING_COUNT; k++)
                    if (strcmp(g_settings[k].key, d[j].key) == 0) shown = g_settings[k].body;
                if (j) buf_puts(b, ",");
                buf_puts(b, "{\"key\":");
                json_escape(b, shown);
                buf_puts(b, ",\"here\":");
                json_escape(b, d[j].here ? d[j].here : "");
                buf_puts(b, ",\"there\":");
                json_escape(b, d[j].there ? d[j].there : "");
                buf_puts(b, "}");
            }
            buf_puts(b, "]}");
        }
        sync_diffs_free(d, nd);
        registry_free(&theirs);
    }
    pthread_mutex_unlock(&g_conflict_mu);
    free(peers);
    if (any) buf_puts(b, "]");
}

int registry_keep(const char *id, const char *node) {
    char *section = NULL;
    char who[128] = "";
    pthread_mutex_lock(&g_conflict_mu);
    bool asked = false;
    for (int i = 0; i < g_conflict_count; i++) {
        const reg_conflict *c = &g_conflicts[i];
        if (strcmp(c->id, id) != 0) continue;
        asked = true;
        if (strcmp(c->node, node) == 0 && c->section) {
            section = strdup(c->section);
            snprintf(who, sizeof(who), "%s", c->name);
        }
    }
    pthread_mutex_unlock(&g_conflict_mu);
    const bool mine = strcmp(node, g_node.node_id) == 0;
    if (!asked || (!mine && !section)) { free(section); return 404; }
    pthread_mutex_lock(&g_sync_mu);
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const reg_entry *here = registry_get(&reg, id);
    char rev[96];
    rev_now(rev, sizeof(rev));
    bool ok = false;
    if (mine && here) {
        ok = sync_write(here, here, rev);
    } else if (!mine) {
        registry theirs;
        if (registry_load_text(&theirs, section) && theirs.count > 0)
            ok = sync_write(&theirs.entries[0], here, rev);
        registry_free(&theirs);
    }
    registry_free(&reg);
    pthread_mutex_unlock(&g_sync_mu);
    free(section);
    if (!ok) return 500;
    conflicts_drop(id);
    log_line("registry: kept %s (from %s)", id, mine ? "this machine" : (who[0] ? who : node));
    return 200;
}

void registry_here_json(buf *b) {
    registry reg;
    registry_load(&reg, g_cfg.registry);
    buf_puts(b, "{\"models\":[");
    bool first = true;
    gguf_header *g = calloc(1, sizeof(*g));
    for (int i = 0; i < reg.count; i++) {
        const reg_entry *e = &reg.entries[i];
        if (!e->id || !e->id[0] || registry_get(&reg, e->id) != e) continue;
        if (blend_entry_p(e) || !registry_value(e, "model")[0]) continue;
        char where[MAX_PATH_LEN];
        struct stat st;
        entry_file_path(registry_value(e, "model"), where, sizeof(where));
        if (stat(where, &st) != 0 || slice_present(where)) continue;
        if (!first) buf_puts(b, ",");
        first = false;
        buf_puts(b, "{\"id\":");
        json_escape(b, e->id);
        buf_puts(b, ",\"model\":");
        json_escape(b, base_name(registry_value(e, "model")));
        buf_puts(b, ",\"gguf\":");
        if (g) {
            gguf_read_cached(where, g);
            gguf_json(b, g);
            uint32_t layers[2];
            if (g->readable && (gguf_arch_is_hy4(g->arch) || strcmp(g->arch, "glm5-next") == 0) &&
                hy4_dfly_read(e, g, layers) == HY4_DFLY_READY) {
                char rev[96];
                rev_of(e, rev, sizeof(rev));
                buf_puts(b, ",\"dflySource\":{\"rev\":");
                json_escape(b, rev);
                buf_puts(b, ",\"model\":");
                json_escape(b, base_name(kv(e, "model")));
                buf_puts(b, ",\"file\":");
                json_escape(b, base_name(kv(e, "mtp_model")));
                buf_puts(b, "}");
                hy4_dfly_json(b, g, layers);
            }
        } else {
            buf_puts(b, "null");
        }
        buf_puts(b, "}");
    }
    buf_puts(b, "],\"sliced\":[");
    first = true;
    slice_manifest *sm = NULL;
    for (int i = 0; i < reg.count; i++) {
        const reg_entry *e = &reg.entries[i];
        if (!e->id || !e->id[0] || registry_get(&reg, e->id) != e) continue;
        if (blend_entry_p(e) || !registry_value(e, "model")[0]) continue;
        char where[MAX_PATH_LEN];
        struct stat st;
        entry_file_path(registry_value(e, "model"), where, sizeof(where));
        if (stat(where, &st) != 0 || !slice_present(where) || split_slice_incomplete(where)) continue;
        if (!first) buf_puts(b, ",");
        first = false;
        buf_puts(b, "{\"id\":");
        json_escape(b, e->id);
        buf_puts(b, ",\"model\":");
        json_escape(b, base_name(registry_value(e, "model")));
        buf_printf(b, ",\"bytes\":%lld", (long long)st.st_blocks * 512LL);
        if (!sm) sm = calloc(1, sizeof(*sm));
        if (sm && slice_load(where, sm)) {
            buf_printf(b, ",\"pinned\":%s", slice_identity_is_content(sm->identity) ? "true" : "false");
            buf sl = {0};
            slice_layers_text(sm, &sl);
            if (sl.ptr && sl.ptr[0]) {
                buf_puts(b, ",\"layers\":");
                json_escape(b, sl.ptr);
            }
            buf_free(&sl);
        }
        buf_puts(b, ",\"gguf\":");
        if (g) {
            gguf_read_cached(where, g);
            gguf_json(b, g);
            uint32_t layers[2];
            if (g->readable && (gguf_arch_is_hy4(g->arch) || strcmp(g->arch, "glm5-next") == 0) &&
                hy4_dfly_read(e, g, layers) == HY4_DFLY_READY) {
                char rev[96];
                rev_of(e, rev, sizeof(rev));
                buf_puts(b, ",\"dflySource\":{\"rev\":");
                json_escape(b, rev);
                buf_puts(b, ",\"model\":");
                json_escape(b, base_name(kv(e, "model")));
                buf_puts(b, ",\"file\":");
                json_escape(b, base_name(kv(e, "mtp_model")));
                buf_puts(b, "}");
                hy4_dfly_json(b, g, layers);
            }
        } else {
            buf_puts(b, "null");
        }
        buf_puts(b, "}");
    }
    free(sm);
    free(g);
    buf_puts(b, "]}");
    registry_free(&reg);
}

void sliced_here_json(buf *b) {
    registry reg;
    registry_load(&reg, g_cfg.registry);
    buf_puts(b, "[");
    bool first = true;
    for (int i = 0; i < reg.count; i++) {
        const reg_entry *e = &reg.entries[i];
        if (!e->id || !e->id[0] || registry_get(&reg, e->id) != e) continue;
        if (blend_entry_p(e) || !registry_value(e, "model")[0]) continue;
        char where[MAX_PATH_LEN];
        struct stat st;
        entry_file_path(registry_value(e, "model"), where, sizeof(where));
        if (stat(where, &st) != 0 || !slice_present(where) || split_slice_incomplete(where)) continue;
        if (!first) buf_puts(b, ",");
        first = false;
        json_escape(b, e->id);
    }
    buf_puts(b, "]");
    registry_free(&reg);
}

static void here_text_digest(const char *text, size_t len, char *out, size_t cap) {
    unsigned long long h = 1469598103934665603ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned char)text[i];
        h *= 1099511628211ULL;
    }
    snprintf(out, cap, "%016llx", h);
}

void here_digest(char *out, size_t cap) {
    buf b = {0};
    registry_here_json(&b);
    here_text_digest(b.ptr, b.len, out, cap);
    buf_free(&b);
}

static bool here_keyed(void) {
    uint8_t key[32];
    const bool keyed = cluster_key(key);
    memset(key, 0, sizeof(key));
    return keyed;
}

static void here_pull(peer *p) {
    char digest[32] = "";
    json_top_field(p->supervisor, "here", digest, sizeof(digest));
    if (!digest[0] || !p->node_id[0]) return;
    const bool keyed = here_keyed();
    pthread_mutex_lock(&g_here_mu);
    bool fresh = false;
    for (int i = 0; i < g_here_count; i++) {
        here_cache *c = &g_here[i];
        if (strcmp(c->node, p->node_id) != 0) continue;
        fresh = (!keyed || c->proven) && strcmp(c->digest, digest) == 0;
        break;
    }
    pthread_mutex_unlock(&g_here_mu);
    if (fresh) return;
    char *text = malloc(SYNC_BODY);
    if (!text) return;
    if (!http_get_within(p->ip, p->port, "/registry/here", text, SYNC_BODY, 5000)
        || (keyed && !t_get_proven) || strlen(text) + 1 >= SYNC_BODY || !json_object_whole(text)) {
        free(text);
        return;
    }
    char actual[32];
    here_text_digest(text, strlen(text), actual, sizeof(actual));
    char *copy = strcmp(actual, digest) == 0 ? json_top_raw(text, "models") : NULL;
    if (copy && *copy != '[') { free(copy); copy = NULL; }
    char *sliced_copy = copy ? json_top_raw(text, "sliced") : NULL;
    if (sliced_copy && *sliced_copy != '[') { free(sliced_copy); sliced_copy = NULL; }
    free(text);
    if (!copy) { free(sliced_copy); return; }
    pthread_mutex_lock(&g_here_mu);
    here_cache *c = NULL;
    for (int i = 0; i < g_here_count && !c; i++)
        if (strcmp(g_here[i].node, p->node_id) == 0) c = &g_here[i];
    if (!c && g_here_count < PEER_MAX) {
        c = &g_here[g_here_count++];
        memset(c, 0, sizeof(*c));
        snprintf(c->node, sizeof(c->node), "%s", p->node_id);
    }
    if (c) {
        free(c->models);
        free(c->sliced);
        c->models = copy;
        c->sliced = sliced_copy;
        c->proven = t_get_proven;
        snprintf(c->digest, sizeof(c->digest), "%s", digest);
    } else { free(copy); free(sliced_copy); }
    pthread_mutex_unlock(&g_here_mu);
}

static const char *here_row(const char *models, const buf *id, const char **end) {
    const char *row = models + 1;
    while (row) {
        while (isspace((unsigned char)*row) || *row == ',') row++;
        if (*row != '{') break;
        *end = json_value_end(row);
        if (!*end || (*end)[-1] != '}') break;
        const char *v = json_top_value(row, "id", NULL);
        const char *value_end = v && v < *end && *v == '"' ? json_value_end(v) : NULL;
        if (value_end && value_end < *end && (size_t)(value_end - v) == id->len
            && !memcmp(v, id->ptr, id->len)) return row;
        row = *end;
    }
    return NULL;
}

static const char *here_object(const char *row, const char *row_end, const char *name) {
    const char *v = json_top_value(row, name, NULL);
    const char *end = v && v < row_end && *v == '{' ? json_value_end(v) : NULL;
    return end && end < row_end && end[-1] == '}' ? v : NULL;
}

static const char *here_dfly(const char *row, const char *row_end, const char *gguf, const reg_entry *entry, const char *rev) {
    const char *source = here_object(row, row_end, "dflySource");
    if (!source) return NULL;
    char arch[64], reported[96], file[MAX_PATH_LEN];
    json_top_field(gguf, "arch", arch, sizeof(arch));
    if (!gguf_arch_is_hy4(arch) || json_top_bool(gguf, "readable") != 1) return NULL;
    json_top_field(source, "rev", reported, sizeof(reported));
    if (strcmp(reported, rev) != 0) return NULL;
    json_top_field(source, "model", file, sizeof(file));
    if (strcmp(file, base_name(kv(entry, "model"))) != 0) return NULL;
    json_top_field(source, "file", file, sizeof(file));
    if (strcmp(file, base_name(kv(entry, "mtp_model"))) != 0) return NULL;
    return here_object(row, row_end, "dflyDraft");
}

static char *here_copy_object(const char *value) {
    const char *end = json_value_end(value);
    return end ? strndup(value, (size_t)(end - value)) : NULL;
}

static long long here_row_bytes(const char *row, const char *row_end) {
    const char *v = json_top_value(row, "bytes", NULL);
    if (!v || v >= row_end) return -1;
    char *end = NULL;
    const long long n = strtoll(v, &end, 10);
    return end && end > v && end <= row_end && n >= 0 ? n : -1;
}

static void here_row_string(const char *row, const char *row_end, const char *name, char *out, size_t cap) {
    out[0] = '\0';
    const char *v = json_top_value(row, name, NULL);
    const char *end = v && v < row_end && *v == '"' ? json_value_end(v) : NULL;
    if (!end || end > row_end || end < v + 2) return;
    size_t len = (size_t)(end - v - 2);
    if (len >= cap) len = cap - 1;
    memcpy(out, v + 1, len);
    out[len] = '\0';
}

static int here_row_bool(const char *row, const char *row_end, const char *name) {
    const char *v = json_top_value(row, name, NULL);
    const char *end = v && v < row_end ? json_value_end(v) : NULL;
    if (!end || end > row_end) return -1;
    while (end > v && isspace((unsigned char)end[-1])) end--;
    const size_t len = (size_t)(end - v);
    if (len == 4 && strncmp(v, "true", 4) == 0) return 1;
    if (len == 5 && strncmp(v, "false", 5) == 0) return 0;
    return -1;
}

bool peers_hold_model_whole(const char *id) {
    if (!id || !id[0]) return false;
    int peerc = 0;
    peer *peers = peers_snapshot(&peerc);
    if (!peerc) { free(peers); return false; }
    buf wanted = {0};
    json_escape(&wanted, id);
    const bool keyed = here_keyed();
    bool found = false;
    pthread_mutex_lock(&g_here_mu);
    for (int j = 0; j < peerc && !found; j++) {
        const peer *p = &peers[j];
        if (!p->answered || p->offline || !p->member || !p->node_id[0]) continue;
        const here_cache *c = NULL;
        for (int i = 0; i < g_here_count && !c; i++)
            if (strcmp(g_here[i].node, p->node_id) == 0) c = &g_here[i];
        if (!c || (keyed && !c->proven)) continue;
        const char *row_end = NULL;
        const char *row = c->models && wanted.ptr ? here_row(c->models, &wanted, &row_end) : NULL;
        if (row && here_object(row, row_end, "gguf")) found = true;
    }
    pthread_mutex_unlock(&g_here_mu);
    buf_free(&wanted);
    free(peers);
    return found;
}

static void here_holders_json(buf *b, const char *id, char **gguf, const reg_entry *entry, char **dfly, bool keyed) {
    if (gguf) *gguf = NULL;
    if (dfly) *dfly = NULL;
    if (!id || !id[0]) return;
    int peerc = 0;
    peer *peers = peers_snapshot(&peerc);
    if (!peerc) { free(peers); return; }
    buf wanted = {0};
    json_escape(&wanted, id);
    char rev[96] = "";
    if (dfly && hy4_dfly_configured(entry)) rev_of(entry, rev, sizeof(rev));
    const char *header = NULL, *sheader = NULL, *draft = NULL, *sdraft = NULL;
    bool any = false, sliced_any = false;
    buf sh = {0};
    pthread_mutex_lock(&g_here_mu);
    for (int j = 0; j < peerc; j++) {
        const peer *p = &peers[j];
        if (!p->answered || p->offline || !p->member || !p->node_id[0]) continue;
        const here_cache *c = NULL;
        for (int i = 0; i < g_here_count && !c; i++)
            if (strcmp(g_here[i].node, p->node_id) == 0) c = &g_here[i];
        if (!c || (keyed && !c->proven)) continue;
        const char *row_end = NULL;
        const char *row = c->models && wanted.ptr ? here_row(c->models, &wanted, &row_end) : NULL;
        const char *g = row ? here_object(row, row_end, "gguf") : NULL;
        if (g) {
            buf_puts(b, any ? "," : ",\"holders\":[");
            any = true;
            buf_puts(b, "{\"nodeId\":");
            json_escape(b, p->node_id);
            buf_puts(b, ",\"name\":");
            json_escape(b, p->name[0] ? p->name : p->host);
            buf_puts(b, "}");
            if (!header) header = g;
            if (!draft && rev[0]) {
                char digest[32];
                json_top_field(p->supervisor, "here", digest, sizeof(digest));
                if (strcmp(digest, c->digest) == 0) {
                    draft = here_dfly(row, row_end, g, entry, rev);
                    if (draft) header = g;
                }
            }
        }
        const char *srow_end = NULL;
        const char *srow = c->sliced && wanted.ptr ? here_row(c->sliced, &wanted, &srow_end) : NULL;
        const char *sg = srow ? here_object(srow, srow_end, "gguf") : NULL;
        if (sg) {
            buf_puts(&sh, sliced_any ? "," : ",\"slicedHolders\":[");
            sliced_any = true;
            buf_puts(&sh, "{\"nodeId\":");
            json_escape(&sh, p->node_id);
            buf_puts(&sh, ",\"name\":");
            json_escape(&sh, p->name[0] ? p->name : p->host);
            const long long sb = here_row_bytes(srow, srow_end);
            if (sb >= 0) buf_printf(&sh, ",\"bytes\":%lld", sb);
            char slayers[128];
            here_row_string(srow, srow_end, "layers", slayers, sizeof(slayers));
            if (slayers[0]) {
                buf_puts(&sh, ",\"layers\":");
                json_escape(&sh, slayers);
            }
            const int spinned = here_row_bool(srow, srow_end, "pinned");
            if (spinned >= 0) buf_printf(&sh, ",\"pinned\":%s", spinned ? "true" : "false");
            buf_puts(&sh, "}");
            if (!sheader) sheader = sg;
            if (!sdraft && rev[0]) {
                char digest[32];
                json_top_field(p->supervisor, "here", digest, sizeof(digest));
                if (strcmp(digest, c->digest) == 0) {
                    sdraft = here_dfly(srow, srow_end, sg, entry, rev);
                    if (sdraft) sheader = sg;
                }
            }
        }
    }
    if (gguf && (header || sheader)) *gguf = here_copy_object(header ? header : sheader);
    if (dfly && (draft || sdraft)) *dfly = here_copy_object(draft ? draft : sdraft);
    pthread_mutex_unlock(&g_here_mu);
    if (any) buf_puts(b, "]");
    if (sliced_any) {
        buf_puts(&sh, "]");
        buf_puts(b, sh.ptr);
    }
    buf_free(&sh);
    buf_free(&wanted);
    free(peers);
}

bool here_header(const char *id, gguf_header *g, uint64_t *file_bytes) {
    char *text = NULL;
    buf scratch = {0};
    here_holders_json(&scratch, id, &text, NULL, NULL, here_keyed());
    buf_free(&scratch);
    if (!text) return false;
    jv *v = jv_parse(text);
    free(text);
    bool ok = false;
    if (v && jv_is_true(jv_get(v, "readable"))) {
        const double count = jv_num(jv_get(v, "expertCount"), 0);
        const double experts = jv_num(jv_get(v, "expertBytes"), 0);
        if (count > 0 && experts > 0) {
            memset(g, 0, sizeof(*g));
            g->readable = true;
            snprintf(g->arch, sizeof(g->arch), "%s", jv_s(jv_get(v, "arch")));
            g->expert_count = (uint32_t)count;
            g->expert_bytes = (uint64_t)experts;
            g->resident_bytes = (uint64_t)jv_num(jv_get(v, "residentBytes"), 0);
            g->file_bytes = (uint64_t)jv_num(jv_get(v, "fileBytes"), 0);
            if (file_bytes && !*file_bytes) *file_bytes = g->file_bytes;
            ok = true;
        }
    }
    jv_free(v);
    return ok;
}

void registry_pull(peer *p) {
    if (!p->member) return;
    here_pull(p);
    if (!g_cfg.allow_control) return;
    char digest[32] = "";
    json_field(p->supervisor, "registry", digest, sizeof(digest));
    if (!digest[0] || strcmp(digest, p->registry_seen) == 0) return;
    char *text = malloc(SYNC_BODY);
    if (!text) return;
    if (http_get_body(p->ip, p->port, "/registry/sync", text, SYNC_BODY)
        && strlen(text) + 1 < SYNC_BODY) {
        registry_merge(text, p->node_id, p->name, true);
        snprintf(p->registry_seen, sizeof(p->registry_seen), "%s", digest);
    }
    free(text);
}

static void payload_peer_link_union(buf *b) {
    link_fact *links = calloc(LINK_FACT_MAX, sizeof(*links));
    int count = 0;
    int peers = 0;
    peer *snap = peers_snapshot(&peers);
    if (links && snap) {
        for (int i = 0; i < peers; i++) {
            const peer *p = &snap[i];
            if (!p->node_id[0] || (!p->member && !p->ever_member)) continue;
            link_add(links, &count, g_node.node_id, p->node_id, "self",
                     p->answered, p->offline, p->answered, p->rtt_ms,
                     p->cables, p->answered ? p->cable_count : 0);
        }
        for (int i = 0; i < peers; i++) {
            const peer *p = &snap[i];
            if (!p->answered || !p->node_id[0] || !p->member) continue;
            for (int j = 0; j < p->link_count; j++) {
                const peer_link *l = &p->links[j];
                if (!l->node_id[0] || strcmp(l->node_id, p->node_id) == 0) continue;
                link_add(links, &count, p->node_id, l->node_id, p->node_id,
                         l->answered, l->offline, l->answered, l->rtt_ms,
                         l->cables, l->cable_count);
            }
        }
    }
    free(snap);
    buf_puts(b, "[");
    for (int i = 0; i < count; i++) {
        if (i) buf_puts(b, ",");
        const link_fact *l = &links[i];
        buf_puts(b, "{\"a\":");
        json_escape(b, l->a);
        buf_puts(b, ",\"b\":");
        json_escape(b, l->b);
        buf_puts(b, ",\"answered\":");
        buf_puts(b, l->answered ? "true" : "false");
        buf_puts(b, ",\"offline\":");
        buf_puts(b, l->offline ? "true" : "false");
        buf_puts(b, ",\"rttMs\":");
        if (l->has_rtt) buf_printf(b, "%.2f", l->rtt_ms); else buf_puts(b, "null");
        buf_puts(b, ",\"from\":");
        json_escape(b, l->from);
        put_cables(b, l->cables, l->cable_count);
        buf_puts(b, "}");
    }
    buf_puts(b, "]");
    free(links);
}

void payload_peers(buf *b) {
    buf_puts(b, "{\"service\":");
    json_escape(b, g_cfg.service);
    buf_puts(b, ",\"supported\":true,\"advertised\":");
    buf_puts(b, g_cfg.advertise ? "true" : "false");
    buf_puts(b, ",\"thisNode\":");
    json_escape(b, g_node.node_id);
    buf_puts(b, ",\"peers\":[{\"name\":");
    json_escape(b, g_node.friendly_name);
    buf_puts(b, ",\"nodeId\":");
    json_escape(b, g_node.node_id);
    buf_puts(b, ",\"host\":\"localhost\",\"port\":");
    buf_printf(b, "%d", g_cfg.port);
    buf_puts(b, ",\"model\":null,\"seenSecondsAgo\":0.0,\"self\":true,"
                "\"offline\":false,\"member\":true,\"everMember\":true,\"probe\":null}");
    int peerc = 0;
    peer *peers_snap = peers_snapshot(&peerc);
    for (int i = 0; i < peerc; i++) {
        const peer *p = &peers_snap[i];
        buf_puts(b, ",{\"name\":");
        if (p->name[0]) json_escape(b, p->name); else json_escape(b, p->host);
        buf_puts(b, ",\"nodeId\":");
        json_escape(b, p->node_id);
        buf_puts(b, ",\"host\":");
        json_escape(b, p->host);
        buf_printf(b, ",\"port\":%d,\"model\":", p->port);
        if (p->model[0]) json_escape(b, p->model); else buf_puts(b, "null");
        buf_printf(b, ",\"seenSecondsAgo\":%.1f,\"self\":false,\"offline\":%s,\"member\":%s,\"everMember\":%s",
                   p->seen_at > 0 ? (double)time(NULL) - p->seen_at : 0.0,
                   p->offline ? "true" : "false", p->member ? "true" : "false",
                   p->ever_member ? "true" : "false");
        buf_puts(b, ",\"ip\":");
        if (p->ip[0]) json_escape(b, p->ip); else buf_puts(b, "null");
        buf_puts(b, ",\"route\":");
        if (p->answered && p->route.addr[0]) {
            buf_puts(b, "{\"addr\":");
            json_escape(b, p->route.addr);
            buf_puts(b, ",\"via\":");
            if (p->route.ifname[0]) json_escape(b, p->route.ifname); else buf_puts(b, "null");
            buf_puts(b, ",\"rttMs\":");
            if (p->route.rtt_ms > 0.0) buf_printf(b, "%.2f", p->route.rtt_ms); else buf_puts(b, "null");
            buf_puts(b, "}");
        } else {
            buf_puts(b, "null");
        }
        put_cables(b, p->cables, p->answered ? p->cable_count : 0);
        buf_puts(b, ",\"addresses\":[");
        for (int i = 0; i < p->alt_count; i++) {
            if (i) buf_putc_write(b, ',');
            json_escape(b, p->alt[i]);
        }
        buf_puts(b, "]");
        buf_puts(b, ",\"probe\":");
        if (!p->answered) {
            buf_puts(b, "null");
        } else {
            buf_puts(b, "{\"answered\":true,\"cors\":true,\"build\":");
            if (p->build[0]) json_escape(b, p->build); else buf_puts(b, "null");
            buf_puts(b, ",\"supervisor\":");
            buf_puts(b, p->supervisor[0] ? p->supervisor : "null");
            buf_printf(b, ",\"rttMs\":%.2f}", p->rtt_ms);
        }
        buf_puts(b, "}");
    }
    free(peers_snap);
    buf_puts(b, "],\"links\":");
    payload_peer_link_union(b);
    buf_puts(b, "}");
}

int answers_in_flight(void) {
    pthread_mutex_lock(&g_answers.mu);
    const int n = g_answers.n;
    pthread_mutex_unlock(&g_answers.mu);
    return n;
}

int sends_in_flight(void) {
    pthread_mutex_lock(&g_sends.mu);
    const int n = g_sends.n;
    pthread_mutex_unlock(&g_sends.mu);
    return n;
}

static void pipe_link_note_worker(const char *addr) {
    if (!addr || !addr[0]) return;
    char mine[64] = "";
    if (!local_addr_for(addr, 9, mine, sizeof(mine))) return;
    char ifname[IFNAMSIZ] = "";
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) return;
    for (struct ifaddrs *ifa = ifs; ifa && !ifname[0]; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
        char text[INET_ADDRSTRLEN] = "";
        inet_ntop(AF_INET, &((const struct sockaddr_in *)ifa->ifa_addr)->sin_addr,
                  text, sizeof(text));
        if (strcmp(text, mine) == 0) snprintf(ifname, sizeof(ifname), "%s", ifa->ifa_name);
    }
    freeifaddrs(ifs);
    if (!ifname[0]) return;
    char port_name[64] = "";
    hardware_port_name(ifname, port_name, sizeof(port_name));
    pthread_mutex_lock(&g_instance_mu);
    if (g_pipe_link.leader[0]) {
        g_pipe_link.count = 1;
        snprintf(g_pipe_link.peer_host[0], sizeof(g_pipe_link.peer_host[0]), "%s",
                 g_pipe_link.leader);
        snprintf(g_pipe_link.via[0], sizeof(g_pipe_link.via[0]), "%s", ifname);
        snprintf(g_pipe_link.port[0], sizeof(g_pipe_link.port[0]), "%s",
                 port_name[0] ? port_name : ifname);
    }
    pthread_mutex_unlock(&g_instance_mu);
}

static void known_runs_path(char *out, size_t cap) {
    const char *at = strrchr(g_cfg.registry, '/');
    if (!at) { snprintf(out, cap, "known-runs.json"); return; }
    snprintf(out, cap, "%.*s/known-runs.json", (int)(at - g_cfg.registry), g_cfg.registry);
}

static void known_runs_json_locked(buf *b) {
    buf_puts(b, "[");
    for (int i = 0; i < g_known_count; i++) {
        const known_run *k = &g_known[i];
        if (i) buf_puts(b, ",");
        buf_puts(b, "{\"model\":");
        json_escape(b, k->model);
        buf_puts(b, ",\"mode\":");
        json_escape(b, k->mode);
        buf_puts(b, ",\"machines\":[");
        for (int m = 0; m < k->count; m++) { if (m) buf_puts(b, ","); json_escape(b, k->machines[m]); }
        buf_puts(b, "],\"served\":[");
        for (int m = 0; m < k->served_count; m++) { if (m) buf_puts(b, ","); json_escape(b, k->served[m]); }
        buf_puts(b, "]}");
    }
    buf_puts(b, "]");
}

void known_runs_json(buf *b) {
    pthread_mutex_lock(&g_known_mu);
    known_runs_json_locked(b);
    pthread_mutex_unlock(&g_known_mu);
}

static pthread_mutex_t g_known_save_mu = PTHREAD_MUTEX_INITIALIZER;

static void known_runs_write(void) {
    pthread_mutex_lock(&g_known_save_mu);
    buf b = {0};
    known_runs_json(&b);
    char path[MAX_PATH_LEN];
    known_runs_path(path, sizeof(path));
    buf_puts(&b, "\n");
    if (!write_file_atomic(path, b.ptr ? b.ptr : "", b.len))
        log_line("load: failed to save known runs to %s: %s", path, strerror(errno));
    buf_free(&b);
    pthread_mutex_unlock(&g_known_save_mu);
}

static bool known_run_from(const jv *e, known_run *k) {
    memset(k, 0, sizeof(*k));
    const char *model = jv_str(jv_get(e, "model"));
    const char *mode = jv_str(jv_get(e, "mode"));
    if (!model || !model[0] || !mode) return false;
    snprintf(k->model, sizeof(k->model), "%s", model);
    snprintf(k->mode, sizeof(k->mode), "%s", mode);
    const jv *ms = jv_get(e, "machines");
    for (int i = 0; i < jv_len(ms) && k->count < KNOWN_MACHINES_MAX; i++)
        if (jv_str(jv_at(ms, i))) snprintf(k->machines[k->count++], 64, "%s", jv_str(jv_at(ms, i)));
    const jv *sv = jv_get(e, "served");
    for (int i = 0; i < jv_len(sv) && k->served_count < RELOAD_SERVED_MAX; i++)
        if (jv_str(jv_at(sv, i)))
            snprintf(k->served[k->served_count++], RELOAD_SERVED_ID, "%s", jv_str(jv_at(sv, i)));
    return k->count > 0;
}

void known_runs_load(void) {
    char path[MAX_PATH_LEN];
    known_runs_path(path, sizeof(path));
    buf text = {0};
    if (!read_file(path, &text) || !text.ptr) { buf_free(&text); return; }
    jv *list = jv_parse(text.ptr);
    buf_free(&text);
    pthread_mutex_lock(&g_known_mu);
    g_known_count = 0;
    for (int i = 0; i < jv_len(list) && g_known_count < KNOWN_RUNS_MAX; i++)
        if (known_run_from(jv_at(list, i), &g_known[g_known_count])) g_known_count++;
    pthread_mutex_unlock(&g_known_mu);
    jv_free(list);
}

static void known_run_commit(const char *model, const char *body) {
    if (!model || !model[0] || !body || !body[0]) return;
    jv *b = jv_parse(body);
    if (!jv_is_obj(b)) { jv_free(b); return; }
    known_run k;
    memset(&k, 0, sizeof(k));
    snprintf(k.model, sizeof(k.model), "%s", model);
    const jv *workers = jv_get(b, "workers");
    const bool tensor = jv_is_true(jv_get(b, "tensorParallel"));
    bool helper = false;
    for (int i = 0; i < jv_len(workers); i++)
        if (strcmp(jv_s(jv_get(jv_at(workers, i), "role")), "helper") == 0) helper = true;
    snprintf(k.mode, sizeof(k.mode), "%s",
             helper ? "helper" : jv_len(workers) == 0 ? "single" : tensor ? "tensor" : "pipeline");
    snprintf(k.machines[k.count++], 64, "%s", g_node.node_id);
    for (int i = 0; i < jv_len(workers) && k.count < KNOWN_MACHINES_MAX; i++) {
        const char *node = jv_str(jv_get(jv_at(workers, i), "node"));
        if (node && node[0]) snprintf(k.machines[k.count++], 64, "%s", node);
    }
    jv_free(b);
    pthread_mutex_lock(&g_serving_mu);
    for (int i = 0; i < g_serving_count && k.served_count < RELOAD_SERVED_MAX; i++)
        snprintf(k.served[k.served_count++], RELOAD_SERVED_ID, "%s", g_serving_ids[i]);
    pthread_mutex_unlock(&g_serving_mu);
    pthread_mutex_lock(&g_known_mu);
    int at = -1;
    for (int i = 0; i < g_known_count; i++) if (strcmp(g_known[i].model, model) == 0) at = i;
    if (at < 0) {
        if (g_known_count >= KNOWN_RUNS_MAX) {
            memmove(&g_known[0], &g_known[1], sizeof(g_known[0]) * (KNOWN_RUNS_MAX - 1));
            g_known_count--;
        }
        at = g_known_count++;
    }
    g_known[at] = k;
    pthread_mutex_unlock(&g_known_mu);
    known_runs_write();
}

void known_run_ready(void) {
    char model[sizeof(g_reload_model)] = "", running[128] = "", body[sizeof(g_reload_body)] = "";
    pthread_mutex_lock(&g_instance_mu);
    snprintf(running, sizeof(running), "%s", g_instance.model_id);
    const bool bench = g_instance.bench_id[0] != '\0';
    pthread_mutex_unlock(&g_instance_mu);
    pthread_mutex_lock(&g_reload_mu);
    snprintf(model, sizeof(model), "%s", g_reload_model);
    snprintf(body, sizeof(body), "%s", g_reload_body);
    pthread_mutex_unlock(&g_reload_mu);
    if (bench || !model[0] || strcmp(model, running) != 0) return;
    known_run_commit(model, body);
}

static bool known_run_names(const known_run *k, const char *asked) {
    if (strcmp(k->model, asked) == 0) return true;
    for (int i = 0; i < k->served_count; i++) if (strcmp(k->served[i], asked) == 0) return true;
    return false;
}

bool known_run_find(const char *asked, known_run *out) {
    bool found = false;
    pthread_mutex_lock(&g_known_mu);
    for (int i = 0; i < g_known_count && !found; i++)
        if (known_run_names(&g_known[i], asked)) { *out = g_known[i]; found = true; }
    pthread_mutex_unlock(&g_known_mu);
    if (found) return true;
    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    for (int i = 0; snap && i < peerc && !found; i++) {
        const peer *p = &snap[i];
        if (!p->answered || p->offline || !p->supervisor[0]) continue;
        jv *sup = jv_parse(p->supervisor);
        const jv *list = jv_get(sup, "knownRuns");
        for (int k = 0; k < jv_len(list) && !found; k++) {
            known_run kr;
            if (known_run_from(jv_at(list, k), &kr) && known_run_names(&kr, asked)) { *out = kr; found = true; }
        }
        jv_free(sup);
    }
    free(snap);
    return found;
}

int v1_rows(v1_row *rows, int cap) {
    jv *kinds = NULL;
    {
        buf w = {0};
        buf_puts(&w, "{\"registry\":");
        payload_models(&w);
        buf_puts(&w, ",\"scan\":");
        payload_scan(&w);
        buf_puts(&w, ",\"catalog\":");
        payload_catalog(&w);
        buf_puts(&w, "}");
        jv *world = jv_parse(w.ptr ? w.ptr : "");
        char *k = world ? planner_kinds(world) : NULL;
        kinds = k ? jv_parse(k) : NULL;
        free(k);
        jv_free(world);
        buf_free(&w);
    }
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const bool keyed = here_keyed();
    int n = 0;
    char model_of[V1_MODELS_MAX][128], blend_mode[V1_MODELS_MAX][16];
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < reg.count && n < cap && n < V1_MODELS_MAX; i++) {
            const reg_entry *e = &reg.entries[i];
            if (!e->id || !e->id[0]) continue;
            const bool blend = blend_entry_p(e);
            if (blend != (pass == 1)) continue;
            const reg_entry *m = blend ? registry_get(&reg, registry_value(e, "blend")) : e;
            if (!m || blend_entry_p(m)) continue;
            if (kinds && strcmp(jv_s(jv_get(kinds, m->id)), "chat") != 0) continue;
            const char *file = kv(m, "model");
            if (!file[0]) continue;
            char path[MAX_PATH_LEN];
            entry_file_path(file, path, sizeof(path));
            struct stat st;
            const bool here = stat(path, &st) == 0;
            char *theirs = NULL;
            buf held = {0};
            here_holders_json(&held, m->id, here ? NULL : &theirs, NULL, NULL, keyed);
            const bool somewhere = here || (held.ptr && (strstr(held.ptr, "\"holders\"") || strstr(held.ptr, "\"slicedHolders\"")));
            buf_free(&held);
            char arch[64] = "", name[128] = "";
            if (here) {
                gguf_header *g = calloc(1, sizeof(*g));
                if (g) {
                    gguf_read_cached(path, g);
                    snprintf(arch, sizeof(arch), "%s", g->arch);
                    snprintf(name, sizeof(name), "%s", g->name);
                    free(g);
                }
            } else if (theirs) {
                const char *av = json_top_value(theirs, "arch", NULL);
                if (av && *av == '"') json_top_field(theirs, "arch", arch, sizeof(arch));
                const char *nv = json_top_value(theirs, "name", NULL);
                if (nv && *nv == '"') json_top_field(theirs, "name", name, sizeof(name));
            }
            free(theirs);
            if (!somewhere || v1_component_arch(arch)) continue;
            v1_row *r = &rows[n];
            memset(r, 0, sizeof(*r));
            snprintf(r->reg, sizeof(r->reg), "%s", e->id);
            snprintf(model_of[n], sizeof(model_of[n]), "%s", m->id);
            snprintf(blend_mode[n], sizeof(blend_mode[n]), "%s", blend ? registry_value(e, "mode") : "");
            const char *custom = kv(m, "title");
            if (blend) snprintf(r->base, sizeof(r->base), "%s (blend)", e->id);
            else if (custom[0]) snprintf(r->base, sizeof(r->base), "%s", custom);
            else v1_label(m->id, name, r->base, sizeof(r->base));
            r->vision = kv(m, "vision")[0] != '\0';
            const int declared = atoi(kv(m, "ctx"));
            r->ctx = declared > 0 ? declared : SUP_DEFAULT_CONTEXT;
            n++;
        }
    }
    registry_free(&reg);
    jv_free(kinds);
    bool twin[V1_MODELS_MAX] = {0};
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n && !twin[i]; j++) twin[i] = j != i && !strcmp(rows[i].base, rows[j].base);
    for (int i = 0; i < n; i++) {
        if (!twin[i]) continue;
        char named[V1_MODELS_ID];
        snprintf(named, sizeof(named), "%s \xC2\xB7 %s", rows[i].base, rows[i].reg);
        snprintf(rows[i].base, sizeof(rows[i].base), "%s", named);
    }
    for (int i = 0; i < n; i++) {
        char mode[16] = "";
        bool on = v1_running_model(model_of[i], mode, sizeof(mode));
        if (on && blend_mode[i][0]) on = !strcmp(mode, blend_mode[i]);
        rows[i].running = on;
        snprintf(rows[i].id, sizeof(rows[i].id), "%s", rows[i].base);
    }
    return n;
}
