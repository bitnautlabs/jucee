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

#include "cluster.h"

#include "access.h"

#include "launch.h"

#include "plan.h"

#include "relay.h"

#include "settings.h"

#include "setup.h"

#include "status.h"

#include "supervisor.h"

#include "update.h"

#include "util.h"

volatile double g_tp_world_failed_at = 0.0;

volatile double g_tp_carry_on_at = 0.0;

volatile double g_peer_link_broken_at = 0.0;

static DNSServiceRef g_browse_ref = NULL;

static DNSServiceRef g_reg_ref = NULL;

static DNSServiceRef g_ssh_browse_ref = NULL;

static DNSServiceRef g_lan_browse_ref = NULL;

static DNSServiceRef g_rfb_browse_ref = NULL;

static char g_reg_name[128] = "";

#define CLUSTER_HOST_DEFAULT "jucee"
#define CLUSTER_HOST_MAX 64
#define CLUSTER_HOST_TTL 20
#define CLUSTER_HOST_RETRY_SECONDS 10.0

static pthread_mutex_t g_cluster_host_mu = PTHREAD_MUTEX_INITIALIZER;
static bool g_cluster_host_loaded = false;
static char g_cluster_host[CLUSTER_HOST_MAX] = CLUSTER_HOST_DEFAULT;
static long g_cluster_host_epoch = 0;
static char g_cluster_host_want_fqdn[128] = "";
static char g_cluster_host_want_ip[INET_ADDRSTRLEN] = "";
static bool g_cluster_host_active = false;
static bool g_cluster_host_conflict = false;
static double g_cluster_host_retry_at = 0.0;

static DNSServiceRef g_alias_conn = NULL;
static DNSRecordRef g_alias_rec = NULL;
static char g_alias_fqdn[128] = "";
static char g_alias_ip[INET_ADDRSTRLEN] = "";
static bool g_alias_drop = false;

volatile bool g_worker_connected = false;

volatile bool g_route_reported = false;

volatile bool g_route_complete = false;

sup_g_expected g_expected;

sup_g_tp_workers g_tp_workers;

sup_g_helper g_helper;

sup_g_pull g_pull = {.mu = PTHREAD_MUTEX_INITIALIZER};

#define IFI_BAUDRATE_CEILING 4294967295ULL

__thread char t_sign_nonce[33];

__thread bool t_get_proven;
static __thread bool instance_refusal_proven;

char g_rdma_status[32];

int g_rdma_devices = -1;

int g_local_net_blocked = 0;

int g_firewall_blocked = 0;

static __thread int t_connect_err = 0;

static __thread bool t_connect_ok = false;

static __thread int t_connect_tried = 0;

static __thread double t_connect_elapsed = 0.0;

#define PEER_ROUTE_SECONDS 30.0

peer g_peers[PEER_MAX];

int g_peer_count = 0;

pthread_mutex_t g_peers_mu = PTHREAD_MUTEX_INITIALIZER;

static pthread_mutex_t g_nodes_save_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct { bool answered, mac; char model[48]; } device_info;

#define ROUTE_TRY_MS 600

typedef struct {
    char value[INET_ADDRSTRLEN];
    bool answered;
} address_answer;

#define RESOLVE_SECONDS 3.0

typedef struct {
    char host[256];
    char out[INET_ADDRSTRLEN];
    bool done;
    pthread_mutex_t mu;
} resolve_job;

#define PEER_LINKS_BODY (64 * 1024)

#define RUN_POLL_SECONDS 2.0

#define RUN_SILENT_POLLS 2

#define FAILOVER_MAX (EXPECTED_WORKERS_MAX + 1)

typedef struct {
    char lost[64];
    char node[64];
    char host[128];
    int port;
    char via_node[64];
    char via_host[128];
    int via_port;
    char why[512];
    char *body;
    char *raw;
} failover_entry;

static pthread_mutex_t g_failover_mu = PTHREAD_MUTEX_INITIALIZER;

static char g_failover_run[48] = "";

static failover_entry g_failover[FAILOVER_MAX];

static int g_failover_count = 0;

typedef struct {
    char host[128];
    int port;
    char node[64];
} sup_g_failover_members;

static sup_g_failover_members g_failover_members[EXPECTED_WORKERS_MAX];

static int g_failover_member_count = 0;

typedef enum {
    RUN_PEER_IN_RUN,
    RUN_PEER_SILENT,
    RUN_PEER_FAILED,
    RUN_PEER_HANDING_ON,
    RUN_PEER_STOPPED,
    RUN_PEER_ELSEWHERE,
} run_peer_word;

typedef struct {
    double last_answer;
    int silent_polls;
    int strikes;
    run_peer_word last;
} run_peer_watch;

typedef struct {
    char run_id[48];
    char hosts[384];
    int port;
    char node[64];
    char name[160];
} leader_watch;

#define CLUSTER_SKEW_S 60

#define CLUSTER_NONCES 1024

static pthread_mutex_t g_nonce_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct { long long t; char nonce[33]; } sup_g_nonces;

static sup_g_nonces g_nonces[CLUSTER_NONCES];

static int g_nonce_next = 0;

typedef enum { WATCH_SENT_MAIN, WATCH_RETAINED_MAIN, WATCH_PREPARING_MAIN } worker_main_state;
typedef enum { TRANSFER_REFUSED, TRANSFER_ACCEPTED, TRANSFER_WAIT_PREPARATION } launch_transfer_result;

typedef struct {
    double deadline;
    bool replanned_main;
} worker_transfer_limit;

typedef struct {
    char host[128];
    int port;
    char *body;
    char id[128];
    char model_path[MAX_PATH_LEN];
    bool slice;
    bool allow_topup;
    char last_pull[256];
    char **pulls;
    int pull_count;
    int pull_next;
    unsigned long stop_epoch;
    worker_main_state main_state;
    worker_transfer_limit limit;
} worker_watch;

static atomic_ulong transfer_stop_epoch;
static pthread_once_t transfer_epoch_once = PTHREAD_ONCE_INIT;

const char *iface_media_kind(int fd, const char *name);
void iface_driver_facts(const char *bsd, unsigned long long *rate, bool *thunderbolt);
unsigned long long iface_speed_bps(unsigned int ifindex);
void rdma_read(void);
void put_cables(buf *b, const peer_cable *c, int n);
static bool address_is_ours(const struct in_addr *want);
bool host_is_local(const char *host);
void peers_load(void);
peer *peers_snapshot(int *count);
static void peers_apply(const peer *p);
static void peers_forget(void);
static void peers_save(void);
void socket_watch_peer(int fd);
static int txt_ip_addresses(const unsigned char *txt, uint16_t len,
                            char out[][64], int max);
static uint16_t advertise_txt(unsigned char *out, size_t cap);
static void resolve_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                          DNSServiceErrorType err, const char *fullname,
                          const char *hosttarget, uint16_t port, uint16_t txtlen,
                          const unsigned char *txt, void *context);
bool mdns_resolve(const char *name, const char *regtype, const char *domain,
                         uint32_t iface, found_service *found);
static void device_info_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                              DNSServiceErrorType err, const char *fullname, uint16_t rrtype,
                              uint16_t rrclass, uint16_t rdlen, const void *rdata, uint32_t ttl,
                              void *context);
bool mdns_is_mac(const char *name, char model[48]);
static void browse_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                         DNSServiceErrorType err, const char *name, const char *regtype,
                         const char *domain, void *context);
static void register_reply(DNSServiceRef sd, DNSServiceFlags flags, DNSServiceErrorType err,
                           const char *name, const char *regtype, const char *domain,
                           void *context);
static void *mdns_loop(void *arg);
void mdns_start(void);
static void addr_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                       DNSServiceErrorType err, const char *hostname,
                       const struct sockaddr *address, uint32_t ttl, void *context);
static void *resolve_system_run(void *arg);
static bool resolve_system_v4(const char *host, char *out, size_t cap);
bool local_address_is_ours(const char *ip);
bool resolve_v4(const char *host, char *out, size_t cap);
static void peer_links_parse(peer *p, const char *body);
static void peer_links_fetch(peer *p);
static unsigned long long interfaces_digest(const char *body);
static void peer_probe(peer *p);
int peer_build_epoch(const peer *p);
bool peer_can_serve_build(const peer *p);
static void peer_refresh_addresses(peer *p);
void *probe_loop(void *arg);
static int link_find(const link_fact *links, int count, const char *a, const char *b);
void link_add(link_fact *links, int *count, const char *a, const char *b,
                     const char *from, bool answered, bool offline,
                     bool has_rtt, double rtt_ms, const peer_cable *cables, int cable_count);
bool peer_node_for_host(const char *host, char *out, size_t cap);
void peer_label_for(const char *host, int port, char *out, size_t cap);
static bool worker_joined(const char *host, int port, const char *layers,
                          const char *model_id);
static int run_poll_answer_ms(void);
static double awake_sec(void);
static void failover_clear_locked(void);
void failover_store(const char *run_id, const char *table, int count,
                           const char hosts[][128], const int *ports, const char nodes[][64]);
static void failover_node_of(const char *host, int port, char *out, size_t cap);
static void run_machine_label(const char *host, int port, char *out, size_t cap);
static bool failover_take(const char *run_id, const char *lost_node, failover_entry *out);
static void failover_entry_free(failover_entry *e);
char *failover_leader_entry_raw(const char *run_id);
static bool failover_launch(const failover_entry *e, const char *old_run,
                            const char *who, const char *said);
static run_peer_word run_peer_read(const char *host, int port, const char *run_id,
                                   bool after_ready, char *said, size_t said_cap,
                                   char *lost, size_t lost_cap);
static bool run_peer_rehome(const char *node, const char *host, int port, const char *run_id,
                            char *out, size_t out_cap, int *out_port);
static void run_worker_lost(pid_t pid, const char *kind, const char *who, const char *reason,
                            const char hosts[][128], const int *ports, int count, int lost,
                            bool accident, const char *run_id, const char *lost_node);
void run_refused(const char *run_id, const char *reason);
void worker_refusal(const char *host, int port, int status, const char *answer, char *out, size_t cap);
static void run_loss_reason(run_peer_word word, const char *who, const char *said,
                            bool starting, const char *layers, char *out, size_t cap);
static void run_peer_watch_begin(run_peer_watch *w, int count);
static bool run_peer_watch_note(run_peer_watch *w, run_peer_word word, bool link_broken);
static void watch_run_workers(pid_t pid, const char *kind, const char *run_id,
                              const char hosts[][128], const int *ports, int count);
static void host_csv_prepend_unique(char *out, size_t cap, const char *first, const char *list);

static run_peer_word leader_read(leader_watch *lw, char *said, size_t said_cap,
                                 char *lost, size_t lost_cap);
static void leader_lost_stop_slice(const char *run_id, const char *reason, bool cause);
static void *watch_run_leader(void *arg);
void leader_watch_start(const char *run_id, const char *watch_raw, const char *from_ip);
void *await_ready(void *arg);
void placement_read(const char *body, placement *pl);
bool placement_asked(const char *body);
static bool await_connected(int fd, int timeout_ms);
int connect_within(const char *host, int port, int timeout_ms);
int connect_peer_lan(const char *host, int port, int timeout_ms);
int connect_raw(const char *host, int port, unsigned ifindex, int timeout_ms);
static bool is_link_local_v4(const char *host);
static bool route_field_true(const char *obj, const char *key);
static int route_candidates_from_supervisor(const char *body, route_candidate *out, int cap);
int route_candidate_add(route_candidate *c, int n, int cap, const char *addr, bool known);
bool peer_route_choose(const route_candidate *c, int n, int port,
                              const peer_route *skip, peer_route *out);
bool peer_named_by(const peer *p, const char *host, bool ours);
static bool peer_route_for(const char *host, int port, peer_route *out);
bool peer_route_now(const char *host, int port, const peer_route *skip,
                           peer_route *out);
static void route_rate_text(const peer_route *r, char *out, size_t cap);
void route_describe(const peer_route *r, char *out, size_t cap);
static void peer_route_refresh(peer *p);
static bool route_host_iface(const char *addr, char *ifname);
static void route_resolve_poke(const char *addr);
static void peer_cables_refresh(peer *p);
int connect_on(const char *host, int port, unsigned ifindex, int timeout_ms);
static void cluster_key_path(char *out, size_t cap);
bool cluster_key(uint8_t key[32]);
bool cluster_mac_hex(const char *label, const char *data, char hex[65]);
bool cluster_run_token(const char *run_id, char hex[65]);
bool cluster_build_mac(const char *sha_hex, char mac_hex[65]);
static void cluster_mac(const uint8_t key[32], const char *method, const char *target, long long t,
                        const char *nonce, const void *body, size_t blen, uint8_t mac[CC_SHA256_DIGEST_LENGTH]);
void cluster_sign(buf *req, const char *method, const char *target, const void *body, size_t blen);
int cluster_verify(const char *method, const char *target, const void *body, size_t blen,
                          char *why, size_t cap);
bool peer_is_loopback(int fd);
void cluster_epoch_path(char *out, size_t cap);
long cluster_epoch(void);
bool cluster_epoch_write(long n);
void with_epoch(const char *data, char *out, size_t cap);
bool cluster_api_key(char hex[65]);
bool cluster_api_key_short(char out[20]);
int peer_send(const char *method, const char *host, int port,
                     const char *path, const char *body, buf *reply);
int peer_post(const char *host, int port, const char *path, const char *body,
                     buf *reply);
static void cluster_epoch_catch_up(const char *host, int port, const char *supervisor_body);
static void cluster_host_catch_up(const char *host, int port, const char *supervisor_body);
static void cluster_community_upload_catch_up(const char *host, int port, const char *supervisor_body);
void cluster_tell_all(const char *path, const char *body, int *told, int *others);
void cluster_tell_members(const char *path, const char *body, int *told, int *others);
static void worker_watch_free(worker_watch *w);
static void worker_watch_refused(const worker_watch *w, const char *reason);
static bool worker_watch_joined(const worker_watch *w);
static bool worker_watch_live(const worker_watch *w);
static bool worker_watch_stopped(const worker_watch *w);
static void *watch_worker(void *arg);
static bool watch_worker_start_plan(const char *host, int port, const char *body,
                                    const char *id, const char *model_path, char *const *pulls, int pull_count,
                                    worker_main_state main_state, bool slice, bool allow_topup, unsigned long stop_epoch,
                                    const char *last_pull, const char *dest_epoch, worker_transfer_limit limit);
static bool known_peer_ip(const char *host, int port, char *out, size_t cap);
bool peer_ip(const char *host, int port, char *out, size_t cap);
bool peer_log_address(const char *host, int port, char *out, size_t cap);
bool peer_address_query(const char *query, char *host, size_t cap, int *port);
bool local_peer_name(char *out, size_t cap);
int peer_get_whole(const char *host, int port, const char *path, buf *reply, size_t cap);
static void model_file_stamp(const struct stat *st, char out[COMPANION_SOURCE_ID_SIZE]);
static launch_transfer_result send_transfer_plan(buf *b, const char *host, int port, const char *ip,
    const char *id, const char *model_path, const char *launch_body, const char *answer, bool slice, bool allow_topup,
    unsigned long stop_epoch, worker_transfer_limit limit, bool watching, char *refused, size_t refused_cap);
bool send_model_then_start(buf *b, const char *host, int port, const char *ip,
                                  const char *id, const char *model_path,
                                  const char *launch_body, const char *answer, bool slice, bool allow_topup,
                                  unsigned long stop_epoch, char *refused, size_t refused_cap);
void cluster_launch_via(int fd, const char *body, const char *via_host, int via_port);
bool cluster_launch_send(int fd, const char *host, int port, const char *ip,
                                const char *body, const char *answer, unsigned long stop_epoch);
uint64_t kv_mem_size_bytes(const char *raw);
void body_with_self_worker(buf *out, const char *body, const char *leader_ip,
                                  int leader_port);
bool peer_supervisor_read(const char *host, int port, char *body);
void placement_engine_launch(engine_launch *el, const char *model_path, const char *ctx,
                                    const placement *pl, const char *arch, char *port_text);
int probe_serving_page(int port, const char *path, char *head, size_t head_cap);
static void serving_ids_read(pid_t pid);
bool peer_serving(const char *asked, char *node_id, size_t node_cap,
                         char *name, size_t name_cap,
                         char *host, size_t host_cap, int *port_out);
bool peer_remembering(const char *asked, char *node_id, size_t node_cap,
                             char *name, size_t name_cap,
                             char *host, size_t host_cap, int *port_out, double *at_out);
bool machine_address(const char *node, char *host, size_t hcap, int *port, bool *self);
void peers_supervisor_now(void);
bool peer_endpoint(const char *node_id, char *host, size_t host_cap, int *port_out);
void hardware_port_name(const char *ifname, char *out, size_t cap);
static void put_link_addresses(buf *b);
void serve_model_file(int cfd, const char *query);
bool cluster_key_write(const uint8_t key[32]);
void resolve_engine(void);

const char *iface_media_kind(int fd, const char *name) {
    if (fd < 0) return NULL;
    struct ifmediareq ifmr;
    memset(&ifmr, 0, sizeof(ifmr));
    snprintf(ifmr.ifm_name, sizeof(ifmr.ifm_name), "%s", name);
    if (ioctl(fd, SIOCGIFMEDIA, &ifmr) != 0) return NULL;
    const int type = IFM_TYPE(ifmr.ifm_active);
    if (type == IFM_IEEE80211) return "wifi";
    if (type == IFM_ETHER) return "ethernet";
    return NULL;
}

void iface_driver_facts(const char *bsd, unsigned long long *rate, bool *thunderbolt) {
    *rate = 0;
    *thunderbolt = false;
    if (!bsd || !bsd[0]) return;
    CFMutableDictionaryRef match = IOBSDNameMatching(IO_MAIN_PORT, 0, bsd);
    if (!match) return;
    const io_service_t itf = IOServiceGetMatchingService(IO_MAIN_PORT, match);
    if (!itf) return;
    io_registry_entry_t ctl = 0;
    if (IORegistryEntryGetParentEntry(itf, kIOServicePlane, &ctl) == KERN_SUCCESS) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(ctl, CFSTR("IOLinkSpeed"),
                                                      kCFAllocatorDefault, 0);
        if (v) {
            long long n = 0;
            if (CFGetTypeID(v) == CFNumberGetTypeID() &&
                CFNumberGetValue((CFNumberRef)v, kCFNumberSInt64Type, &n) && n > 0)
                *rate = (unsigned long long)n;
            CFRelease(v);
        }
        *thunderbolt = IOObjectConformsTo(ctl, "AppleThunderboltIPPort");
        IOObjectRelease(ctl);
    }
    IOObjectRelease(itf);
}

unsigned long long iface_speed_bps(unsigned int ifindex) {
    int mib[6] = { CTL_NET, PF_LINK, NETLINK_GENERIC, IFMIB_IFDATA,
                   (int)ifindex, IFDATA_GENERAL };
    struct ifmibdata d;
    size_t len = sizeof(d);
    memset(&d, 0, sizeof(d));
    if (sysctl(mib, 6, &d, &len, NULL, 0) != 0) return 0;
    unsigned long long rate = (unsigned long long)d.ifmd_data.ifi_baudrate;
    if (rate >= IFI_BAUDRATE_CEILING) {
        char name[IFNAMSIZ];
        unsigned long long driver = 0;
        bool thunderbolt = false;
        if (if_indextoname(ifindex, name)) iface_driver_facts(name, &driver, &thunderbolt);
        if (driver > rate) rate = driver;
    }
    return rate;
}

void rdma_read(void) {
    buf out = {0};
    char *const st[] = {"rdma_ctl", "status", NULL};
    if (wizard_run(st, NULL, NULL, &out, 10.0) >= 0 && out.ptr) {
        size_t n = strspn(out.ptr, "abcdefghijklmnopqrstuvwxyz");
        if (n > 0 && n < sizeof(g_rdma_status)) snprintf(g_rdma_status, sizeof(g_rdma_status), "%.*s", (int)n, out.ptr);
    }
    buf_free(&out);
    char *const dv[] = {"ibv_devices", NULL};
    if (wizard_run(dv, NULL, NULL, &out, 10.0) == 0) {
        g_rdma_devices = 0;
        for (const char *c = out.ptr ? out.ptr : ""; (c = strstr(c, "rdma_")) != NULL; c += 5) g_rdma_devices++;
    }
    buf_free(&out);
    log_line("rdma: %s, %d device(s) listed", g_rdma_status[0] ? g_rdma_status : "no rdma_ctl", g_rdma_devices);
}

void put_cables(buf *b, const peer_cable *c, int n) {
    buf_puts(b, ",\"cables\":[");
    for (int k = 0; k < n; k++) {
        buf_puts(b, k ? ",{\"via\":" : "{\"via\":");
        json_escape(b, c[k].via);
        buf_puts(b, ",\"addr\":");
        json_escape(b, c[k].addr);
        buf_puts(b, "}");
    }
    buf_puts(b, "]");
}

static bool address_is_ours(const struct in_addr *want) {
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) return false;
    bool ours = false;
    for (struct ifaddrs *ifa = ifs; ifa && !ours; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
        const struct sockaddr_in *a = (const struct sockaddr_in *)ifa->ifa_addr;
        if (a->sin_addr.s_addr == want->s_addr) ours = true;
    }
    freeifaddrs(ifs);
    return ours;
}

bool host_is_local(const char *host) {
    if (!host || !host[0]) return false;
    if (strcasecmp(host, "localhost") == 0 || strcmp(host, "127.0.0.1") == 0 ||
        strcmp(host, "::1") == 0)
        return true;

    struct in_addr literal;
    if (inet_pton(AF_INET, host, &literal) == 1) return address_is_ours(&literal);

    char ip[64] = "";
    if (!resolve_v4(host, ip, sizeof(ip))) return false;
    struct in_addr resolved;
    if (inet_pton(AF_INET, ip, &resolved) != 1) return false;
    return address_is_ours(&resolved);
}

void peers_load(void) {
    pthread_mutex_lock(&g_peers_mu);
    FILE *f = fopen(g_cfg.nodes_file, "r");
    if (!f) {
        pthread_mutex_unlock(&g_peers_mu);
        return;
    }
    char text[65536];
    size_t n = fread(text, 1, sizeof(text) - 1, f);
    fclose(f);
    text[n] = '\0';
    const char *at = text;
    while (*at && g_peer_count < PEER_MAX) {
        const char *open = strchr(at, '{');
        if (!open) break;
        const char *close = strpbrk(open, "}]");
        if (!close) break;
        char object[4096];
        size_t len = (size_t)(close - open) + 1;
        if (len >= sizeof(object)) len = sizeof(object) - 1;
        memcpy(object, open, len);
        object[len] = '\0';
        peer *p = &g_peers[g_peer_count];
        memset(p, 0, sizeof(*p));
        char port_text[16] = "", seen[32] = "";
        json_field(object, "nodeId", p->node_id, sizeof(p->node_id));
        json_field(object, "name", p->name, sizeof(p->name));
        json_field(object, "host", p->host, sizeof(p->host));
        json_field(object, "port", port_text, sizeof(port_text));
        json_field(object, "model", p->model, sizeof(p->model));
        json_field(object, "seenAt", seen, sizeof(seen));
        p->port = atoi(port_text);
        p->seen_at = atof(seen);
        {
            const char *list = strstr(object, "\"addresses\"");
            if (list) {
                list = strchr(list, '[');
                if (list) {
                    char quoted[PEER_ALT_MAX][64];
                    int n = 0;
                    for (const char *q = list; *q && *q != ']' && n < PEER_ALT_MAX; q++) {
                        if (*q != '"') continue;
                        q++;
                        size_t j = 0;
                        while (*q && *q != '"' && j + 1 < sizeof(quoted[0])) quoted[n][j++] = *q++;
                        quoted[n][j] = '\0';
                        if (j) n++;
                        if (!*q) break;
                    }
                    p->alt_count = n;
                    for (int a = 0; a < n; a++)
                        snprintf(p->alt[a], sizeof(p->alt[0]), "%s", quoted[a]);
                }
            }
        }
        if (!p->host[0] || p->port <= 0) {
            at = close + 1;
            continue;
        }
        if (!p->node_id[0]) {
            at = close + 1;
            continue;
        }
        bool duplicate = false;
        for (int j = 0; j < g_peer_count; j++) {
            if (g_peers[j].port == p->port && strcmp(g_peers[j].host, p->host) == 0) {
                if (p->seen_at > g_peers[j].seen_at) g_peers[j] = *p;
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            at = close + 1;
            continue;
        }
        if (p->seen_at > 0.0 && now_sec() - p->seen_at > (double)PEER_FORGET_SECONDS) {
            at = close + 1;
            continue;
        }
        p->ever_member = true;
        p->discovered_at = p->seen_at > 0.0 ? p->seen_at : now_sec();
        g_peer_count++;
        at = close + 1;
    }
    pthread_mutex_unlock(&g_peers_mu);
}

peer *peers_snapshot(int *count) {
    peer *out = calloc(PEER_MAX, sizeof(peer));
    if (!out) {
        *count = 0;
        return NULL;
    }
    pthread_mutex_lock(&g_peers_mu);
    const int n = g_peer_count;
    memcpy(out, g_peers, (size_t)n * sizeof(peer));
    pthread_mutex_unlock(&g_peers_mu);
    *count = n;
    return out;
}

static void peers_apply(const peer *p) {
    pthread_mutex_lock(&g_peers_mu);
    for (int i = 0; i < g_peer_count; i++) {
        if (g_peers[i].port == p->port && strcmp(g_peers[i].host, p->host) == 0) {
            const bool had_member = g_peers[i].ever_member;
            const double had_discovered = g_peers[i].discovered_at;
            g_peers[i] = *p;
            if (!p->answered && had_member) g_peers[i].ever_member = true;
            if (g_peers[i].discovered_at <= 0.0 && had_discovered > 0.0)
                g_peers[i].discovered_at = had_discovered;
            pthread_mutex_unlock(&g_peers_mu);
            return;
        }
    }
    if (g_peer_count < PEER_MAX) {
        g_peers[g_peer_count] = *p;
        g_peer_count++;
    }
    pthread_mutex_unlock(&g_peers_mu);
}

static void peers_forget(void) {
    pthread_mutex_lock(&g_peers_mu);
    int kept = 0;
    const double now = now_sec();
    for (int i = 0; i < g_peer_count; i++) {
        if (g_peers[i].offline && g_peers[i].ever_member && g_peers[i].seen_at > 0.0 &&
            now - g_peers[i].seen_at > (double)PEER_FORGET_SECONDS) {
            log_line("forgetting %s:%d: no response for %d s",
                     g_peers[i].host, g_peers[i].port, PEER_FORGET_SECONDS);
            continue;
        }
        if (g_peers[i].offline && !g_peers[i].ever_member) {
            const double ref_at = g_peers[i].seen_at > 0.0 ? g_peers[i].seen_at : g_peers[i].discovered_at;
            if (ref_at > 0.0 && now - ref_at > (double)PEER_FOREIGN_FORGET_SECONDS) {
                log_line("forgetting %s:%d: non-member unreachable for %d s",
                         g_peers[i].host, g_peers[i].port, PEER_FOREIGN_FORGET_SECONDS);
                continue;
            }
        }
        if (kept != i) g_peers[kept] = g_peers[i];
        kept++;
    }
    g_peer_count = kept;
    pthread_mutex_unlock(&g_peers_mu);
}

static void peers_save(void) {
    pthread_mutex_lock(&g_nodes_save_mu);
    int count = 0;
    peer *snap = peers_snapshot(&count);
    if (!snap) {
        pthread_mutex_unlock(&g_nodes_save_mu);
        return;
    }
    buf out = {0};
    buf_puts(&out, "[\n");
    bool first = true;
    for (int i = 0; i < count; i++) {
        if (!snap[i].ever_member) continue;
        buf line = {0};
        if (!first) buf_puts(&line, ",\n");
        first = false;
        buf_puts(&line, "  {\"nodeId\": ");
        json_escape(&line, snap[i].node_id);
        buf_puts(&line, ", \"name\": ");
        json_escape(&line, snap[i].name);
        buf_puts(&line, ", \"host\": ");
        json_escape(&line, snap[i].host);
        buf_printf(&line, ", \"port\": %d, \"model\": ", snap[i].port);
        if (snap[i].model[0]) json_escape(&line, snap[i].model);
        else buf_puts(&line, "null");
        buf_printf(&line, ", \"seenAt\": %lld, \"addresses\": [",
                   (long long)snap[i].seen_at);
        for (int a = 0; a < snap[i].alt_count; a++) {
            if (a) buf_puts(&line, ", ");
            json_escape(&line, snap[i].alt[a]);
        }
        buf_puts(&line, "]}");
        buf_puts(&out, line.ptr ? line.ptr : "");
        buf_free(&line);
    }
    if (!first) buf_puts(&out, "\n");
    buf_puts(&out, "]\n");
    if (!write_file_atomic(g_cfg.nodes_file, out.ptr ? out.ptr : "", out.len))
        log_line("peers: failed to save cluster list to %s: %s",
                 g_cfg.nodes_file, strerror(errno));
    buf_free(&out);
    free(snap);
    pthread_mutex_unlock(&g_nodes_save_mu);
}

void socket_watch_peer(int fd) {
    int on = 1, idle = 5, interval = 2, probes = 3;
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &on, sizeof(on));
#ifdef TCP_KEEPALIVE
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle));
#endif
#ifdef TCP_KEEPINTVL
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval, sizeof(interval));
#endif
#ifdef TCP_KEEPCNT
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &probes, sizeof(probes));
#endif
#ifdef TCP_RXT_CONNDROPTIME
    int drop = 10;
    setsockopt(fd, IPPROTO_TCP, TCP_RXT_CONNDROPTIME, &drop, sizeof(drop));
#endif
    (void)idle; (void)interval; (void)probes;
}

static int txt_ip_addresses(const unsigned char *txt, uint16_t len,
                            char out[][64], int max) {
    int n = 0;
    const unsigned char *p = txt;
    const unsigned char *end = txt + len;
    while (txt && p < end && n < max) {
        const unsigned size = *p++;
        if (size == 0 || p + size > end) break;
        if (size > 4 && strncmp((const char *)p, "ip", 2) == 0) {
            const char *eq = memchr(p, '=', size);
            if (eq && eq > (const char *)p + 2) {
                const size_t vlen = (size_t)((const char *)p + size - (eq + 1));
                char value[64];
                if (vlen < sizeof(value)) {
                    memcpy(value, eq + 1, vlen);
                    value[vlen] = '\0';
                    struct in_addr quad;
                    if (inet_pton(AF_INET, value, &quad) == 1)
                        snprintf(out[n++], 64, "%s", value);
                }
            }
        }
        p += size;
    }
    return n;
}

static uint16_t advertise_txt(unsigned char *out, size_t cap) {
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) return 0;
    uint16_t used = 0;
    int n = 0;
    for (struct ifaddrs *ifa = ifs; ifa && n < PEER_ALT_MAX; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
        if (ifa->ifa_flags & IFF_LOOPBACK) continue;
        if (!(ifa->ifa_flags & IFF_UP)) continue;
        const struct sockaddr_in *in = (const struct sockaddr_in *)ifa->ifa_addr;
        if (ntohl(in->sin_addr.s_addr) >> 24 == 169) continue;
        char text[64];
        if (!inet_ntop(AF_INET, &in->sin_addr, text, sizeof(text))) continue;
        char pair[80];
        const int len = snprintf(pair, sizeof(pair), "ip%d=%s", n, text);
        if (len < 1 || used + 1 + (size_t)len > cap) break;
        out[used++] = (unsigned char)len;
        memcpy(out + used, pair, (size_t)len);
        used += (uint16_t)len;
        n++;
    }
    freeifaddrs(ifs);
    return used;
}

static void resolve_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                          DNSServiceErrorType err, const char *fullname,
                          const char *hosttarget, uint16_t port, uint16_t txtlen,
                          const unsigned char *txt, void *context) {
    found_service *f = (found_service *)context;
    (void)sd; (void)flags; (void)iface; (void)fullname;
    if (err != kDNSServiceErr_NoError) {
        f->answered = true;
        return;
    }
    snprintf(f->host, sizeof(f->host), "%s", hosttarget ? hosttarget : "");
    size_t n = strlen(f->host);
    while (n > 0 && f->host[n - 1] == '.') f->host[--n] = '\0';
    f->port = (int)ntohs(port);
    f->addr_count = txt_ip_addresses(txt, txtlen, f->addr, PEER_ALT_MAX);
    f->answered = true;
}

bool mdns_resolve(const char *name, const char *regtype, const char *domain,
                         uint32_t iface, found_service *found) {
    memset(found, 0, sizeof(*found));
    DNSServiceRef ref = NULL;
    if (!domain || !domain[0]) domain = "local.";
    if (DNSServiceResolve(&ref, 0, iface, name, regtype, domain, resolve_reply, found)
        != kDNSServiceErr_NoError)
        return false;
    const int fd = DNSServiceRefSockFD(ref);
    const double deadline = now_sec() + 2.0;
    while (!found->answered && fd >= 0 && now_sec() < deadline) {
        fd_set set;
        FD_ZERO(&set);
        FD_SET(fd, &set);
        struct timeval tv = {0, 100000};
        if (select(fd + 1, &set, NULL, NULL, &tv) > 0) DNSServiceProcessResult(ref);
    }
    DNSServiceRefDeallocate(ref);
    return found->answered && found->host[0] != '\0' && found->port > 0;
}

static void device_info_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                              DNSServiceErrorType err, const char *fullname, uint16_t rrtype,
                              uint16_t rrclass, uint16_t rdlen, const void *rdata, uint32_t ttl,
                              void *context) {
    device_info *d = (device_info *)context;
    (void)sd; (void)flags; (void)iface; (void)fullname; (void)rrtype; (void)rrclass; (void)ttl;
    d->answered = true;
    if (err != kDNSServiceErr_NoError || !rdata) return;
    uint8_t len = 0;
    const char *model = TXTRecordGetValuePtr(rdlen, rdata, "model", &len);
    d->mac = model && len >= 3 && (memmem(model, len, "Mac", 3) != NULL);
    if (d->mac) snprintf(d->model, sizeof(d->model), "%.*s", (int)len, model);
}

bool mdns_is_mac(const char *name, char model[48]) {
    model[0] = '\0';
    char full[kDNSServiceMaxDomainName];
    if (DNSServiceConstructFullName(full, name, "_device-info._tcp.", "local.") != kDNSServiceErr_NoError)
        return false;
    device_info d = {false, false, ""};
    DNSServiceRef ref = NULL;
    if (DNSServiceQueryRecord(&ref, 0, 0, full, kDNSServiceType_TXT, kDNSServiceClass_IN,
                              device_info_reply, &d) != kDNSServiceErr_NoError)
        return false;
    const int fd = DNSServiceRefSockFD(ref);
    const double deadline = now_sec() + 1.0;
    while (!d.answered && fd >= 0 && now_sec() < deadline) {
        fd_set set;
        FD_ZERO(&set);
        FD_SET(fd, &set);
        struct timeval tv = {0, 100000};
        if (select(fd + 1, &set, NULL, NULL, &tv) > 0) DNSServiceProcessResult(ref);
    }
    DNSServiceRefDeallocate(ref);
    if (d.mac) snprintf(model, 48, "%s", d.model);
    return d.mac;
}

static void browse_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                         DNSServiceErrorType err, const char *name, const char *regtype,
                         const char *domain, void *context) {
    (void)sd; (void)context;
    if (err != kDNSServiceErr_NoError) return;
    if (!(flags & kDNSServiceFlagsAdd)) return;
    if (g_reg_name[0] && strcmp(name, g_reg_name) == 0) return;

    found_service found;
    if (!mdns_resolve(name, regtype, domain, iface, &found)) return;

    if (found.port == g_cfg.port && host_is_local(found.host)) return;

    peer probe_me;
    memset(&probe_me, 0, sizeof(probe_me));
    bool added = false, addresses_changed = false;
    pthread_mutex_lock(&g_peers_mu);
    int known_at = -1;
    for (int i = 0; i < g_peer_count; i++)
        if (g_peers[i].port == found.port && strcmp(g_peers[i].host, found.host) == 0)
            known_at = i;
    if (known_at >= 0) {
        peer *p2 = &g_peers[known_at];
        const int was = p2->alt_count;
        p2->alt_count = found.addr_count;
        for (int i = 0; i < found.addr_count; i++)
            snprintf(p2->alt[i], sizeof(p2->alt[0]), "%s", found.addr[i]);
        addresses_changed = p2->alt_count != was;
        probe_me = *p2;
    } else if (g_peer_count < PEER_MAX) {
        peer *p2 = &g_peers[g_peer_count++];
        memset(p2, 0, sizeof(*p2));
        p2->discovered_at = now_sec();
        snprintf(p2->name, sizeof(p2->name), "%s", name);
        snprintf(p2->host, sizeof(p2->host), "%s", found.host);
        p2->port = found.port;
        p2->alt_count = found.addr_count;
        for (int i = 0; i < found.addr_count; i++)
            snprintf(p2->alt[i], sizeof(p2->alt[0]), "%s", found.addr[i]);
        probe_me = *p2;
        added = true;
    }
    pthread_mutex_unlock(&g_peers_mu);
    if (addresses_changed)
        log_line("peer %s advertises %d addresses", probe_me.name, probe_me.alt_count);
    if (!added) return;
    log_line("found %s at %s:%d%s", name, found.host, found.port,
             found.addr_count > 1 ? " (more than one address)" : "");
    peer_probe(&probe_me);
    peers_apply(&probe_me);
    peers_save();
}

static void register_reply(DNSServiceRef sd, DNSServiceFlags flags, DNSServiceErrorType err,
                           const char *name, const char *regtype, const char *domain,
                           void *context) {
    (void)sd; (void)flags; (void)regtype; (void)domain; (void)context;
    if (err != kDNSServiceErr_NoError) {
        log_line("failed to register network name (%d)", (int)err);
        return;
    }
    snprintf(g_reg_name, sizeof(g_reg_name), "%s", name ? name : "");
}

static void cluster_host_path(char *out, size_t cap) {
    const char *at = strrchr(g_cfg.registry, '/');
    if (at) snprintf(out, cap, "%.*s/cluster-host", (int)(at - g_cfg.registry), g_cfg.registry);
    else snprintf(out, cap, "cluster-host");
}

bool cluster_host_normalize(const char *raw, char *out, size_t cap) {
    if (!out || cap == 0) return false;
    out[0] = '\0';
    if (!raw) return true;
    while (*raw && isspace((unsigned char)*raw)) raw++;
    size_t len = strlen(raw);
    while (len > 0 && isspace((unsigned char)raw[len - 1])) len--;
    if (len == 0) return true;
    char tmp[128];
    if (len >= sizeof(tmp)) return false;
    for (size_t i = 0; i < len; i++) tmp[i] = (char)tolower((unsigned char)raw[i]);
    tmp[len] = '\0';
    if (len > 0 && tmp[len - 1] == '.') tmp[--len] = '\0';
    if (len > 6 && strcmp(tmp + len - 6, ".local") == 0) {
        len -= 6;
        tmp[len] = '\0';
    }
    if (len == 0 || len > 63 || len >= cap) return false;
    if (tmp[0] == '-' || tmp[len - 1] == '-') return false;
    for (size_t i = 0; i < len; i++) {
        const unsigned char c = (unsigned char)tmp[i];
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-')) return false;
    }
    memcpy(out, tmp, len + 1);
    return true;
}

static void cluster_host_load_locked(void) {
    if (g_cluster_host_loaded) return;
    g_cluster_host_loaded = true;
    snprintf(g_cluster_host, sizeof(g_cluster_host), "%s", CLUSTER_HOST_DEFAULT);
    g_cluster_host_epoch = 0;
    char path[MAX_PATH_LEN];
    cluster_host_path(path, sizeof(path));
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[256] = "";
    if (fgets(line, sizeof(line), f)) {
        char tok[128] = "";
        long ep = 0;
        const int got = sscanf(line, "%127s %ld", tok, &ep);
        if (got >= 1) {
            if (strcmp(tok, "-") == 0) {
                g_cluster_host[0] = '\0';
                g_cluster_host_epoch = got >= 2 && ep > 0 ? ep : 0;
            } else {
                char norm[CLUSTER_HOST_MAX];
                if (cluster_host_normalize(tok, norm, sizeof(norm))) {
                    snprintf(g_cluster_host, sizeof(g_cluster_host), "%s", norm);
                    g_cluster_host_epoch = got >= 2 && ep > 0 ? ep : 0;
                }
            }
        }
    }
    fclose(f);
}

void cluster_host_load(void) {
    pthread_mutex_lock(&g_cluster_host_mu);
    cluster_host_load_locked();
    pthread_mutex_unlock(&g_cluster_host_mu);
}

void cluster_host_status(char *host, size_t host_cap, long *epoch, bool *active, bool *conflict) {
    pthread_mutex_lock(&g_cluster_host_mu);
    cluster_host_load_locked();
    if (host && host_cap) snprintf(host, host_cap, "%s", g_cluster_host);
    if (epoch) *epoch = g_cluster_host_epoch;
    if (active) *active = g_cluster_host_active;
    if (conflict) *conflict = g_cluster_host_conflict;
    pthread_mutex_unlock(&g_cluster_host_mu);
}

static bool cluster_host_is_desktop(const char *product) {
    if (!product || !product[0]) return false;
    return strstr(product, "MacBook") == NULL && strstr(product, "macbook") == NULL;
}

static bool iface_is_virtual(const char *name) {
    if (!name || !name[0]) return true;
    return strncmp(name, "bridge", 6) == 0 || strncmp(name, "vmenet", 6) == 0 ||
           strncmp(name, "utun", 4) == 0 || strncmp(name, "awdl", 4) == 0 ||
           strncmp(name, "llw", 3) == 0 || strncmp(name, "anpi", 4) == 0 ||
           strncmp(name, "ap", 2) == 0;
}

static bool cluster_host_lan_ip(char *out, size_t cap) {
    out[0] = '\0';
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) return false;
    const int sock = socket(AF_INET, SOCK_DGRAM, 0);
    char best[INET_ADDRSTRLEN] = "";
    int best_rank = -1;
    for (struct ifaddrs *ifa = ifs; ifa; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
        if (!(ifa->ifa_flags & IFF_UP) || (ifa->ifa_flags & IFF_LOOPBACK)) continue;
        if (iface_is_virtual(ifa->ifa_name)) continue;
        const struct sockaddr_in *in = (const struct sockaddr_in *)ifa->ifa_addr;
        char ip[INET_ADDRSTRLEN] = "";
        if (!inet_ntop(AF_INET, &in->sin_addr, ip, sizeof(ip))) continue;
        if (strncmp(ip, "127.", 4) == 0 || strncmp(ip, "169.254.", 8) == 0) continue;
        unsigned long long driver_rate = 0;
        bool tb = false;
        iface_driver_facts(ifa->ifa_name, &driver_rate, &tb);
        if (tb) continue;
        const char *kind = sock >= 0 ? iface_media_kind(sock, ifa->ifa_name) : NULL;
        int rank = -1;
        if (kind && strcmp(kind, "ethernet") == 0) rank = 2;
        else if (kind && strcmp(kind, "wifi") == 0) rank = 1;
        if (rank > best_rank) {
            best_rank = rank;
            snprintf(best, sizeof(best), "%s", ip);
        }
    }
    if (sock >= 0) close(sock);
    freeifaddrs(ifs);
    if (!best[0]) return false;
    snprintf(out, cap, "%s", best);
    return true;
}

void cluster_host_refresh(void) {
    char host[CLUSTER_HOST_MAX] = "";
    long snap_epoch = 0;
    pthread_mutex_lock(&g_cluster_host_mu);
    cluster_host_load_locked();
    snprintf(host, sizeof(host), "%s", g_cluster_host);
    snap_epoch = g_cluster_host_epoch;
    pthread_mutex_unlock(&g_cluster_host_mu);

    char want_fqdn[128] = "", want_ip[INET_ADDRSTRLEN] = "";
    if (g_cfg.advertise && !g_cfg.no_peers && host[0]) {
        const bool self_desk = cluster_host_is_desktop(g_node.product_name);
        bool outranked = false;
        pthread_mutex_lock(&g_peers_mu);
        for (int i = 0; i < g_peer_count && !outranked; i++) {
            const peer *p = &g_peers[i];
            if (!p->answered || p->offline || !p->member || !p->node_id[0]) continue;
            if (strcmp(p->node_id, g_node.node_id) == 0) continue;
            char phost[CLUSTER_HOST_MAX] = "";
            if (!p->supervisor[0]) continue;
            json_field(p->supervisor, "clusterHost", phost, sizeof(phost));
            if (!phost[0] || strcmp(phost, host) != 0) continue;
            char pprod[128] = "";
            json_field(p->supervisor, "productName", pprod, sizeof(pprod));
            const bool peer_desk = cluster_host_is_desktop(pprod);
            if ((peer_desk && !self_desk) ||
                (peer_desk == self_desk && strcmp(p->node_id, g_node.node_id) < 0)) {
                outranked = true;
            }
        }
        pthread_mutex_unlock(&g_peers_mu);
        if (!outranked && cluster_host_lan_ip(want_ip, sizeof(want_ip))) {
            snprintf(want_fqdn, sizeof(want_fqdn), "%s.local", host);
        }
    }

    pthread_mutex_lock(&g_cluster_host_mu);
    if (g_cluster_host_epoch != snap_epoch || strcmp(g_cluster_host, host) != 0) {
        pthread_mutex_unlock(&g_cluster_host_mu);
        return;
    }
    if (strcmp(g_cluster_host_want_fqdn, want_fqdn) != 0) {
        g_cluster_host_conflict = false;
        g_cluster_host_retry_at = 0.0;
    }
    snprintf(g_cluster_host_want_fqdn, sizeof(g_cluster_host_want_fqdn), "%s", want_fqdn);
    snprintf(g_cluster_host_want_ip, sizeof(g_cluster_host_want_ip), "%s", want_ip);
    pthread_mutex_unlock(&g_cluster_host_mu);
}

bool cluster_host_set(const char *raw, long epoch, bool from_peer, char *host_out, size_t host_cap,
                      char *why, size_t why_cap) {
    char norm[CLUSTER_HOST_MAX];
    if (!cluster_host_normalize(raw, norm, sizeof(norm))) {
        if (why && why_cap) {
            snprintf(why, why_cap,
                     "A cluster name uses letters, digits and hyphens (1 to 63 characters, no leading or trailing hyphen).");
        }
        return false;
    }
    pthread_mutex_lock(&g_cluster_host_mu);
    cluster_host_load_locked();
    if (from_peer && epoch <= g_cluster_host_epoch) {
        if (host_out && host_cap) snprintf(host_out, host_cap, "%s", g_cluster_host);
        pthread_mutex_unlock(&g_cluster_host_mu);
        return true;
    }
    long next_epoch = epoch;
    if (!from_peer) {
        const long now = (long)time(NULL);
        next_epoch = now > g_cluster_host_epoch ? now : g_cluster_host_epoch + 1;
    }
    char path[MAX_PATH_LEN];
    cluster_host_path(path, sizeof(path));
    char line[128];
    const int line_len = snprintf(line, sizeof(line), "%s %ld\n", norm[0] ? norm : "-", next_epoch);
    if (line_len <= 0 || (size_t)line_len >= sizeof(line) ||
        !write_file_atomic(path, line, (size_t)line_len)) {
        pthread_mutex_unlock(&g_cluster_host_mu);
        if (why && why_cap) snprintf(why, why_cap, "This machine could not write its cluster name.");
        return false;
    }
    snprintf(g_cluster_host, sizeof(g_cluster_host), "%s", norm);
    g_cluster_host_epoch = next_epoch;
    g_cluster_host_conflict = false;
    g_cluster_host_retry_at = 0.0;
    if (host_out && host_cap) snprintf(host_out, host_cap, "%s", g_cluster_host);
    pthread_mutex_unlock(&g_cluster_host_mu);
    log_line("cluster host: updated to %s (epoch %ld)", norm[0] ? norm : "(disabled)", next_epoch);
    cluster_host_refresh();
    return true;
}

static void cluster_host_reply(DNSServiceRef sd, DNSRecordRef rec, DNSServiceFlags flags,
                               DNSServiceErrorType err, void *context) {
    (void)sd; (void)rec; (void)flags; (void)context;
    if (err == kDNSServiceErr_NoError) {
        pthread_mutex_lock(&g_cluster_host_mu);
        g_cluster_host_active = true;
        g_cluster_host_conflict = false;
        pthread_mutex_unlock(&g_cluster_host_mu);
        return;
    }
    pthread_mutex_lock(&g_cluster_host_mu);
    g_cluster_host_active = false;
    if (err == kDNSServiceErr_NameConflict) g_cluster_host_conflict = true;
    g_cluster_host_retry_at = now_sec() + CLUSTER_HOST_RETRY_SECONDS;
    pthread_mutex_unlock(&g_cluster_host_mu);
    log_line("cluster host: %s rejected on the network (%d); retrying later",
             g_alias_fqdn[0] ? g_alias_fqdn : "alias", (int)err);
    g_alias_drop = true;
}

static void cluster_host_alias_drop(void) {
    if (g_alias_conn) {
        DNSServiceRefDeallocate(g_alias_conn);
        g_alias_conn = NULL;
    }
    g_alias_rec = NULL;
    g_alias_fqdn[0] = '\0';
    g_alias_ip[0] = '\0';
    g_alias_drop = false;
}

static void cluster_host_mdns_sync(void) {
    if (g_alias_drop) cluster_host_alias_drop();
    char want_fqdn[128] = "", want_ip[INET_ADDRSTRLEN] = "";
    bool conflict = false;
    double retry_at = 0.0;
    pthread_mutex_lock(&g_cluster_host_mu);
    snprintf(want_fqdn, sizeof(want_fqdn), "%s", g_cluster_host_want_fqdn);
    snprintf(want_ip, sizeof(want_ip), "%s", g_cluster_host_want_ip);
    conflict = g_cluster_host_conflict;
    retry_at = g_cluster_host_retry_at;
    pthread_mutex_unlock(&g_cluster_host_mu);

    if (!want_fqdn[0] || !want_ip[0]) {
        if (g_alias_conn) {
            log_line("cluster host: releasing %s", g_alias_fqdn);
            cluster_host_alias_drop();
        }
        pthread_mutex_lock(&g_cluster_host_mu);
        g_cluster_host_active = false;
        g_cluster_host_conflict = false;
        pthread_mutex_unlock(&g_cluster_host_mu);
        return;
    }
    if (g_alias_conn && strcmp(g_alias_fqdn, want_fqdn) == 0 && strcmp(g_alias_ip, want_ip) == 0) return;
    if (retry_at > 0.0 && now_sec() < retry_at) return;
    if (conflict) {
        pthread_mutex_lock(&g_cluster_host_mu);
        g_cluster_host_conflict = false;
        g_cluster_host_retry_at = 0.0;
        pthread_mutex_unlock(&g_cluster_host_mu);
    }
    cluster_host_alias_drop();
    struct in_addr addr;
    if (inet_pton(AF_INET, want_ip, &addr) != 1) return;
    if (DNSServiceCreateConnection(&g_alias_conn) != kDNSServiceErr_NoError || !g_alias_conn) {
        g_alias_conn = NULL;
        pthread_mutex_lock(&g_cluster_host_mu);
        g_cluster_host_active = false;
        g_cluster_host_retry_at = now_sec() + CLUSTER_HOST_RETRY_SECONDS;
        pthread_mutex_unlock(&g_cluster_host_mu);
        return;
    }
    const DNSServiceErrorType err = DNSServiceRegisterRecord(
        g_alias_conn, &g_alias_rec, kDNSServiceFlagsUnique, 0, want_fqdn,
        kDNSServiceType_A, kDNSServiceClass_IN, sizeof(addr), &addr,
        CLUSTER_HOST_TTL, cluster_host_reply, NULL);
    if (err != kDNSServiceErr_NoError) {
        cluster_host_alias_drop();
        pthread_mutex_lock(&g_cluster_host_mu);
        g_cluster_host_active = false;
        g_cluster_host_retry_at = now_sec() + CLUSTER_HOST_RETRY_SECONDS;
        pthread_mutex_unlock(&g_cluster_host_mu);
        return;
    }
    snprintf(g_alias_fqdn, sizeof(g_alias_fqdn), "%s", want_fqdn);
    snprintf(g_alias_ip, sizeof(g_alias_ip), "%s", want_ip);
    pthread_mutex_lock(&g_cluster_host_mu);
    g_cluster_host_active = true;
    g_cluster_host_conflict = false;
    g_cluster_host_retry_at = 0.0;
    pthread_mutex_unlock(&g_cluster_host_mu);
    log_line("cluster host: advertising %s -> %s", want_fqdn, want_ip);
}

static void *mdns_loop(void *arg) {
    (void)arg;
    for (;;) {
        cluster_host_mdns_sync();
        const int bfd = g_browse_ref ? DNSServiceRefSockFD(g_browse_ref) : -1;
        const int rfd = g_reg_ref ? DNSServiceRefSockFD(g_reg_ref) : -1;
        const int sfd = g_ssh_browse_ref ? DNSServiceRefSockFD(g_ssh_browse_ref) : -1;
        const int lfd = g_lan_browse_ref ? DNSServiceRefSockFD(g_lan_browse_ref) : -1;
        const int ffd = g_rfb_browse_ref ? DNSServiceRefSockFD(g_rfb_browse_ref) : -1;
        const int afd = g_alias_conn ? DNSServiceRefSockFD(g_alias_conn) : -1;
        int maxfd = bfd > rfd ? bfd : rfd;
        if (sfd > maxfd) maxfd = sfd;
        if (lfd > maxfd) maxfd = lfd;
        if (ffd > maxfd) maxfd = ffd;
        if (afd > maxfd) maxfd = afd;
        if (maxfd < 0) return NULL;
        fd_set set;
        FD_ZERO(&set);
        if (bfd >= 0) FD_SET(bfd, &set);
        if (rfd >= 0) FD_SET(rfd, &set);
        if (sfd >= 0) FD_SET(sfd, &set);
        if (lfd >= 0) FD_SET(lfd, &set);
        if (ffd >= 0) FD_SET(ffd, &set);
        if (afd >= 0) FD_SET(afd, &set);
        struct timeval tv = {0, 200000};
        if (select(maxfd + 1, &set, NULL, NULL, &tv) <= 0) continue;
        if (bfd >= 0 && FD_ISSET(bfd, &set)) DNSServiceProcessResult(g_browse_ref);
        if (rfd >= 0 && FD_ISSET(rfd, &set)) DNSServiceProcessResult(g_reg_ref);
        if (sfd >= 0 && FD_ISSET(sfd, &set)) DNSServiceProcessResult(g_ssh_browse_ref);
        if (lfd >= 0 && FD_ISSET(lfd, &set)) DNSServiceProcessResult(g_lan_browse_ref);
        if (ffd >= 0 && FD_ISSET(ffd, &set)) DNSServiceProcessResult(g_rfb_browse_ref);
        if (afd >= 0 && FD_ISSET(afd, &set)) {
            if (DNSServiceProcessResult(g_alias_conn) != kDNSServiceErr_NoError) {
                pthread_mutex_lock(&g_cluster_host_mu);
                g_cluster_host_active = false;
                g_cluster_host_retry_at = now_sec() + CLUSTER_HOST_RETRY_SECONDS;
                pthread_mutex_unlock(&g_cluster_host_mu);
                g_alias_drop = true;
            }
        }
        if (g_alias_drop) cluster_host_alias_drop();
    }
    return NULL;
}

void mdns_start(void) {
    cluster_host_load();
    if (DNSServiceBrowse(&g_browse_ref, 0, 0, g_cfg.service, NULL, browse_reply, NULL)
        != kDNSServiceErr_NoError) {
        log_line("failed to start peer discovery; no machines will be discovered");
        g_browse_ref = NULL;
    }
    if (DNSServiceBrowse(&g_ssh_browse_ref, 0, 0, "_ssh._tcp", NULL, ssh_browse_reply, NULL)
        != kDNSServiceErr_NoError) {
        log_line("failed to start Remote Login discovery; setup wizard will only list Jucee machines");
        g_ssh_browse_ref = NULL;
    }
    if (DNSServiceBrowse(&g_lan_browse_ref, 0, 0, "_companion-link._tcp", NULL, lan_browse_reply, (void *)1)
        != kDNSServiceErr_NoError) {
        g_lan_browse_ref = NULL;
    }
    if (DNSServiceBrowse(&g_rfb_browse_ref, 0, 0, "_rfb._tcp", NULL, lan_browse_reply, (void *)2)
        != kDNSServiceErr_NoError) {
        g_rfb_browse_ref = NULL;
    }
    if (g_cfg.advertise) {
        unsigned char txt[PEER_ALT_MAX * 24];
        const uint16_t txt_len = advertise_txt(txt, sizeof(txt));
        if (DNSServiceRegister(&g_reg_ref, 0, 0, g_node.friendly_name, g_cfg.service, NULL,
                               NULL, htons((uint16_t)g_cfg.port), txt_len, txt,
                               register_reply, NULL) != kDNSServiceErr_NoError) {
            log_line("failed to advertise this machine on the network");
            g_reg_ref = NULL;
        } else {
            log_line("advertising %s on port %d", g_cfg.service, g_cfg.port);
        }
    } else {
        if (strncmp(g_cfg.host, "127.", 4) == 0)
            log_line("not advertising %s (bound to %s, localhost only)",
                     g_cfg.service, g_cfg.host);
        else
            log_line("not advertising %s (--no-advertise or --no-peers)", g_cfg.service);
    }
    cluster_host_refresh();
    pthread_t thread;
    if (pthread_create(&thread, NULL, mdns_loop, NULL) == 0) pthread_detach(thread);
}

static void addr_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                       DNSServiceErrorType err, const char *hostname,
                       const struct sockaddr *address, uint32_t ttl, void *context) {
    address_answer *a = (address_answer *)context;
    (void)sd; (void)flags; (void)iface; (void)hostname; (void)ttl;
    if (err != kDNSServiceErr_NoError || !address) {
        a->answered = true;
        return;
    }
    if (address->sa_family != AF_INET) return;
    const struct sockaddr_in *in = (const struct sockaddr_in *)address;
    if (inet_ntop(AF_INET, &in->sin_addr, a->value, sizeof(a->value)))
        a->answered = true;
}

static void *resolve_system_run(void *arg) {
    resolve_job *j = arg;
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    char text[INET_ADDRSTRLEN] = "";
    if (getaddrinfo(j->host, NULL, &hints, &res) == 0 && res) {
        inet_ntop(AF_INET, &((struct sockaddr_in *)res->ai_addr)->sin_addr,
                  text, sizeof(text));
        freeaddrinfo(res);
    }
    pthread_mutex_lock(&j->mu);
    snprintf(j->out, sizeof(j->out), "%s", text);
    j->done = true;
    pthread_mutex_unlock(&j->mu);
    return NULL;
}

static bool resolve_system_v4(const char *host, char *out, size_t cap) {
    resolve_job *j = calloc(1, sizeof(*j));
    if (!j) return false;
    snprintf(j->host, sizeof(j->host), "%s", host);
    pthread_mutex_init(&j->mu, NULL);
    pthread_t th;
    if (pthread_create(&th, NULL, resolve_system_run, j) != 0) {
        pthread_mutex_destroy(&j->mu);
        free(j);
        return false;
    }
    pthread_detach(th);
    const double deadline = now_sec() + RESOLVE_SECONDS;
    bool answered = false;
    while (now_sec() < deadline) {
        pthread_mutex_lock(&j->mu);
        answered = j->done;
        if (answered) snprintf(out, cap, "%s", j->out);
        pthread_mutex_unlock(&j->mu);
        if (answered) break;
        struct timespec pause = {0, 20 * 1000 * 1000};
        nanosleep(&pause, NULL);
    }
    if (!answered) return false;
    pthread_mutex_destroy(&j->mu);
    free(j);
    return out[0] != '\0';
}

bool local_address_is_ours(const char *ip) {
    if (!ip || !ip[0]) return false;
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) return false;
    bool ours = false;
    for (struct ifaddrs *ifa = ifs; ifa && !ours; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
        const struct sockaddr_in *in = (const struct sockaddr_in *)ifa->ifa_addr;
        char text[INET_ADDRSTRLEN] = "";
        if (!inet_ntop(AF_INET, &in->sin_addr, text, sizeof(text))) continue;
        if (strcmp(text, ip) == 0) ours = true;
    }
    freeifaddrs(ifs);
    return ours;
}

static bool address_on_local_subnet(const char *ip) {
    if (!ip || !ip[0]) return false;
    struct in_addr cand;
    if (inet_pton(AF_INET, ip, &cand) != 1) return false;
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) return false;
    bool shared = false;
    for (struct ifaddrs *ifa = ifs; ifa && !shared; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || !ifa->ifa_netmask) continue;
        if (ifa->ifa_addr->sa_family != AF_INET) continue;
        if ((ifa->ifa_flags & IFF_LOOPBACK) || !(ifa->ifa_flags & IFF_UP)) continue;
        const struct sockaddr_in *own = (const struct sockaddr_in *)ifa->ifa_addr;
        const uint32_t mask = ((const struct sockaddr_in *)ifa->ifa_netmask)->sin_addr.s_addr;
        if (!mask) continue;
        if ((own->sin_addr.s_addr & mask) == (cand.s_addr & mask)) shared = true;
    }
    freeifaddrs(ifs);
    return shared;
}

bool resolve_v4(const char *host, char *out, size_t cap) {
    struct in_addr addr;
    if (inet_pton(AF_INET, host, &addr) == 1) {
        snprintf(out, cap, "%s", host);
        return true;
    }
    if (!strstr(host, ".local")) return resolve_system_v4(host, out, cap);
    address_answer answer;
    memset(&answer, 0, sizeof(answer));
    DNSServiceRef ref = NULL;
    if (DNSServiceGetAddrInfo(&ref, 0, 0, kDNSServiceProtocol_IPv4, host,
                              addr_reply, &answer) != kDNSServiceErr_NoError)
        return false;
    const int fd = DNSServiceRefSockFD(ref);
    const double deadline = now_sec() + 3.0;
    while (!answer.answered && fd >= 0 && now_sec() < deadline) {
        fd_set set;
        FD_ZERO(&set);
        FD_SET(fd, &set);
        struct timeval tv = {0, 100000};
        if (select(fd + 1, &set, NULL, NULL, &tv) > 0) DNSServiceProcessResult(ref);
    }
    DNSServiceRefDeallocate(ref);
    if (!answer.value[0]) return false;
    snprintf(out, cap, "%s", answer.value);
    return true;
}

static void peer_links_parse(peer *p, const char *body) {
    p->link_count = 0;
    const char *marker = "\"nodeId\":\"";
    const char *at = body;
    while (p->link_count < PEER_LINK_MAX) {
        const char *hit = strstr(at, marker);
        if (!hit) break;
        const char *next = strstr(hit + strlen(marker), marker);
        size_t obj_len = next ? (size_t)(next - hit) : strlen(hit);
        char object[2048];
        if (obj_len >= sizeof(object)) obj_len = sizeof(object) - 1;
        memcpy(object, hit, obj_len);
        object[obj_len] = '\0';
        peer_link *l = &p->links[p->link_count];
        memset(l, 0, sizeof(*l));
        json_field(object, "nodeId", l->node_id, sizeof(l->node_id));
        char text[32] = "";
        json_field(object, "offline", text, sizeof(text));
        l->offline = strcmp(text, "true") == 0;
        const char *probe = strstr(object, "\"probe\":{");
        const char *where = probe ? probe : object;
        json_field(where, "answered", text, sizeof(text));
        l->answered = strcmp(text, "true") == 0;
        json_field(where, "rttMs", text, sizeof(text));
        l->rtt_ms = (l->answered && text[0] && strcmp(text, "null") != 0)
                    ? atof(text) : 0.0;
        const char *cab = strstr(object, "\"cables\":[");
        const char *cab_end = cab ? strchr(cab, ']') : NULL;
        while (cab && cab_end && l->cable_count < PEER_CABLE_MAX &&
               (cab = strchr(cab, '{')) != NULL && cab < cab_end) {
            const char *shut = strchr(cab, '}');
            if (!shut || shut > cab_end) break;
            char one[256];
            const size_t n = (size_t)(shut - cab + 1);
            if (n < sizeof(one)) {
                memcpy(one, cab, n);
                one[n] = '\0';
                peer_cable *c = &l->cables[l->cable_count];
                json_field(one, "via", c->via, sizeof(c->via));
                json_field(one, "addr", c->addr, sizeof(c->addr));
                if (c->via[0] && c->addr[0]) l->cable_count++;
            }
            cab = shut + 1;
        }
        if (l->node_id[0]) p->link_count++;
        at = hit + strlen(marker);
    }
}

static void peer_links_fetch(peer *p) {
    p->link_count = 0;
    char *body = malloc(PEER_LINKS_BODY);
    if (!body) return;
    if (http_get_body(p->ip, p->port, "/peers/links", body, PEER_LINKS_BODY))
        peer_links_parse(p, body);
    free(body);
}

static unsigned long long interfaces_digest(const char *body) {
    const char *key = body ? strstr(body, "\"interfaces\"") : NULL;
    if (!key) return 0;
    const char *open = strchr(key, '[');
    if (!open) return 0;
    unsigned long long h = 1469598103934665603ULL;
    int depth = 0;
    for (const char *c = open; *c; c++) {
        h = (h ^ (unsigned char)*c) * 1099511628211ULL;
        if (*c == '{' || *c == '[') depth++;
        else if (*c == '}' || *c == ']') { if (--depth == 0) break; }
    }
    return h;
}

static void peer_probe_one(peer *p, bool *lan_blocked_out, bool *lan_reachable_out) {
    if (lan_blocked_out) *lan_blocked_out = false;
    if (lan_reachable_out) *lan_reachable_out = false;
    char answer[PEER_SUPERVISOR_BODY];
    if (!p->ip[0] && now_sec() - p->ip_at > 300.0) {
        p->ip_at = now_sec();
        if (!resolve_v4(p->host, p->ip, sizeof(p->ip))) p->ip[0] = '\0';
    }
    if (!p->ip[0] && p->alt_count == 0) {
        p->answered = false;
        p->link_count = 0;
        if (!p->offline) log_line("peer %s is not responding", p->host);
        p->offline = true;
        return;
    }
    char candidates[PEER_ALT_MAX + 1][64];
    int candidate_count = 0;
    if (p->ip[0] && !is_link_local_v4(p->ip))
        snprintf(candidates[candidate_count++], sizeof(candidates[0]), "%s", p->ip);
    for (int i = 0; i < p->alt_count && candidate_count < PEER_ALT_MAX + 1; i++) {
        if (is_link_local_v4(p->alt[i])) continue;
        if (p->ip[0] && strcmp(p->alt[i], p->ip) == 0) continue;
        snprintf(candidates[candidate_count++], sizeof(candidates[0]), "%s", p->alt[i]);
    }
    if (p->ip[0] && is_link_local_v4(p->ip) && candidate_count < PEER_ALT_MAX + 1)
        snprintf(candidates[candidate_count++], sizeof(candidates[0]), "%s", p->ip);
    for (int i = 0; i < p->alt_count && candidate_count < PEER_ALT_MAX + 1; i++) {
        if (!is_link_local_v4(p->alt[i])) continue;
        if (p->ip[0] && strcmp(p->alt[i], p->ip) == 0) continue;
        snprintf(candidates[candidate_count++], sizeof(candidates[0]), "%s", p->alt[i]);
    }
    double asked_at = now_sec();
    p->answered = false;
    bool answered_proven = false;
    bool saw_lan_blocked = false;
    bool saw_lan_reachable = false;
    int other_node = -1;
    for (int pass = 0; pass < 2 && !p->answered; pass++) {
        for (int i = 0; i < candidate_count; i++) {
            if (pass == 1 && i != other_node) continue;
            if (strcmp(candidates[i], "127.0.0.1") != 0 &&
                p->port == g_cfg.port && local_address_is_ours(candidates[i])) continue;
            asked_at = now_sec();
            if (http_get_direct(candidates[i], p->port, 0, "/supervisor", answer, sizeof(answer), 0)) {
                answered_proven = t_get_proven;
                char answered_node[64] = "";
                json_field(answer, "nodeId", answered_node, sizeof(answered_node));
                if (!answered_node[0]) {
                    log_line("peer %s: %s is not a supervisor; trying next address",
                             p->name[0] ? p->name : p->host, candidates[i]);
                    continue;
                }
                if (strcmp(answered_node, g_node.node_id) == 0) {
                    log_line("peer %s: %s returned this machine's own ID; trying next address",
                             p->name, candidates[i]);
                    continue;
                }
                if (pass == 0 && p->node_id[0] && strcmp(answered_node, p->node_id) != 0) {
                    if (other_node < 0) other_node = i;
                    continue;
                }
                cluster_epoch_catch_up(candidates[i], p->port, answer);
                if (strcmp(candidates[i], p->ip) != 0) {
                    log_line("peer %s responded at %s instead of %s", p->name, candidates[i],
                             p->ip[0] ? p->ip : "its advertised address");
                    snprintf(p->ip, sizeof(p->ip), "%s", candidates[i]);
                }
                p->answered = true;
                break;
            } else if (strcmp(candidates[i], "127.0.0.1") != 0 &&
                       !is_link_local_v4(candidates[i]) &&
                       !local_address_is_ours(candidates[i])) {
                if (t_connect_ok || t_connect_err == ECONNREFUSED) {
                    saw_lan_reachable = true;
                } else if ((t_connect_err == EHOSTUNREACH || t_connect_err == EPERM) &&
                           address_on_local_subnet(candidates[i])) {
                    saw_lan_blocked = true;
                }
            }
        }
    }
    if (!p->answered && p->route.addr[0]) {
        asked_at = now_sec();
        if (http_get_direct(p->route.addr, p->port, p->route.ifindex, "/supervisor",
                            answer, sizeof(answer), 0)) {
            char answered_node[64] = "";
            json_field(answer, "nodeId", answered_node, sizeof(answered_node));
            if (answered_node[0] && strcmp(answered_node, g_node.node_id) != 0 &&
                (!p->node_id[0] || strcmp(answered_node, p->node_id) == 0)) {
                answered_proven = t_get_proven;
                cluster_epoch_catch_up(p->route.addr, p->port, answer);
                if (!p->ip[0]) snprintf(p->ip, sizeof(p->ip), "%s", p->route.addr);
                p->answered = true;
            }
        }
    }
    const double answered_at = now_sec();
    p->rtt_ms = p->answered && answered_at >= asked_at
                ? (answered_at - asked_at) * 1000.0 : 0.0;
    if (!p->answered) {
        if (saw_lan_reachable) {
            __atomic_store_n(&g_local_net_blocked, 0, __ATOMIC_RELAXED);
            if (lan_reachable_out) *lan_reachable_out = true;
        } else if (saw_lan_blocked) {
            if (lan_blocked_out) *lan_blocked_out = true;
        }
        p->link_count = 0;
        memset(&p->route, 0, sizeof(p->route));
        p->route_at = 0.0;
        if (!p->offline) log_line("peer %s:%d is not responding", p->ip, p->port);
        p->offline = true;
        p->member = false;
        p->ip[0] = '\0';
        p->ip_at = 0.0;
        return;
    }
    __atomic_store_n(&g_local_net_blocked, 0, __ATOMIC_RELAXED);
    if (lan_reachable_out) *lan_reachable_out = true;
    {
        uint8_t probe[32];
        const bool keyed = cluster_key(probe);
        memset(probe, 0, sizeof(probe));
        const bool member = !keyed || answered_proven;
        if (!member && (p->member || !p->member_seen))
            log_line("peer %s failed cluster key check (listed, but won't exchange data with it)",
                     p->name[0] ? p->name : p->host);
        p->member = member;
        p->member_seen = true;
        p->ever_member = member;
    }
    if (p->member && p->ip[0]) {
        cluster_host_catch_up(p->ip, p->port, answer);
        cluster_community_upload_catch_up(p->ip, p->port, answer);
    }
    const bool usable = strlen(answer) + 1 < sizeof(answer) && json_object_whole(answer);
    if (usable) {
        snprintf(p->supervisor, sizeof(p->supervisor), "%s", answer);
        const unsigned long long sig = interfaces_digest(answer);
        if (sig && p->ifaces_sig && sig != p->ifaces_sig) {
            p->route_at = 0.0;
            p->cables_at = 0.0;
        }
        if (sig) p->ifaces_sig = sig;
        if (p->cables_pending || now_sec() - p->cables_at > PEER_ROUTE_SECONDS) {
            const int was_cables = p->cable_count;
            peer_cables_refresh(p);
            if (p->cable_count != was_cables) p->route_at = 0.0;
        }
        if (!p->route.addr[0] || now_sec() - p->route_at > PEER_ROUTE_SECONDS)
            peer_route_refresh(p);
        if (p->route.addr[0]) {
            const double t0 = now_sec();
            const int fd = connect_raw(p->route.addr, p->port, p->route.ifindex, ROUTE_TRY_MS);
            p->route.rtt_ms = fd >= 0 ? (now_sec() - t0) * 1000.0 : 0.0;
            if (fd >= 0) close(fd);
        }
        char node[64] = "", name[128] = "", model[128] = "";
        json_field(answer, "nodeId", node, sizeof(node));
        if (node[0]) snprintf(p->node_id, sizeof(p->node_id), "%s", node);
        char build[64] = "";
        json_field(answer, "git", build, sizeof(build));
        if (build[0]) snprintf(p->build, sizeof(p->build), "%s", build);
        const char *node_at = strstr(answer, "\"node\"");
        if (node_at) {
            json_field(node_at, "friendlyName", name, sizeof(name));
            if (name[0]) snprintf(p->name, sizeof(p->name), "%s", name);
        }
        const char *inst_at = strstr(answer, "\"instance\"");
        if (inst_at) {
            json_field(inst_at, "modelId", model, sizeof(model));
            if (model[0] && strcmp(model, "null") != 0)
                snprintf(p->model, sizeof(p->model), "%s", model);
            else
                p->model[0] = '\0';
        }
        registry_pull(p);
    } else {
        if (p->supervisor[0])
            log_line("peer %s returned an unreadable response",
                     p->name[0] ? p->name : p->host);
        p->supervisor[0] = '\0';
    }
    p->seen_at = (double)time(NULL);
    p->offline = false;
    peer_links_fetch(p);
}

static void peer_probe(peer *p) {
    peer_probe_one(p, NULL, NULL);
}

int peer_build_epoch(const peer *p) {
    char text[32] = "";
    json_field(p->supervisor, "epoch", text, sizeof(text));
    return text[0] ? atoi(text) : 0;
}

bool peer_can_serve_build(const peer *p) {
    char text[16] = "";
    json_field(p->supervisor, "appBundle", text, sizeof(text));
    return strcmp(text, "true") == 0;
}

static void peer_refresh_addresses(peer *p) {
    if (!p->name[0]) return;
    found_service found;
    if (!mdns_resolve(p->name, g_cfg.service, NULL, 0, &found)) return;
    if (found.addr_count == p->alt_count) {
        bool same = true;
        for (int i = 0; i < found.addr_count && same; i++)
            same = strcmp(found.addr[i], p->alt[i]) == 0;
        if (same) return;
    }
    p->alt_count = found.addr_count;
    for (int i = 0; i < found.addr_count; i++)
        snprintf(p->alt[i], sizeof(p->alt[0]), "%s", found.addr[i]);
    log_line("peer %s now advertises %d addresses", p->name, p->alt_count);
}

static pthread_mutex_t g_probe_wake_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_probe_wake_cv = PTHREAD_COND_INITIALIZER;
static unsigned long g_probe_wake_seq = 0;
static unsigned long g_probe_done_seq = 0;
static int g_probe_loop_running = 0;

void peers_wake_probe(void) {
    pthread_mutex_lock(&g_probe_wake_mu);
    g_probe_wake_seq++;
    pthread_cond_broadcast(&g_probe_wake_cv);
    pthread_mutex_unlock(&g_probe_wake_mu);
}

void peers_probe_sync(double timeout_s) {
    if (!__atomic_load_n(&g_probe_loop_running, __ATOMIC_RELAXED) || timeout_s <= 0.0) {
        peers_wake_probe();
        return;
    }
    int count = 0;
    peer *snap = peers_snapshot(&count);
    free(snap);
    if (count <= 0) return;
    pthread_mutex_lock(&g_probe_wake_mu);
    const unsigned long target = ++g_probe_wake_seq;
    pthread_cond_broadcast(&g_probe_wake_cv);
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    const long whole = (long)timeout_s;
    const long nsec = (long)((timeout_s - (double)whole) * 1e9);
    until.tv_sec += whole + (until.tv_nsec + nsec) / 1000000000L;
    until.tv_nsec = (until.tv_nsec + nsec) % 1000000000L;
    while (g_probe_done_seq < target) {
        if (pthread_cond_timedwait(&g_probe_wake_cv, &g_probe_wake_mu, &until) == ETIMEDOUT)
            break;
    }
    pthread_mutex_unlock(&g_probe_wake_mu);
}

static int local_net_blocked_step(bool round_blocked, bool round_reachable,
                                  double now, double *blocked_since, int *blocked_rounds) {
    if (round_blocked && !round_reachable) {
        if (*blocked_since == 0.0 || now < *blocked_since) *blocked_since = now;
        (*blocked_rounds)++;
        if (*blocked_rounds >= 3 && now - *blocked_since >= 10.0)
            return 1;
        return 0;
    }
    *blocked_since = 0.0;
    *blocked_rounds = 0;
    return 0;
}

extern char **environ;

typedef struct {
    int state;
} firewall_state_ctx;

typedef struct {
    bool downloaded_allowed;
} firewall_signed_ctx;

typedef struct {
    const char *engine_path;
    const char *engine_real;
    bool matched;
    int status;
} firewall_app_ctx;

static int firewall_run_lines(const char *cmd, const char *arg,
                              int (*on_line)(const char *, void *), void *ctx) {
    int fds[2];
    if (pipe(fds) != 0) return -1;
    const int fl = fcntl(fds[0], F_GETFL, 0);
    if (fl < 0 || fcntl(fds[0], F_SETFL, fl | O_NONBLOCK) != 0) {
        close(fds[0]);
        close(fds[1]);
        return -1;
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addclose(&fa, fds[0]);
    posix_spawn_file_actions_addclose(&fa, fds[1]);
    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT);
    char *argv[3] = { (char *)cmd, (char *)arg, NULL };
    pid_t pid = -1;
    const int rc = posix_spawn(&pid, cmd, &fa, &attr, argv, environ);
    posix_spawnattr_destroy(&attr);
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    if (rc != 0) {
        close(fds[0]);
        return -1;
    }
    const double deadline = now_sec() + 2.0;
    char chunk[4096];
    char line[4096];
    size_t line_len = 0;
    bool overflow = false;
    bool done = false;
    bool late = false;
    bool read_err = false;
    for (;;) {
        const double left = deadline - now_sec();
        if (left <= 0.0) {
            late = true;
            break;
        }
        struct pollfd pfd = { .fd = fds[0], .events = POLLIN, .revents = 0 };
        const int pr = poll(&pfd, 1, (int)(left * 1000.0) + 1);
        if (pr < 0) {
            if (errno == EINTR) continue;
            read_err = true;
            break;
        }
        if (pr == 0) {
            late = true;
            break;
        }
        const ssize_t got = read(fds[0], chunk, sizeof(chunk));
        if (got < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            read_err = true;
            break;
        }
        if (got == 0) break;
        for (ssize_t i = 0; i < got; i++) {
            const char c = chunk[i];
            if (c == '\n') {
                if (!done && !overflow) {
                    line[line_len] = '\0';
                    if (on_line(line, ctx) != 0) done = true;
                }
                line_len = 0;
                overflow = false;
            } else if (!overflow) {
                if (line_len + 1 < sizeof(line)) line[line_len++] = c;
                else overflow = true;
            }
        }
    }
    if (!late && !read_err && !done && !overflow && line_len > 0) {
        line[line_len] = '\0';
        (void)on_line(line, ctx);
    }
    close(fds[0]);
    if (late || read_err) kill(pid, SIGKILL);
    int status = 0;
    pid_t w;
    while ((w = waitpid(pid, &status, 0)) < 0 && errno == EINTR) {}
    return (!late && !read_err && w == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}

static int firewall_parse_state_line(const char *line, void *raw) {
    firewall_state_ctx *ctx = (firewall_state_ctx *)raw;
    const char *p = strstr(line, "(State = ");
    if (!p) return 0;
    const char *num = p + 9;
    if (*num < '0' || *num > '9') return 0;
    char *end = NULL;
    const long v = strtol(num, &end, 10);
    if (end && end != num && *end == ')' && v >= 0 && v <= 2) {
        ctx->state = (int)v;
        return 1;
    }
    return 0;
}

static int firewall_parse_allowsigned_line(const char *line, void *raw) {
    firewall_signed_ctx *ctx = (firewall_signed_ctx *)raw;
    if (strstr(line, "Automatically allow downloaded signed software ENABLED")) {
        ctx->downloaded_allowed = true;
        return 1;
    }
    return 0;
}

static int firewall_parse_app_line(const char *line, void *raw) {
    firewall_app_ctx *ctx = (firewall_app_ctx *)raw;
    char buf[4096];
    snprintf(buf, sizeof(buf), "%s", line);
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' ||
                       buf[len - 1] == ' ' || buf[len - 1] == '\t')) {
        buf[--len] = '\0';
    }
    if (len == 0) {
        ctx->matched = false;
        return 0;
    }
    if (ctx->matched) {
        if (strstr(buf, "(Block incoming connections)")) {
            ctx->matched = false;
            ctx->status = -1;
            return 1;
        }
        if (strstr(buf, "(Allow incoming connections)")) {
            ctx->matched = false;
            if (ctx->status == 0) ctx->status = 1;
            return 0;
        }
        ctx->matched = false;
    }
    const char *sep = strstr(buf, " : ");
    if (sep && sep > buf) {
        bool digits = true;
        for (const char *q = buf; q < sep; q++) {
            if (*q < '0' || *q > '9') { digits = false; break; }
        }
        if (digits) {
            const char *path = sep + 3;
            while (*path == ' ' || *path == '\t') path++;
            ctx->matched = (strcmp(path, ctx->engine_path) == 0) ||
                           (ctx->engine_real[0] && strcmp(path, ctx->engine_real) == 0);
        }
    }
    return 0;
}

static bool firewall_engine_is_signed(const char *engine_path) {
#if defined(__APPLE__)
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        NULL, (const UInt8 *)engine_path, (CFIndex)strlen(engine_path), false);
    if (!url) return false;
    SecStaticCodeRef code = NULL;
    SecRequirementRef req = NULL;
    CFDictionaryRef info = NULL;
    bool signed_ok = false;
    if (SecStaticCodeCreateWithPath(url, kSecCSDefaultFlags, &code) == errSecSuccess &&
        SecRequirementCreateWithString(CFSTR("anchor apple generic"), kSecCSDefaultFlags, &req) == errSecSuccess &&
        SecStaticCodeCheckValidity(code, kSecCSDefaultFlags, req) == errSecSuccess &&
        SecCodeCopySigningInformation(code, kSecCSSigningInformation, &info) == errSecSuccess &&
        info != NULL) {
        CFNumberRef flags_ref = (CFNumberRef)CFDictionaryGetValue(info, kSecCodeInfoFlags);
        CFStringRef team_ref = (CFStringRef)CFDictionaryGetValue(info, kSecCodeInfoTeamIdentifier);
        long long flags = 0;
        const bool have_flags = flags_ref && CFNumberGetValue(flags_ref, kCFNumberLongLongType, &flags);
        const bool adhoc = have_flags && ((unsigned long long)flags & (unsigned long long)kSecCodeSignatureAdhoc) != 0;
        const bool have_team = team_ref && CFGetTypeID(team_ref) == CFStringGetTypeID() && CFStringGetLength(team_ref) > 0;
        signed_ok = !adhoc && have_team;
    }
    if (info) CFRelease(info);
    if (req) CFRelease(req);
    if (code) CFRelease(code);
    CFRelease(url);
    return signed_ok;
#else
    (void)engine_path;
    return false;
#endif
}

static int firewall_check_engine(const char *engine_path, bool has_peer) {
    if (!engine_path || !engine_path[0] || !has_peer) return 0;
    const char *test_cmd = getenv("JUCEE_TEST_FIREWALL_CMD");
#if !defined(__APPLE__)
    if (!test_cmd || !test_cmd[0]) return 0;
#endif
    const char *cmd = (test_cmd && test_cmd[0]) ? test_cmd : "/usr/libexec/ApplicationFirewall/socketfilterfw";
    firewall_state_ctx st = { .state = -1 };
    if (firewall_run_lines(cmd, "--getglobalstate", firewall_parse_state_line, &st) != 0 || st.state <= 0)
        return 0;
    if (st.state == 2) return 1;
    char real_buf[MAX_PATH_LEN] = "";
    const char *resolved = realpath(engine_path, real_buf);
    firewall_app_ctx app = {
        .engine_path = engine_path,
        .engine_real = (resolved && strcmp(resolved, engine_path) != 0) ? resolved : "",
        .matched = false,
        .status = 0,
    };
    if (firewall_run_lines(cmd, "--listapps", firewall_parse_app_line, &app) != 0)
        return 0;
    if (app.status == 1) return 0;
    if (app.status == -1) return 1;
    firewall_signed_ctx sc = { .downloaded_allowed = false };
    if (firewall_run_lines(cmd, "--getallowsigned", firewall_parse_allowsigned_line, &sc) == 0 &&
        sc.downloaded_allowed && firewall_engine_is_signed(resolved ? resolved : engine_path)) {
        return 0;
    }
    return 1;
}

void *probe_loop(void *arg) {
    (void)arg;
    int round = 0;
    double blocked_since = 0.0;
    int blocked_rounds = 0;
    double fw_checked_at = 0.0;
    bool fw_had_peer = false;
    __atomic_store_n(&g_probe_loop_running, 1, __ATOMIC_RELAXED);
    for (;;) {
        pthread_mutex_lock(&g_probe_wake_mu);
        const unsigned long seen = g_probe_wake_seq;
        pthread_mutex_unlock(&g_probe_wake_mu);
        bool round_blocked = false;
        bool round_reachable = false;
        bool has_member_peer = false;
        int count = 0;
        peer *snap = peers_snapshot(&count);
        if (snap) {
            for (int i = 0; i < count; i++) {
                bool pb = false, pr = false;
                peer_probe_one(&snap[i], &pb, &pr);
                if (pb) round_blocked = true;
                if (pr) round_reachable = true;
                if (!snap[i].offline && snap[i].member && snap[i].node_id[0]) has_member_peer = true;
                if (!snap[i].answered) {
                    peer_refresh_addresses(&snap[i]);
                }
                peers_apply(&snap[i]);
            }
            peers_forget();
            if (count) peers_save();
            free(snap);
        }
        const double loop_now = now_sec();
        if (local_net_blocked_step(round_blocked, round_reachable, loop_now,
                                   &blocked_since, &blocked_rounds))
            __atomic_store_n(&g_local_net_blocked, 1, __ATOMIC_RELAXED);
        else if (round_reachable || !round_blocked)
            __atomic_store_n(&g_local_net_blocked, 0, __ATOMIC_RELAXED);
        if (!has_member_peer) {
            __atomic_store_n(&g_firewall_blocked, 0, __ATOMIC_RELAXED);
            fw_had_peer = false;
        } else {
            const char *fw_test = getenv("JUCEE_TEST_FIREWALL_CMD");
            const double fw_interval = __atomic_load_n(&g_firewall_blocked, __ATOMIC_RELAXED) ? 5.0 : 15.0;
            if ((fw_test && fw_test[0]) || !fw_had_peer || loop_now < fw_checked_at ||
                loop_now - fw_checked_at >= fw_interval) {
                const int fw = firewall_check_engine(g_engine, true);
                __atomic_store_n(&g_firewall_blocked, fw, __ATOMIC_RELAXED);
                fw_checked_at = now_sec();
                fw_had_peer = true;
            }
        }
        cluster_host_refresh();
        pthread_mutex_lock(&g_probe_wake_mu);
        if (seen > g_probe_done_seq) g_probe_done_seq = seen;
        pthread_cond_broadcast(&g_probe_wake_cv);
        pthread_mutex_unlock(&g_probe_wake_mu);
        if (++round % 12 == 0) {
            snap = peers_snapshot(&count);
            if (snap) {
                for (int i = 0; i < count; i++) {
                    peer_refresh_addresses(&snap[i]);
                    peers_apply(&snap[i]);
                }
                peers_forget();
                if (count) peers_save();
                free(snap);
            }
        }
        struct timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        const bool confirming_local_net =
            blocked_since > 0.0 && !__atomic_load_n(&g_local_net_blocked, __ATOMIC_RELAXED);
        until.tv_sec += confirming_local_net ? 2 : 5;
        pthread_mutex_lock(&g_probe_wake_mu);
        if (g_probe_wake_seq == seen)
            pthread_cond_timedwait(&g_probe_wake_cv, &g_probe_wake_mu, &until);
        pthread_mutex_unlock(&g_probe_wake_mu);
    }
    return NULL;
}

static int link_find(const link_fact *links, int count, const char *a, const char *b) {
    for (int i = 0; i < count; i++) {
        if ((strcmp(links[i].a, a) == 0 && strcmp(links[i].b, b) == 0) ||
            (strcmp(links[i].a, b) == 0 && strcmp(links[i].b, a) == 0))
            return i;
    }
    return -1;
}

void link_add(link_fact *links, int *count, const char *a, const char *b,
                     const char *from, bool answered, bool offline,
                     bool has_rtt, double rtt_ms, const peer_cable *cables, int cable_count) {
    if (!a[0] || !b[0] || strcmp(a, b) == 0) return;
    if (link_find(links, *count, a, b) >= 0) return;
    if (*count >= LINK_FACT_MAX) return;
    link_fact *l = &links[(*count)++];
    snprintf(l->a, sizeof(l->a), "%s", a);
    snprintf(l->b, sizeof(l->b), "%s", b);
    snprintf(l->from, sizeof(l->from), "%s", from);
    l->answered = answered;
    l->offline = offline;
    l->has_rtt = has_rtt;
    l->rtt_ms = rtt_ms;
    l->cable_count = cable_count < PEER_CABLE_MAX ? cable_count : PEER_CABLE_MAX;
    if (l->cable_count > 0) memcpy(l->cables, cables, sizeof(cables[0]) * (size_t)l->cable_count);
}

bool peer_node_for_host(const char *host, char *out, size_t cap) {
    if (!host || !host[0]) return false;
    bool found = false;
    pthread_mutex_lock(&g_peers_mu);
    for (int i = 0; i < g_peer_count && !found; i++) {
        const peer *pr = &g_peers[i];
        if (!pr->node_id[0]) continue;
        bool match = strcasecmp(pr->host, host) == 0 || strcmp(pr->ip, host) == 0;
        for (int k = 0; !match && k < pr->alt_count; k++)
            if (strcmp(pr->alt[k], host) == 0) match = true;
        if (!match && pr->name[0]) {
            char bonjour[300];
            snprintf(bonjour, sizeof(bonjour), "%s.local", pr->name);
            for (char *c = bonjour; *c; c++) if (*c == ' ') *c = '-';
            match = strcasecmp(bonjour, host) == 0;
        }
        if (match) { snprintf(out, cap, "%s", pr->node_id); found = true; }
    }
    pthread_mutex_unlock(&g_peers_mu);
    return found;
}

void peer_label_for(const char *host, int port, char *out, size_t cap) {
    snprintf(out, cap, "%s", host ? host : "");
    if (!host || !host[0]) return;
    char ip[64] = "";
    if (!resolve_v4(host, ip, sizeof(ip))) snprintf(ip, sizeof(ip), "%s", host);
    pthread_mutex_lock(&g_peers_mu);
    for (int i = 0; i < g_peer_count; i++) {
        const peer *p = &g_peers[i];
        if (!p->name[0]) continue;
        if (port > 0 && p->port != port) continue;
        bool match = strcmp(p->host, host) == 0 || strcmp(p->ip, ip) == 0;
        for (int k = 0; !match && k < p->alt_count; k++)
            if (strcmp(p->alt[k], ip) == 0) match = true;
        if (match) { snprintf(out, cap, "%s", p->name); break; }
    }
    pthread_mutex_unlock(&g_peers_mu);
}

static bool worker_joined(const char *host, int port, const char *layers,
                          const char *model_id) {
    if (!host[0] || port <= 0) return false;
    char body[4096];
    if (!http_get_within(host, port, "/instance", body, sizeof(body), run_poll_answer_ms()))
        return false;
    char want[256];
    if (model_id[0]) {
        snprintf(want, sizeof(want), "\"modelId\":\"%s\"", model_id);
        if (!strstr(body, want)) return false;
    }
    const char *ranks = strstr(body, "\"ranks\":[");
    if (layers[0] && ranks) {
        snprintf(want, sizeof(want), "\"layers\":\"%s\",\"state\":\"ready\"", layers);
        const char *end = strchr(ranks, ']');
        const char *at = strstr(ranks, want);
        if (at && (!end || at < end)) return true;
    }
    if (!strstr(body, "\"state\":\"ready\"")) return false;
    if (!strstr(body, "\"role\":\"worker\"")) return false;
    if (layers[0]) {
        snprintf(want, sizeof(want), "\"layers\":\"%s\"", layers);
        if (!strstr(body, want)) return false;
    }
    return true;
}

static int run_poll_answer_ms(void) {
    const int half = g_cfg.lost_after * 500;
    return half > 0 && half < 5000 ? half : 5000;
}

static double awake_sec(void) {
    struct timespec ts;
#ifdef CLOCK_UPTIME_RAW
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void failover_clear_locked(void) {
    for (int i = 0; i < g_failover_count; i++) {
        free(g_failover[i].body);
        free(g_failover[i].raw);
    }
    memset(g_failover, 0, sizeof(g_failover));
    g_failover_count = 0;
    g_failover_member_count = 0;
    g_failover_run[0] = '\0';
}

void failover_store(const char *run_id, const char *table, int count,
                           const char hosts[][128], const int *ports, const char nodes[][64]) {
    pthread_mutex_lock(&g_failover_mu);
    failover_clear_locked();
    snprintf(g_failover_run, sizeof(g_failover_run), "%s", run_id ? run_id : "");
    for (int i = 0; i < count && i < EXPECTED_WORKERS_MAX; i++) {
        snprintf(g_failover_members[i].host, sizeof(g_failover_members[i].host), "%s", hosts[i]);
        g_failover_members[i].port = ports[i];
        snprintf(g_failover_members[i].node, sizeof(g_failover_members[i].node), "%s", nodes[i]);
        g_failover_member_count = i + 1;
    }
    const char *at = table;
    while (at && isspace((unsigned char)*at)) at++;
    if (at && *at == '[') {
        at++;
        while (g_failover_count < FAILOVER_MAX) {
            while (isspace((unsigned char)*at) || *at == ',') at++;
            if (*at != '{') break;
            const char *end = json_value_end(at);
            if (!end) break;
            const size_t len = (size_t)(end - at);
            char *raw = malloc(len + 1);
            if (!raw) break;
            memcpy(raw, at, len);
            raw[len] = '\0';
            at = end;
            failover_entry *e = &g_failover[g_failover_count];
            memset(e, 0, sizeof(*e));
            e->raw = raw;
            e->body = json_top_raw(raw, "body");
            char *flat = json_without(raw, "body");
            char port_text[16] = "", via_port_text[16] = "";
            json_field(flat, "lost", e->lost, sizeof(e->lost));
            json_field(flat, "node", e->node, sizeof(e->node));
            json_field(flat, "host", e->host, sizeof(e->host));
            json_field(flat, "port", port_text, sizeof(port_text));
            json_field(flat, "viaNode", e->via_node, sizeof(e->via_node));
            json_field(flat, "viaHost", e->via_host, sizeof(e->via_host));
            json_field(flat, "viaPort", via_port_text, sizeof(via_port_text));
            json_field(flat, "why", e->why, sizeof(e->why));
            free(flat);
            e->port = atoi(port_text);
            e->via_port = atoi(via_port_text);
            if (e->body && e->body[0] != '{') { free(e->body); e->body = NULL; }
            if (!e->lost[0]) { free(e->body); free(e->raw); memset(e, 0, sizeof(*e)); continue; }
            g_failover_count++;
        }
    }
    const int entries = g_failover_count;
    pthread_mutex_unlock(&g_failover_mu);
    if (entries > 0)
        log_line("failover: plan covers %d machine%s dropping",
                 entries, entries == 1 ? "" : "s");
}

static void failover_node_of(const char *host, int port, char *out, size_t cap) {
    out[0] = '\0';
    pthread_mutex_lock(&g_failover_mu);
    for (int i = 0; i < g_failover_member_count; i++)
        if (strcmp(g_failover_members[i].host, host) == 0 && g_failover_members[i].port == port) {
            snprintf(out, cap, "%s", g_failover_members[i].node);
            break;
        }
    pthread_mutex_unlock(&g_failover_mu);
}

static void run_machine_label(const char *host, int port, char *out, size_t cap) {
    char node[64] = "";
    failover_node_of(host, port, node, sizeof(node));
    out[0] = '\0';
    if (node[0]) {
        pthread_mutex_lock(&g_peers_mu);
        for (int i = 0; i < g_peer_count && !out[0]; i++)
            if (strcmp(g_peers[i].node_id, node) == 0 && g_peers[i].name[0])
                snprintf(out, cap, "%s", g_peers[i].name);
        pthread_mutex_unlock(&g_peers_mu);
    }
    if (!out[0]) peer_label_for(host, port, out, cap);
}

static bool failover_take(const char *run_id, const char *lost_node, failover_entry *out) {
    memset(out, 0, sizeof(*out));
    if (!lost_node || !lost_node[0]) return false;
    bool found = false;
    pthread_mutex_lock(&g_failover_mu);
    if (strcmp(g_failover_run, run_id) == 0) {
        for (int i = 0; i < g_failover_count && !found; i++) {
            if (strcmp(g_failover[i].lost, lost_node) != 0) continue;
            *out = g_failover[i];
            out->body = g_failover[i].body ? strdup(g_failover[i].body) : NULL;
            out->raw = g_failover[i].raw ? strdup(g_failover[i].raw) : NULL;
            found = true;
        }
    }
    pthread_mutex_unlock(&g_failover_mu);
    return found;
}

static void failover_entry_free(failover_entry *e) {
    free(e->body);
    free(e->raw);
    e->body = e->raw = NULL;
}

char *failover_leader_entry_raw(const char *run_id) {
    char *out = NULL;
    pthread_mutex_lock(&g_failover_mu);
    if (strcmp(g_failover_run, run_id) == 0)
        for (int i = 0; i < g_failover_count && !out; i++)
            if (strcmp(g_failover[i].lost, g_node.node_id) == 0 && g_failover[i].raw)
                out = strdup(g_failover[i].raw);
    pthread_mutex_unlock(&g_failover_mu);
    return out;
}

static void failover_member_rehome(const char *node, const char *new_host, int new_port) {
    if (!node || !node[0] || !new_host || !new_host[0] || new_port <= 0) return;
    pthread_mutex_lock(&g_failover_mu);
    for (int i = 0; i < g_failover_member_count; i++) {
        if (strcmp(g_failover_members[i].node, node) == 0) {
            snprintf(g_failover_members[i].host, sizeof(g_failover_members[i].host), "%s", new_host);
            g_failover_members[i].port = new_port;
        }
    }
    pthread_mutex_unlock(&g_failover_mu);
}

static void run_worker_endpoint_update(const char *old_host, int old_port,
                                       const char *new_host, int new_port) {
    if (!old_host || !new_host || !new_host[0] || new_port <= 0) return;
    pthread_mutex_lock(&g_instance_mu);
    for (int i = 0; i < g_expected.count && i < EXPECTED_WORKERS_MAX; i++) {
        if (strcmp(g_expected.host[i], old_host) == 0 && g_expected.port[i] == old_port) {
            snprintf(g_expected.host[i], sizeof(g_expected.host[i]), "%s", new_host);
            g_expected.port[i] = new_port;
        }
    }
    for (int i = 0; i < g_tp_workers.count && i < EXPECTED_WORKERS_MAX; i++) {
        if (strcmp(g_tp_workers.host[i], old_host) == 0 && g_tp_workers.port[i] == old_port) {
            snprintf(g_tp_workers.host[i], sizeof(g_tp_workers.host[i]), "%s", new_host);
            g_tp_workers.port[i] = new_port;
        }
    }
    for (int i = 0; i < g_helper.count && i < EXPECTED_WORKERS_MAX; i++) {
        if (strcmp(g_helper.host[i], old_host) == 0 && g_helper.port[i] == old_port) {
            snprintf(g_helper.host[i], sizeof(g_helper.host[i]), "%s", new_host);
            g_helper.port[i] = new_port;
        }
    }
    pthread_mutex_unlock(&g_instance_mu);
}

char *failover_replan(const char *model_id, const placement *pl, const char *ctx) {
    if (!model_id || !model_id[0] || !pl || pl->worker_count <= 0) return NULL;
    char members[EXPECTED_WORKERS_MAX + 1][64];
    int nmembers = 0;
    if (g_node.node_id[0]) snprintf(members[nmembers++], sizeof(members[0]), "%s", g_node.node_id);
    for (int i = 0; i < pl->worker_count && nmembers < EXPECTED_WORKERS_MAX + 1; i++) {
        const char *nid = pl->workers[i].node;
        if (!nid[0]) continue;
        bool seen = false;
        for (int k = 0; k < nmembers && !seen; k++) seen = strcmp(members[k], nid) == 0;
        if (!seen) snprintf(members[nmembers++], sizeof(members[0]), "%s", nid);
    }
    if (nmembers < 2) return NULL;
    const char *mode = pl->tensor ? "tensor" : pl->helper[0] ? "helper" : "pipeline";
    buf req = {0};
    buf_puts(&req, "{\"model\":");
    json_escape(&req, model_id);
    buf_puts(&req, ",\"placement\":");
    json_escape(&req, mode);
    buf_puts(&req, ",\"node\":");
    json_escape(&req, g_node.node_id);
    buf_puts(&req, ",\"leaderPicked\":true,\"failover\":true,\"displace\":true,\"members\":[");
    for (int i = 0; i < nmembers; i++) {
        if (i) buf_puts(&req, ",");
        json_escape(&req, members[i]);
    }
    buf_puts(&req, "]");
    if (ctx && atoi(ctx) > 0) buf_printf(&req, ",\"ctx\":%d", atoi(ctx));
    if (pl->stream_set) buf_printf(&req, ",\"streamRun\":%s", pl->stream ? "true" : "false");
    buf_puts(&req, "}");
    char *answer = req.ptr ? plan_run_internal(req.ptr) : NULL;
    buf_free(&req);
    if (!answer) return NULL;
    char *table = json_top_raw(answer, "failover");
    free(answer);
    if (!table || table[0] != '[' || !strstr(table, "\"lost\"")) {
        free(table);
        return NULL;
    }
    return table;
}

static bool failover_launch(const failover_entry *e, const char *old_run,
                            const char *who, const char *said) {
    if (!e->body) return false;
    buf body = {0};
    const size_t len = strlen(e->body);
    size_t close_at = len;
    while (close_at > 0 && e->body[close_at - 1] != '}') close_at--;
    if (close_at == 0) { buf_free(&body); return false; }
    buf_append(&body, e->body, close_at - 1);
    size_t k = close_at - 1;
    while (k > 0 && isspace((unsigned char)e->body[k - 1])) k--;
    if (k > 0 && e->body[k - 1] != '{') buf_puts(&body, ",");
    buf_puts(&body, "\"failoverFrom\":{\"run\":");
    json_escape(&body, old_run);
    buf_puts(&body, ",\"lost\":");
    json_escape(&body, who);
    buf_puts(&body, ",\"said\":");
    json_escape(&body, said);
    buf_puts(&body, "}}");
    bool started = false;
    if ((e->via_node[0] || e->via_host[0]) && (e->via_node[0] || e->via_port > 0)) {
        const char *self_ip = g_cfg.host[0] && strcmp(g_cfg.host, "0.0.0.0") != 0 &&
            strcmp(g_cfg.host, "::") != 0 ? g_cfg.host : "127.0.0.1";
        char resolved_via_host[128] = "";
        int resolved_via_port = 0;
        if (e->via_node[0] && strcmp(e->via_node, g_node.node_id) == 0) {
            snprintf(resolved_via_host, sizeof(resolved_via_host), "%s", self_ip);
            resolved_via_port = g_cfg.port;
        } else if (e->via_node[0] &&
                   peer_member_endpoint(e->via_node, resolved_via_host, sizeof(resolved_via_host),
                                        &resolved_via_port)) {
        } else if (e->via_host[0] && e->via_port > 0) {
            snprintf(resolved_via_host, sizeof(resolved_via_host), "%s", e->via_host);
            resolved_via_port = e->via_port;
        }
        if (resolved_via_host[0] && resolved_via_port > 0) {
            const bool self_lead = !e->node[0] || strcmp(e->node, g_node.node_id) == 0;
            char target_host[128] = "";
            int target_port = 0;
            if (!self_lead) {
                if (!peer_member_endpoint(e->node, target_host, sizeof(target_host), &target_port)) {
                    snprintf(target_host, sizeof(target_host), "%s", e->host);
                    target_port = e->port;
                }
            }
            buf via = {0};
            buf_puts(&via, "{\"host\":");
            json_escape(&via, target_host);
            buf_printf(&via, ",\"port\":%d,\"viaHost\":", target_port);
            json_escape(&via, resolved_via_host);
            buf_printf(&via, ",\"viaPort\":%d,", resolved_via_port);
            buf_puts(&via, body.ptr + 1);
            buf reply = {0};
            log_line("failover: %s lost; relaunching via %s:%d", who, resolved_via_host, resolved_via_port);
            const int status = peer_post(self_ip, g_cfg.port, "/cluster/launch", via.ptr, &reply);
            started = status == 202;
            if (!started) log_line("failover: launch via %s:%d returned HTTP %d",
                                   resolved_via_host, resolved_via_port, status);
            buf_free(&reply);
            buf_free(&via);
            buf_free(&body);
            return started;
        }
    }
    if (!e->node[0] || strcmp(e->node, g_node.node_id) == 0) {
        log_line("failover: %s lost; taking over as leader without it", who);
        buf reply = {0};
        char why[512] = "";
        const int status = instance_launch(body.ptr, NULL, &reply, why, sizeof(why));
        started = status == 202;
        if (!started) log_line("failover: launch refused (HTTP %d): %s", status, why);
        buf_free(&reply);
    } else {
        char cand_host[16][128];
        int cand_port[16];
        int nc = peer_member_addresses(e->node, cand_host, cand_port, 15);
        if (e->host[0] && e->port > 0) {
            bool dup = false;
            for (int i = 0; i < nc && !dup; i++)
                dup = strcmp(cand_host[i], e->host) == 0 && cand_port[i] == e->port;
            if (!dup && nc < 16) {
                snprintf(cand_host[nc], sizeof(cand_host[nc]), "%s", e->host);
                cand_port[nc++] = e->port;
            }
        }
        int last_status = 0;
        for (int i = 0; i < nc && !started; i++) {
            char ip[64] = "";
            if (!peer_ip(cand_host[i], cand_port[i], ip, sizeof(ip)))
                snprintf(ip, sizeof(ip), "%s", cand_host[i]);
            log_line("failover: %s lost; %s:%d taking over as leader without it", who, cand_host[i], cand_port[i]);
            buf reply = {0};
            const int status = peer_post(ip, cand_port[i], "/instance", body.ptr, &reply);
            last_status = status;
            started = status == 202;
            buf_free(&reply);
            if (started) {
                peer_endpoint_adopt(e->node, ip, cand_port[i]);
                break;
            }
            if (status > 0) {
                log_line("failover: %s:%d returned HTTP %d", cand_host[i], cand_port[i], status);
                break;
            }
        }
        if (!started && last_status <= 0)
            log_line("failover: %s could not be reached on any address", e->node);
    }
    buf_free(&body);
    return started;
}

static run_peer_word run_peer_read_joined(const char *host, int port, const char *run_id,
                                          bool after_ready, bool *joined, char *said, size_t said_cap,
                                          char *lost, size_t lost_cap) {
    said[0] = '\0';
    if (lost && lost_cap) lost[0] = '\0';
    char body[4096];
    if (!host[0] || port <= 0 ||
        !http_get_within(host, port, "/instance", body, sizeof(body), run_poll_answer_ms()))
        return RUN_PEER_SILENT;
    char state[32] = "", theirs[48] = "", stopped[48] = "";
    json_field(body, "state", state, sizeof(state));
    json_field(body, "runId", theirs, sizeof(theirs));
    json_field(body, "stoppedRun", stopped, sizeof(stopped));
    const run_state their_state = run_state_from_name(state);
    const bool down = their_state == RUN_OFF || their_state == RUN_FAILED;
    if (strcmp(theirs, run_id) == 0) {
        if (their_state == RUN_FAILED) {
            json_field(body, "lastError", said, said_cap);
            char gone[160] = "";
            json_field(body, "lostMachine", gone, sizeof(gone));
            if (lost && lost_cap) snprintf(lost, lost_cap, "%s", gone);
            if (!said[0] || strcmp(said, "null") == 0) snprintf(said, said_cap, "The model on it stopped.");
            return gone[0] ? RUN_PEER_HANDING_ON : RUN_PEER_FAILED;
        }
        if (run_state_from_name(state) == RUN_OFF) return RUN_PEER_STOPPED;
        if (joined) *joined = true;
        return RUN_PEER_IN_RUN;
    }
    if (down) {
        if (stopped[0] && strcmp(stopped, run_id) == 0) return RUN_PEER_STOPPED;
        if (!after_ready) return RUN_PEER_IN_RUN;
        json_field(body, "lastError", said, said_cap);
        if (!said[0] || strcmp(said, "null") == 0) snprintf(said, said_cap, "The model on it stopped.");
        return RUN_PEER_FAILED;
    }
    if (!theirs[0]) return RUN_PEER_IN_RUN;
    return RUN_PEER_ELSEWHERE;
}

static run_peer_word run_peer_read(const char *host, int port, const char *run_id,
                                   bool after_ready, char *said, size_t said_cap,
                                   char *lost, size_t lost_cap) {
    return run_peer_read_joined(host, port, run_id, after_ready, NULL, said, said_cap, lost, lost_cap);
}

static bool run_peer_rehome(const char *node, const char *host, int port, const char *run_id,
                            char *out, size_t out_cap, int *out_port) {
    out[0] = '\0';
    if (!node || !node[0]) return false;
    char cand_host[16][128];
    int cand_port[16];
    const int nc = peer_member_addresses(node, cand_host, cand_port, 16);
    for (int i = 0; i < nc; i++) {
        const int alt_port = cand_port[i] > 0 ? cand_port[i] : port;
        if (strcmp(cand_host[i], host) == 0 && alt_port == port) continue;
        char said[128] = "";
        if (run_peer_read(cand_host[i], alt_port, run_id, true, said, sizeof(said), NULL, 0)
            == RUN_PEER_SILENT)
            continue;
        peer_endpoint_adopt(node, cand_host[i], alt_port);
        failover_member_rehome(node, cand_host[i], alt_port);
        run_worker_endpoint_update(host, port, cand_host[i], alt_port);
        snprintf(out, out_cap, "%s", cand_host[i]);
        if (out_port) *out_port = alt_port;
        return true;
    }
    return false;
}

static void run_worker_lost(pid_t pid, const char *kind, const char *who, const char *reason,
                            const char hosts[][128], const int *ports, int count, int lost,
                            bool accident, const char *run_id, const char *lost_node) {
    failover_entry plan;
    const bool planned = accident && failover_take(run_id, lost_node, &plan);
    pthread_mutex_lock(&g_instance_mu);
    const bool mine = g_child_pid == pid && g_instance.state != RUN_STOPPING &&
                      g_instance.state != RUN_OFF && g_instance.state != RUN_FAILED;
    if (mine) {
        if (planned && !plan.body && plan.why[0])
            snprintf(g_instance.last_error, sizeof(g_instance.last_error), "%s. %s",
                     reason, plan.why);
        else
            snprintf(g_instance.last_error, sizeof(g_instance.last_error), "%s", reason);
        snprintf(g_instance.lost_machine, sizeof(g_instance.lost_machine), "%s", who);
        run_move(RUN_FAILED);
        g_child_pid = 0;
        g_instance.pid = 0;
        g_instance.port = 0;
        g_instance.started_at = 0;
        instance_clear_wait();
        g_tp_workers.count = 0;
        g_expected.count = 0;
    }
    pthread_mutex_unlock(&g_instance_mu);
    if (!mine) {
        if (planned) failover_entry_free(&plan);
        return;
    }
    log_line("%s run lost a worker (%s); stopping local rank", kind, reason);
    kill(pid, SIGTERM);
    for (int t = 0; t < 10 && kill(pid, 0) == 0; t++) usleep(100000);
    if (kill(pid, 0) == 0) kill(pid, SIGKILL);
    char rest[EXPECTED_WORKERS_MAX][128];
    int rest_port[EXPECTED_WORKERS_MAX];
    int n = 0;
    for (int i = 0; i < count && i < EXPECTED_WORKERS_MAX; i++) {
        if (i == lost) continue;
        snprintf(rest[n], sizeof(rest[n]), "%s", hosts[i]);
        rest_port[n++] = ports[i];
    }
    if (n > 0) stop_launched_workers((const char (*)[128])rest, rest_port, n);
    extra_ranks_stop();
    if (!accident) return;
    if (!planned) {
        log_line("failover: no plan if %s drops; ending run", who);
        return;
    }
    if (plan.body) failover_launch(&plan, run_id, who, reason);
    else log_line("failover: nothing fits without %s: %s", who, plan.why);
    failover_entry_free(&plan);
}

void run_refused(const char *run_id, const char *reason) {
    char w_host[3 * EXPECTED_WORKERS_MAX][128];
    int w_port[3 * EXPECTED_WORKERS_MAX];
    int w_count = 0;
    pthread_mutex_lock(&g_instance_mu);
    const pid_t pid = g_child_pid;
    const bool mine = pid > 0 && run_id && run_id[0] && strcmp(g_instance.run_id, run_id) == 0
        && g_instance.state == RUN_STARTING;
    if (mine) {
        for (int w = 0; w < g_expected.count && w < EXPECTED_WORKERS_MAX; w++) {
            snprintf(w_host[w_count], sizeof(w_host[0]), "%s", g_expected.host[w]);
            w_port[w_count++] = g_expected.port[w];
        }
        for (int w = 0; w < g_tp_workers.count && w < EXPECTED_WORKERS_MAX; w++) {
            snprintf(w_host[w_count], sizeof(w_host[0]), "%s", g_tp_workers.host[w]);
            w_port[w_count++] = g_tp_workers.port[w];
        }
        for (int w = 0; w < g_helper.count && w < EXPECTED_WORKERS_MAX; w++) {
            snprintf(w_host[w_count], sizeof(w_host[0]), "%s", g_helper.host[w]);
            w_port[w_count++] = g_helper.port[w];
        }
        snprintf(g_instance.last_error, sizeof(g_instance.last_error), "%s", reason);
        run_move(RUN_FAILED);
        g_child_pid = 0;
        g_instance.pid = 0;
        g_instance.port = 0;
        g_instance.started_at = 0;
        instance_clear_wait();
        g_tp_workers.count = 0;
        g_expected.count = 0;
        g_helper.count = 0;
        g_instance.helper = false;
    }
    pthread_mutex_unlock(&g_instance_mu);
    if (!mine) return;
    log_line("launch: %s; stopping local part", reason);
    kill(pid, SIGTERM);
    for (int t = 0; t < 10 && kill(pid, 0) == 0; t++) usleep(100000);
    if (kill(pid, 0) == 0) kill(pid, SIGKILL);
    char in_host[3 * EXPECTED_WORKERS_MAX][128];
    int in_port[3 * EXPECTED_WORKERS_MAX];
    int in_count = 0;
    for (int w = 0; w < w_count; w++) {
        char body[4096], theirs[48] = "";
        if (!http_get_within(w_host[w], w_port[w], "/instance", body, sizeof(body), run_poll_answer_ms())) continue;
        json_field(body, "runId", theirs, sizeof(theirs));
        if (strcmp(theirs, run_id) != 0) continue;
        snprintf(in_host[in_count], sizeof(in_host[0]), "%s", w_host[w]);
        in_port[in_count++] = w_port[w];
    }
    stop_launched_workers((const char (*)[128])in_host, in_port, in_count);
    extra_ranks_stop();
}

void worker_refusal(const char *host, int port, int status, const char *answer, char *out, size_t cap) {
    char who[160] = "";
    run_machine_label(host, port, who, sizeof(who));
    jv *a = answer && answer[0] ? jv_parse(answer) : NULL;
    const char *said = a ? jv_s(jv_path(a, "error.message")) : "";
    if (said[0])
        snprintf(out, cap, "%s refused its part of the run: %s", who, said);
    else
        snprintf(out, cap, "%s refused its part of the run (HTTP %d)", who, status);
    jv_free(a);
}

static void run_loss_reason(run_peer_word word, const char *who, const char *said,
                            bool starting, const char *layers, char *out, size_t cap) {
    switch (word) {
    case RUN_PEER_SILENT:
        if (starting && layers && layers[0]) {
            const char *to = strchr(layers, ':');
            if (to)
                snprintf(out, cap, "%s stopped answering while loading layers %.*s to %s", who,
                         (int)(to - layers), layers, to + 1);
            else
                snprintf(out, cap, "%s stopped answering while loading layers %s", who, layers);
        }
        else
            snprintf(out, cap, "%s stopped answering", who);
        break;
    case RUN_PEER_STOPPED:
        snprintf(out, cap, "%s was stopped", who);
        break;
    case RUN_PEER_ELSEWHERE:
        snprintf(out, cap, "%s is running another run", who);
        break;
    default:
        snprintf(out, cap, "%s: %s", who, said && said[0] ? said : "The model on it stopped.");
        break;
    }
}

static void run_peer_watch_begin(run_peer_watch *w, int count) {
    const double now = awake_sec();
    for (int i = 0; i < count; i++) {
        w[i].last_answer = now;
        w[i].silent_polls = 0;
        w[i].strikes = 0;
        w[i].last = RUN_PEER_IN_RUN;
    }
}

static bool run_peer_watch_note(run_peer_watch *w, run_peer_word word, bool link_broken) {
    const double now = awake_sec();
    if (word == RUN_PEER_IN_RUN) {
        w->last_answer = now;
        w->silent_polls = 0;
        w->strikes = 0;
        w->last = word;
        return false;
    }
    if (word == RUN_PEER_SILENT) {
        w->silent_polls++;
        w->strikes = 0;
        w->last = word;
        if (link_broken) return w->silent_polls >= RUN_SILENT_POLLS;
        return w->silent_polls >= RUN_SILENT_POLLS &&
               now - w->last_answer >= (double)g_cfg.lost_after;
    }
    w->last_answer = now;
    w->silent_polls = 0;
    w->strikes = w->last == word ? w->strikes + 1 : 1;
    w->last = word;
    return w->strikes >= 2;
}

static void helper_shed_locked(pid_t pid, const char *run_id) {
    if (g_child_pid == pid && strcmp(g_instance.run_id, run_id) == 0) {
        g_instance.helper = false;
        g_helper.count = 0;
    }
}

static void helper_shed(pid_t pid, const char *run_id, const char hosts[][128], const int *ports,
                        int count, bool stop_peer, const char *reason) {
    log_line("run lost co-prefill helper (%s); running all layers locally", reason);
    if (stop_peer && count > 0) stop_launched_workers(hosts, ports, count);
    pthread_mutex_lock(&g_instance_mu);
    helper_shed_locked(pid, run_id);
    pthread_mutex_unlock(&g_instance_mu);
}

static void watch_run_workers(pid_t pid, const char *kind, const char *run_id,
                              const char hosts[][128], const int *ports, int count) {
    if (!run_id[0] || count <= 0) return;
    char h[EXPECTED_WORKERS_MAX][128];
    int p[EXPECTED_WORKERS_MAX];
    char launch_h[EXPECTED_WORKERS_MAX][128];
    int launch_p[EXPECTED_WORKERS_MAX];
    for (int i = 0; i < count && i < EXPECTED_WORKERS_MAX; i++) {
        snprintf(h[i], sizeof(h[i]), "%s", hosts[i]);
        p[i] = ports[i];
        snprintf(launch_h[i], sizeof(launch_h[i]), "%s", hosts[i]);
        launch_p[i] = ports[i];
    }
    run_peer_watch watch[EXPECTED_WORKERS_MAX];
    run_peer_watch_begin(watch, count);
    const double began = now_sec();
    double started_at = began;
    pthread_mutex_lock(&g_instance_mu);
    if (g_child_pid == pid && strcmp(g_instance.run_id, run_id) == 0 && g_instance.started_at > 0.0)
        started_at = g_instance.started_at;
    pthread_mutex_unlock(&g_instance_mu);
    double next_poll = awake_sec() + RUN_POLL_SECONDS;
    const bool tensor = strcmp(kind, "tensor") == 0;
    const bool helper = strcmp(kind, "helper") == 0;
    bool joined[EXPECTED_WORKERS_MAX];
    for (int i = 0; i < count && i < EXPECTED_WORKERS_MAX; i++) joined[i] = !helper;
    for (;;) {
        usleep(250000);
        pthread_mutex_lock(&g_instance_mu);
        const bool mine = g_child_pid == pid && strcmp(g_instance.run_id, run_id) == 0;
        pthread_mutex_unlock(&g_instance_mu);
        if (!mine) return;
        if (tensor && g_tp_carry_on_at >= started_at) {
            log_line("run: tensor-parallel group failed; leader continuing solo (stopping workers, not relaunching)");
            stop_launched_workers(h, p, count);
            pthread_mutex_lock(&g_instance_mu);
            if (g_child_pid == pid && strcmp(g_instance.run_id, run_id) == 0) {
                g_instance.tensor_parallel = false;
                g_instance.decode_leader = false;
                g_instance.role[0] = '\0';
            }
            pthread_mutex_unlock(&g_instance_mu);
            return;
        }
        if (helper && g_tp_carry_on_at >= started_at) {
            helper_shed(pid, run_id, h, p, count, true, "the engine dropped the helper link");
            return;
        }
        if (tensor && g_tp_world_failed_at >= started_at) {
            int lost = 0;
            run_peer_word word = RUN_PEER_IN_RUN;
            char said[sizeof(g_instance.last_error)] = "";
            for (int i = 0; i < count && i < EXPECTED_WORKERS_MAX; i++) {
                char s[sizeof(said)];
                const run_peer_word w = run_peer_read(h[i], p[i], run_id, true,
                                                      s, sizeof(s), NULL, 0);
                if (w != RUN_PEER_IN_RUN) {
                    lost = i;
                    word = w;
                    snprintf(said, sizeof(said), "%s", s);
                    break;
                }
            }
            char who[160] = "", reason[sizeof(g_instance.last_error)];
            run_machine_label(h[lost], p[lost], who, sizeof(who));
            if (word == RUN_PEER_IN_RUN)
                snprintf(reason, sizeof(reason), "The connection between this machine and %s failed.", who);
            else
                run_loss_reason(word, who, said, false, NULL, reason, sizeof(reason));
            char lost_node[64] = "";
            failover_node_of(launch_h[lost], launch_p[lost], lost_node, sizeof(lost_node));
            if (!lost_node[0]) failover_node_of(h[lost], p[lost], lost_node, sizeof(lost_node));
            run_worker_lost(pid, kind, who, reason, h, p, count, lost,
                            word != RUN_PEER_STOPPED && word != RUN_PEER_ELSEWHERE, run_id,
                            lost_node);
            return;
        }
        if (awake_sec() < next_poll) continue;
        next_poll = awake_sec() + RUN_POLL_SECONDS;
        for (int i = 0; i < count && i < EXPECTED_WORKERS_MAX; i++) {
            char said[sizeof(g_instance.last_error)];
            run_peer_word word = run_peer_read_joined(h[i], p[i], run_id, joined[i], &joined[i],
                                                      said, sizeof(said), NULL, 0);
            if (word == RUN_PEER_SILENT) {
                char alt[128] = "";
                int alt_port = 0;
                char node[64] = "";
                failover_node_of(launch_h[i], launch_p[i], node, sizeof(node));
                if (!node[0]) failover_node_of(h[i], p[i], node, sizeof(node));
                if (run_peer_rehome(node, h[i], p[i], run_id, alt, sizeof(alt), &alt_port)) {
                    char who[160] = "";
                    run_machine_label(h[i], p[i], who, sizeof(who));
                    log_line("run: %s responded at %s instead of %s; keeping stage",
                             who, alt, h[i]);
                    snprintf(h[i], sizeof(h[i]), "%s", alt);
                    p[i] = alt_port;
                    word = run_peer_read_joined(h[i], p[i], run_id, joined[i], &joined[i],
                                                said, sizeof(said), NULL, 0);
                }
            }
            if (!run_peer_watch_note(&watch[i], word, g_peer_link_broken_at >= started_at)) continue;
            char who[160] = "", reason[sizeof(g_instance.last_error)];
            run_machine_label(h[i], p[i], who, sizeof(who));
            run_loss_reason(word, who, said, false, NULL, reason, sizeof(reason));
            char lost_node[64] = "";
            failover_node_of(launch_h[i], launch_p[i], lost_node, sizeof(lost_node));
            if (!lost_node[0]) failover_node_of(h[i], p[i], lost_node, sizeof(lost_node));
            if (helper) {
                const bool stop_lost = word != RUN_PEER_ELSEWHERE && word != RUN_PEER_STOPPED &&
                                       word != RUN_PEER_SILENT;
                char stop_h[EXPECTED_WORKERS_MAX][128];
                int stop_p[EXPECTED_WORKERS_MAX];
                int stop_n = 0;
                for (int j = 0; j < count && j < EXPECTED_WORKERS_MAX; j++) {
                    if (j == i && !stop_lost) continue;
                    snprintf(stop_h[stop_n], sizeof(stop_h[0]), "%s", h[j]);
                    stop_p[stop_n++] = p[j];
                }
                helper_shed(pid, run_id, (const char (*)[128])stop_h, stop_p, stop_n, stop_n > 0, reason);
                return;
            }
            run_worker_lost(pid, kind, who, reason, h, p, count, i,
                            word != RUN_PEER_STOPPED && word != RUN_PEER_ELSEWHERE, run_id,
                            lost_node);
            return;
        }
    }
}

static run_peer_word leader_read(leader_watch *lw, char *said, size_t said_cap,
                                 char *lost, size_t lost_cap) {
    char list[sizeof(lw->hosts)];
    snprintf(list, sizeof(list), "%s", lw->hosts);
    char *save = NULL;
    for (char *h = strtok_r(list, ",", &save); h; h = strtok_r(NULL, ",", &save)) {
        while (*h == ' ') h++;
        if (!h[0]) continue;
        const run_peer_word word = run_peer_read(h, lw->port, lw->run_id, true,
                                                 said, said_cap, lost, lost_cap);
        if (word == RUN_PEER_SILENT) continue;
        if (h != list) {
            char front[sizeof(lw->hosts)];
            host_csv_prepend_unique(front, sizeof(front), h, lw->hosts);
            snprintf(lw->hosts, sizeof(lw->hosts), "%s", front);
        }
        return word;
    }
    if (lw->node[0]) {
        char cand_host[16][128];
        int cand_port[16];
        const int nc = peer_member_addresses(lw->node, cand_host, cand_port, 16);
        for (int i = 0; i < nc; i++) {
            const int alt_port = cand_port[i] > 0 ? cand_port[i] : lw->port;
            char copy[sizeof(lw->hosts)];
            snprintf(copy, sizeof(copy), "%s", lw->hosts);
            char *sp = NULL;
            bool listed = false;
            for (char *h = strtok_r(copy, ",", &sp); h && !listed; h = strtok_r(NULL, ",", &sp)) {
                while (*h == ' ') h++;
                listed = strcmp(h, cand_host[i]) == 0 && lw->port == alt_port;
            }
            if (listed) continue;
            const run_peer_word word = run_peer_read(cand_host[i], alt_port, lw->run_id, true,
                                                     said, said_cap, lost, lost_cap);
            if (word != RUN_PEER_SILENT) {
                peer_endpoint_adopt(lw->node, cand_host[i], alt_port);
                char front[sizeof(lw->hosts)];
                host_csv_prepend_unique(front, sizeof(front), cand_host[i], lw->hosts);
                snprintf(lw->hosts, sizeof(lw->hosts), "%s", front);
                lw->port = alt_port;
                return word;
            }
        }
    }
    return RUN_PEER_SILENT;
}

static void leader_lost_stop_slice(const char *run_id, const char *reason, bool cause) {
    pthread_mutex_lock(&g_instance_mu);
    const bool running = g_child_pid > 0 && strcmp(g_instance.run_id, run_id) == 0;
    pthread_mutex_unlock(&g_instance_mu);
    if (running && !stop_model_run(run_id, reason)) return;
    if (!cause) return;
    pthread_mutex_lock(&g_instance_mu);
    if (g_instance.state == RUN_OFF || g_instance.state == RUN_FAILED) {
        run_move(RUN_FAILED);
        snprintf(g_instance.last_error, sizeof(g_instance.last_error), "%s", reason);
    }
    pthread_mutex_unlock(&g_instance_mu);
}

static void *watch_run_leader(void *arg) {
    leader_watch lw = *(leader_watch *)arg;
    free(arg);
    run_peer_watch watch;
    run_peer_watch_begin(&watch, 1);
    const double began = now_sec();
    const char *who = lw.name[0] ? lw.name : "the leader";
    for (;;) {
        sleep(2);
        pthread_mutex_lock(&g_instance_mu);
        const bool ours = strcmp(g_instance.run_id, lw.run_id) == 0;
        pthread_mutex_unlock(&g_instance_mu);
        if (!ours) return NULL;
        char said[sizeof(g_instance.last_error)] = "", lost[160] = "";
        const run_peer_word word = leader_read(&lw, said, sizeof(said), lost, sizeof(lost));
        pthread_mutex_lock(&g_instance_mu);
        const bool engine_gone = g_child_pid == 0;
        pthread_mutex_unlock(&g_instance_mu);
        const bool link_broken = engine_gone || g_peer_link_broken_at >= began;
        if (!run_peer_watch_note(&watch, word, link_broken)) continue;
        char reason[sizeof(g_instance.last_error)];
        if (word == RUN_PEER_HANDING_ON) {
            snprintf(reason, sizeof(reason), "%s ended the run: %s", who, said);
            log_line("run: %s; freeing local slice", reason);
            leader_lost_stop_slice(lw.run_id, reason, false);
            return NULL;
        }
        if (word == RUN_PEER_STOPPED || word == RUN_PEER_ELSEWHERE) {
            run_loss_reason(word, who, said, false, NULL, reason, sizeof(reason));
            log_line("run: %s; freeing local slice", reason);
            leader_lost_stop_slice(lw.run_id, reason, false);
            return NULL;
        }
        run_loss_reason(word, who, said, false, NULL, reason, sizeof(reason));
        log_line("run: lost leader (%s); freeing local slice", reason);
        failover_entry plan;
        const bool planned = failover_take(lw.run_id, lw.node, &plan);
        if (planned && !plan.body && plan.why[0]) {
            char whole[sizeof(g_instance.last_error)];
            snprintf(whole, sizeof(whole), "%s. %s", reason, plan.why);
            leader_lost_stop_slice(lw.run_id, whole, true);
        } else {
            leader_lost_stop_slice(lw.run_id, reason, true);
        }
        if (!planned) {
            log_line("failover: no plan if %s drops; ending run", who);
        } else if (!plan.body) {
            log_line("failover: nothing fits without %s: %s", who, plan.why);
        } else if (strcmp(plan.node, g_node.node_id) == 0) {
            failover_launch(&plan, lw.run_id, who, reason);
        } else {
            log_line("failover: if %s drops, %s:%d will take over; waiting",
                     who, plan.host, plan.port);
        }
        if (planned) failover_entry_free(&plan);
        return NULL;
    }
}

static bool host_csv_contains(const char *csv, const char *entry, size_t entry_len) {
    if (!csv || !entry || !entry_len) return false;
    for (const char *p = csv; *p; ) {
        const char *comma = strchr(p, ',');
        const size_t len = comma ? (size_t)(comma - p) : strlen(p);
        if (len == entry_len && memcmp(p, entry, entry_len) == 0) return true;
        if (!comma) break;
        p = comma + 1;
    }
    return false;
}

static void host_csv_prepend_unique(char *out, size_t cap, const char *first, const char *list) {
    if (!out || !cap) return;
    out[0] = '\0';
    size_t used = 0;
    if (first && first[0]) {
        const size_t flen = strlen(first);
        if (flen + 1 <= cap) {
            memcpy(out, first, flen + 1);
            used = flen;
        }
    }
    for (const char *p = list ? list : ""; *p; ) {
        const char *comma = strchr(p, ',');
        const size_t len = comma ? (size_t)(comma - p) : strlen(p);
        if (len > 0 && !host_csv_contains(out, p, len)) {
            const size_t sep = used ? 1 : 0;
            if (used + sep + len + 1 <= cap) {
                if (sep) out[used++] = ',';
                memcpy(out + used, p, len);
                used += len;
                out[used] = '\0';
            }
        }
        if (!comma) break;
        p = comma + 1;
    }
}

void leader_watch_start(const char *run_id, const char *watch_raw, const char *from_ip) {
    if (!run_id[0] || !watch_raw) return;
    leader_watch *lw = calloc(1, sizeof(*lw));
    if (!lw) return;
    snprintf(lw->run_id, sizeof(lw->run_id), "%s", run_id);
    char hosts[256] = "", port_text[16] = "";
    json_field(watch_raw, "hosts", hosts, sizeof(hosts));
    json_field(watch_raw, "port", port_text, sizeof(port_text));
    json_field(watch_raw, "node", lw->node, sizeof(lw->node));
    json_field(watch_raw, "name", lw->name, sizeof(lw->name));
    lw->port = atoi(port_text);
    host_csv_prepend_unique(lw->hosts, sizeof(lw->hosts), from_ip, hosts);
    pthread_mutex_lock(&g_reload_mu);
    snprintf(g_leader_hosts, sizeof(g_leader_hosts), "%s", lw->hosts);
    g_leader_port = lw->port;
    pthread_mutex_unlock(&g_reload_mu);
    if (!lw->hosts[0] || lw->port <= 0) { free(lw); return; }
    pthread_mutex_lock(&g_instance_mu);
    if (strcmp(g_instance.run_id, run_id) == 0) {
        snprintf(g_instance.watches_name, sizeof(g_instance.watches_name), "%s", lw->name);
        snprintf(g_instance.watches_hosts, sizeof(g_instance.watches_hosts), "%s", lw->hosts);
        g_instance.watches_port = lw->port;
    }
    pthread_mutex_unlock(&g_instance_mu);
    log_line("run: watching leader %s at %s:%d",
             lw->name[0] ? lw->name : "(unnamed)", lw->hosts, lw->port);
    pthread_t t;
    if (pthread_create(&t, NULL, watch_run_leader, lw) == 0) pthread_detach(t);
    else free(lw);
}

void *await_ready(void *arg) {
    (void)arg;
    pid_t pid;
    int port;
    pthread_mutex_lock(&g_instance_mu);
    pid = g_child_pid;
    port = g_instance.port;
    pthread_mutex_unlock(&g_instance_mu);

    bool worker = false;
    char w_host[EXPECTED_WORKERS_MAX][128];
    int w_port[EXPECTED_WORKERS_MAX];
    char w_launch_host[EXPECTED_WORKERS_MAX][128];
    int w_launch_port[EXPECTED_WORKERS_MAX];
    char w_layers[EXPECTED_WORKERS_MAX][64];
    char w_model[EXPECTED_WORKERS_MAX][128];
    int expected = 0;
    pthread_mutex_lock(&g_instance_mu);
    worker = g_instance.role[0] && strcmp(g_instance.role, "coordinator") != 0;
    expected = g_expected.count;
    if (expected > EXPECTED_WORKERS_MAX) expected = EXPECTED_WORKERS_MAX;
    for (int i = 0; i < expected; i++) {
        snprintf(w_host[i], sizeof(w_host[i]), "%s", g_expected.host[i]);
        w_port[i] = g_expected.port[i];
        snprintf(w_layers[i], sizeof(w_layers[i]), "%s", g_expected.layers[i]);
        snprintf(w_launch_host[i], sizeof(w_launch_host[i]), "%s", g_expected.host[i]);
        w_launch_port[i] = g_expected.port[i];
        snprintf(w_model[i], sizeof(w_model[i]), "%s", g_expected.model_id[i]);
    }
    pthread_mutex_unlock(&g_instance_mu);
    char tp_host[EXPECTED_WORKERS_MAX][128];
    int tp_port[EXPECTED_WORKERS_MAX];
    int tp_count = 0;
    char tp_launch_host[EXPECTED_WORKERS_MAX][128];
    int tp_launch_port[EXPECTED_WORKERS_MAX];
    char help_host[EXPECTED_WORKERS_MAX][128];
    int help_port[EXPECTED_WORKERS_MAX];
    int help_count = 0;
    char run_id[sizeof(g_instance.run_id)] = "";
    pthread_mutex_lock(&g_instance_mu);
    if (!worker) {
        tp_count = g_tp_workers.count;
        if (tp_count > EXPECTED_WORKERS_MAX) tp_count = EXPECTED_WORKERS_MAX;
        for (int i = 0; i < tp_count; i++) {
            snprintf(tp_host[i], sizeof(tp_host[i]), "%s", g_tp_workers.host[i]);
            tp_port[i] = g_tp_workers.port[i];
            snprintf(tp_launch_host[i], sizeof(tp_launch_host[i]), "%s", g_tp_workers.host[i]);
            tp_launch_port[i] = g_tp_workers.port[i];
        }
        help_count = g_helper.count;
        if (help_count > EXPECTED_WORKERS_MAX) help_count = EXPECTED_WORKERS_MAX;
        for (int i = 0; i < help_count; i++) {
            snprintf(help_host[i], sizeof(help_host[i]), "%s", g_helper.host[i]);
            help_port[i] = g_helper.port[i];
        }
    }
    snprintf(run_id, sizeof(run_id), "%s", g_instance.run_id);
    pthread_mutex_unlock(&g_instance_mu);
    double next_tp_check = now_sec() + 2.0;
    run_peer_watch start_watch[EXPECTED_WORKERS_MAX];
    run_peer_watch_begin(start_watch, EXPECTED_WORKERS_MAX);
    double next_worker_poll = 0.0;
    int joined = 0;
    bool route_ready = expected == 0;

    double deadline = awake_sec() + g_cfg.ready_timeout;
    long long pull_seen[EXPECTED_WORKERS_MAX];
    for (int i = 0; i < EXPECTED_WORKERS_MAX; i++) pull_seen[i] = -1;
    double next_pull_poll = now_sec() + 5.0;
    while (awake_sec() < deadline) {
        int status = 0;
        if (now_sec() >= next_pull_poll) {
            next_pull_poll = now_sec() + 5.0;
            const int n = tp_count > 0 ? tp_count : expected;
            for (int i = 0; i < n && i < EXPECTED_WORKERS_MAX; i++) {
                const char *h = tp_count > 0 ? tp_host[i] : w_host[i];
                const int pt = tp_count > 0 ? tp_port[i] : w_port[i];
                char body[4096];
                if (!http_get_within(h, pt, "/models/pull", body, sizeof(body),
                                     run_poll_answer_ms())) continue;
                if (!strstr(body, "\"active\":true")) continue;
                if (strstr(body, "\"app\":true")) continue;
                char have_text[32] = "";
                json_field(body, "haveBytes", have_text, sizeof(have_text));
                const long long have = strtoll(have_text, NULL, 10);
                if (have > pull_seen[i]) {
                    if (pull_seen[i] >= 0) deadline = awake_sec() + g_cfg.ready_timeout;
                    pull_seen[i] = have;
                }
            }
        }
        const bool engine_serves = worker && engine_status_says("serving");
        if (worker && (g_worker_connected || engine_serves)) {
            pthread_mutex_lock(&g_instance_mu);
            const bool mine = g_child_pid == pid && g_instance.state != RUN_STOPPING;
            if (mine) run_move(RUN_READY);
            pthread_mutex_unlock(&g_instance_mu);
            if (mine && engine_serves)
                log_line("worker ready: engine serving (pid %d)", (int)pid);
            else if (mine)
                log_line("worker ready: joined leader (pid %d)", (int)pid);
            return NULL;
        }
        const pid_t reaped = waitpid(pid, &status, WNOHANG);
        if (reaped == pid) {
            const int code = WIFEXITED(status) ? WEXITSTATUS(status)
                                               : 128 + WTERMSIG(status);
            pthread_mutex_lock(&g_instance_mu);
            const bool mine = g_child_pid == pid;
            const run_state was = g_instance.state;
            const bool deliberate = was == RUN_OFF || was == RUN_STOPPING;
            const double started_at = mine ? g_instance.started_at : 0.0;
            char exit_run_id[sizeof(g_instance.run_id)] = "";
            stopped_run_info info = {0};
            if (mine && !deliberate) {
                snprintf(exit_run_id, sizeof(exit_run_id), "%s", g_instance.run_id);
                stopped_run_info_capture(0, &info);
            }
            pthread_mutex_unlock(&g_instance_mu);
            if (mine && !deliberate) {
                usleep(200000);
                char said[sizeof(g_instance.last_error)] = "";
                pthread_mutex_lock(&g_engine_line_mu);
                if (g_engine_line_at >= started_at - 1.0)
                    snprintf(said, sizeof(said), "%s", g_engine_last_line);
                pthread_mutex_unlock(&g_engine_line_mu);
                char stopped_err[sizeof(g_instance.last_error)] = "";
                model_stopped_sentence(was, 0, code, &info, stopped_err, sizeof(stopped_err));
                pthread_mutex_lock(&g_instance_mu);
                const bool still_mine = g_child_pid == pid &&
                                        g_instance.state != RUN_OFF &&
                                        g_instance.state != RUN_STOPPING &&
                                        strcmp(g_instance.run_id, exit_run_id) == 0;
                if (still_mine) {
                    snprintf(g_instance.last_error, sizeof(g_instance.last_error), "%s", stopped_err);
                    run_move(RUN_FAILED);
                    g_child_pid = 0;
                    if (g_child_pid_path[0]) unlink(g_child_pid_path);
                }
                pthread_mutex_unlock(&g_instance_mu);
                if (still_mine)
                    log_line("the engine exited with code %d%s%s", code,
                             said[0] ? ": " : "", said);
                if (still_mine) extra_ranks_stop();
            }
            return NULL;
        }
        if (reaped < 0 && errno == ECHILD) {
            return NULL;
        }
        if ((tp_count > 0 || expected > 0) && now_sec() >= next_tp_check) {
            next_tp_check = now_sec() + 2.0;
            const int n = tp_count > 0 ? tp_count : expected;
            for (int i = 0; i < n && i < EXPECTED_WORKERS_MAX; i++) {
                char *h = tp_count > 0 ? tp_host[i] : w_host[i];
                int pt = tp_count > 0 ? tp_port[i] : w_port[i];
                char said[sizeof(g_instance.last_error)] = "";
                run_peer_word word = run_peer_read(h, pt, run_id, false,
                                                   said, sizeof(said), NULL, 0);
                if (word == RUN_PEER_SILENT) {
                    char alt[128] = "";
                    int alt_port = 0;
                    char node[64] = "";
                    if (tp_count > 0)
                        failover_node_of(tp_launch_host[i], tp_launch_port[i], node, sizeof(node));
                    else
                        failover_node_of(w_launch_host[i], w_launch_port[i], node, sizeof(node));
                    if (run_peer_rehome(node, h, pt, run_id, alt, sizeof(alt), &alt_port)) {
                        char moved[160] = "";
                        run_machine_label(h, pt, moved, sizeof(moved));
                        log_line("run: %s responded at %s instead of %s; still waiting",
                                 moved, alt, h);
                        snprintf(h, 128, "%s", alt);
                        pt = alt_port;
                        if (tp_count > 0) tp_port[i] = alt_port; else w_port[i] = alt_port;
                        word = run_peer_read(h, pt, run_id, false,
                                             said, sizeof(said), NULL, 0);
                    }
                }
                if (!run_peer_watch_note(&start_watch[i], word, false)) continue;
                char who[160] = "", reason[sizeof(g_instance.last_error)];
                run_machine_label(h, pt, who, sizeof(who));
                pthread_mutex_lock(&g_instance_mu);
                const bool still_loading = g_instance.state == RUN_STARTING;
                pthread_mutex_unlock(&g_instance_mu);
                run_loss_reason(word, who, said, still_loading, tp_count > 0 ? NULL : w_layers[i],
                                reason, sizeof(reason));
                char lost_node[64] = "";
                if (tp_count > 0)
                    failover_node_of(tp_launch_host[i], tp_launch_port[i], lost_node, sizeof(lost_node));
                else
                    failover_node_of(w_launch_host[i], w_launch_port[i], lost_node, sizeof(lost_node));
                if (tp_count > 0)
                    run_worker_lost(pid, "tensor", who, reason,
                                    (const char (*)[128])tp_host, tp_port, tp_count, i,
                                    word != RUN_PEER_STOPPED && word != RUN_PEER_ELSEWHERE, run_id,
                                    lost_node);
                else
                    run_worker_lost(pid, "pipeline", who, reason,
                                    (const char (*)[128])w_host, w_port, expected, i,
                                    word != RUN_PEER_STOPPED && word != RUN_PEER_ELSEWHERE, run_id,
                                    lost_node);
                return NULL;
            }
            if (tp_count > 0) {
                char who[160] = "";
                for (int i = 0; i < tp_count && !who[0]; i++)
                    if (!worker_joined(tp_host[i], tp_port[i], "", ""))
                        run_machine_label(tp_host[i], tp_port[i], who, sizeof(who));
                pthread_mutex_lock(&g_instance_mu);
                if (g_child_pid == pid) {
                    if (who[0])
                        snprintf(g_instance.wait_label, sizeof(g_instance.wait_label),
                                 "waiting for %s", who);
                    else
                        g_instance.wait_label[0] = '\0';
                    snprintf(g_instance.wait_name, sizeof(g_instance.wait_name), "%s", who);
                    g_instance.wait_layers[0] = '\0';
                }
                pthread_mutex_unlock(&g_instance_mu);
            }
        }
        if (!worker && child_serving(port)) {
            bool route = engine_status_says("serving");
            if (!route && expected == 0) route = true;
            if (expected > 0) {
                const double now = now_sec();
                if (now >= next_worker_poll) {
                    next_worker_poll = now + 2.0;
                    joined = 0;
                    char waiting[256] = "";
                    char first_who[160] = "";
                    char first_layers[64] = "";
                    for (int i = 0; i < expected; i++) {
                        if (worker_joined(w_host[i], w_port[i], w_layers[i], w_model[i])) {
                            joined++;
                        } else if (!waiting[0]) {
                            peer_label_for(w_host[i], w_port[i], first_who, sizeof(first_who));
                            snprintf(first_layers, sizeof(first_layers), "%s", w_layers[i]);
                            snprintf(waiting, sizeof(waiting), "waiting for %s (%s)",
                                     first_who, w_layers[i][0] ? w_layers[i] : "its slice");
                        }
                    }
                    route_ready = joined >= expected;
                    pthread_mutex_lock(&g_instance_mu);
                    if (g_child_pid == pid) {
                        snprintf(g_instance.wait_label, sizeof(g_instance.wait_label),
                                 "%s", route_ready ? "" : waiting);
                        snprintf(g_instance.wait_name, sizeof(g_instance.wait_name),
                                 "%s", route_ready ? "" : first_who);
                        snprintf(g_instance.wait_layers, sizeof(g_instance.wait_layers),
                                 "%s", route_ready ? "" : first_layers);
                    }
                    pthread_mutex_unlock(&g_instance_mu);
                }
                route = route_ready && (!g_route_reported || g_route_complete);
                if (route_ready && !route) {
                    pthread_mutex_lock(&g_instance_mu);
                    if (g_child_pid == pid)
                        snprintf(g_instance.wait_label, sizeof(g_instance.wait_label),
                                 "waiting for the route to complete");
                    pthread_mutex_unlock(&g_instance_mu);
                }
            }
            if (route) {
                pthread_mutex_lock(&g_instance_mu);
                const bool mine = g_child_pid == pid && g_instance.state != RUN_STOPPING;
                if (mine) {
                    run_move(RUN_READY);
                    instance_clear_wait();
                }
                pthread_mutex_unlock(&g_instance_mu);
                if (mine) {
                    log_line("model ready on port %d (pid %d)", port, (int)pid);
                    serving_ids_read(pid);
                    known_run_ready();
                    if (tp_count > 0)
                        watch_run_workers(pid, "tensor", run_id,
                                          (const char (*)[128])tp_host, tp_port, tp_count);
                    else if (expected > 0)
                        watch_run_workers(pid, "pipeline", run_id,
                                          (const char (*)[128])w_host, w_port, expected);
                    else if (help_count > 0)
                        watch_run_workers(pid, "helper", run_id,
                                          (const char (*)[128])help_host, help_port, help_count);
                }
                return NULL;
            }
        }
        usleep(200000);
    }
    if (worker) {
        log_line("worker hasn't joined leader after %d s; still running", g_cfg.ready_timeout);
        return NULL;
    }
    if (expected > 0) {
        pthread_mutex_lock(&g_instance_mu);
        if (g_child_pid == pid && !g_instance.wait_label[0]) {
            snprintf(g_instance.wait_label, sizeof(g_instance.wait_label),
                     "waiting for the other machines");
        }
        pthread_mutex_unlock(&g_instance_mu);
        log_line("leader route still incomplete after %d s; still running", g_cfg.ready_timeout);
        return NULL;
    }
    char reason[sizeof(g_instance.last_error)];
    snprintf(reason, sizeof(reason), "The model did not start in time.");
    if (stop_model_run(run_id, reason)) {
        pthread_mutex_lock(&g_instance_mu);
        run_move(RUN_FAILED);
        snprintf(g_instance.last_error, sizeof(g_instance.last_error), "%s", reason);
        pthread_mutex_unlock(&g_instance_mu);
    }
    return NULL;
}

void placement_read(const char *body, placement *pl) {
    memset(pl, 0, sizeof(*pl));
    json_top_field(body, "role", pl->role, sizeof(pl->role));
    json_top_field(body, "layers", pl->layers, sizeof(pl->layers));
    json_top_field(body, "runId", pl->run_id, sizeof(pl->run_id));
    json_top_field(body, "benchmark", pl->bench, sizeof(pl->bench));
    json_top_field(body, "ctx", pl->ctx, sizeof(pl->ctx));
    json_top_field(body, "sessionsFit", pl->sessions_fit, sizeof(pl->sessions_fit));
    json_top_field(body, "batchedSessions", pl->sessions_asked, sizeof(pl->sessions_asked));
    json_top_field(body, "ngramTables", pl->ngram_tables, sizeof(pl->ngram_tables));
    if (strcmp(pl->ngram_tables, "ram") != 0 && strcmp(pl->ngram_tables, "ssd") != 0) pl->ngram_tables[0] = '\0';
    json_top_field(body, "kvMemCache", pl->kv_mem_cache, sizeof(pl->kv_mem_cache));
    json_top_field(body, "listen", pl->listen, sizeof(pl->listen));
    json_top_field(body, "coordinator", pl->coordinator, sizeof(pl->coordinator));
    json_top_field(body, "transport", pl->transport, sizeof(pl->transport));
    json_top_field(body, "tpWorkers", pl->tp_workers, sizeof(pl->tp_workers));
    json_top_field(body, "tpRank", pl->tp_rank, sizeof(pl->tp_rank));
    json_top_field(body, "ranksHere", pl->ranks_here, sizeof(pl->ranks_here));
    json_top_field(body, "ceilingPermille", pl->ceiling_permille, sizeof(pl->ceiling_permille));
    json_top_field(body, "tpShares", pl->tp_shares, sizeof(pl->tp_shares));
    json_top_field(body, "tpDenseShares", pl->tp_dense, sizeof(pl->tp_dense));
    json_top_field(body, "tpPrefillShares", pl->tp_pf, sizeof(pl->tp_pf));
    json_top_field(body, "tpPrefillDenseShares", pl->tp_pf_dense, sizeof(pl->tp_pf_dense));
    json_top_field(body, "tpPrefillRowsShares", pl->tp_pf_rows, sizeof(pl->tp_pf_rows));
    json_top_field(body, "tpWindows", pl->tp_windows, sizeof(pl->tp_windows));
    json_top_field(body, "tpEngramLocalMask", pl->tp_engram_mask, sizeof(pl->tp_engram_mask));
    pl->tp_follow = json_top_bool(body, "tpFollow") == 1;
    pl->tp_decode_leader = json_top_bool(body, "tpDecodeLeader") == 1;
    pl->tp_rows_home = json_top_bool(body, "tpRowsHome") == 1;
    pl->tp_tcp_fallback = json_top_bool(body, "tpTcpFallback") == 1;
    pl->tp_shared_world = json_top_bool(body, "tpSharedWorld") == 1;
    pl->tp_named = json_top_bool(body, "tpNamed") == 1;
    pl->batch_log = json_top_bool(body, "batchLog") == 1;
    pl->tensor = body && json_top_bool(body, "tensorParallel") == 1;
    const int stream = body ? json_top_bool(body, "ssdStreaming") : -1;
    if (stream >= 0) {
        pl->stream = stream == 1;
        pl->stream_set = true;
    }
    const char *w = body ? strstr(body, "\"workers\"") : NULL;
    if (w) w = strchr(w, '[');
    if (w) {
        w++;
        while (*w && pl->worker_count < EXPECTED_WORKERS_MAX) {
            while (*w == ' ' || *w == '\n' || *w == '\t' || *w == ',') w++;
            if (*w != '{') break;
            const char *end = strchr(w, '}');
            if (!end) break;
            char entry[2048];
            size_t len = (size_t)(end - w);
            if (len >= sizeof(entry)) len = sizeof(entry) - 1;
            memcpy(entry, w, len);
            entry[len] = '\0';
            placement_worker *pw = &pl->workers[pl->worker_count];
            char port_text[16] = "";
            json_field(entry, "host", pw->host, sizeof(pw->host));
            json_field(entry, "layers", pw->layers, sizeof(pw->layers));
            json_field(entry, "modelId", pw->model_id, sizeof(pw->model_id));
            json_field(entry, "node", pw->node, sizeof(pw->node));
            json_field(entry, "port", port_text, sizeof(port_text));
            pw->port = atoi(port_text);
            json_field(entry, "role", pw->role, sizeof(pw->role));
            json_field(entry, "listen", pw->listen, sizeof(pw->listen));
            json_field(entry, "coordinator", pw->coordinator, sizeof(pw->coordinator));
            json_field(entry, "transport", pw->transport, sizeof(pw->transport));
            json_field(entry, "ceilingPermille", pw->ceiling_permille, sizeof(pw->ceiling_permille));
            pw->tensor = json_bool(entry, "tensorParallel") == 1;
            pw->helper = strcmp(pw->role, "helper") == 0;
            pl->worker_count++;
            w = end + 1;
        }
        typedef struct { unsigned start, first; int idx; int port; } helper_spec_item;
        helper_spec_item items[EXPECTED_WORKERS_MAX];
        int nitems = 0;
        for (int i = 0; i < pl->worker_count; i++) {
            const placement_worker *pw = &pl->workers[i];
            if (!pw->helper) continue;
            char listen_host[128];
            unsigned start = 0, last = 0;
            int listen_port = 0;
            if (sscanf(pw->layers, "%u:%u", &start, &last) == 2 && start <= last &&
                sscanf(pw->listen, "%127s %d", listen_host, &listen_port) == 2 && listen_port > 0) {
                items[nitems++] = (helper_spec_item){ start, last + 1u, i, listen_port };
            }
        }
        for (int i = 1; i < nitems; i++) {
            helper_spec_item cur = items[i];
            int j = i - 1;
            while (j >= 0 && items[j].start > cur.start) { items[j + 1] = items[j]; j--; }
            items[j + 1] = cur;
        }
        size_t hat = 0;
        pl->helper[0] = '\0';
        for (int i = 0; i < nitems; i++) {
            const placement_worker *pw = &pl->workers[items[i].idx];
            char one[224];
            if (items[i].start > 0u)
                snprintf(one, sizeof(one), "%s:%d:%u:%u", pw->host, items[i].port, items[i].start, items[i].first);
            else
                snprintf(one, sizeof(one), "%s:%d:%u", pw->host, items[i].port, items[i].first);
            const size_t need = strlen(one) + (hat ? 1u : 0u);
            if (hat + need + 1u <= sizeof(pl->helper)) {
                if (hat) pl->helper[hat++] = ';';
                memcpy(pl->helper + hat, one, strlen(one) + 1u);
                hat += strlen(one);
            }
        }
    }
}

bool placement_asked(const char *body) {
    placement pl;
    placement_read(body, &pl);
    if (pl.role[0] && strcmp(pl.role, "none") != 0) return true;
    if (pl.layers[0] || pl.tensor) return true;
    const char *w = body ? strstr(body, "\"workers\"") : NULL;
    if (w) {
        const char *at = strchr(w, '[');
        if (at) {
            at++;
            while (*at == ' ' || *at == '\t') at++;
            if (*at != ']') return true;
        }
    }
    return false;
}

static bool await_connected(int fd, int timeout_ms) {
    const double deadline = now_sec() + (double)timeout_ms / 1000.0;
    for (;;) {
        const double left = deadline - now_sec();
        if (left <= 0) { errno = ETIMEDOUT; return false; }
        fd_set writable;
        FD_ZERO(&writable);
        FD_SET(fd, &writable);
        struct timeval tv;
        tv.tv_sec = (time_t)left;
        tv.tv_usec = (suseconds_t)((left - (double)tv.tv_sec) * 1e6);
        const int ready = select(fd + 1, NULL, &writable, NULL, &tv);
        if (ready == 0) { errno = ETIMEDOUT; return false; }
        if (ready < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        int err = 0;
        socklen_t len = sizeof(err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0) return false;
        if (err != 0) { errno = err; return false; }
        struct sockaddr_in peer;
        socklen_t plen = sizeof(peer);
        if (getpeername(fd, (struct sockaddr *)&peer, &plen) == 0) return true;
        if (errno != ENOTCONN && errno != EINPROGRESS) return false;
    }
}

int connect_within(const char *host, int port, int timeout_ms) {
    return connect_on(host, port, 0, timeout_ms);
}

int connect_raw(const char *host, int port, unsigned ifindex, int timeout_ms) {
    t_connect_err = 0;
    t_connect_ok = false;
    char ip[64];
    if (port <= 0 || !resolve_v4(host, ip, sizeof(ip))) return -1;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        t_connect_err = errno;
        return -1;
    }
    if (ifindex && setsockopt(fd, IPPROTO_IP, IP_BOUND_IF, &ifindex, sizeof(ifindex)) != 0) {
        t_connect_err = errno;
        close(fd);
        return -1;
    }
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, ip, &sa.sin_addr);
    int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    bool connected = connect(fd, (struct sockaddr *)&sa, sizeof(sa)) == 0;
    if (!connected) {
        if (errno == EINPROGRESS) {
            connected = await_connected(fd, timeout_ms);
            if (!connected) t_connect_err = errno;
        } else {
            t_connect_err = errno;
        }
    }
    if (connected) t_connect_ok = true;
    fcntl(fd, F_SETFL, flags);
    if (!connected) {
        close(fd);
        return -1;
    }
    struct timeval io = {30, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &io, sizeof(io));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &io, sizeof(io));
    return fd;
}

static bool route_field_true(const char *obj, const char *key) {
    char needle[64];
    snprintf(needle, sizeof(needle), "\"%s\":true", key);
    return strstr(obj, needle) != NULL;
}

static int route_candidates_from_supervisor(const char *body, route_candidate *out, int cap) {
    const char *at = body ? strstr(body, "\"interfaces\":[") : NULL;
    if (!at) return 0;
    const char *end = strchr(at, ']');
    int n = 0;
    while (n < cap && end && (at = strchr(at, '{')) != NULL && at < end) {
        const char *close = strchr(at, '}');
        if (!close || close > end) break;
        char obj[768];
        const size_t len = (size_t)(close - at + 1);
        if (len < sizeof(obj)) {
            memcpy(obj, at, len);
            obj[len] = '\0';
            char ip[64] = "";
            json_field(obj, "ipv4", ip, sizeof(ip));
            struct in_addr check;
            if (ip[0] && inet_pton(AF_INET, ip, &check) == 1 && route_field_true(obj, "up") &&
                !route_field_true(obj, "loopback") && !local_address_is_ours(ip)) {
                const char *rate = strstr(obj, "\"speedBps\":");
                snprintf(out[n].addr, sizeof(out[n].addr), "%s", ip);
                out[n].bps = rate ? strtoull(rate + strlen("\"speedBps\":"), NULL, 10) : 0;
                out[n].known = false;
                out[n].link = false;
                n++;
            }
        }
        at = close + 1;
    }
    return n;
}

int route_candidate_add(route_candidate *c, int n, int cap, const char *addr, bool known) {
    struct in_addr check;
    if (!addr || !addr[0] || inet_pton(AF_INET, addr, &check) != 1) return n;
    for (int i = 0; i < n; i++)
        if (strcmp(c[i].addr, addr) == 0) { c[i].known = c[i].known || known; return n; }
    if (n >= cap || local_address_is_ours(addr)) return n;
    snprintf(c[n].addr, sizeof(c[n].addr), "%s", addr);
    c[n].bps = 0;
    c[n].known = known;
    c[n].link = false;
    return n + 1;
}

bool peer_route_choose(const route_candidate *c, int n, int port,
                              const peer_route *skip, peer_route *out) {
    peer_route tries[ROUTE_CANDIDATE_MAX * 4];
    int rated[ROUTE_CANDIDATE_MAX * 4];
    int count = 0;
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) ifs = NULL;
    for (int k = 0; k < n; k++) {
        struct in_addr them;
        if (inet_pton(AF_INET, c[k].addr, &them) != 1) continue;
        bool paired = false;
        unsigned seen[IFACE_MAX];
        int seen_count = 0;
        char cable_port[IFNAMSIZ] = "";
        if (strncmp(c[k].addr, "169.254.", 8) == 0 && !route_host_iface(c[k].addr, cable_port)) {
            cable_port[0] = '\0';
            route_resolve_poke(c[k].addr);
        }
        for (struct ifaddrs *ifa = ifs; ifa; ifa = ifa->ifa_next) {
            if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
            if (!ifa->ifa_netmask || !(ifa->ifa_flags & IFF_UP)) continue;
            if ((ifa->ifa_flags & IFF_LOOPBACK) && !c[k].link) continue;
            const struct sockaddr_in *own = (const struct sockaddr_in *)ifa->ifa_addr;
            const uint32_t mask =
                ((const struct sockaddr_in *)ifa->ifa_netmask)->sin_addr.s_addr;
            if (!mask || (own->sin_addr.s_addr & mask) != (them.s_addr & mask)) continue;
            if (cable_port[0] && strcmp(cable_port, ifa->ifa_name) != 0) continue;
            const unsigned idx = if_nametoindex(ifa->ifa_name);
            bool dup = idx == 0;
            for (int t = 0; t < seen_count && !dup; t++) dup = seen[t] == idx;
            if (dup) continue;
            if (seen_count < IFACE_MAX) seen[seen_count++] = idx;
            if (count >= (int)(sizeof(tries) / sizeof(tries[0]))) break;
            peer_route *t = &tries[count++];
            memset(t, 0, sizeof(*t));
            snprintf(t->addr, sizeof(t->addr), "%s", c[k].addr);
            inet_ntop(AF_INET, &own->sin_addr, t->mine, sizeof(t->mine));
            snprintf(t->ifname, sizeof(t->ifname), "%s", ifa->ifa_name);
            t->ifindex = idx;
            const unsigned long long here = iface_speed_bps(idx);
            t->bps = here && c[k].bps ? (here < c[k].bps ? here : c[k].bps)
                                       : (here ? here : c[k].bps);
            rated[count - 1] = (here != 0) + (c[k].bps != 0);
            paired = true;
        }
        if (!paired && c[k].known && count < (int)(sizeof(tries) / sizeof(tries[0]))) {
            peer_route *t = &tries[count++];
            memset(t, 0, sizeof(*t));
            snprintf(t->addr, sizeof(t->addr), "%s", c[k].addr);
            rated[count - 1] = 0;
        }
    }
    if (ifs) freeifaddrs(ifs);
    for (int i = 1; i < count; i++) {
        for (int j = i; j > 0 && (tries[j].bps > tries[j - 1].bps ||
                                  (tries[j].bps == tries[j - 1].bps &&
                                   rated[j] > rated[j - 1])); j--) {
            const peer_route t = tries[j];
            tries[j] = tries[j - 1];
            tries[j - 1] = t;
            const int r = rated[j];
            rated[j] = rated[j - 1];
            rated[j - 1] = r;
        }
    }
    for (int i = 0; i < count; i++) {
        if (skip && skip->addr[0] && strcmp(skip->addr, tries[i].addr) == 0 &&
            skip->ifindex == tries[i].ifindex)
            continue;
        const int fd = connect_raw(tries[i].addr, port, tries[i].ifindex, ROUTE_TRY_MS);
        if (fd < 0) continue;
        close(fd);
        *out = tries[i];
        return true;
    }
    return false;
}

bool peer_named_by(const peer *p, const char *host, bool ours) {
    if (strcmp(p->host, host) == 0 || strcmp(p->ip, host) == 0 ||
        strcmp(p->route.addr, host) == 0)
        return true;
    if (ours) return false;
    for (int i = 0; i < p->alt_count; i++)
        if (strcmp(p->alt[i], host) == 0) return true;
    char needle[96];
    snprintf(needle, sizeof(needle), "\"ipv4\":\"%s\"", host);
    return strstr(p->supervisor, needle) != NULL;
}

static bool peer_route_for(const char *host, int port, peer_route *out) {
    if (!host || !host[0]) return false;
    const bool ours = local_address_is_ours(host);
    bool found = false;
    pthread_mutex_lock(&g_peers_mu);
    for (int i = 0; i < g_peer_count && !found; i++) {
        const peer *p = &g_peers[i];
        if (!p->answered || !p->route.addr[0]) continue;
        if (port > 0 && p->port != port) continue;
        if (now_sec() - p->route_at > 4.0 * PEER_ROUTE_SECONDS) continue;
        if (!peer_named_by(p, host, ours)) continue;
        *out = p->route;
        found = true;
    }
    pthread_mutex_unlock(&g_peers_mu);
    return found;
}

bool peer_route_now(const char *host, int port, const peer_route *skip,
                           peer_route *out) {
    if (!host || !host[0]) return false;
    route_candidate c[ROUTE_CANDIDATE_MAX];
    int n = 0;
    char *body = malloc(PEER_SUPERVISOR_BODY);
    if (!body) return false;
    body[0] = '\0';
    char known[64] = "";
    const bool ours = local_address_is_ours(host);
    bool found = false;
    pthread_mutex_lock(&g_peers_mu);
    for (int i = 0; i < g_peer_count && !found; i++) {
        const peer *p = &g_peers[i];
        if (port > 0 && p->port != port) continue;
        if (!p->answered || !peer_named_by(p, host, ours)) continue;
        snprintf(body, PEER_SUPERVISOR_BODY, "%s", p->supervisor);
        snprintf(known, sizeof(known), "%s", p->ip);
        found = true;
    }
    pthread_mutex_unlock(&g_peers_mu);
    if (found) {
        n = route_candidates_from_supervisor(body, c, ROUTE_CANDIDATE_MAX);
        n = route_candidate_add(c, n, ROUTE_CANDIDATE_MAX, known, true);
    }
    free(body);
    if (!found) return false;
    n = route_candidate_add(c, n, ROUTE_CANDIDATE_MAX, host, true);
    return peer_route_choose(c, n, port, skip, out);
}

static void route_rate_text(const peer_route *r, char *out, size_t cap) {
    if (r->bps >= 1000000000ULL) snprintf(out, cap, "rated %.1f Gb/s", (double)r->bps / 1e9);
    else if (r->bps) snprintf(out, cap, "rated %llu Mb/s", r->bps / 1000000ULL);
    else snprintf(out, cap, "unrated");
}

void route_describe(const peer_route *r, char *out, size_t cap) {
    char port_name[64] = "", rate[48];
    if (r->ifname[0]) hardware_port_name(r->ifname, port_name, sizeof(port_name));
    route_rate_text(r, rate, sizeof(rate));
    if (r->ifname[0])
        snprintf(out, cap, "%s over %s%s%s%s, %s", r->addr, r->ifname,
                 port_name[0] ? " (" : "", port_name, port_name[0] ? ")" : "", rate);
    else
        snprintf(out, cap, "%s, %s", r->addr, rate);
}

static void peer_route_refresh(peer *p) {
    route_candidate c[ROUTE_CANDIDATE_MAX];
    int n = route_candidates_from_supervisor(p->supervisor, c, ROUTE_CANDIDATE_MAX);
    n = route_candidate_add(c, n, ROUTE_CANDIDATE_MAX, p->ip, true);
    peer_route r;
    p->route_at = now_sec();
    if (!peer_route_choose(c, n, p->port, NULL, &r)) {
        memset(&p->route, 0, sizeof(p->route));
        return;
    }
    if (strcmp(r.addr, p->route.addr) != 0 || r.ifindex != p->route.ifindex) {
        char said[200];
        route_describe(&r, said, sizeof(said));
        log_line("peer %s: fastest route is %s", p->name[0] ? p->name : p->host, said);
    }
    p->route = r;
    pthread_mutex_lock(&g_pull.mu);
    if (g_pull.active && !g_pull.app && !g_pull.reroute && g_pull.route.addr[0] &&
        (strcmp(g_pull.host, p->host) == 0 || strcmp(g_pull.host, p->ip) == 0) &&
        r.bps > g_pull.route.bps &&
        !(strcmp(r.addr, g_pull.route.addr) == 0 && r.ifindex == g_pull.route.ifindex)) {
        g_pull.reroute = true;
        char said[200];
        route_describe(&r, said, sizeof(said));
        log_line("pull: faster route to %s available (%s); switching transfer", g_pull.host, said);
    }
    pthread_mutex_unlock(&g_pull.mu);
}

static bool route_host_iface(const char *addr, char *ifname) {
    struct in_addr dst;
    if (inet_pton(AF_INET, addr, &dst) != 1) return false;
    const int s = socket(PF_ROUTE, SOCK_RAW, AF_INET);
    if (s < 0) return false;
    struct {
        struct rt_msghdr hdr;
        struct sockaddr_in dst;
    } m;
    memset(&m, 0, sizeof(m));
    m.hdr.rtm_msglen = sizeof(m);
    m.hdr.rtm_version = RTM_VERSION;
    m.hdr.rtm_type = RTM_GET;
    m.hdr.rtm_addrs = RTA_DST;
    m.hdr.rtm_pid = getpid();
    static int seq = 0;
    m.hdr.rtm_seq = __sync_add_and_fetch(&seq, 1);
    m.dst.sin_len = sizeof(m.dst);
    m.dst.sin_family = AF_INET;
    m.dst.sin_addr = dst;
    bool found = false;
    struct timeval wait = {0, 200 * 1000};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait));
    if (write(s, &m, sizeof(m)) == (ssize_t)sizeof(m)) {
        char reply[2048];
        for (int i = 0; i < 64; i++) {
            const ssize_t n = read(s, reply, sizeof(reply));
            if (n < (ssize_t)sizeof(struct rt_msghdr)) break;
            const struct rt_msghdr *r = (const struct rt_msghdr *)reply;
            if (r->rtm_type != RTM_GET || r->rtm_pid != m.hdr.rtm_pid || r->rtm_seq != m.hdr.rtm_seq)
                continue;
            bool resolved = false;
            if ((r->rtm_addrs & RTA_DST) && (r->rtm_addrs & RTA_GATEWAY)) {
                const char *at = (const char *)(r + 1);
                const struct sockaddr *dst = (const struct sockaddr *)at;
                const size_t step = dst->sa_len ? (1 + (((size_t)dst->sa_len - 1) | 3)) : 4;
                const struct sockaddr_dl *gw = (const struct sockaddr_dl *)(at + step);
                resolved = (const char *)gw + sizeof(*gw) <= (const char *)r + n &&
                           gw->sdl_family == AF_LINK && gw->sdl_alen > 0;
            }
            found = resolved && r->rtm_errno == 0 && r->rtm_index != 0 &&
                    (r->rtm_flags & RTF_HOST) && (r->rtm_flags & RTF_LLINFO) &&
                    if_indextoname(r->rtm_index, ifname) != NULL;
            break;
        }
    }
    close(s);
    return found;
}

static void route_resolve_poke(const char *addr) {
    struct sockaddr_in to;
    memset(&to, 0, sizeof(to));
    to.sin_len = sizeof(to);
    to.sin_family = AF_INET;
    to.sin_port = htons(9);
    if (inet_pton(AF_INET, addr, &to.sin_addr) != 1) return;
    const char byte = 0;
    if (is_link_local_v4(addr)) {
        struct ifaddrs *ifs = NULL;
        if (getifaddrs(&ifs) == 0) {
            unsigned seen[IFACE_MAX];
            int seen_count = 0;
            for (struct ifaddrs *ifa = ifs; ifa; ifa = ifa->ifa_next) {
                if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
                if (!(ifa->ifa_flags & IFF_UP) || (ifa->ifa_flags & IFF_LOOPBACK)) continue;
                unsigned long long rate = 0;
                bool thunderbolt = false;
                iface_driver_facts(ifa->ifa_name, &rate, &thunderbolt);
                if (!thunderbolt) continue;
                const unsigned idx = if_nametoindex(ifa->ifa_name);
                bool dup = idx == 0;
                for (int i = 0; i < seen_count && !dup; i++) dup = seen[i] == idx;
                if (dup) continue;
                if (seen_count < IFACE_MAX) seen[seen_count++] = idx;
                const int sd = socket(AF_INET, SOCK_DGRAM, 0);
                if (sd < 0) continue;
                if (setsockopt(sd, IPPROTO_IP, IP_BOUND_IF, &idx, sizeof(idx)) == 0)
                    (void)sendto(sd, &byte, 1, 0, (const struct sockaddr *)&to, sizeof(to));
                close(sd);
            }
            freeifaddrs(ifs);
            if (seen_count > 0) return;
        }
    }
    const int sd = socket(AF_INET, SOCK_DGRAM, 0);
    if (sd < 0) return;
    (void)sendto(sd, &byte, 1, 0, (const struct sockaddr *)&to, sizeof(to));
    close(sd);
}

static bool peer_cable_add(peer_cable *found, int *n, const char *via, const char *ip) {
    if (*n >= PEER_CABLE_MAX) return false;
    for (int k = 0; k < *n; k++)
        if (strcmp(found[k].via, via) == 0) return false;
    snprintf(found[*n].via, sizeof(found[*n].via), "%s", via);
    snprintf(found[*n].addr, sizeof(found[*n].addr), "%s", ip);
    (*n)++;
    return true;
}

static void peer_cables_refresh(peer *p) {
    peer_cable found[PEER_CABLE_MAX];
    int n = 0;
    bool pending = false;
    char poked[PEER_CABLE_MAX][64];
    int poked_count = 0;
    const char *at = strstr(p->supervisor, "\"interfaces\":[");
    const char *end = at ? strchr(at, ']') : NULL;
    while (at && end && n < PEER_CABLE_MAX && (at = strchr(at, '{')) != NULL && at < end) {
        const char *open_at = at;
        const char *close = strchr(at, '}');
        if (!close || close > end) break;
        at = close + 1;
        char obj[768];
        const size_t len = (size_t)(close - open_at + 1);
        if (len >= sizeof(obj)) continue;
        memcpy(obj, open_at, len);
        obj[len] = '\0';
        char ip[64] = "", kind[32] = "";
        json_field(obj, "ipv4", ip, sizeof(ip));
        json_field(obj, "kind", kind, sizeof(kind));
        if (strcmp(kind, "thunderbolt") != 0 || strncmp(ip, "169.254.", 8) != 0) continue;
        if (!route_field_true(obj, "up") || local_address_is_ours(ip)) continue;
        char via[IFNAMSIZ] = "";
        bool known = route_host_iface(ip, via);
        if (known) {
            unsigned long long rate = 0;
            bool thunderbolt = false;
            iface_driver_facts(via, &rate, &thunderbolt);
            known = thunderbolt;
        } else {
            route_resolve_poke(ip);
            if (poked_count < PEER_CABLE_MAX)
                snprintf(poked[poked_count++], sizeof(poked[0]), "%s", ip);
            continue;
        }
        if (!known) continue;
        peer_cable_add(found, &n, via, ip);
    }
    if (poked_count > 0) {
        usleep(100000);
        for (int i = 0; i < poked_count; i++) {
            char via[IFNAMSIZ] = "";
            bool known = route_host_iface(poked[i], via);
            if (known) {
                unsigned long long rate = 0;
                bool thunderbolt = false;
                iface_driver_facts(via, &rate, &thunderbolt);
                known = thunderbolt;
            }
            if (!known) {
                pending = true;
                for (int k = 0; k < p->cable_count && !known; k++)
                    if (strcmp(p->cables[k].addr, poked[i]) == 0) {
                        snprintf(via, sizeof(via), "%s", p->cables[k].via);
                        known = true;
                    }
            }
            if (known) peer_cable_add(found, &n, via, poked[i]);
        }
    }
    if (n != p->cable_count || memcmp(found, p->cables, sizeof(found[0]) * (size_t)n) != 0) {
        char said[512] = "";
        size_t used = 0;
        for (int k = 0; k < n && used < sizeof(said); k++)
            used += (size_t)snprintf(said + used, sizeof(said) - used, "%s%s to %s",
                                     k ? ", " : "", found[k].via, found[k].addr);
        log_line("peer %s: %d cable%s%s%s", p->name[0] ? p->name : p->host, n, n == 1 ? "" : "s",
                 n ? ": " : "", said);
    }
    memcpy(p->cables, found, sizeof(found[0]) * (size_t)n);
    p->cable_count = n;
    p->cables_at = now_sec();
    p->cables_pending = pending;
    p->ifaces_sig = interfaces_digest(p->supervisor);
}

int connect_on(const char *host, int port, unsigned ifindex, int timeout_ms) {
    peer_route r;
    if (ifindex == 0 && peer_route_for(host, port, &r) &&
        !(r.ifindex == 0 && strcmp(r.addr, host) == 0)) {
        const int fd = connect_raw(r.addr, port, r.ifindex,
                                   timeout_ms < 1500 ? timeout_ms : 1500);
        if (fd >= 0) return fd;
    }
    return connect_raw(host, port, ifindex, timeout_ms);
}

static bool is_link_local_v4(const char *host) {
    return host && strncmp(host, "169.254.", 8) == 0;
}

static int lan_cand_add(char out[][64], int count, int cap, const char *ip, bool skip_ours) {
    if (!ip || !ip[0] || count >= cap || is_link_local_v4(ip)) return count;
    if (skip_ours && strcmp(ip, "127.0.0.1") != 0 && local_address_is_ours(ip)) return count;
    for (int i = 0; i < count; i++)
        if (strcmp(out[i], ip) == 0) return count;
    snprintf(out[count], 64, "%s", ip);
    return count + 1;
}

int connect_last_error(void) {
    return t_connect_err;
}

int connect_last_tried(void) {
    return t_connect_tried;
}

double connect_last_elapsed(void) {
    return t_connect_elapsed;
}

int connect_peer_lan(const char *host, int port, int timeout_ms) {
    const double t0 = now_sec();
    t_connect_tried = 0;
    t_connect_elapsed = 0.0;
    char cands[PEER_ALT_MAX + 2][64];
    int count = 0;
    count = lan_cand_add(cands, count, PEER_ALT_MAX + 2, host, false);
    char peer_ip[64] = "";
    char peer_alts[PEER_ALT_MAX][64];
    int peer_alt_count = 0;
    if (host && host[0]) {
        const bool ours = local_address_is_ours(host);
        pthread_mutex_lock(&g_peers_mu);
        for (int i = 0; i < g_peer_count; i++) {
            const peer *p = &g_peers[i];
            if (!p->answered) continue;
            if (port > 0 && p->port != port) continue;
            if (!peer_named_by(p, host, ours)) continue;
            snprintf(peer_ip, sizeof(peer_ip), "%s", p->ip);
            peer_alt_count = p->alt_count;
            for (int a = 0; a < peer_alt_count; a++)
                snprintf(peer_alts[a], sizeof(peer_alts[a]), "%s", p->alt[a]);
            break;
        }
        pthread_mutex_unlock(&g_peers_mu);
    }
    count = lan_cand_add(cands, count, PEER_ALT_MAX + 2, peer_ip, true);
    for (int a = 0; a < peer_alt_count; a++)
        count = lan_cand_add(cands, count, PEER_ALT_MAX + 2, peer_alts[a], true);
    const double deadline = t0 + (double)(timeout_ms > 0 ? timeout_ms : 4000) / 1000.0;
    int tried = 0;
    int last_err = 0;
    for (int i = 0; i < count; i++) {
        const int left_ms = (int)((deadline - now_sec()) * 1000.0);
        if (left_ms <= 0) break;
        const int try_ms = left_ms < 1000 ? left_ms : 1000;
        tried++;
        const int fd = connect_raw(cands[i], port, 0, try_ms);
        if (fd >= 0) {
            t_connect_tried = tried;
            t_connect_elapsed = now_sec() - t0;
            return fd;
        }
        if (t_connect_err) last_err = t_connect_err;
    }
    tried++;
    const int fd = connect_on(host, port, 0, timeout_ms);
    if (fd < 0 && !t_connect_err && last_err) t_connect_err = last_err;
    t_connect_tried = tried;
    t_connect_elapsed = now_sec() - t0;
    return fd;
}

static void cluster_key_path(char *out, size_t cap) {
    const char *at = strrchr(g_cfg.registry, '/');
    if (at) snprintf(out, cap, "%.*s/cluster.key", (int)(at - g_cfg.registry), g_cfg.registry);
    else snprintf(out, cap, "cluster.key");
}

bool cluster_key(uint8_t key[32]) {
    char path[MAX_PATH_LEN];
    cluster_key_path(path, sizeof(path));
    FILE *f = fopen(path, "r");
    if (!f) return false;
    char hex[80] = "";
    const size_t n = fread(hex, 1, sizeof(hex) - 1, f);
    fclose(f);
    hex[n] = '\0';
    for (int i = 0; i < 32; i++) {
        unsigned v;
        if (!isxdigit((unsigned char)hex[2 * i]) || !isxdigit((unsigned char)hex[2 * i + 1]) ||
            sscanf(hex + 2 * i, "%2x", &v) != 1) return false;
        key[i] = (uint8_t)v;
    }
    return true;
}

bool cluster_mac_hex(const char *label, const char *data, char hex[65]) {
    uint8_t key[32];
    if (!data || !data[0] || !cluster_key(key)) return false;
    uint8_t mac[CC_SHA256_DIGEST_LENGTH];
    CCHmacContext c;
    CCHmacInit(&c, kCCHmacAlgSHA256, key, 32);
    CCHmacUpdate(&c, label, strlen(label));
    CCHmacUpdate(&c, data, strlen(data));
    CCHmacFinal(&c, mac);
    memset(key, 0, sizeof(key));
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) snprintf(hex + 2 * i, 3, "%02x", mac[i]);
    return true;
}

bool cluster_run_token(const char *run_id, char hex[65]) {
    return cluster_mac_hex("jucee run token v1\n", run_id, hex);
}

bool cluster_build_mac(const char *sha_hex, char mac_hex[65]) {
    return cluster_mac_hex("jucee build v1\n", sha_hex, mac_hex);
}

static void cluster_mac(const uint8_t key[32], const char *method, const char *target, long long t,
                        const char *nonce, const void *body, size_t blen, uint8_t mac[CC_SHA256_DIGEST_LENGTH]) {
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(body ? body : "", (CC_LONG)blen, digest);
    char dhex[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) snprintf(dhex + 2 * i, 3, "%02x", digest[i]);
    buf m = {0};
    buf_printf(&m, "v1\n%s\n%s\n%lld\n%s\n%s", method, target, t, nonce, dhex);
    CCHmac(kCCHmacAlgSHA256, key, 32, m.ptr, m.len, mac);
    buf_free(&m);
}

void cluster_sign(buf *req, const char *method, const char *target, const void *body, size_t blen) {
    uint8_t key[32];
    t_sign_nonce[0] = '\0';
    if (!cluster_key(key)) return;
    uint8_t nb[16];
    arc4random_buf(nb, sizeof(nb));
    char nonce[33];
    for (int i = 0; i < 16; i++) snprintf(nonce + 2 * i, 3, "%02x", nb[i]);
    snprintf(t_sign_nonce, sizeof(t_sign_nonce), "%s", nonce);
    const long long t = (long long)time(NULL);
    uint8_t mac[CC_SHA256_DIGEST_LENGTH];
    cluster_mac(key, method, target, t, nonce, body, blen, mac);
    buf_printf(req, "X-Jucee-Signature: v1 %lld %s ", t, nonce);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) buf_printf(req, "%02x", mac[i]);
    buf_puts(req, "\r\n");
    memset(key, 0, sizeof(key));
}

int cluster_verify(const char *method, const char *target, const void *body, size_t blen,
                          char *why, size_t cap) {
    uint8_t key[32];
    if (!cluster_key(key)) return 0;
    long long t = 0;
    char nonce[40] = "", machex[80] = "";
    if (!request_signature[0] ||
        sscanf(request_signature, "v1 %lld %39s %79s", &t, nonce, machex) != 3 || strlen(nonce) != 32 ||
        strlen(machex) != 2 * CC_SHA256_DIGEST_LENGTH) {
        snprintf(why, cap, "this machine is in a cluster: a write from another machine is signed with the cluster's "
                           "key (X-Jucee-Signature)");
        memset(key, 0, sizeof(key));
        return 401;
    }
    const long long now = (long long)time(NULL);
    if (t < now - CLUSTER_SKEW_S || t > now + CLUSTER_SKEW_S) {
        snprintf(why, cap, "the signature's time is %lld s from this machine's clock (%d allowed): the two machines' "
                           "clocks differ", t - now, CLUSTER_SKEW_S);
        memset(key, 0, sizeof(key));
        return 401;
    }
    uint8_t want[CC_SHA256_DIGEST_LENGTH], got[CC_SHA256_DIGEST_LENGTH];
    cluster_mac(key, method, target, t, nonce, body, blen, want);
    memset(key, 0, sizeof(key));
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        unsigned v = 0;
        if (sscanf(machex + 2 * i, "%2x", &v) != 1) v = (unsigned)(want[i] ^ 0xffu);
        got[i] = (uint8_t)v;
    }
    if (timingsafe_bcmp(want, got, sizeof(want)) != 0) {
        snprintf(why, cap, "the signature is not the cluster's key's: the machine that sent it is in another cluster "
                           "or none");
        return 401;
    }
    pthread_mutex_lock(&g_nonce_mu);
    bool seen = false;
    for (int i = 0; i < CLUSTER_NONCES && !seen; i++)
        seen = g_nonces[i].t >= now - 2 * CLUSTER_SKEW_S && !strcmp(g_nonces[i].nonce, nonce);
    if (!seen) {
        g_nonces[g_nonce_next].t = t;
        snprintf(g_nonces[g_nonce_next].nonce, sizeof(g_nonces[0].nonce), "%s", nonce);
        g_nonce_next = (g_nonce_next + 1) % CLUSTER_NONCES;
    }
    pthread_mutex_unlock(&g_nonce_mu);
    if (seen) {
        snprintf(why, cap, "that signature was already used: a write is signed once");
        return 401;
    }
    return 0;
}

static bool peer_loopback_address(int fd, char ipv4[INET_ADDRSTRLEN]) {
    struct sockaddr_storage ss;
    socklen_t len = sizeof(ss);
    if (getpeername(fd, (struct sockaddr *)&ss, &len) != 0) return false;
    if (ss.ss_family == AF_INET) {
        const struct in_addr *address = &((struct sockaddr_in *)&ss)->sin_addr;
        return (ntohl(address->s_addr) >> 24) == 127 &&
            (!ipv4 || inet_ntop(AF_INET, address, ipv4, INET_ADDRSTRLEN));
    }
    if (ipv4) return false;
    if (ss.ss_family == AF_INET6) {
        const struct in6_addr *a = &((struct sockaddr_in6 *)&ss)->sin6_addr;
        if (IN6_IS_ADDR_LOOPBACK(a)) return true;
        return IN6_IS_ADDR_V4MAPPED(a) && a->s6_addr[12] == 127;
    }
    return false;
}

bool peer_is_loopback(int fd) {
    return peer_loopback_address(fd, NULL);
}

void cluster_epoch_path(char *out, size_t cap) {
    const char *at = strrchr(g_cfg.registry, '/');
    if (at) snprintf(out, cap, "%.*s/cluster.epoch", (int)(at - g_cfg.registry), g_cfg.registry);
    else snprintf(out, cap, "cluster.epoch");
}

long cluster_epoch(void) {
    char path[MAX_PATH_LEN], text[32] = "";
    cluster_epoch_path(path, sizeof(path));
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    const bool got = fgets(text, sizeof(text), f) != NULL;
    fclose(f);
    const long n = got ? strtol(text, NULL, 10) : 0;
    return n > 0 ? n : 0;
}

bool cluster_epoch_write(long n) {
    char path[MAX_PATH_LEN], tmp[MAX_PATH_LEN + 8];
    cluster_epoch_path(path, sizeof(path));
    snprintf(tmp, sizeof(tmp), "%s.new", path);
    FILE *f = fopen(tmp, "w");
    if (!f) return false;
    const bool wrote = fprintf(f, "%ld\n", n) > 0;
    if (fclose(f) != 0 || !wrote) { unlink(tmp); return false; }
    return rename(tmp, path) == 0;
}

void with_epoch(const char *data, char *out, size_t cap) {
    const long n = cluster_epoch();
    if (n > 0) snprintf(out, cap, "%s:%ld", data, n);
    else snprintf(out, cap, "%s", data);
}

bool cluster_api_key(char hex[65]) {
    char data[48];
    with_epoch("api", data, sizeof(data));
    return cluster_mac_hex("jucee api key v1\n", data, hex);
}

bool cluster_api_key_short(char out[20]) {
    static const char a32[] = "0123456789abcdefghjkmnpqrstvwxyz";
    char hex[65];
    if (!cluster_api_key(hex)) return false;
    uint8_t b[10];
    for (int i = 0; i < 10; i++) { unsigned v; sscanf(hex + 2 * i, "%2x", &v); b[i] = (uint8_t)v; }
    memset(hex, 0, sizeof(hex));
    int o = 0;
    for (int g = 0; g < 16; g++) {
        const int bit = g * 5;
        const unsigned v = ((unsigned)b[bit / 8] << 8 | (bit / 8 + 1 < 10 ? b[bit / 8 + 1] : 0)) >> (11 - bit % 8) & 31;
        if (g && g % 4 == 0) out[o++] = '-';
        out[o++] = a32[v];
    }
    out[o] = '\0';
    memset(b, 0, sizeof(b));
    return true;
}

static int peer_send_on(const char *method, const char *host, int port,
                        const char *path, const char *body, buf *reply, bool loopback) {
    const bool instance_post = strcmp(method, "POST") == 0 && strcmp(path, "/instance") == 0;
    if (instance_post) instance_refusal_proven = false;
    if (reply) buf_clear(reply);
    int fd = loopback ? connect_raw(host, port, 0, 4000) : connect_within(host, port, 4000);
    if (fd < 0) return 0;
    if (loopback && !peer_is_loopback(fd)) {
        close(fd);
        return 0;
    }
    buf req = {0};
    buf_printf(&req, "%s %s HTTP/1.0\r\nHost: %s:%d\r\n"
                     "Content-Type: application/json\r\nContent-Length: %zu\r\n",
               method, path, host, port, strlen(body));
    cluster_sign(&req, method, path, body, strlen(body));
    buf_printf(&req, "Connection: close\r\n\r\n%s", body);
    int status = 0;
    send_all(fd, req.ptr, req.len);
    {
        char head[8192];
        size_t used = 0, want = 0, head_len = 0;
        for (;;) {
            if (used + 1 >= sizeof(head)) break;
            ssize_t n = recv(fd, head + used, sizeof(head) - used - 1, 0);
            if (n <= 0) break;
            used += (size_t)n;
            head[used] = '\0';
            const char *sep = strstr(head, "\r\n\r\n");
            if (!sep) continue;
            if (!head_len) {
                head_len = (size_t)(sep + 4 - head);
                const char *cl = strstr(head, "Content-Length:");
                if (cl) want = (size_t)strtoul(cl + 15, NULL, 10);
            }
            if (want && used >= head_len + want) break;
        }
        head[used] = '\0';
        if (strncmp(head, "HTTP/1.", 7) == 0) status = atoi(head + 9);
        if (reply) {
            const char *sep = strstr(head, "\r\n\r\n");
            if (instance_post && (status == 404 || status == 409 || status == 422) &&
                head_len && want && used - head_len == want)
                instance_refusal_proven = http_response_proven(t_sign_nonce, head, sep, want);
            buf_puts(reply, sep ? sep + 4 : "");
        }
    }
    buf_free(&req);
    close(fd);
    return status;
}

int peer_send(const char *method, const char *host, int port, const char *path, const char *body, buf *reply) {
    return peer_send_on(method, host, port, path, body, reply, false);
}

int peer_post(const char *host, int port, const char *path, const char *body,
                     buf *reply) {
    return peer_send("POST", host, port, path, body, reply);
}

int peer_post_loopback_instance(const char *ip, int port, const char *body, buf *reply) {
    return peer_send_on("POST", ip, port, "/instance", body, reply, true);
}

static void cluster_epoch_catch_up(const char *host, int port, const char *supervisor_body) {
    const char *at = supervisor_body ? strstr(supervisor_body, "\"apiKeyEpoch\":") : NULL;
    if (!at) return;
    const long theirs = strtol(at + 14, NULL, 10), mine = cluster_epoch();
    if (theirs >= mine) return;
    buf body = {0};
    api_key_message(&body, mine);
    if (peer_post(host, port, "/cluster/apikey/epoch", body.ptr, NULL) == 200)
        log_line("cluster: %s:%d had API key v%ld; sent v%ld", host, port, theirs, mine);
    buf_free(&body);
}

static void cluster_host_catch_up(const char *host, int port, const char *supervisor_body) {
    const char *at = supervisor_body ? strstr(supervisor_body, "\"clusterHostEpoch\":") : NULL;
    if (!at) return;
    const long theirs = strtol(at + 19, NULL, 10);
    char chost[CLUSTER_HOST_MAX] = "";
    long mine = 0;
    cluster_host_status(chost, sizeof(chost), &mine, NULL, NULL);
    if (mine <= 0 || theirs >= mine) return;
    buf body = {0};
    buf_puts(&body, "{\"host\":");
    json_escape(&body, chost);
    buf_printf(&body, ",\"epoch\":%ld}", mine);
    if (peer_post(host, port, "/cluster/host/apply", body.ptr, NULL) == 200)
        log_line("cluster: %s:%d had cluster host epoch %ld; sent %s (epoch %ld)",
                 host, port, theirs, chost[0] ? chost : "(disabled)", mine);
    buf_free(&body);
}

static void cluster_community_upload_catch_up(const char *host, int port,
                                               const char *supervisor_body) {
    const char *needle = "\"communityUploadEpoch\":";
    const char *at = supervisor_body ? strstr(supervisor_body, needle) : NULL;
    if (!at) return;
    const long theirs = strtol(at + strlen(needle), NULL, 10);
    const long mine = community_upload_policy_epoch();
    if (mine <= 0 || theirs >= mine) return;
    char upload[32] = "";
    engine_setting_copy("community_upload", upload, sizeof(upload));
    const bool off = community_upload_off(upload);
    buf body = {0};
    buf_printf(&body, "{\"off\":%s,\"epoch\":%ld}", off ? "true" : "false", mine);
    if (peer_post(host, port, "/cluster/community-upload/apply", body.ptr, NULL) == 200)
        log_line("cluster: %s:%d had the benchmark upload choice at epoch %ld; sent %s (epoch %ld)",
                 host, port, theirs, off ? "off" : "on", mine);
    buf_free(&body);
}

void cluster_tell_all(const char *path, const char *body, int *told, int *others) {
    int count = 0;
    *told = *others = 0;
    peer *snap = peers_snapshot(&count);
    for (int i = 0; snap && i < count; i++) {
        const peer *q = &snap[i];
        if (!q->answered || q->offline || q->port <= 0 || !strstr(q->supervisor, "\"clusterKeyed\":true")) continue;
        (*others)++;
        if (peer_post(q->ip[0] ? q->ip : q->host, q->port, path, body, NULL) == 200) (*told)++;
    }
    free(snap);
}

void cluster_tell_members(const char *path, const char *body, int *told, int *others) {
    int count = 0;
    *told = *others = 0;
    peer *snap = peers_snapshot(&count);
    for (int i = 0; snap && i < count; i++) {
        const peer *q = &snap[i];
        if (!q->answered || q->offline || q->port <= 0 || !q->member) continue;
        if (q->node_id[0] && g_node.node_id[0] && !strcmp(q->node_id, g_node.node_id)) continue;
        (*others)++;
        buf reply = {0};
        const int st = peer_post(q->ip[0] ? q->ip : q->host, q->port, path, body, &reply);
        if (st == 200 && !(reply.ptr && strstr(reply.ptr, "\"applied\":false"))) (*told)++;
        buf_free(&reply);
    }
    free(snap);
}

static void worker_watch_free(worker_watch *w) {
    if (!w) return;
    free(w->body);
    for (int i = 0; i < w->pull_count; i++) free(w->pulls[i]);
    free(w->pulls);
    free(w);
}

static void worker_watch_refused(const worker_watch *w, const char *reason) {
    char run_id[48] = "";
    json_field(w->body, "runId", run_id, sizeof(run_id));
    if (run_id[0]) run_refused(run_id, reason);
}

static bool worker_watch_joined(const worker_watch *w) {
    char run_id[48] = "", body[4096], theirs[48] = "";
    json_field(w->body, "runId", run_id, sizeof(run_id));
    if (!run_id[0] || !http_get_within(w->host, w->port, "/instance", body, sizeof(body), run_poll_answer_ms()))
        return false;
    json_field(body, "runId", theirs, sizeof(theirs));
    return strcmp(theirs, run_id) == 0;
}

static bool worker_watch_live(const worker_watch *w) {
    char run_id[48] = "";
    json_field(w->body, "runId", run_id, sizeof(run_id));
    if (!run_id[0]) return true;
    pthread_mutex_lock(&g_instance_mu);
    const bool live = strcmp(g_instance.run_id, run_id) == 0
        && (g_instance.state == RUN_STARTING || g_instance.state == RUN_READY);
    pthread_mutex_unlock(&g_instance_mu);
    return live;
}

static bool worker_watch_stopped(const worker_watch *w) {
    return w->stop_epoch != transfer_epoch() || !worker_watch_live(w);
}

static void init_transfer_epoch(void) {
    unsigned long seed;
    arc4random_buf(&seed, sizeof(seed));
    atomic_store(&transfer_stop_epoch, seed);
}

void cancel_transfer_watches(void) {
    pthread_once(&transfer_epoch_once, init_transfer_epoch);
    atomic_fetch_add(&transfer_stop_epoch, 1);
}

unsigned long transfer_epoch(void) {
    pthread_once(&transfer_epoch_once, init_transfer_epoch);
    return atomic_load(&transfer_stop_epoch);
}

static bool peer_pull_busy(int status, const char *reply) {
    if (status != 409) return false;
    char code[64] = "";
    json_field(reply, "code", code, sizeof(code));
    return strcmp(code, "transfer_busy") == 0 || strcmp(code, "pull_refused") == 0;
}

bool launch_refusal_proven(const char *answer) {
    if (!json_object_whole(answer)) return false;
    uint8_t key[32];
    const bool keyed = cluster_key(key);
    memset(key, 0, sizeof(key));
    return !keyed || instance_refusal_proven;
}

static bool launch_refusal_epoch_matches(const char *answer, const char *epoch) {
    char theirs[32] = "";
    json_top_field(answer, "launchEpoch", theirs, sizeof(theirs));
    return epoch[0] && strcmp(epoch, theirs) == 0;
}

static bool launch_refusal_same_epoch(const char *answer, const char *request) {
    char epoch[32] = "";
    json_top_field(request, "launchEpoch", epoch, sizeof(epoch));
    return launch_refusal_epoch_matches(answer, epoch);
}

static void *watch_worker(void *arg) {
    worker_watch *w = arg;
    int failure = 0;
    char detail[512] = "";
    while (awake_sec() < w->limit.deadline) {
        for (int s = 0; s < 4 && !worker_watch_stopped(w); s++) usleep(250000);
        if (worker_watch_stopped(w)) goto cancelled;
        if (awake_sec() >= w->limit.deadline) break;
        if (w->pull_next == w->pull_count || w->last_pull[0]) {
            char pending[4096] = "", file[256] = "", stage[32] = "";
            const int pulling = http_get_body(w->host, w->port, "/models/pull", pending, sizeof(pending))
                ? json_top_bool(pending, "active") : -1;
            if (worker_watch_stopped(w)) goto cancelled;
            if (pulling == 1 && w->pull_next == w->pull_count) continue;
            if (pulling == 0 && w->last_pull[0]) {
                json_top_field(pending, "file", file, sizeof(file));
                json_top_field(pending, "stage", stage, sizeof(stage));
                if (strcmp(file, w->last_pull) == 0 && strcmp(stage, "failed") == 0) {
                    failure = 422;
                    json_top_field(pending, "error", detail, sizeof(detail));
                    break;
                }
            }
        }
        int pull_status = 200;
        while (w->pull_next < w->pull_count && pull_status == 200 && awake_sec() < w->limit.deadline) {
            if (worker_watch_stopped(w)) goto cancelled;
            const char *pull = w->pulls[w->pull_next];
            buf reply = {0};
            pull_status = peer_post(w->host, w->port, "/models/pull", pull, &reply);
            if (worker_watch_stopped(w)) {
                buf_free(&reply);
                goto cancelled;
            }
            if (pull_status == 200 || pull_status == 202) w->pull_next++;
            if (pull_status == 202) json_top_field(pull, "file", w->last_pull, sizeof(w->last_pull));
            if (pull_status != 200 && pull_status != 202 && !peer_pull_busy(pull_status, reply.ptr)) {
                failure = pull_status ? pull_status : -1;
                json_field(reply.ptr, "message", detail, sizeof(detail));
            }
            buf_free(&reply);
            if (worker_watch_stopped(w)) goto cancelled;
        }
        if (failure || awake_sec() >= w->limit.deadline) break;
        if (pull_status != 200) continue;
        if (json_top_bool(w->body, "automaticRank") == 1 &&
            !peer_auto_rank_allowed(w->host, w->port, true, NULL, NULL, detail, sizeof(detail))) {
            failure = 409;
            break;
        }
        if (worker_watch_stopped(w)) goto cancelled;
        buf reply = {0};
        int status = peer_post(w->host, w->port, "/instance", w->body, &reply);
        if (worker_watch_stopped(w)) {
            buf_free(&reply);
            goto cancelled;
        }
        const bool preparing = status == 409 && json_top_bool(reply.ptr, "mainPreparing") == 1;
        if (preparing &&
            launch_refusal_same_epoch(reply.ptr, w->body) && launch_refusal_proven(reply.ptr)) {
            w->main_state = WATCH_PREPARING_MAIN;
            snprintf(w->last_pull, sizeof(w->last_pull), "%s", base_name(w->model_path));
            buf_free(&reply);
            continue;
        }
        const bool missing_main = (status == 404 || status == 422) && json_top_bool(reply.ptr, "missingMain") == 1 &&
            launch_refusal_same_epoch(reply.ptr, w->body) && launch_refusal_proven(reply.ptr);
        const bool replan_main = w->main_state == WATCH_PREPARING_MAIN && !w->limit.replanned_main && missing_main &&
            json_top_bool(reply.ptr, "mainPreparing") != 1;
        if (replan_main || (status == 404 && json_top_value(reply.ptr, "missingCompanions", NULL))) {
            char reason[sizeof(g_instance.last_error)] = "";
            buf sent = {0};
            worker_transfer_limit limit = w->limit;
            limit.replanned_main |= replan_main;
            bool slice = w->slice;
            if (replan_main && !slice && json_top_bool(reply.ptr, "wholeMain") != 1) {
                placement pl;
                placement_read(w->body, &pl);
                slice = placement_can_slice(&pl) &&
                    (!(pl.stream_set && pl.stream) || placement_can_stream_slice(&pl));
            }
            const bool retry_topup = w->allow_topup && json_top_value(w->body, "failoverFrom", NULL) == NULL;
            const launch_transfer_result result = send_transfer_plan(&sent, w->host, w->port, w->host, w->id,
                w->model_path, w->body, reply.ptr, slice, retry_topup, w->stop_epoch, limit, true, reason, sizeof(reason));
            if (result == TRANSFER_WAIT_PREPARATION) {
                w->main_state = WATCH_PREPARING_MAIN;
                w->limit = limit;
                snprintf(w->last_pull, sizeof(w->last_pull), "%s", base_name(w->model_path));
                buf_free(&sent);
                buf_free(&reply);
                continue;
            }
            if (result == TRANSFER_REFUSED && !worker_watch_stopped(w)) {
                if (!reason[0]) worker_refusal(w->host, w->port, status, reply.ptr, reason, sizeof(reason));
                worker_watch_refused(w, reason);
            }
            buf_free(&sent);
            buf_free(&reply);
            worker_watch_free(w);
            return NULL;
        }
        if (status == 202) {
            buf_free(&reply);
            log_line("worker %s:%d started %s after download finished", w->host, w->port, w->id);
            worker_watch_free(w);
            return NULL;
        }
        const bool held = status == 409 && json_top_bool(reply.ptr, "loadHeld") == 1 &&
            launch_refusal_proven(reply.ptr);
        const bool refused_after_transfer = missing_main ||
            (w->main_state != WATCH_SENT_MAIN && status > 0 && status != 200 && status != 409);
        if (status == 200 || status == 409 || refused_after_transfer) {
            log_line("worker %s:%d is no longer waiting for %s (HTTP %d)",
                     w->host, w->port, w->id, status);
            if (held || preparing || refused_after_transfer || (status == 409 && !worker_watch_joined(w))) {
                char reason[sizeof(g_instance.last_error)];
                worker_refusal(w->host, w->port, status, reply.ptr, reason, sizeof(reason));
                worker_watch_refused(w, reason);
            }
            buf_free(&reply);
            worker_watch_free(w);
            return NULL;
        }
        buf_free(&reply);
    }
    char who[160] = "", reason[sizeof(g_instance.last_error)];
    run_machine_label(w->host, w->port, who, sizeof(who));
    if (detail[0])
        snprintf(reason, sizeof(reason), "%s: %s", who, detail);
    else if (failure < 0)
        snprintf(reason, sizeof(reason), "%s did not answer the transfer request.", who);
    else if (failure)
        snprintf(reason, sizeof(reason), "%s refused the transfer (HTTP %d).", who, failure);
    else
        snprintf(reason, sizeof(reason), "%s never got the model, so its part of the run was not started", who);
    log_line("launch: %s", reason);
    worker_watch_refused(w, reason);
    worker_watch_free(w);
    return NULL;
cancelled:
    log_line("worker %s:%d: run stopped; skipping transfer of %s", w->host, w->port, w->id);
    worker_watch_free(w);
    return NULL;
}

static bool watch_worker_start_plan(const char *host, int port, const char *body,
                                    const char *id, const char *model_path, char *const *pulls, int pull_count,
                                    worker_main_state main_state, bool slice, bool allow_topup, unsigned long stop_epoch,
                                    const char *last_pull, const char *dest_epoch, worker_transfer_limit limit) {
    worker_watch *w = calloc(1, sizeof(*w));
    if (!w) return false;
    w->main_state = main_state;
    w->limit = limit;
    w->slice = slice;
    w->allow_topup = allow_topup;
    snprintf(w->model_path, sizeof(w->model_path), "%s", model_path);
    snprintf(w->last_pull, sizeof(w->last_pull), "%s", last_pull ? last_pull : "");
    w->stop_epoch = stop_epoch;
    snprintf(w->host, sizeof(w->host), "%s", host);
    w->port = port;
    if (dest_epoch[0] && body && body[0] == '{' && !json_top_value(body, "launchEpoch", NULL)) {
        buf launch = {0};
        buf_printf(&launch, "{\"launchEpoch\":\"%s\",%s", dest_epoch, body + 1);
        w->body = launch.ptr;
    } else {
        w->body = strdup(body ? body : "");
    }
    if (!w->body) {
        free(w);
        return false;
    }
    if (pull_count > 0) {
        w->pulls = calloc((size_t)pull_count, sizeof(*w->pulls));
        if (!w->pulls) { worker_watch_free(w); return false; }
        for (int i = 0; i < pull_count; i++) {
            w->pulls[i] = strdup(pulls[i] ? pulls[i] : "");
            if (!w->pulls[i]) { worker_watch_free(w); return false; }
            w->pull_count = i + 1;
        }
    }
    snprintf(w->id, sizeof(w->id), "%s", id);
    pthread_t th;
    if (pthread_create(&th, NULL, watch_worker, w) == 0) {
        pthread_detach(th);
        return true;
    }
    worker_watch_free(w);
    return false;
}

static bool known_peer_ip(const char *host, int port, char *out, size_t cap) {
    if (!host || !host[0]) return false;
    bool found = false;
    pthread_mutex_lock(&g_peers_mu);
    for (int i = 0; i < g_peer_count; i++) {
        if (strcmp(g_peers[i].host, host) != 0) continue;
        if (port > 0 && g_peers[i].port != port) continue;
        if (!g_peers[i].ip[0]) continue;
        if (now_sec() - g_peers[i].ip_at > 300.0) continue;
        snprintf(out, cap, "%s", g_peers[i].ip);
        found = true;
        break;
    }
    pthread_mutex_unlock(&g_peers_mu);
    return found;
}

bool peer_ip(const char *host, int port, char *out, size_t cap) {
    if (known_peer_ip(host, port, out, cap)) return true;
    if (!resolve_v4(host, out, cap)) return false;
    if (local_address_is_ours(out)) { out[0] = '\0'; return false; }
    return true;
}

bool peer_log_address(const char *host, int port, char *out, size_t cap) {
    if (known_peer_ip(host, port, out, cap)) return true;
    bool listed = false;
    pthread_mutex_lock(&g_peers_mu);
    for (int i = 0; i < g_peer_count && !listed; i++)
        listed = strcmp(g_peers[i].host, host) == 0 && g_peers[i].port == port;
    pthread_mutex_unlock(&g_peers_mu);
    if (listed) {
        if (!resolve_v4(host, out, cap)) snprintf(out, cap, "%s", host);
        return true;
    }
    return port == g_cfg.port && resolve_v4(host, out, cap) && local_address_is_ours(out);
}

bool peer_address_query(const char *query, char *host, size_t cap, int *port) {
    char port_text[16] = "";
    host[0] = '\0';
    const char *at = strstr(query, "host=");
    if (at) {
        at += 5;
        size_t j = 0;
        while (*at && *at != '&' && j + 1 < cap) host[j++] = *at++;
        host[j] = '\0';
    }
    at = strstr(query, "port=");
    if (at) {
        at += 5;
        size_t j = 0;
        while (*at && *at != '&' && j + 1 < sizeof(port_text)) port_text[j++] = *at++;
        port_text[j] = '\0';
    }
    *port = atoi(port_text);
    return host[0] && *port > 0;
}

bool local_peer_name(char *out, size_t cap) {
    char bonjour[300] = "";
    if (g_node.friendly_name[0] && strcmp(g_node.friendly_name, "this machine") != 0) {
        snprintf(bonjour, sizeof(bonjour), "%s.local", g_node.friendly_name);
        for (char *c = bonjour; *c && c < bonjour + sizeof(bonjour) - 8; c++)
            if (*c == ' ') *c = '-';
    }
    char host[256] = "";
    if (gethostname(host, sizeof(host)) != 0) host[0] = '\0';
    char qualified[300] = "";
    if (host[0] && !strstr(host, ".local"))
        snprintf(qualified, sizeof(qualified), "%s.local", host);
    const char *candidates[4] = { bonjour[0] ? bonjour : NULL, qualified[0] ? qualified : NULL,
                                  host[0] ? host : NULL, NULL };
    for (int i = 0; i < 4 && candidates[i]; i++) {
        char ip[64] = "";
        if (!resolve_v4(candidates[i], ip, sizeof(ip))) continue;
        if (!local_address_is_ours(ip)) continue;
        snprintf(out, cap, "%s", candidates[i]);
        return true;
    }
    return false;
}

static bool response_has_proof_header(const char *headers, const char *end) {
    static const char name[] = "X-Jucee-Proof";
    for (const char *h = strstr(headers, "\r\n"); h && h < end; h = strstr(h + 2, "\r\n")) {
        const char *field = h + 2;
        while (*field == ' ' || *field == '\t') field++;
        if (strncasecmp(field, name, sizeof(name) - 1) == 0 && strchr(": \t\r", field[sizeof(name) - 1]))
            return true;
    }
    return false;
}

static int peer_get_whole_mode(const char *host, int port, const char *path, buf *reply, size_t cap,
                               bool authoritative, char loopback[INET_ADDRSTRLEN]) {
    buf_clear(reply);
    const bool pinned = loopback && loopback[0];
    int fd = pinned ? connect_raw(loopback, port, 0, 4000) : connect_within(host, port, 4000);
    if (fd < 0) return 0;
    if (pinned && !peer_is_loopback(fd)) {
        close(fd);
        return 0;
    }
    buf req = {0};
    buf_printf(&req, "GET %s HTTP/1.0\r\nHost: %s:%d\r\nContent-Length: 0\r\n", path, host, port);
    cluster_sign(&req, "GET", path, "", 0);
    char nonce[sizeof(t_sign_nonce)];
    if (authoritative) memcpy(nonce, t_sign_nonce, sizeof(nonce));
    buf_puts(&req, "Connection: close\r\n\r\n");
    send_all(fd, req.ptr, req.len);
    buf_free(&req);
    buf all = {0};
    char chunk[16384];
    size_t head_len = 0, want = 0;
    for (;;) {
        const ssize_t n = recv(fd, chunk, sizeof(chunk), 0);
        if (n <= 0) break;
        buf_append(&all, chunk, (size_t)n);
        if (!head_len && all.ptr) {
            const char *sep = strstr(all.ptr, "\r\n\r\n");
            if (sep) {
                head_len = (size_t)(sep + 4 - all.ptr);
                const char *cl = strstr(all.ptr, authoritative ? "\r\nContent-Length:" : "Content-Length:");
                if (cl && cl < sep && !authoritative) {
                    want = (size_t)strtoul(cl + 15, NULL, 10);
                } else if (cl && cl < sep) {
                    char *end;
                    const unsigned long long length = strtoull(cl + 17, &end, 10);
                    if (end > cl + 17 && strncmp(end, "\r\n", 2) == 0 && length <= cap) want = (size_t)length;
                }
            }
        }
        if (all.len > cap || (head_len && want && all.len >= head_len + want)) break;
    }
    int status = 0;
    if (all.ptr && strncmp(all.ptr, "HTTP/1.", 7) == 0) status = atoi(all.ptr + 9);
    if (authoritative) {
        uint8_t key[32];
        const bool keyed = (loopback && nonce[0]) || cluster_key(key);
        memset(key, 0, sizeof(key));
        if (status != 200 || !head_len || !want || all.len > cap ||
            all.len - head_len != want || strlen(all.ptr + head_len) != want) {
            status = 0;
        } else if (keyed) {
            const char *end = all.ptr + head_len - 4;
            if (!http_response_proven(nonce, all.ptr, end, want) &&
                (!loopback || response_has_proof_header(all.ptr, end) || !peer_loopback_address(fd, loopback)))
                status = 0;
        }
    }
    close(fd);
    if ((!authoritative || status == 200) && head_len && all.len >= head_len)
        buf_puts(reply, all.ptr + head_len);
    buf_free(&all);
    return status;
}

int peer_get_whole(const char *host, int port, const char *path, buf *reply, size_t cap) {
    return peer_get_whole_mode(host, port, path, reply, cap, false, NULL);
}

static bool peer_rank_instance_valid(const jv *instance) {
    const char *state = jv_s(jv_get(instance, "state"));
    return strcmp(state, run_state_name(run_state_from_name(state))) == 0;
}

static bool peer_rank_hold_clear(const jv *status, const char *host, int port, char *why, size_t why_cap) {
    const jv *expiry = jv_get(status, "loadHeldUntil");
    const jv *holder = jv_get(status, "loadHeldBy");
    const jv *waiting = jv_get(status, "loadHeldWaiting");
    const double until = jv_num(expiry, 0);
    if ((expiry && (!jv_is_num(expiry) || until < 0 || until >= 0x1p63 ||
                    until != (double)(long long)until)) ||
        (holder && (!jv_is_str(holder) || until == 0)) ||
        (waiting && !jv_is_false(waiting) && (!jv_is_true(waiting) || until == 0))) {
        snprintf(why, why_cap, "%s:%d returned an invalid load hold.", host, port);
        return false;
    }
    if (until == 0) return true;
    const char *by = jv_s(holder);
    snprintf(why, why_cap, "%s:%d is held by %s until its job ends.", host, port, by[0] ? by : "a queue job");
    return false;
}

bool peer_auto_rank_allowed(const char *host, int port, bool required, bool *guarded,
                            char loopback[INET_ADDRSTRLEN], char *why, size_t why_cap) {
    if (guarded) *guarded = false;
    if (loopback) loopback[0] = '\0';
    buf reply = {0};
    char *legacy = required ? NULL : loopback;
    jv *status = peer_get_whole_mode(host, port, "/instance", &reply, 256u << 10, true, legacy) == 200 ?
        jv_parse(reply.ptr) : NULL;
    const jv *capability = jv_get(status, "automaticRankLoadHold");
    const bool supports = jv_is_true(capability);
    bool allowed = false;
    if (!peer_rank_instance_valid(status) || (capability && (!supports || (legacy && legacy[0])))) {
        snprintf(why, why_cap, "%s:%d could not confirm its instance status.", host, port);
    } else if (required && !supports) {
        snprintf(why, why_cap, "%s:%d could not confirm that it checks load holds for automatic ranks.", host, port);
    } else if (peer_rank_hold_clear(status, host, port, why, why_cap)) {
        if (supports) {
            allowed = true;
            if (guarded) *guarded = true;
        } else {
            jv_free(status);
            status = peer_get_whole_mode(host, port, "/supervisor", &reply, 4u << 20, true, legacy) == 200 ?
                jv_parse(reply.ptr) : NULL;
            const jv *instance = jv_get(status, "instance");
            if (strcmp(jv_s(jv_get(status, "role")), "supervisor") != 0 ||
                !jv_s(jv_get(status, "nodeId"))[0] || !peer_rank_instance_valid(instance) ||
                jv_get(instance, "automaticRankLoadHold")) {
                snprintf(why, why_cap, "%s:%d could not confirm its legacy load hold status.", host, port);
            } else {
                allowed = peer_rank_hold_clear(status, host, port, why, why_cap);
            }
        }
    }
    jv_free(status);
    buf_free(&reply);
    return allowed;
}

static bool model_export_path(const char *name, char path[MAX_PATH_LEN]) {
    const char *dot = strrchr(name, '.');
    if (!dot || strcasecmp(dot, ".gguf") != 0 || strchr(name, '/') || strlen(name) >= 256)
        return false;
    char root[MAX_PATH_LEN], real[MAX_PATH_LEN];
    path_join(path, MAX_PATH_LEN, g_cfg.models_dir, name);
    if (!realpath(g_cfg.models_dir, root) || !realpath(path, real)) return false;
    const size_t n = strlen(root);
    return n && strcmp(root, real) != 0 && strncmp(root, real, n) == 0 &&
           (root[n - 1] == '/' || real[n] == '/');
}

bool model_export_readable(const char *name, char path[MAX_PATH_LEN]) {
    struct stat st;
    if (!model_export_path(name, path) || stat(path, &st) != 0 || !S_ISREG(st.st_mode) ||
        slice_present(path)) return false;
    gguf_header header;
    gguf_read_cached(path, &header);
    return header.readable;
}

static bool configured_export(const char *path, const char *name) {
    char exported[MAX_PATH_LEN];
    if (!model_export_path(name, exported) || slice_present(exported) || slice_present(path)) return false;
    struct stat configured, published;
    return stat(path, &configured) == 0 && S_ISREG(configured.st_mode) &&
           stat(exported, &published) == 0 && configured.st_dev == published.st_dev &&
           configured.st_ino == published.st_ino;
}

static bool configured_slice_export(const char *path, const char *name) {
    char exported[MAX_PATH_LEN];
    if (!path || !path[0] || !model_export_path(name, exported) ||
        !slice_present(exported) || !slice_present(path)) return false;
    struct stat configured, published;
    return stat(path, &configured) == 0 && S_ISREG(configured.st_mode) &&
           stat(exported, &published) == 0 && configured.st_dev == published.st_dev &&
           configured.st_ino == published.st_ino;
}

static const jv *peer_model_row(const jv *models, const char *id) {
    for (int i = 0; i < jv_len(models); i++) {
        const jv *row = jv_at(models, i);
        if (strcmp(id, jv_s(jv_get(row, "id"))) == 0) return row;
    }
    return NULL;
}

static const char *peer_setting(const jv *row, const char *key) {
    const jv *value = jv_get(row, key);
    return jv_is_true(value) ? "true" : jv_is_false(value) ? "false" : jv_s(value);
}

static unsigned peer_companion_files(const placement *pl, const jv *row) {
    reg_pair stream = { .key = "ssd_streaming", .value = (char *)peer_setting(row, "ssdStreaming") };
    reg_pair prefill = { .key = "spec_prefill", .value = (char *)peer_setting(row, "specPrefill"), .next = &stream };
    reg_pair dspark = { .key = "dspark", .value = (char *)peer_setting(row, "dspark"), .next = &prefill };
    reg_pair dflash = { .key = "dflash", .value = (char *)peer_setting(row, "dflash"), .next = &dspark };
    reg_pair mtp_on = { .key = "mtp", .value = (char *)peer_setting(row, "mtp"), .next = &dflash };
    reg_pair mtp = { .key = "mtp_model", .value = (char *)peer_setting(row, "mtpModel"), .next = &mtp_on };
    const reg_entry entry = { .pairs = &mtp };
    return placement_companion_files(pl, &entry, jv_s(jv_path(row, "gguf.arch")));
}

static bool peer_companion_in_folder(const jv *inventory, const char *configured, const char *name) {
    if (strcmp(configured, name) == 0) return true;
    const char *dir = jv_s(jv_get(inventory, "modelsDir"));
    if (!dir[0]) return false;
    char path[MAX_PATH_LEN];
    path_join(path, sizeof(path), dir, name);
    return strcmp(configured, path) == 0;
}

static bool peer_lists_companion(const jv *row, const char *name) {
    const jv *files = jv_get(row, "files");
    for (int i = 0; i < jv_len(files); i++)
        if (strcmp(jv_s(jv_get(jv_at(files, i), "name")), name) == 0) return true;
    return false;
}

static void companion_retry_body(buf *out, const char *body, const char *epoch, int port,
                                 const char *main, const char *need, const buf *local, const buf *cluster_peers) {
    char *clean = json_without(body, "companionSource");
    if (!clean) return;
    const char *rest = clean;
    while (isspace((unsigned char)*rest)) rest++;
    if (*rest++ != '{') {
        free(clean);
        return;
    }
    while (isspace((unsigned char)*rest)) rest++;
    buf_puts(out, "{\"companionSource\":{\"epoch\":");
    json_escape(out, epoch);
    buf_printf(out, ",\"port\":%d,\"main\":", port);
    json_escape(out, main);
    buf_puts(out, ",\"files\":");
    buf_puts(out, need);
    if (local && local->len) {
        buf_puts(out, ",\"local\":{");
        buf_puts(out, local->ptr);
        buf_puts(out, "}");
    }
    if (cluster_peers && cluster_peers->len) {
        buf_puts(out, ",\"peers\":{");
        buf_puts(out, cluster_peers->ptr);
        buf_puts(out, "}");
    }
    buf_puts(out, *rest == '}' ? "}" : "},");
    buf_puts(out, rest);
    free(clean);
}

bool peer_has_model_file(const char *host, int port, const char *file, const char *id, const char *main,
                         const char *key, char identity[COMPANION_SOURCE_ID_SIZE]) {
    if (identity) identity[0] = '\0';
    if (strlen(file) >= 256 || (id && (strlen(id) >= 128 || strlen(main) >= 256))) return false;
    buf endpoint = {0};
    buf_puts(&endpoint, "/models/file/meta?name=");
    url_escape_name(&endpoint, file);
    if (id) {
        buf_puts(&endpoint, "&id=");
        url_escape_name(&endpoint, id);
        buf_puts(&endpoint, "&main=");
        url_escape_name(&endpoint, main);
        buf_puts(&endpoint, "&companion=");
        url_escape_name(&endpoint, key);
    }
    char response[2048], named[256] = "";
    uint8_t cluster[32];
    const bool keyed = cluster_key(cluster);
    memset(cluster, 0, sizeof(cluster));
    const bool found = http_get_within(host, port, endpoint.ptr, response, sizeof(response), 2000) &&
        (!keyed || t_get_proven) && json_bool(response, "readable") == 1;
    if (found) json_top_field(response, "name", named, sizeof(named));
    if (found && identity) json_top_field(response, "identity", identity, COMPANION_SOURCE_ID_SIZE);
    buf_free(&endpoint);
    return found && strcmp(named, file) == 0 &&
        (!identity || strspn(identity, "0123456789abcdef") == COMPANION_SOURCE_ID_SIZE - 1);
}

static void put_companion_binding(buf *b, const char *id, const char *main, const char *key) {
    buf_puts(b, ",\"id\":");
    json_escape(b, id);
    buf_puts(b, ",\"main\":");
    json_escape(b, main);
    buf_puts(b, ",\"companion\":");
    json_escape(b, key);
}

typedef struct companion_launch {
    struct companion_launch *next;
    char *body;
    atomic_bool cancelled;
    bool download_cancelled;
    char id[128];
    char prior_run[48];
    char prior_stopped[48];
    char run[48];
    char rank[64];
    bool tensor;
    char leader[64];
    int leader_port;
    launch_settings_snapshot expected;
    int count;
    char ticket[COMPANION_TICKET_SIZE];
    struct {
        buf body;
        char *attachment;
        launch_file_snapshot *file;
        char source_identity[COMPANION_SOURCE_ID_SIZE];
        bool confirmed;
    } pulls[ENGINE_COMPANION_COUNT];
} companion_launch;

static pthread_mutex_t companion_launch_mu = PTHREAD_MUTEX_INITIALIZER;
static companion_launch *pending_companion_launch;
static companion_launch *finished_companion_launches;

static companion_main_pin *companion_main_pins;

static bool same_model_path(const char *a, const char *b, const struct stat *known) {
    if (strcmp(a, b) == 0) return true;
    struct stat sa, sb;
    const struct stat *first = known ? known : &sa;
    return (known || stat(a, &sa) == 0) && stat(b, &sb) == 0 &&
        sb.st_dev == first->st_dev && sb.st_ino == first->st_ino;
}

bool model_transfer_pending(const char *path) {
    char file[256] = "";
    pthread_mutex_lock(&g_pull.mu);
    if (g_pull.active && !g_pull.app) snprintf(file, sizeof(file), "%s", g_pull.file);
    pthread_mutex_unlock(&g_pull.mu);
    if (!file[0]) return false;
    char dest[MAX_PATH_LEN];
    path_join(dest, sizeof(dest), g_cfg.models_dir, file);
    return same_model_path(dest, path, NULL);
}

static bool model_pinned_locked(const char *path) {
    if (companion_main_pins) {
        const unsigned long stop_epoch = transfer_epoch();
        for (const companion_main_pin *pin = companion_main_pins; pin; pin = pin->next)
            if (pin->stop_epoch == stop_epoch && same_model_path(pin->path, path, pin->identity)) return true;
    }
    for (const companion_launch *job = pending_companion_launch; job; job = job->next) {
        if (atomic_load(&job->cancelled)) continue;
        for (size_t i = 0; i < job->expected.count; i++) {
            const launch_file_snapshot *file = &job->expected.files[i];
            if (!file->path[0]) continue;
            char resolved[MAX_PATH_LEN];
            entry_file_path(file->path, resolved, sizeof(resolved));
            if (same_model_path(resolved, path, &file->identity)) return true;
        }
    }
    return false;
}

bool model_mutation_lock(const char *path) {
    pthread_mutex_lock(&companion_launch_mu);
    if (!model_pinned_locked(path)) return true;
    pthread_mutex_unlock(&companion_launch_mu);
    return false;
}

void model_mutation_unlock(void) {
    pthread_mutex_unlock(&companion_launch_mu);
}

int launch_main_stat(const char *path, struct stat *identity, companion_main_pin *pin,
                     unsigned long stop_epoch, buf *reply, char *why, size_t why_cap) {
    if (pin) pthread_mutex_lock(&companion_launch_mu);
    int status = 200;
    if (pin && transfer_epoch() != stop_epoch) {
        snprintf(why, why_cap, "The pending launch was stopped before its files arrived.");
        status = 409;
    } else if (pin && model_transfer_pending(path)) {
        snprintf(why, why_cap, "Another placement is still preparing %s on this machine.", base_name(path));
        buf_printf(reply, "{\"mainPreparing\":true,\"launchEpoch\":\"%lu\"}", stop_epoch);
        status = 409;
    } else if (stat(path, identity) != 0) {
        if (errno == ENOENT) {
            snprintf(why, why_cap, "%s is not on this machine.", base_name(path));
            status = 404;
        } else {
            snprintf(why, why_cap, "%s could not be checked on this machine.", base_name(path));
            status = 500;
        }
    } else if (!S_ISREG(identity->st_mode)) {
        snprintf(why, why_cap, "%s is not a regular model file on this machine.", base_name(path));
        status = 409;
    } else if (pin) {
        *pin = (companion_main_pin){
            .next = companion_main_pins, .path = path, .identity = identity,
            .stop_epoch = stop_epoch, .sliced = slice_present(path),
        };
        companion_main_pins = pin;
    }
    if (pin) pthread_mutex_unlock(&companion_launch_mu);
    return status;
}

void companion_main_unpin(companion_main_pin *pin) {
    if (!pin->path) return;
    pthread_mutex_lock(&companion_launch_mu);
    companion_main_pin **next = &companion_main_pins;
    while (*next != pin) next = &(*next)->next;
    *next = pin->next;
    pin->path = NULL;
    pthread_mutex_unlock(&companion_launch_mu);
}

static void companion_launch_free(companion_launch *job) {
    free(job->body);
    for (int i = 0; i < job->count; i++) {
        buf_free(&job->pulls[i].body);
        free(job->pulls[i].attachment);
    }
    for (size_t i = 0; i < job->expected.count; i++) free(job->expected.files[i].path);
    free(job);
}

static void free_companion_launch_history(void) {
    while (finished_companion_launches) {
        companion_launch *one = finished_companion_launches;
        finished_companion_launches = one->next;
        companion_launch_free(one);
    }
}

static bool companion_same_run(const companion_launch *a, const companion_launch *b) {
    return a->run[0] && strcmp(a->run, b->run) == 0 && a->leader_port == b->leader_port &&
        strcmp(a->leader, b->leader) == 0;
}

static bool companion_same_file(const struct stat *a, const struct stat *b) {
    return a->st_dev == b->st_dev && a->st_ino == b->st_ino && a->st_size == b->st_size &&
        a->st_mtimespec.tv_sec == b->st_mtimespec.tv_sec && a->st_mtimespec.tv_nsec == b->st_mtimespec.tv_nsec;
}

bool companion_main_matches(const companion_main_pin *pin) {
    struct stat current;
    return stat(pin->path, &current) == 0 && companion_same_file(pin->identity, &current) &&
        slice_present(pin->path) == pin->sliced;
}

static const launch_file_snapshot *companion_shared_file(const companion_launch *job,
    const launch_file_snapshot *file, const char *original, const char *source_identity, bool confirmed) {
    const companion_launch *prior = pending_companion_launch;
    bool active = true;
    while (prior || active) {
        if (prior && prior != job && companion_same_run(job, prior) && strcmp(job->id, prior->id) == 0 &&
            strcmp(job->expected.files[0].path, prior->expected.files[0].path) == 0 &&
            companion_same_file(&job->expected.files[0].identity, &prior->expected.files[0].identity)) {
            for (int i = 0; i < prior->count; i++) {
                const launch_file_snapshot *old = prior->pulls[i].file;
                if (strcmp(old->key, file->key) != 0 || strcmp(old->path, file->path) != 0 ||
                    strcmp(prior->pulls[i].source_identity, source_identity) != 0 ||
                    (original && (!prior->pulls[i].attachment || strcmp(prior->pulls[i].attachment, original) != 0)))
                    continue;
                if (!confirmed || (prior->pulls[i].confirmed &&
                    (original || companion_same_file(&old->identity, &file->identity)))) return old;
            }
        }
        prior = active ? finished_companion_launches : prior->next;
        active = false;
    }
    return NULL;
}

void cancel_launch_companions(void) {
    pthread_mutex_lock(&companion_launch_mu);
    if (pending_companion_launch) {
        pthread_mutex_lock(&g_instance_mu);
        for (companion_launch *job = pending_companion_launch; job; job = job->next) {
            job->download_cancelled = false;
            atomic_store(&job->cancelled, true);
        }
        pthread_mutex_unlock(&g_instance_mu);
    }
    free_companion_launch_history();
    pthread_mutex_unlock(&companion_launch_mu);
}

void cancel_inbound_transfer(void) {
    pthread_mutex_lock(&companion_launch_mu);
    companion_launch *job = pending_companion_launch;
    if (cancel_active_pull(job ? job->ticket : NULL, false)) {
        pthread_mutex_lock(&g_instance_mu);
        if (!atomic_load(&job->cancelled))
            job->download_cancelled = job->run[0] != '\0' || job->expected.reserved_run[0] != '\0';
        for (; job; job = job->next) atomic_store(&job->cancelled, true);
        pthread_mutex_unlock(&g_instance_mu);
    }
    pthread_mutex_unlock(&companion_launch_mu);
}

static bool companion_launch_in_time(const companion_launch *job) {
    return !job->expected.deadline || time(NULL) < job->expected.deadline;
}

static bool companion_replay_current(const companion_launch *job) {
    if (!job->expected.replay_owner) return true;
    pthread_mutex_lock(&g_reload_mu);
    const bool current = g_reload_owner == job->expected.replay_owner;
    pthread_mutex_unlock(&g_reload_mu);
    return current;
}

static bool wait_launch_companion(companion_launch *job, struct stat *identity, char *why, size_t why_cap) {
    const double until = now_sec() + COMPANION_WAIT_SECONDS;
    while (now_sec() < until && companion_launch_in_time(job) && companion_replay_current(job)) {
        if (atomic_load(&job->cancelled)) return false;
        const int status = companion_transfer_status(job->ticket, identity, why, why_cap);
        if (status != 202) return status == 200;
        usleep(250000);
    }
    cancel_active_pull(job->ticket, true);
    snprintf(why, why_cap, "The companion file did not arrive in time.");
    return false;
}

bool companion_run_current(const char *leader, int port, const char *run_id) {
    buf instance = {0};
    char run[48] = "", state[32] = "";
    if (peer_get_whole_mode(leader, port, "/instance", &instance, 256u << 10, true, NULL) == 200) {
        json_top_field(instance.ptr, "runId", run, sizeof(run));
        json_top_field(instance.ptr, "state", state, sizeof(state));
    }
    buf_free(&instance);
    return strcmp(run, run_id) == 0 &&
        (strcmp(state, "starting") == 0 || strcmp(state, "ready") == 0);
}

static bool finish_companion_placement(companion_launch *job) {
    char why[512] = "";
    const char *reserved = job->expected.reserved_run;
    bool complete = !atomic_load(&job->cancelled);
    for (int next = 0; complete && next < job->count; next++) {
        struct stat identity;
        const double until = now_sec() + COMPANION_WAIT_SECONDS;
        int status;
        do {
            pthread_mutex_lock(&companion_launch_mu);
            if (atomic_load(&job->cancelled) || !companion_launch_in_time(job) || !companion_replay_current(job)) {
                status = 0;
            } else {
                const launch_file_snapshot *shared = companion_shared_file(job, job->pulls[next].file,
                    job->pulls[next].attachment, job->pulls[next].source_identity, true);
                if (shared) {
                    identity = shared->identity;
                    status = 200;
                } else if (job->pulls[next].body.ptr) {
                    status = pull_companion(job->pulls[next].body.ptr, job->expected.files[0].path,
                        job->pulls[next].attachment, job->pulls[next].source_identity,
                        job->ticket, &identity, why, sizeof(why));
                } else {
                    snprintf(why, sizeof(why), "The verified copy of %s is no longer available for this rank.",
                             base_name(job->pulls[next].file->path));
                    status = 422;
                }
            }
            pthread_mutex_unlock(&companion_launch_mu);
            if (status == 409) usleep(250000);
        } while (status == 409 && now_sec() < until && companion_launch_in_time(job));
        complete = status == 200 || (status == 202 && wait_launch_companion(job, &identity, why, sizeof(why)));
        if (complete) {
            pthread_mutex_lock(&companion_launch_mu);
            complete = !atomic_load(&job->cancelled);
            if (complete) {
                job->pulls[next].file->identity = identity;
                job->pulls[next].confirmed = true;
            }
            pthread_mutex_unlock(&companion_launch_mu);
        }
    }
    if (complete)
        complete = companion_launch_in_time(job) && !atomic_load(&job->cancelled) && companion_replay_current(job) &&
            (!job->expected.replay_owner || !reload_worker_busy(job->body, reserved, why, sizeof(why))) &&
            instance_launch_deferred(job->body, job->expected.leader, &job->cancelled,
                                     &job->expected, why, sizeof(why)) == 202;
    pthread_mutex_lock(&companion_launch_mu);
    const bool report = !complete && (!atomic_load(&job->cancelled) || job->download_cancelled);
    if (job->download_cancelled)
        snprintf(why, sizeof(why), "The companion download was cancelled on this machine.");
    if (report && !why[0]) snprintf(why, sizeof(why), "The model could not start after transferring its companions.");
    if (report && !companion_launch_in_time(job))
        snprintf(why, sizeof(why), "The companion files took too long for this launch.");
    if (report && !job->download_cancelled && !companion_replay_current(job))
        snprintf(why, sizeof(why), "The remembered launch is no longer current.");
    pthread_mutex_unlock(&companion_launch_mu);
    const bool stopped_extra = report && job->expected.extra && stop_model_run(job->run, why);
    pthread_mutex_lock(&companion_launch_mu);
    if (report && (!atomic_load(&job->cancelled) || job->download_cancelled)) {
        pthread_mutex_lock(&g_instance_mu);
        const bool own_reservation = reserved[0] && g_instance.state == RUN_STARTING &&
            strcmp(g_instance.run_id, reserved) == 0;
        if (g_child_pid == 0 && (own_reservation || (!reserved[0] &&
            (g_instance.state == RUN_OFF || g_instance.state == RUN_FAILED) &&
            ((strcmp(g_instance.run_id, job->prior_run) == 0 && strcmp(g_instance.stopped_run, job->prior_stopped) == 0) ||
             (stopped_extra && !g_instance.run_id[0] && strcmp(g_instance.stopped_run, job->run) == 0))))) {
            run_move(RUN_FAILED);
            snprintf(g_instance.run_id, sizeof(g_instance.run_id), "%s", reserved[0] ? reserved : job->run);
            g_instance.bench_id[0] = '\0';
            g_instance.started_at = 0;
            instance_clear_wait();
            snprintf(g_instance.model_id, sizeof(g_instance.model_id), "%s", job->id);
            snprintf(g_instance.last_error, sizeof(g_instance.last_error), "%s", why);
        }
        pthread_mutex_unlock(&g_instance_mu);
        log_line("launch after companion transfer: %s", why);
    }
    pthread_mutex_unlock(&companion_launch_mu);
    return complete;
}

static void *finish_companion_launch(void *arg) {
    companion_launch *job = arg;
    while (job) {
        const bool complete = finish_companion_placement(job);
        const uint64_t replay_owner = job->expected.replay_owner;
        pthread_mutex_lock(&companion_launch_mu);
        companion_launch *next = job->next;
        const bool keep = complete && !atomic_load(&job->cancelled) && job->run[0];
        if (!keep)
            for (companion_launch *queued = next; queued; queued = queued->next)
                atomic_store(&queued->cancelled, true);
        pending_companion_launch = next;
        if (keep) {
            free(job->body);
            job->body = NULL;
            for (int i = 0; i < job->count; i++) buf_free(&job->pulls[i].body);
            job->next = finished_companion_launches;
            finished_companion_launches = job;
        }
        pthread_mutex_unlock(&companion_launch_mu);
        reload_finish(replay_owner, !complete);
        if (!keep) companion_launch_free(job);
        job = next;
    }
    return NULL;
}

int recover_launch_companions(const reg_entry *entry, const char *model, const struct stat *initial,
                              const companion_main_pin *preflight, unsigned files,
                              const placement *pl, bool admit_extra, const char *body, const char *source,
                              const char *from_ip, bool trusted_local, unsigned long stop_epoch,
                              bool respect_load_hold, uint64_t replay_owner,
                              buf *reply, char *why, size_t why_cap) {
    companion_launch *job = calloc(1, sizeof(*job));
    if (!job) {
        snprintf(why, why_cap, "The launch could not be held while its companion files arrive.");
        return 500;
    }
    atomic_init(&job->cancelled, false);
    snprintf(job->id, sizeof(job->id), "%s", entry->id);
    const char *failover = trusted_local ? json_top_value(body, "failoverFrom", NULL) : NULL;
    char old_run[48] = "";
    if (failover) json_top_field(failover, "run", old_run, sizeof(old_run));
    job->expected.respect_load_hold = respect_load_hold;
    job->expected.replay_owner = replay_owner;
    const char *main = base_name(model);
    char source_port_text[16] = "";
    if (source) json_top_field(source, "port", source_port_text, sizeof(source_port_text));
    const int source_port = atoi(source_port_text);
    if (pl->run_id[0]) {
        if (!from_ip || !from_ip[0] || source_port <= 0 || source_port > 65535) {
            companion_launch_free(job);
            snprintf(why, why_cap, "The coordinator for the companion transfer could not be confirmed.");
            return 409;
        }
        snprintf(job->leader, sizeof(job->leader), "%s", from_ip);
        job->leader_port = source_port;
        job->expected.leader = job->leader;
        job->expected.leader_port = source_port;
        snprintf(job->run, sizeof(job->run), "%s", pl->run_id);
        snprintf(job->rank, sizeof(job->rank), "%s", pl->tensor ? pl->tp_rank : pl->layers);
        job->tensor = pl->tensor;
    }
    struct stat checked;
    companion_main_pin pin = {0};
    const char *local_files = source ? json_top_value(source, "local", NULL) : NULL;
    const char *peer_files = source ? json_top_value(source, "peers", NULL) : NULL;
    const char *requested_files = source ? json_top_value(source, "files", NULL) : NULL;
    peer *peers = NULL;
    int count = 0, status = 404;
    bool snapped = false;
    job->expected.id = job->id;
    job->expected.companions = files;
    launch_file_snapshot *main_file = &job->expected.files[job->expected.count++];
    main_file->key = "model";
    main_file->path = strdup(registry_value(entry, "model"));
    if (!main_file->path) goto no_memory;
    main_file->identity = *initial;
    if (!preflight->path) {
        const int checked_status = launch_main_stat(model, &checked, &pin, stop_epoch, reply, why, why_cap);
        if (checked_status == 404 || (checked_status == 200 && !companion_same_file(initial, &checked))) {
            snprintf(why, why_cap, "The local main file changed before its companions could be recovered.");
            status = 409;
            goto done;
        }
        if (checked_status != 200) {
            status = checked_status;
            goto done;
        }
        preflight = &pin;
    }
    job->expected.sliced = preflight->sliced;
    for (int k = 0; k < SETTING_COUNT; k++) {
        const setting_def *d = &g_settings[k];
        if (!entry_companion_key(d->key) || !engine_opens_companion(files, d->key)) continue;
        if (job->expected.count >= sizeof(job->expected.files) / sizeof(job->expected.files[0])) {
            snprintf(why, why_cap, "Too many companion files were requested for this launch.");
            status = 500;
            goto done;
        }
        const char *value = registry_value(entry, d->key);
        launch_file_snapshot *snapshot = &job->expected.files[job->expected.count++];
        snapshot->key = d->key;
        char path[MAX_PATH_LEN], configured[MAX_PATH_LEN];
        entry_file_path(value, configured, sizeof(configured));
        char requested[256] = "";
        if (requested_files) json_top_field(requested_files, d->key, requested, sizeof(requested));
        const bool ready = !value[0] || (stat(configured, &snapshot->identity) == 0 &&
            S_ISREG(snapshot->identity.st_mode) && access(configured, R_OK) == 0);
        if (ready && !requested[0]) {
            snapshot->path = strdup(value);
            if (!snapshot->path) goto no_memory;
            continue;
        }
        const char *file = base_name(value);
        const char *host = "";
        int port = 0;
        char source_identity[COMPANION_SOURCE_ID_SIZE] = "";
        if (source) {
            if (strcmp(requested, file) != 0) {
                snprintf(why, why_cap, "The required companion settings changed before the transfer started.");
                status = 409;
                goto done;
            }
            char local[256] = "", from_peer[256] = "";
            if (local_files) json_top_field(local_files, d->key, local, sizeof(local));
            if (peer_files) json_top_field(peer_files, d->key, from_peer, sizeof(from_peer));
            if (local[0]) {
                if (strcmp(local, file) != 0 || !model_export_readable(file, path)) {
                    snprintf(why, why_cap, "%s is not on this machine and the requester cannot send its configured copy.", file);
                    goto done;
                }
            } else if (from_peer[0]) {
                if (strcmp(from_peer, file) != 0) {
                    snprintf(why, why_cap, "The required companion settings changed before the transfer started.");
                    status = 409;
                    goto done;
                }
                if (!snapped) {
                    peers = peers_snapshot(&count);
                    snapped = true;
                }
                for (int i = 0; peers && i < count; i++) {
                    const peer *p = &peers[i];
                    if (!p->answered || p->offline || !p->member || p->port <= 0) continue;
                    const char *pip = p->ip[0] ? p->ip : p->host;
                    if (!peer_has_model_file(pip, p->port, file, entry->id, main, d->key, source_identity)) continue;
                    host = pip;
                    port = p->port;
                    break;
                }
                if (!host[0]) {
                    snprintf(why, why_cap, "%s is not on this machine and no peer can send its configured copy.", file);
                    goto done;
                }
            } else {
                const bool available = source_port > 0 && source_port <= 65535 && from_ip && from_ip[0] &&
                    peer_has_model_file(from_ip, source_port, file, entry->id, main, d->key, source_identity);
                if (!available) {
                    snprintf(why, why_cap, "%s is not on this machine and the requester cannot send its configured copy.", file);
                    goto done;
                }
                host = from_ip;
                port = source_port;
            }
        } else {
            if (!snapped) {
                peers = peers_snapshot(&count);
                snapped = true;
            }
            for (int i = 0; peers && i < count; i++) {
                const peer *p = &peers[i];
                if (!p->answered || p->offline || !p->member || p->port <= 0) continue;
                const char *ip = p->ip[0] ? p->ip : p->host;
                if (!peer_has_model_file(ip, p->port, file, entry->id, main, d->key, source_identity)) continue;
                host = ip;
                port = p->port;
                break;
            }
            if (!host[0] && !model_export_readable(file, path)) {
                snprintf(why, why_cap, "%s is not on this machine and no peer can send its configured copy.", file);
                goto done;
            }
        }
        path_join(path, sizeof(path), g_cfg.models_dir, file);
        snapshot->path = strdup(ready || strcmp(configured, path) == 0 ? value : path);
        if (!snapshot->path) goto no_memory;
        struct stat namesake;
        if (ready || (host[0] && lstat(path, &namesake) == 0)) {
            pthread_mutex_lock(&companion_launch_mu);
            const bool shared = companion_shared_file(job, snapshot, ready ? NULL : value, source_identity, false) != NULL;
            pthread_mutex_unlock(&companion_launch_mu);
            if (!shared) {
                snprintf(why, why_cap, "This machine has an unverified copy of %s; it was not replaced or attached.", file);
                status = 409;
                goto done;
            }
        }
        const int next = job->count++;
        if (!ready) {
            job->pulls[next].attachment = strdup(value);
            if (!job->pulls[next].attachment) goto no_memory;
        }
        job->pulls[next].file = snapshot;
        memcpy(job->pulls[next].source_identity, source_identity, sizeof(source_identity));
        if (ready) continue;
        buf *pull = &job->pulls[next].body;
        buf_puts(pull, "{\"file\":");
        json_escape(pull, file);
        if (host[0]) {
            buf_puts(pull, ",\"host\":");
            json_escape(pull, host);
            buf_printf(pull, ",\"port\":%d", port);
        }
        put_companion_binding(pull, entry->id, main, d->key);
    }
    if (job->count == 0) goto done;
    job->body = json_without(body, "companionSource");
    if (!job->body) goto no_memory;
    for (int i = 0; i < job->count; i++)
        if (job->pulls[i].body.ptr)
            buf_printf(&job->pulls[i].body, ",\"step\":%d,\"steps\":%d}", i + 1, job->count);
    pthread_mutex_lock(&companion_launch_mu);
    if (finished_companion_launches && !companion_same_run(job, finished_companion_launches) &&
        !pending_companion_launch) free_companion_launch_history();
    const bool known_run = finished_companion_launches && companion_same_run(job, finished_companion_launches);
    companion_launch **tail = &pending_companion_launch;
    bool compatible = job->rank[0] != '\0';
    int ranks = 0;
    while (*tail) {
        const companion_launch *prior = *tail;
        compatible = compatible && companion_same_run(job, prior) && !atomic_load(&prior->cancelled) &&
            job->tensor == prior->tensor && strcmp(job->rank, prior->rank) != 0;
        ranks++;
        tail = &(*tail)->next;
    }
    bool duplicate = false;
    if (known_run) {
        for (const companion_launch *prior = finished_companion_launches; prior; prior = prior->next) {
            if (job->tensor != prior->tensor || strcmp(job->rank, prior->rank) == 0) duplicate = true;
            ranks++;
        }
    }
    const bool main_unchanged = companion_main_matches(preflight);
    char held_by[128], accepted_run[sizeof(g_instance.run_id)] = "";
    pthread_mutex_lock(&g_instance_mu);
    const bool held = respect_load_hold && load_hold_until(held_by, sizeof(held_by));
    if (replay_owner) pthread_mutex_lock(&g_reload_mu);
    job->expected.extra = (admit_extra || known_run) && strcmp(g_instance.run_id, job->run) == 0 &&
        run_state_up(g_instance.state);
    const bool busy = !job->expected.extra && (run_state_up(g_instance.state) || g_instance.state == RUN_STOPPING ||
        (trusted_local && g_child_pid > 0));
    snprintf(job->prior_run, sizeof(job->prior_run), "%s", g_instance.run_id);
    snprintf(job->prior_stopped, sizeof(job->prior_stopped), "%s", g_instance.stopped_run);
    const bool failover_stale = old_run[0] && (g_instance.state != RUN_FAILED ||
        (strcmp(g_instance.run_id, old_run) != 0 && strcmp(g_instance.stopped_run, old_run) != 0));
    if (transfer_epoch() != stop_epoch) {
        snprintf(why, why_cap, "The pending launch was stopped before its files arrived.");
        status = 409;
    } else if (replay_owner && g_reload_owner != replay_owner) {
        snprintf(why, why_cap, "The remembered launch is no longer current.");
        status = 409;
    } else if (!main_unchanged) {
        snprintf(why, why_cap, "The local main file changed before its companions could be recovered.");
        status = 409;
    } else if (failover_stale) {
        snprintf(why, why_cap, "The run this launch would replace is no longer current.");
        status = 409;
    } else if (held) {
        snprintf(why, why_cap, "The machines are held by %s until its job ends.", held_by[0] ? held_by : "a queue job");
        status = 409;
    } else if (duplicate || ranks >= EXPECTED_WORKERS_MAX ||
               (pending_companion_launch ? !compatible : busy)) {
        snprintf(why, why_cap, "A model is already running or starting on this machine.");
        status = 409;
    } else if (pending_companion_launch) {
        job->expected.extra = true;
        *tail = job;
        job = NULL;
        status = 202;
    } else {
        pthread_t thread;
        pending_companion_launch = job;
        if (pthread_create(&thread, NULL, finish_companion_launch, job) == 0) {
            pthread_detach(thread);
            if (trusted_local) {
                job->expected.deadline = time(NULL) + g_cfg.ready_timeout;
                launch_reserve_companions_locked(&job->expected, pl, failover);
                snprintf(accepted_run, sizeof(accepted_run), "%s", job->expected.reserved_run);
            }
            job = NULL;
            status = 202;
            if (!known_run) free_companion_launch_history();
        } else {
            pending_companion_launch = NULL;
            snprintf(why, why_cap, "The launch could not be held while its companion files arrive.");
            status = 500;
        }
    }
    if (replay_owner) pthread_mutex_unlock(&g_reload_mu);
    pthread_mutex_unlock(&g_instance_mu);
    if (status == 202) {
        buf_puts(reply, "{\"leader\":{\"downloading\":true,\"detail\":\"The required companion files are being sent.\"}");
        if (accepted_run[0]) {
            buf_puts(reply, ",\"runId\":");
            json_escape(reply, accepted_run);
        }
        buf_puts(reply, "}");
    }
    pthread_mutex_unlock(&companion_launch_mu);
    goto done;
no_memory:
    snprintf(why, why_cap, "The launch could not be held while its companion files arrive.");
    status = 500;
done:
    companion_main_unpin(&pin);
    free(peers);
    if (job) companion_launch_free(job);
    return status;
}

static void export_refusal(buf *b, const char *host, int port, const char *name, bool model,
                           char *refused, size_t refused_cap) {
    char detail[512], who[160];
    run_machine_label(host, port, who, sizeof(who));
    snprintf(detail, sizeof(detail), "The configured %s cannot be sent from this machine's models folder. "
             "Put the intended file there and attach it, or install it on %s%s.",
             name, who, model ? " and register it under the same model ID" : "");
    buf_puts(b, ",\"detail\":");
    json_escape(b, detail);
    if (!refused[0]) snprintf(refused, refused_cap, "%s", detail);
}

static jv *peer_model_inventory(const char *host, int port) {
    buf reply = {0};
    const int status = peer_get_whole_mode(host, port, "/models", &reply, 16u << 20, true, NULL);
    jv *out = status == 200 && json_object_whole(reply.ptr) ? jv_parse(reply.ptr) : NULL;
    buf_free(&reply);
    return out;
}

static launch_transfer_result wait_for_model_preparation(buf *b, const char *ip, int port, const char *id,
    const char *model_path, const char *launch_body, bool slice, bool allow_topup, unsigned long stop_epoch,
    const char *epoch, worker_transfer_limit limit, bool watching, char *refused, size_t refused_cap) {
    if (epoch[0] && stop_epoch == transfer_epoch() && awake_sec() < limit.deadline) {
        if (watching && json_top_value(launch_body, "launchEpoch", NULL)) return TRANSFER_WAIT_PREPARATION;
        if (!watching && watch_worker_start_plan(ip, port, launch_body, id, model_path, NULL, 0,
                WATCH_PREPARING_MAIN, slice, allow_topup, stop_epoch, base_name(model_path), epoch, limit)) {
            buf_puts(b, ",\"downloading\":true,\"detail\":\"that machine is still preparing its model\"");
            return TRANSFER_ACCEPTED;
        }
    }
    snprintf(refused, refused_cap, "The launch could not be held while the model is prepared.");
    return TRANSFER_REFUSED;
}

static bool peer_has_companion(const char *target_ip, int target_port, const char *file,
                               const char *id, const char *main, const char *key) {
    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    bool found = false;
    for (int i = 0; snap && i < peerc && !found; i++) {
        const peer *p = &snap[i];
        if (!p->answered || p->offline || !p->member || p->port <= 0) continue;
        const char *addr = p->ip[0] ? p->ip : p->host;
        if (!addr[0]) continue;
        if (p->port == target_port &&
            (strcmp(addr, target_ip) == 0 || strcmp(p->host, target_ip) == 0)) continue;
        found = peer_has_model_file(addr, p->port, file, id, main, key, NULL);
    }
    free(snap);
    return found;
}

static bool peer_slice_source(const char *target_ip, int target_port, const char *file, const char *id,
                              char *host_out, size_t host_cap, int *port_out,
                              long long *file_bytes_out, unsigned long long *header_bytes_out,
                              char identity_out[COMPANION_SOURCE_ID_SIZE], buf *links_out) {
    host_out[0] = '\0';
    *port_out = 0;
    *file_bytes_out = 0;
    *header_bytes_out = 0;
    identity_out[0] = '\0';
    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    bool found = false;
    for (int i = 0; snap && i < peerc && !found; i++) {
        const peer *p = &snap[i];
        if (!p->answered || p->offline || !p->member || p->port <= 0) continue;
        const char *probe_addr = p->ip[0] ? p->ip : p->host;
        if (!probe_addr[0]) continue;
        if (p->port == target_port &&
            (strcmp(probe_addr, target_ip) == 0 || strcmp(p->host, target_ip) == 0)) continue;
        buf ep = {0};
        buf_puts(&ep, "/models/file/meta?name=");
        url_escape_name(&ep, file);
        buf_puts(&ep, "&id=");
        url_escape_name(&ep, id);
        buf_puts(&ep, "&main=");
        url_escape_name(&ep, file);
        buf_puts(&ep, "&companion=model");
        char resp[2048], named[256] = "", fb_s[32] = "", hb_s[32] = "", ident[COMPANION_SOURCE_ID_SIZE] = "";
        uint8_t cluster[32];
        const bool keyed = cluster_key(cluster);
        memset(cluster, 0, sizeof(cluster));
        const bool ok = http_get_within(probe_addr, p->port, ep.ptr, resp, sizeof(resp), 2000) &&
            (!keyed || t_get_proven) && json_bool(resp, "readable") == 1;
        buf_free(&ep);
        if (!ok) continue;
        json_top_field(resp, "name", named, sizeof(named));
        json_top_field(resp, "fileBytes", fb_s, sizeof(fb_s));
        json_top_field(resp, "headerBytes", hb_s, sizeof(hb_s));
        json_top_field(resp, "identity", ident, sizeof(ident));
        const long long fb = strtoll(fb_s, NULL, 10);
        const unsigned long long hb = strtoull(hb_s, NULL, 10);
        if (strcmp(named, file) != 0 || fb < (64ll << 20) || !hb || (unsigned long long)fb <= hb ||
            strspn(ident, "0123456789abcdef") != COMPANION_SOURCE_ID_SIZE - 1) continue;
        const char *chosen = NULL;
        if (p->ip[0] && strncmp(p->ip, "169.254.", 8) != 0) chosen = p->ip;
        for (int k = 0; !chosen && k < p->alt_count; k++)
            if (p->alt[k][0] && strncmp(p->alt[k], "169.254.", 8) != 0) chosen = p->alt[k];
        if (!chosen) chosen = p->host[0] ? p->host : probe_addr;
        snprintf(host_out, host_cap, "%s", chosen);
        *port_out = p->port;
        *file_bytes_out = fb;
        *header_bytes_out = hb;
        snprintf(identity_out, COMPANION_SOURCE_ID_SIZE, "%s", ident);
        if (links_out) {
            bool first = true;
            if (p->ip[0] && strncmp(p->ip, "169.254.", 8) == 0) {
                buf_puts(links_out, ",\"links\":[");
                json_escape(links_out, p->ip);
                first = false;
            }
            for (int k = 0; k < p->alt_count; k++) {
                if (!p->alt[k][0] || strncmp(p->alt[k], "169.254.", 8) != 0) continue;
                if (!first && strcmp(p->alt[k], p->ip) == 0) continue;
                buf_puts(links_out, first ? ",\"links\":[" : ",");
                json_escape(links_out, p->alt[k]);
                first = false;
            }
            if (!first) buf_puts(links_out, "]");
        }
        found = true;
    }
    free(snap);
    return found;
}

static void slice_merged_ranges_json(buf *b, const slice_manifest *m);

static int collect_slice_sources(const char *target_ip, int target_port, const char *me,
                                 const char *model_path, const char *file, const char *id,
                                 const char *want_identity,
                                 char *host_out, size_t host_cap, int *port_out,
                                 long long *file_bytes_out, unsigned long long *header_bytes_out,
                                 char identity_out[SLICE_IDENTITY_SIZE], buf *links_out,
                                 buf *sources_json) {
    host_out[0] = '\0';
    *port_out = 0;
    *file_bytes_out = 0;
    *header_bytes_out = 0;
    identity_out[0] = '\0';
    int count = 0;
    bool have_header_source = false;

    if (me && me[0] && configured_slice_export(model_path, file) &&
        !(target_port == g_cfg.port && host_is_local(target_ip))) {
        struct stat st;
        gguf_header gh;
        memset(&gh, 0, sizeof(gh));
        slice_manifest *m = calloc(1, sizeof(*m));
        if (m && stat(model_path, &st) == 0 && st.st_size >= (64ll << 20) &&
            slice_load(model_path, m) && slice_identity_is_pinned(m->identity) &&
            m->size == (unsigned long long)st.st_size && m->count > 0) {
            gguf_read_cached(model_path, &gh);
            if (gh.readable && gh.data_start > 0 && (unsigned long long)st.st_size > gh.data_start) {
                snprintf(host_out, host_cap, "%s", me);
                *port_out = g_cfg.port;
                *file_bytes_out = (long long)st.st_size;
                *header_bytes_out = (unsigned long long)gh.data_start;
                snprintf(identity_out, SLICE_IDENTITY_SIZE, "%s", m->identity);
                if (links_out) put_link_addresses(links_out);
                have_header_source = slice_range_covered(m, 0, (unsigned long long)gh.data_start);
                buf_puts(sources_json, "{\"host\":");
                json_escape(sources_json, me);
                buf_printf(sources_json, ",\"port\":%d,\"sliced\":true", g_cfg.port);
                put_link_addresses(sources_json);
                slice_merged_ranges_json(sources_json, m);
                buf_puts(sources_json, "}");
                count++;
            }
        }
        free(m);
    }

    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    uint8_t cluster[32];
    const bool keyed = cluster_key(cluster);
    memset(cluster, 0, sizeof(cluster));
    for (int i = 0; snap && i < peerc && count < SLICE_SOURCES_MAX; i++) {
        const peer *p = &snap[i];
        if (!p->answered || p->offline || !p->member || p->port <= 0) continue;
        const char *probe_addr = p->ip[0] ? p->ip : p->host;
        if (!probe_addr[0]) continue;
        if (p->port == target_port &&
            (strcmp(probe_addr, target_ip) == 0 || strcmp(p->host, target_ip) == 0)) continue;
        buf ep = {0};
        buf_puts(&ep, "/models/file/meta?name=");
        url_escape_name(&ep, file);
        buf_puts(&ep, "&id=");
        url_escape_name(&ep, id);
        buf_puts(&ep, "&main=");
        url_escape_name(&ep, file);
        buf_puts(&ep, "&companion=model&allowSlice=1");
        buf resp = {0};
        const int st = peer_get_whole_mode(probe_addr, p->port, ep.ptr, &resp, 512u << 10, keyed, NULL);
        buf_free(&ep);
        if (st != 200 || !resp.ptr) { buf_free(&resp); continue; }
        jv *doc = jv_parse(resp.ptr);
        buf_free(&resp);
        if (!doc) continue;
        const bool readable = jv_is_true(jv_get(doc, "readable"));
        const bool sliced = jv_is_true(jv_get(doc, "sliced"));
        const char *named = jv_s(jv_get(doc, "name"));
        const long long fb = (long long)jv_num(jv_get(doc, "fileBytes"), 0);
        const unsigned long long hb = (unsigned long long)jv_num(jv_get(doc, "headerBytes"), 0);
        const char *ident = jv_s(jv_get(doc, "identity"));
        const jv *ranges = jv_get(doc, "ranges");
        bool ok = readable && strcmp(named, file) == 0 && fb >= (64ll << 20) &&
            hb > 0 && (unsigned long long)fb > hb && slice_identity_is_pinned(ident) &&
            (!want_identity || !want_identity[0] || strcmp(ident, want_identity) == 0) &&
            (!sliced || (jv_is_arr(ranges) && jv_len(ranges) > 0));
        if (ok && count > 0)
            ok = strcmp(ident, identity_out) == 0 && fb == *file_bytes_out && hb == *header_bytes_out;
        if (!ok) { jv_free(doc); continue; }
        const char *chosen = NULL;
        if (p->ip[0] && strncmp(p->ip, "169.254.", 8) != 0) chosen = p->ip;
        for (int k = 0; !chosen && k < p->alt_count; k++)
            if (p->alt[k][0] && strncmp(p->alt[k], "169.254.", 8) != 0) chosen = p->alt[k];
        if (!chosen) chosen = p->host[0] ? p->host : probe_addr;
        buf plinks = {0};
        bool first_lk = true;
        if (p->ip[0] && strncmp(p->ip, "169.254.", 8) == 0) {
            buf_puts(&plinks, ",\"links\":[");
            json_escape(&plinks, p->ip);
            first_lk = false;
        }
        for (int k = 0; k < p->alt_count; k++) {
            if (!p->alt[k][0] || strncmp(p->alt[k], "169.254.", 8) != 0) continue;
            if (!first_lk && strcmp(p->alt[k], p->ip) == 0) continue;
            buf_puts(&plinks, first_lk ? ",\"links\":[" : ",");
            json_escape(&plinks, p->alt[k]);
            first_lk = false;
        }
        if (!first_lk) buf_puts(&plinks, "]");
        bool peer_has_header = !sliced;
        if (sliced) {
            for (int k = 0; k < jv_len(ranges); k++) {
                const jv *rg = jv_at(ranges, k);
                if (jv_is_arr(rg) && jv_len(rg) >= 2 &&
                    (unsigned long long)jv_num(jv_at(rg, 0), 1) == 0 &&
                    (unsigned long long)jv_num(jv_at(rg, 1), 0) >= hb) {
                    peer_has_header = true;
                    break;
                }
            }
        }
        if (count == 0 || (!have_header_source && peer_has_header)) {
            snprintf(host_out, host_cap, "%s", chosen);
            *port_out = p->port;
            *file_bytes_out = fb;
            *header_bytes_out = hb;
            snprintf(identity_out, SLICE_IDENTITY_SIZE, "%s", ident);
            if (links_out) {
                buf_clear(links_out);
                if (plinks.len) buf_puts(links_out, plinks.ptr);
            }
            if (peer_has_header) have_header_source = true;
        }
        if (count) buf_puts(sources_json, ",");
        buf_puts(sources_json, "{\"host\":");
        json_escape(sources_json, chosen);
        buf_printf(sources_json, ",\"port\":%d,\"sliced\":%s", p->port, sliced ? "true" : "false");
        if (plinks.len) buf_puts(sources_json, plinks.ptr);
        if (sliced) {
            buf_puts(sources_json, ",\"ranges\":[");
            bool first_rg = true;
            for (int k = 0; k < jv_len(ranges); k++) {
                const jv *rg = jv_at(ranges, k);
                if (!jv_is_arr(rg) || jv_len(rg) < 2) continue;
                const unsigned long long a = (unsigned long long)jv_num(jv_at(rg, 0), 0);
                const unsigned long long b = (unsigned long long)jv_num(jv_at(rg, 1), 0);
                if (b <= a || b > (unsigned long long)fb) continue;
                buf_printf(sources_json, "%s[%llu,%llu]", first_rg ? "" : ",", a, b);
                first_rg = false;
            }
            buf_puts(sources_json, "]");
        }
        buf_puts(sources_json, "}");
        buf_free(&plinks);
        jv_free(doc);
        count++;
    }
    free(snap);
    return count;
}

typedef struct {
    char *body;
    char from_ip[64];
    char id[128];
    unsigned long stop_epoch;
    int prev_gen;
    bool respect_load_hold;
    uint64_t replay_owner;
} leader_slice_launch;

static void *finish_leader_slice_launch(void *arg) {
    leader_slice_launch *job = arg;
    const double deadline = awake_sec() + 3600.0;
    bool ok = false;
    bool finished = false;
    char pull_err[256] = "";
    while (awake_sec() < deadline) {
        if (transfer_epoch() != job->stop_epoch) {
            cancel_inbound_transfer();
            log_line("launch: leader slice pull for %s stopped before completion", job->id);
            free(job->body);
            free(job);
            return NULL;
        }
        pthread_mutex_lock(&g_pull.mu);
        const bool done = !g_pull.active && g_pull.generation != job->prev_gen;
        if (done) {
            ok = strcmp(g_pull.stage, "complete") == 0;
            snprintf(pull_err, sizeof(pull_err), "%s", g_pull.error);
        }
        pthread_mutex_unlock(&g_pull.mu);
        if (done) { finished = true; break; }
        usleep(100 * 1000);
    }
    if (!finished) {
        cancel_inbound_transfer();
        snprintf(pull_err, sizeof(pull_err), "The missing model parts took too long to arrive.");
    }
    char fail_msg[512] = "";
    if (ok && transfer_epoch() == job->stop_epoch) {
        char lwhy[512] = "";
        const int st = instance_launch_recovered(job->body, job->from_ip[0] ? job->from_ip : NULL,
                                                 job->respect_load_hold, job->replay_owner,
                                                 lwhy, sizeof(lwhy));
        if (st == 202) {
            log_line("launch: leader slice for %s downloaded and started", job->id);
        } else {
            snprintf(fail_msg, sizeof(fail_msg), "%s",
                     lwhy[0] ? lwhy : "The model could not start after copying its missing parts.");
            log_line("launch: leader slice for %s downloaded, but launch returned HTTP %d: %s", job->id, st, fail_msg);
        }
    } else if (transfer_epoch() == job->stop_epoch) {
        snprintf(fail_msg, sizeof(fail_msg), "%s",
                 pull_err[0] ? pull_err : "The missing model parts could not be copied.");
        log_line("launch: leader slice pull for %s did not finish: %s", job->id, fail_msg);
    }
    if (fail_msg[0] && transfer_epoch() == job->stop_epoch) {
        pthread_mutex_lock(&g_instance_mu);
        if (g_child_pid == 0 && (g_instance.state == RUN_OFF || g_instance.state == RUN_FAILED)) {
            run_move(RUN_FAILED);
            g_instance.bench_id[0] = '\0';
            g_instance.started_at = 0;
            instance_clear_wait();
            snprintf(g_instance.model_id, sizeof(g_instance.model_id), "%s", job->id);
            snprintf(g_instance.last_error, sizeof(g_instance.last_error), "%s", fail_msg);
        }
        pthread_mutex_unlock(&g_instance_mu);
    }
    free(job->body);
    free(job);
    return NULL;
}

int recover_launch_slice(const reg_entry *entry, const char *model_path, const placement *pl,
                         const char *body_in, const char *from_ip, bool allow_topup,
                         unsigned long stop_epoch, bool respect_load_hold, uint64_t replay_owner,
                         buf *reply, char *why, size_t why_cap) {
    if (!entry || !model_path || !model_path[0] || !pl || !body_in || !body_in[0]) return 404;
    pthread_mutex_lock(&g_instance_mu);
    const bool busy = run_state_up(g_instance.state) || g_instance.state == RUN_STOPPING;
    pthread_mutex_unlock(&g_instance_mu);
    if (transfer_epoch() != stop_epoch) {
        snprintf(why, why_cap, "The pending launch was stopped before its files arrived.");
        return 409;
    }
    if (busy) {
        snprintf(why, why_cap, "A model is already running or starting on this machine.");
        return 409;
    }
    slice_manifest *m = calloc(1, sizeof(*m));
    gguf_header gh;
    memset(&gh, 0, sizeof(gh));
    const bool m_ok = m && slice_load(model_path, m) && slice_identity_is_content(m->identity);
    if (m_ok) gguf_read_cached(model_path, &gh);
    if (!m_ok || !gh.readable || gh.data_start <= 0 || m->size <= (unsigned long long)gh.data_start) {
        free(m);
        return 404;
    }
    char ident[SLICE_IDENTITY_SIZE];
    snprintf(ident, sizeof(ident), "%s", m->identity);
    const unsigned long long file_bytes = m->size;
    const unsigned long long header_bytes = (unsigned long long)gh.data_start;
    free(m);

    const char *name = base_name(model_path);
    char remote_host[256] = "";
    int remote_port = 0;
    long long remote_size = 0;
    unsigned long long remote_header = 0;
    char remote_identity[SLICE_IDENTITY_SIZE] = "";
    buf remote_links = {0}, sources_json = {0};
    const int nsrc = collect_slice_sources("127.0.0.1", g_cfg.port, NULL, model_path, name, entry->id,
                                           ident, remote_host, sizeof(remote_host), &remote_port,
                                           &remote_size, &remote_header, remote_identity,
                                           &remote_links, &sources_json);
    const bool peers_match = nsrc > 0 && strcmp(remote_identity, ident) == 0 &&
        (unsigned long long)remote_size == file_bytes && remote_header == header_bytes;
    const bool can_topup = allow_topup && slice_identity_is_content(ident);
    if (!peers_match && !can_topup) {
        buf_free(&remote_links);
        buf_free(&sources_json);
        return 404;
    }
    if (!peers_match) {
        snprintf(remote_host, sizeof(remote_host), "127.0.0.1");
        remote_port = g_cfg.port;
        buf_clear(&remote_links);
        buf_clear(&sources_json);
    }

    buf slice_body = {0};
    {
        static const char *const tp_keys[5] = {
            "tpShares", "tpDenseShares", "tpPrefillShares", "tpPrefillDenseShares", "tpPrefillRowsShares",
        };
        const char *tp_vals[5] = {
            pl->tp_shares, pl->tp_dense, pl->tp_pf, pl->tp_pf_dense, pl->tp_pf_rows,
        };
        const char *open = strchr(body_in, '{');
        if (open) {
            buf extra_tp = {0};
            for (int k = 0; k < 5; k++) {
                if (!tp_vals[k][0] || json_top_value(body_in, tp_keys[k], NULL)) continue;
                if (extra_tp.len) buf_putc_write(&extra_tp, ',');
                buf_printf(&extra_tp, "\"%s\":", tp_keys[k]);
                json_escape(&extra_tp, tp_vals[k]);
            }
            if (extra_tp.len) {
                const char *rest = open + 1;
                while (isspace((unsigned char)*rest)) rest++;
                buf_putc_write(&slice_body, '{');
                buf_puts(&slice_body, extra_tp.ptr);
                if (*rest != '}') buf_putc_write(&slice_body, ',');
                buf_puts(&slice_body, rest);
            }
            buf_free(&extra_tp);
        }
    }
    const char *slice_src = slice_body.ptr ? slice_body.ptr : body_in;

    buf pb = {0};
    buf_puts(&pb, "{\"host\":");
    json_escape(&pb, remote_host);
    buf_printf(&pb, ",\"port\":%d,\"file\":", remote_port);
    json_escape(&pb, name);
    buf_puts(&pb, ",\"id\":");
    json_escape(&pb, entry->id);
    buf_put_travelling_settings(&pb, entry);
    buf_puts(&pb, ",\"slice\":");
    json_escape(&pb, slice_src);
    buf_printf(&pb, ",\"fileBytes\":%llu,\"headerBytes\":%llu,\"identity\":", file_bytes, header_bytes);
    json_escape(&pb, ident);
    buf_puts(&pb, ",\"slicedOnly\":true");
    if (remote_links.len) buf_puts(&pb, remote_links.ptr);
    if (sources_json.len) {
        buf_puts(&pb, ",\"sources\":[");
        buf_puts(&pb, sources_json.ptr);
        buf_puts(&pb, "]");
    }
    if (can_topup) {
        split_topup_authorize(name, ident, 1800);
        buf_printf(&pb, ",\"allowTopup\":true,\"topupHost\":\"127.0.0.1\",\"topupPort\":%d", g_cfg.port);
    }
    buf_printf(&pb, ",\"launchEpoch\":\"%lu\"}", stop_epoch);
    buf_free(&remote_links);
    buf_free(&sources_json);

    leader_slice_launch *job = calloc(1, sizeof(*job));
    if (!job || !(job->body = strdup(slice_src))) {
        buf_free(&slice_body);
        if (job) free(job->body);
        free(job);
        buf_free(&pb);
        snprintf(why, why_cap, "Out of memory.");
        return 500;
    }
    buf_free(&slice_body);
    snprintf(job->id, sizeof(job->id), "%s", entry->id);
    if (from_ip && from_ip[0]) snprintf(job->from_ip, sizeof(job->from_ip), "%s", from_ip);
    job->stop_epoch = stop_epoch;
    job->respect_load_hold = respect_load_hold;
    job->replay_owner = replay_owner;

    char pull_why[256] = "";
    int st = 409;
    if (!model_mutation_lock(model_path)) {
        snprintf(why, why_cap, "Another operation is already using this model.");
    } else {
        pthread_mutex_lock(&g_pull.mu);
        job->prev_gen = g_pull.generation;
        pthread_mutex_unlock(&g_pull.mu);
        st = start_pull(remote_host, remote_port, name, entry->id, pb.ptr, true, pull_why, sizeof(pull_why));
        model_mutation_unlock();
        if (st != 202)
            snprintf(why, why_cap, "%s", pull_why[0] ? pull_why : "A transfer is already in progress.");
    }
    buf_free(&pb);
    if (st != 202) {
        free(job->body);
        free(job);
        return st == 409 ? 409 : 500;
    }
    pthread_t th;
    if (pthread_create(&th, NULL, finish_leader_slice_launch, job) != 0) {
        cancel_inbound_transfer();
        free(job->body);
        free(job);
        snprintf(why, why_cap, "Could not wait for missing model parts.");
        return 500;
    }
    pthread_detach(th);
    log_line("launch: leader slice for %s is missing ranges; pulling from %d peer source(s)", entry->id, peers_match ? nsrc : 0);
    buf_puts(reply, "{\"leader\":{\"downloading\":true,\"detail\":\"The missing model parts are being copied.\"}}");
    return 202;
}

static launch_transfer_result send_transfer_plan(buf *b, const char *host, int port, const char *ip,
    const char *id, const char *model_path, const char *launch_body, const char *answer, bool slice, bool allow_topup,
    unsigned long stop_epoch, worker_transfer_limit limit, bool watching, char *refused, size_t refused_cap) {
    bool sending = false;
    if (stop_epoch != transfer_epoch()) {
        snprintf(refused, refused_cap, "The launch was stopped before its files arrived.");
        return TRANSFER_REFUSED;
    }
    if (awake_sec() >= limit.deadline) {
        snprintf(refused, refused_cap, "The required model files did not arrive in time.");
        return TRANSFER_REFUSED;
    }
    const bool proven = launch_refusal_proven(answer);
    if (json_top_value(launch_body, "launchEpoch", NULL) &&
        (!proven || !launch_refusal_same_epoch(answer, launch_body))) {
        snprintf(refused, refused_cap, "The pending launch is no longer current on that machine.");
        return TRANSFER_REFUSED;
    }
    char epoch[32] = "";
    if (proven) json_top_field(answer, "launchEpoch", epoch, sizeof(epoch));
    if (strspn(epoch, "0123456789") != strlen(epoch)) epoch[0] = '\0';
    if (proven && json_top_bool(answer, "mainPreparing") == 1)
        return wait_for_model_preparation(b, ip, port, id, model_path, launch_body, slice, allow_topup, stop_epoch, epoch,
                                          limit, watching, refused, refused_cap);
    char name[256] = "";
    const char *slash = model_path ? strrchr(model_path, '/') : NULL;
    snprintf(name, sizeof(name), "%s", slash ? slash + 1 : (model_path ? model_path : ""));
    char me[64] = "";
    if (name[0] && local_addr_for(ip, port, me, sizeof(me))) {
        char *need = proven ? json_top_raw(answer, "missingCompanions") : NULL;
        if (need && need[0] != '{') { free(need); need = NULL; }
        const bool can_send_model = configured_export(model_path, name);
        const bool missing_main = proven && json_top_bool(answer, "missingMain") == 1;
        if (need && missing_main) {
            free(need);
            return TRANSFER_REFUSED;
        }
        const bool file_only = missing_main && json_top_bool(answer, "fileOnlyPull") == 1;
        bool inventory_checked = !need && !missing_main;
        jv *inventory = inventory_checked ? peer_model_inventory(ip, port) : NULL;
        const jv *models = jv_get(inventory, "models");
        const jv *row = peer_model_row(models, id);
        const bool full = jv_is_true(jv_get(row, "onDisk"));
        const bool held_peer = full || jv_is_true(jv_get(row, "sliced"));
        const bool keep_main = need || full;
        if (!need && held_peer && strcmp(name, base_name(jv_s(jv_get(row, "model")))) != 0) {
            if (refused && refused_cap > 0 && !refused[0])
                snprintf(refused, refused_cap,
                         "%s is set to %s instead of %s. Update or resolve the model settings conflict before running across Macs.",
                         host, base_name(jv_s(jv_get(row, "model"))), name);
            jv_free(inventory);
            free(need);
            return TRANSFER_REFUSED;
        }
        if (!keep_main && !missing_main &&
            (!jv_is_arr(models) || (row && !jv_is_false(jv_get(row, "onDisk"))))) {
            jv_free(inventory);
            free(need);
            return TRANSFER_REFUSED;
        }
        char remote_host[256] = "";
        int remote_port = 0;
        long long remote_size = 0;
        unsigned long long remote_header = 0;
        char remote_identity[SLICE_IDENTITY_SIZE] = "";
        buf remote_links = {0};
        buf slice_sources_json = {0};
        int slice_source_count = 0;
        bool sliced_only = false;
        bool remote_source = !can_send_model && !keep_main && slice && launch_body &&
            (!proven || json_top_bool(answer, "wholeMain") != 1) &&
            peer_slice_source(ip, port, name, id, remote_host, sizeof(remote_host), &remote_port,
                              &remote_size, &remote_header, remote_identity, &remote_links);
        if (!can_send_model && !remote_source && !keep_main && slice && launch_body &&
            (!proven || json_top_bool(answer, "wholeMain") != 1)) {
            slice_source_count = collect_slice_sources(ip, port, me, model_path, name, id, NULL,
                                                       remote_host, sizeof(remote_host), &remote_port,
                                                       &remote_size, &remote_header, remote_identity,
                                                       &remote_links, &slice_sources_json);
            if (slice_source_count > 0) {
                remote_source = true;
                sliced_only = true;
            }
        }
        if (!can_send_model && !remote_source && !keep_main) {
            buf_free(&slice_sources_json);
            buf_free(&remote_links);
            jv_free(inventory);
            free(need);
            if (configured_slice_export(model_path, name)) {
                snprintf(refused, refused_cap,
                         "This launch needs the whole model on one Mac, and this model is split across Macs.");
            } else {
                export_refusal(b, host, port, name, true, refused, refused_cap);
            }
            return TRANSFER_REFUSED;
        }
        const bool legacy_companions = keep_main && !need;
        if (legacy_companions && !jv_s(jv_path(row, "gguf.arch"))[0]) {
            buf_free(&slice_sources_json);
            buf_free(&remote_links);
            jv_free(inventory);
            return TRANSFER_REFUSED;
        }
        placement pl;
        placement_read(launch_body, &pl);
        const bool bound = need != NULL;
        if (bound && !epoch[0]) {
            buf_free(&slice_sources_json);
            buf_free(&remote_links);
            jv_free(inventory);
            free(need);
            return TRANSFER_REFUSED;
        }
        buf pb = {0};
        registry reg;
        registry_load(&reg, g_cfg.registry);
        const reg_entry *entry = registry_get(&reg, id);
        if (!keep_main) {
            buf_puts(&pb, "{\"host\":");
            json_escape(&pb, remote_source ? remote_host : me);
            buf_printf(&pb, ",\"port\":%d,\"file\":", remote_source ? remote_port : g_cfg.port);
            json_escape(&pb, name);
            buf_puts(&pb, ",\"id\":");
            json_escape(&pb, id);
            if (entry) buf_put_travelling_settings(&pb, entry);
            if (remote_source) {
                if (remote_links.len) buf_puts(&pb, remote_links.ptr);
            } else {
                put_link_addresses(&pb);
            }
        }
        struct stat mst;
        gguf_header mgh;
        memset(&mgh, 0, sizeof(mgh));
        bool preparing_slice = false;
        bool remote_sliced = false;
        if (!keep_main && slice && (!proven || json_top_bool(answer, "wholeMain") != 1) &&
            launch_body && (remote_source || (stat(model_path, &mst) == 0 && mst.st_size >= (64ll << 20)))) {
            if (model_path && model_path[0]) gguf_read(model_path, &mgh);
            const engine_launch args = {
                .role = pl.role, .arch = mgh.arch, .layers = pl.layers, .tensor = pl.tensor,
                .stream = pl.stream, .stream_set = pl.stream_set,
                .model_value = model_setting, .model_ctx = (void *)entry,
            };
            const long long fsize = remote_source ? remote_size : (long long)mst.st_size;
            const unsigned long long hbytes = remote_source ? remote_header : (unsigned long long)mgh.data_start;
            if ((!engine_streams_from_ssd(&args) || placement_can_stream_slice(&pl)) &&
                hbytes > 0 && (unsigned long long)fsize > hbytes) {
                preparing_slice = file_only && pl.run_id[0];
                remote_sliced = remote_source;
                buf_puts(&pb, ",\"slice\":");
                json_escape(&pb, launch_body);
                char identity[SLICE_IDENTITY_SIZE];
                if (remote_source) snprintf(identity, sizeof(identity), "%s", remote_identity);
                else if (file_only) model_file_stamp(&mst, identity);
                else snprintf(identity, sizeof(identity), "%lld:%lld", (long long)mst.st_size, (long long)mst.st_mtime);
                buf_printf(&pb, ",\"fileBytes\":%lld,\"headerBytes\":%llu,\"identity\":\"%s\"",
                           fsize, hbytes, identity);
                if (sliced_only && slice_sources_json.len) {
                    buf_puts(&pb, ",\"slicedOnly\":true,\"sources\":[");
                    buf_puts(&pb, slice_sources_json.ptr);
                    buf_puts(&pb, "]");
                    if (allow_topup) {
                        split_topup_authorize(name, identity, 1800);
                        buf_puts(&pb, ",\"allowTopup\":true,\"topupHost\":");
                        json_escape(&pb, me);
                        buf_printf(&pb, ",\"topupPort\":%d", g_cfg.port);
                    }
                }
            }
        }
        if (!keep_main && !remote_source && pb.ptr && !strstr(pb.ptr, "\"fileBytes\":") &&
            model_path && model_path[0] && stat(model_path, &mst) == 0 && mst.st_size > 0) {
            buf_printf(&pb, ",\"fileBytes\":%lld", (long long)mst.st_size);
        }
        buf_free(&slice_sources_json);
        if (remote_source && !remote_sliced) {
            buf_free(&remote_links);
            buf_free(&pb);
            registry_free(&reg);
            jv_free(inventory);
            free(need);
            export_refusal(b, host, port, name, true, refused, refused_cap);
            return TRANSFER_REFUSED;
        }
        if (remote_source) {
            if (sliced_only)
                log_line("launch: %s:%d pulls its slice of %s from %d slice source(s)",
                         host, port, id, slice_source_count);
            else
                log_line("launch: %s:%d pulls its slice of %s from %s:%d", host, port, id, remote_host, remote_port);
        }
        unsigned companion_files = ENGINE_COMPANION_ALL;
        if (legacy_companions) {
            companion_files = peer_companion_files(&pl, row);
        } else if (!need && launch_body && (registry_value(entry, "mtp_model")[0] ||
                   registry_value(entry, "vision")[0] || registry_value(entry, "spec_prefill_model")[0])) {
            if (!mgh.readable) gguf_read_cached(model_path, &mgh);
            companion_files = placement_companion_files(&pl, entry, mgh.arch);
        }
        char *plan[SETTING_COUNT + 1];
        int plan_count = 0;
        buf local = {0};
        buf cluster_peers = {0};
        const char *blocked = NULL;
        bool mismatch = false;
        for (int k = 0; !preparing_slice && k < SETTING_COUNT; k++) {
            const setting_def *d = &g_settings[k];
            if (d->kind != SET_FILE || !entry_companion_key(d->key)) continue;
            if (!need && !engine_opens_companion(companion_files, d->key)) continue;
            const char *v = registry_value(entry, d->key);
            char requested[256] = "";
            if (need) {
                json_top_field(need, d->key, requested, sizeof(requested));
                if (!requested[0]) continue;
            } else if (legacy_companions) {
                const char *value = jv_s(jv_get(row, d->body));
                if (!value[0]) continue;
                snprintf(requested, sizeof(requested), "%s", base_name(value));
                if (peer_lists_companion(row, requested)) continue;
                if (!peer_companion_in_folder(inventory, value, requested)) {
                    mismatch = true;
                    break;
                }
            } else if (!v[0]) continue;
            const char *base = requested[0] ? requested : base_name(v);
            if (!v[0] || strcmp(base, base_name(v)) != 0) {
                mismatch = true;
                break;
            }
            char configured[MAX_PATH_LEN];
            entry_file_path(v, configured, sizeof(configured));
            char exported[MAX_PATH_LEN];
            const bool can_send = configured_export(configured, base) && model_export_readable(base, exported);
            const bool remote_can_send = !can_send && remote_source &&
                peer_has_model_file(remote_host, remote_port, base, NULL, NULL, NULL, NULL);
            if (legacy_companions && !can_send) {
                mismatch = true;
                break;
            }
            const bool worker_has = !can_send && !remote_can_send &&
                peer_has_model_file(ip, port, base, NULL, NULL, NULL, NULL);
            const bool cluster_has = bound && !can_send && !worker_has &&
                peer_has_companion(ip, port, base, id, name, d->key);
            if (!can_send && !remote_can_send && !worker_has && !cluster_has) {
                blocked = base_name(v);
                break;
            }
            if (!can_send && !remote_can_send && !keep_main) continue;
            if (bound) {
                if (!can_send) {
                    buf *dest = worker_has ? &local : &cluster_peers;
                    if (dest->len) buf_puts(dest, ",");
                    json_escape(dest, d->key);
                    buf_puts(dest, ":");
                    json_escape(dest, base);
                }
                plan_count++;
                continue;
            }
            if (!file_only) {
                if (!inventory_checked) {
                    inventory_checked = true;
                    inventory = peer_model_inventory(ip, port);
                    models = jv_get(inventory, "models");
                }
                char stem[128];
                snprintf(stem, sizeof(stem), "%s", base);
                char *dot = strrchr(stem, '.');
                if (dot) *dot = '\0';
                if (!jv_is_arr(models) || peer_model_row(models, stem)) {
                    snprintf(refused, refused_cap, "%s cannot be sent without risking the %s entry on that machine.",
                             base, stem);
                    mismatch = true;
                    break;
                }
            }
            buf companion = {0};
            buf_puts(&companion, "{");
            if (can_send || remote_can_send) {
                buf_puts(&companion, "\"host\":");
                json_escape(&companion, can_send ? me : remote_host);
                buf_printf(&companion, ",\"port\":%d,", can_send ? g_cfg.port : remote_port);
            }
            buf_puts(&companion, "\"file\":");
            json_escape(&companion, base);
            if (file_only) buf_puts(&companion, ",\"fileOnly\":true");
            if (can_send) {
                struct stat cst;
                if (stat(exported, &cst) == 0 && cst.st_size > 0)
                    buf_printf(&companion, ",\"fileBytes\":%lld", (long long)cst.st_size);
                put_link_addresses(&companion);
            }
            else if (remote_can_send && remote_links.len) buf_puts(&companion, remote_links.ptr);
            plan[plan_count++] = companion.ptr;
        }
        jv_free(inventory);
        buf_free(&remote_links);
        buf retry = {0};
        if (bound && !blocked && !mismatch && plan_count > 0)
            companion_retry_body(&retry, launch_body, epoch, g_cfg.port, name, need, &local, &cluster_peers);
        buf_free(&local);
        buf_free(&cluster_peers);
        if (blocked || mismatch) {
            if (blocked) export_refusal(b, host, port, blocked, false, refused, refused_cap);
            free(need);
            if (!bound) for (int k = 0; k < plan_count; k++) free(plan[k]);
            registry_free(&reg);
            buf_free(&pb);
            return TRANSFER_REFUSED;
        }
        free(need);
        registry_free(&reg);
        if (bound) {
            buf peer = {0};
            const bool stopped = stop_epoch != transfer_epoch();
            const bool expired = awake_sec() >= limit.deadline;
            const int status = retry.ptr && !stopped && !expired ?
                peer_post(ip, port, "/instance", retry.ptr, &peer) : 0;
            launch_transfer_result result = TRANSFER_REFUSED;
            if (stopped || stop_epoch != transfer_epoch()) {
                snprintf(refused, refused_cap, "The launch was stopped before its files arrived.");
            } else if (expired) {
                snprintf(refused, refused_cap, "The required model files did not arrive in time.");
            } else if (status == 202) {
                const char *leader = json_top_value(peer.ptr, "leader", NULL);
                if (json_top_bool(leader, "downloading") == 1)
                    buf_puts(b, ",\"downloading\":true,\"detail\":\"Sending required companion files. It will start when ready.\"");
                result = TRANSFER_ACCEPTED;
            } else if (status == 409) {
                if (json_top_bool(peer.ptr, "mainPreparing") == 1 && launch_refusal_epoch_matches(peer.ptr, epoch) &&
                    launch_refusal_proven(peer.ptr)) {
                    result = wait_for_model_preparation(b, ip, port, id, model_path, launch_body, slice, allow_topup,
                        stop_epoch, epoch, limit, watching, refused, refused_cap);
                } else {
                    json_field(peer.ptr, "message", refused, refused_cap);
                }
            }
            buf_free(&peer);
            buf_free(&retry);
            return result;
        }
        if (!keep_main) plan[plan_count++] = pb.ptr;
        else buf_free(&pb);
        for (int k = 0; k < plan_count; k++) {
            buf numbered = {0};
            buf_puts(&numbered, plan[k]);
            if (epoch[0]) buf_printf(&numbered, ",\"launchEpoch\":\"%s\"", epoch);
            buf_printf(&numbered, ",\"step\":%d,\"steps\":%d}", k + 1, plan_count);
            free(plan[k]);
            plan[k] = numbered.ptr;
        }
        int pull_status = 0;
        int accepted = 0;
        bool sent_any = false;
        bool busy_pull = false;
        char last_pull[256] = "";
        for (int k = 0; k < plan_count; k++) {
            if (stop_epoch != transfer_epoch() || awake_sec() >= limit.deadline) break;
            buf receipt = {0};
            pull_status = peer_post(ip, port, "/models/pull", plan[k], &receipt);
            busy_pull = peer_pull_busy(pull_status, receipt.ptr);
            if (pull_status >= 400 && !busy_pull)
                json_field(receipt.ptr, "message", refused, refused_cap);
            buf_free(&receipt);
            log_line("launch: %s:%d pull %d/%d returned HTTP %d",
                     host, port, k + 1, plan_count, pull_status);
            if (pull_status != 200 && pull_status != 202) break;
            if (pull_status == 202) {
                sent_any = true;
                json_top_field(plan[k], "file", last_pull, sizeof(last_pull));
            }
            accepted = k + 1;
        }
        const bool accepted_transfer = stop_epoch == transfer_epoch() &&
            (busy_pull || pull_status == 200 || pull_status == 202);
        sending = accepted_transfer && watch_worker_start_plan(ip, port, launch_body, id, model_path,
            plan + accepted, plan_count - accepted, keep_main ? WATCH_RETAINED_MAIN : WATCH_SENT_MAIN,
            slice, allow_topup, stop_epoch, last_pull, epoch, limit);
        if (stop_epoch != transfer_epoch()) {
            snprintf(refused, refused_cap, "The launch was stopped before its files arrived.");
            sending = false;
        } else if (accepted_transfer && !sending) {
            snprintf(refused, refused_cap, "The launch could not be held while the files arrive.");
        } else if (busy_pull) {
            buf_puts(b, ",\"downloading\":true,\"detail\":\"Waiting for another transfer to finish before sending the model.\"");
            log_line("worker %s:%d is busy transferring; queued %s and will start it when done",
                     host, port, name);
        } else if (pull_status == 200 && sent_any) {
            buf_puts(b, ",\"downloading\":true,\"detail\":\"Sending the remaining model files. It will start when ready.\"");
            log_line("worker %s:%d has part of %s; sending the rest and will start when finished",
                     host, port, name);
        } else if (pull_status == 200) {
            buf_puts(b, ",\"downloading\":true,\"detail\":\"Model is already on disk. Starting now.\"");
            log_line("worker %s:%d already has %s; skipped transfer", host, port, name);
        } else if (pull_status == 202) {
            buf_puts(b, ",\"downloading\":true,\"detail\":\"Sending the model. It will start when ready.\"");
            log_line("worker %s:%d is downloading %s and will start when finished",
                     host, port, name);
        } else {
            if (refused[0]) {
                buf_puts(b, ",\"detail\":");
                json_escape(b, refused);
            } else {
                buf_printf(b, ",\"detail\":\"Could not start transfer (HTTP %d).\"", pull_status);
            }
            log_line("worker %s:%d rejected %s transfer (HTTP %d%s%s)", host, port, name, pull_status,
                     refused[0] ? ": " : "", refused);
        }
        for (int k = 0; k < plan_count; k++) free(plan[k]);
    } else {
        buf_puts(b, ",\"detail\":\"This machine does not have that model.\"");
    }
    return sending ? TRANSFER_ACCEPTED : TRANSFER_REFUSED;
}

bool send_model_then_start(buf *b, const char *host, int port, const char *ip,
                           const char *id, const char *model_path, const char *launch_body, const char *answer,
                           bool slice, bool allow_topup, unsigned long stop_epoch, char *refused, size_t refused_cap) {
    const worker_transfer_limit limit = { .deadline = awake_sec() + COMPANION_WAIT_SECONDS };
    return send_transfer_plan(b, host, port, ip, id, model_path, launch_body, answer, slice, allow_topup, stop_epoch,
                              limit, false, refused, refused_cap) == TRANSFER_ACCEPTED;
}

void cluster_launch_via(int fd, const char *body, const char *via_host, int via_port) {
    char via_ip[64] = "";
    if (!peer_ip(via_host, via_port, via_ip, sizeof(via_ip)))
        snprintf(via_ip, sizeof(via_ip), "%s", via_host);
    char host[256] = "";
    json_top_field(body, "host", host, sizeof(host));
    char *a = json_without(body, "viaHost");
    char *relay = a ? json_without(a, "viaPort") : NULL;
    free(a);
    if (relay && !host[0]) {
        char me[64] = "";
        if (!local_addr_for(via_ip, via_port, me, sizeof(me))) {
            free(relay);
            respond_error(fd, 502, "no_route",
                          "The machine holding the model cannot reach this machine.");
            return;
        }
        char *b = json_without(relay, "host");
        char *c = b ? json_without(b, "port") : NULL;
        free(b);
        free(relay);
        relay = NULL;
        if (c) {
            const char *rest = c;
            while (*rest && *rest != '{') rest++;
            if (*rest == '{') rest++;
            while (isspace((unsigned char)*rest)) rest++;
            buf nb = {0};
            buf_puts(&nb, "{\"host\":");
            json_escape(&nb, me);
            buf_printf(&nb, ",\"port\":%d,\"viaRelayed\":true%s%s", g_cfg.port, *rest == '}' ? "" : ",", rest);
            relay = nb.ptr ? strdup(nb.ptr) : NULL;
            buf_free(&nb);
            free(c);
            log_line("launch: leading without local copy of model; asking %s:%d to send it to %s:%d",
                     via_host, via_port, me, g_cfg.port);
        }
    } else if (relay && host[0]) {
        char port_text[16] = "";
        json_top_field(body, "port", port_text, sizeof(port_text));
        const int leader_port = atoi(port_text);
        char leader_ip[64] = "";
        if (!peer_ip(host, leader_port, leader_ip, sizeof(leader_ip)))
            snprintf(leader_ip, sizeof(leader_ip), "%s", host);
        buf rewritten = {0};
        body_with_self_worker(&rewritten, relay, leader_ip, leader_port);
        free(relay);
        relay = NULL;
        if (rewritten.ptr) {
            const char *rest = rewritten.ptr;
            while (*rest && *rest != '{') rest++;
            if (*rest == '{') rest++;
            while (isspace((unsigned char)*rest)) rest++;
            buf nb = {0};
            buf_printf(&nb, "{\"viaRelayed\":true%s%s", *rest == '}' ? "" : ",", rest);
            relay = nb.ptr ? strdup(nb.ptr) : NULL;
            buf_free(&nb);
        }
        buf_free(&rewritten);
    }
    if (!relay) {
        respond_error(fd, 500, "no_memory", "The launch could not be passed to the machine holding the model.");
        return;
    }
    buf reply = {0};
    const int status = peer_post(via_ip, via_port, "/cluster/launch", relay, &reply);
    free(relay);
    log_line("launch: relayed through %s:%d (HTTP %d)", via_host, via_port, status);
    if (status == 0) respond_error(fd, 502, "no_answer", "The machine that holds the model did not answer.");
    else respond(fd, status, "application/json", reply.ptr ? reply.ptr : "", reply.len);
    buf_free(&reply);
}

bool cluster_launch_send(int fd, const char *host, int port, const char *ip,
                                const char *body, const char *answer, unsigned long stop_epoch) {
    char id[128] = "";
    json_field(body, "modelId", id, sizeof(id));
    if (!id[0]) return false;
    char model_path[MAX_PATH_LEN] = "";
    {
        registry reg;
        registry_load(&reg, g_cfg.registry);
        const reg_entry *e = registry_get(&reg, id);
        if (e && kv(e, "model")[0]) entry_file_path(kv(e, "model"), model_path, sizeof(model_path));
        registry_free(&reg);
    }
    if (!model_path[0])
        return false;
    buf out = {0};
    buf_puts(&out, "{\"leader\":{\"host\":");
    json_escape(&out, host);
    buf_printf(&out, ",\"port\":%d,\"status\":404,\"ok\":false", port);
    char refused[512] = "";
    placement *pl = calloc(1, sizeof(*pl));
    bool slice = false;
    if (pl) {
        placement_read(body, pl);
        const bool whole_main = (pl->stream_set && pl->stream && !placement_can_stream_slice(pl)) ||
            (launch_refusal_proven(answer) && json_top_bool(answer, "wholeMain") == 1);
        slice = placement_can_slice(pl) && !whole_main;
        free(pl);
    }
    const bool allow_topup = json_top_bool(body, "allowTopup") == 1 &&
                             json_top_value(body, "failoverFrom", NULL) == NULL;
    const bool sending = send_model_then_start(&out, host, port, ip, id, model_path, body, answer, slice, allow_topup,
                                               stop_epoch, refused, sizeof(refused));
    buf_puts(&out, "}}");
    if (sending) {
        log_line("launch: %s:%d didn't have %s; sending it now, and it will lead once downloaded", host, port, id);
        respond_json(fd, 202, &out);
    } else if (refused[0]) {
        respond_error(fd, 409, "launch_refused", refused);
    }
    buf_free(&out);
    return sending || refused[0];
}

uint64_t kv_mem_size_bytes(const char *raw) {
    if (!raw) return 0;
    while (*raw == ' ' || *raw == '\t') raw++;
    size_t n = strlen(raw);
    while (n && (raw[n - 1] == ' ' || raw[n - 1] == '\t')) n--;
    if (!n) return 0;
    char *end = NULL;
    const double v = strtod(raw, &end);
    if (!end || end == raw || !(v > 0.0) || !isfinite(v)) return 0;
    while (*end == ' ' || *end == '\t') end++;
    size_t rem = (size_t)((raw + n) - end);
    if (!rem) return 0;
    const char u = (char)(*end & ~0x20);
    const int shift = u == 'K' ? 10 : u == 'M' ? 20 : u == 'G' ? 30 : u == 'T' ? 40 : -1;
    if (shift < 0) return 0;
    size_t i = 1;
    if (i < rem && (end[i] == 'i' || end[i] == 'I')) i++;
    if (i < rem && (end[i] == 'b' || end[i] == 'B')) i++;
    if (i != rem) return 0;
    const double bytes = ldexp(v, shift);
    if (!(bytes >= 1.0) || bytes >= (double)(1ull << 50)) return 0;
    return (uint64_t)bytes;
}

void body_with_self_worker(buf *out, const char *body, const char *leader_ip,
                                  int leader_port) {
    const char *list = body ? strstr(body, "\"workers\"") : NULL;
    if (list) list = strchr(list, '[');
    if (!list) { buf_puts(out, body ? body : ""); return; }
    char me[128] = "";
    if (!local_peer_name(me, sizeof(me)))
        local_addr_for(leader_ip, leader_port, me, sizeof(me));
    const char *at = list + 1;
    buf_append(out, body, (size_t)(at - body));
    while (*at) {
        const char *open = at;
        while (*open == ' ' || *open == '\n' || *open == '\t' || *open == ',') open++;
        if (*open != '{') break;
        const char *end = strchr(open, '}');
        if (!end) break;
        buf_append(out, at, (size_t)(open - at));
        char entry[2048];
        const size_t len = (size_t)(end - open) + 1;
        if (len >= sizeof(entry)) { buf_append(out, open, len); at = end + 1; continue; }
        memcpy(entry, open, len);
        entry[len] = '\0';
        char host[128] = "", wnode[64] = "", wport_text[16] = "";
        json_field(entry, "host", host, sizeof(host));
        json_field(entry, "node", wnode, sizeof(wnode));
        json_field(entry, "port", wport_text, sizeof(wport_text));
        const int wport = atoi(wport_text);
        if (!me[0] || !host_is_local(host) || (wport > 0 && wport != g_cfg.port) ||
            (wnode[0] && g_node.node_id[0] && strcmp(wnode, g_node.node_id) != 0)) {
            buf_append(out, open, len);
            at = end + 1;
            continue;
        }
        static const char *const keys[] = { "modelId", "role", "layers", "listen",
                                            "coordinator", "transport", "node", "ceilingPermille" };
        buf_puts(out, "{\"host\":");
        json_escape(out, me);
        buf_printf(out, ",\"port\":%d", g_cfg.port);
        for (size_t k = 0; k < sizeof(keys) / sizeof(keys[0]); k++) {
            char value[256] = "";
            json_field(entry, keys[k], value, sizeof(value));
            if (!value[0]) continue;
            buf_printf(out, ",\"%s\":", keys[k]);
            json_escape(out, value);
        }
        if (json_bool(entry, "tensorParallel") == 1) buf_puts(out, ",\"tensorParallel\":true");
        buf_puts(out, "}");
        log_line("launch: joining as worker (%s:%d)", me, g_cfg.port);
        at = end + 1;
    }
    buf_puts(out, at);
    if (json_top_bool(body, "tensorParallel") != 1 &&
        !json_top_value(body, "kvMemCache", NULL) &&
        !json_top_value(body, "benchmark", NULL)) {
        char kv[64] = "";
        engine_setting_copy("kv_mem_cache", kv, sizeof(kv));
        if (kv_mem_size_bytes(kv) > 0 && out->ptr && out->len > 0) {
            size_t end_pos = out->len;
            while (end_pos > 0 && isspace((unsigned char)out->ptr[end_pos - 1])) end_pos--;
            if (end_pos > 1 && out->ptr[end_pos - 1] == '}') {
                out->len = end_pos - 1;
                out->ptr[out->len] = '\0';
                buf_puts(out, ",\"kvMemCache\":");
                json_escape(out, kv);
                buf_puts(out, "}");
            }
        }
    }
}

bool peer_supervisor_read(const char *host, int port, char *body) {
    plan_reads *r = t_plan_reads;
    for (int i = 0; r && i < r->peers; i++) {
        if (r->peer_port[i] != port || strcmp(r->peer_host[i], host) != 0) continue;
        if (!r->peer_body[i]) return false;
        snprintf(body, PEER_SUPERVISOR_BODY, "%s", r->peer_body[i]);
        return true;
    }
    const bool ok = http_get_body(host, port, "/supervisor", body, PEER_SUPERVISOR_BODY);
    if (r && r->peers < 8) {
        char *copy = ok ? strdup(body) : NULL;
        if (!ok || copy) {
            const int at = r->peers++;
            snprintf(r->peer_host[at], sizeof(r->peer_host[at]), "%s", host);
            r->peer_port[at] = port;
            r->peer_body[at] = copy;
        }
    }
    return ok;
}

bool placement_shares_a_machine(const placement *pl) {
    if (!pl || !pl->tensor) return false;
    for (int i = 0; i < pl->worker_count; i++) {
        const placement_worker *a = &pl->workers[i];
        if (a->port == g_cfg.port && host_is_local(a->host)) return true;
        for (int j = i + 1; j < pl->worker_count; j++) {
            const placement_worker *b = &pl->workers[j];
            if (a->port == b->port && strcmp(a->host, b->host) == 0) return true;
        }
    }
    return false;
}

unsigned placement_companion_files(const placement *pl, const reg_entry *entry, const char *arch) {
    const engine_launch l = {
        .role = pl->role, .layers = pl->layers, .arch = arch, .tensor = pl->tensor,
        .stream = pl->stream, .stream_set = pl->stream_set, .tp_workers = pl->tp_workers,
        .model_value = model_setting, .model_ctx = (void *)entry,
    };
    return engine_companion_files(&l, registry_value(entry, "mtp_model"));
}
void placement_engine_launch(engine_launch *el, const char *model_path, const char *ctx,
                                    const placement *pl, const char *arch, char *port_text) {
    uint64_t gpu_ceiling = 0, ram_ceiling = 0;
    rank_memory_ceilings(pl ? atoi(pl->ranks_here) : 1,
                         pl ? atoi(pl->ceiling_permille) : 0,
                         &gpu_ceiling, &ram_ceiling);
    *el = (engine_launch){
        .model_path = model_path,
        .ctx = ctx,
        .port = port_text,
        .role = pl ? pl->role : "",
        .layers = pl ? pl->layers : "",
        .listen = pl ? pl->listen : "",
        .coordinator = pl ? pl->coordinator : "",
        .transport = pl ? pl->transport : "",
        .helper = pl ? pl->helper : "",
        .tp_workers = pl ? pl->tp_workers : "",
        .tp_rank = pl ? pl->tp_rank : "",
        .tp_shares = pl ? pl->tp_shares : "",
        .tp_dense = pl ? pl->tp_dense : "",
        .tp_pf = pl ? pl->tp_pf : "",
        .tp_pf_dense = pl ? pl->tp_pf_dense : "",
        .tp_pf_rows = pl ? pl->tp_pf_rows : "",
        .tp_windows = pl ? pl->tp_windows : "",
        .tp_engram_mask = pl ? pl->tp_engram_mask : "",
        .tp_follow = pl && pl->tensor && pl->tp_follow,
        .tp_decode_leader = pl && pl->tensor && pl->tp_decode_leader,
        .tp_rows_home = pl && pl->tensor && pl->tp_rows_home,
        .tp_tcp_fallback = pl && pl->tensor && pl->tp_tcp_fallback,
        .tensor = pl && pl->tensor,
        .stream = pl && pl->stream,
        .stream_set = pl && pl->stream_set,
        .arch = arch,
        .model_value = model_setting,
        .machine_value = machine_setting_locked,
        .memory_ceiling_bytes = gpu_ceiling,
        .kv_memory_ceiling_bytes = ram_ceiling,
        .sessions_cap = pl ? atoi(pl->sessions_fit) : 0,
        .sessions_asked = pl ? atoi(pl->sessions_asked) : 0,
        .ngram_tables = pl ? pl->ngram_tables : "",
        .kv_mem_cache_fallback = pl ? pl->inherited_kv_mem_cache : "",
        .batch_log = pl && pl->batch_log,
    };
    if (engine_streams(el))
        el->memory_ceiling_bytes = rank_streaming_budget(pl ? atoi(pl->ranks_here) : 1,
                                                         pl ? atoi(pl->ceiling_permille) : 0);
}

int probe_serving_page(int port, const char *path, char *head, size_t head_cap) {
    if (port <= 0) return -1;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    struct timeval tv = {5, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    buf req = {0};
    buf_printf(&req, "GET %s HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
               path);
    send_all(fd, req.ptr, req.len);
    buf_free(&req);

    size_t used = 0;
    while (used + 1 < head_cap) {
        ssize_t n = recv(fd, head + used, 1, 0);
        if (n <= 0) { close(fd); return -1; }
        used += (size_t)n;
        head[used] = '\0';
        if (used >= 4 && strcmp(head + used - 4, "\r\n\r\n") == 0) break;
    }
    if (strncmp(head, "HTTP/1.", 7) != 0) { close(fd); return -1; }
    int status = atoi(head + 9);
    if (status != 200) { close(fd); return -1; }
    return fd;
}

static void serving_ids_read(pid_t pid) {
    char ids[RELOAD_SERVED_MAX][RELOAD_SERVED_ID];
    int count = 0;
    char *body = malloc(V1_MODELS_BODY);
    if (body && models_own_fetch(body, V1_MODELS_BODY))
        count = models_ids(body, ids, RELOAD_SERVED_MAX);
    free(body);
    pthread_mutex_lock(&g_serving_mu);
    memcpy(g_serving_ids, ids, sizeof(ids));
    g_serving_count = count;
    g_serving_pid = pid;
    pthread_mutex_unlock(&g_serving_mu);
}

bool peer_serving(const char *asked, char *node_id, size_t node_cap,
                         char *name, size_t name_cap,
                         char *host, size_t host_cap, int *port_out) {
    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    if (!snap) return false;
    char *body = malloc(V1_MODELS_BODY);
    bool found = false;
    for (int i = 0; body && i < peerc && !found; i++) {
        const peer *p = &snap[i];
        if (!p->answered || p->offline || !p->member || p->port <= 0 || !p->node_id[0]) continue;
        const char *at = p->ip[0] ? p->ip : p->host;
        if (!http_get_within(at, p->port, "/v1/models?own=1", body, V1_MODELS_BODY, 5000))
            continue;
        char ids[RELOAD_SERVED_MAX][RELOAD_SERVED_ID];
        const int count = models_ids(body, ids, RELOAD_SERVED_MAX);
        for (int k = 0; k < count && !found; k++) {
            if (strcmp(ids[k], asked) != 0) continue;
            snprintf(node_id, node_cap, "%s", p->node_id);
            snprintf(name, name_cap, "%s", p->name[0] ? p->name : p->host);
            snprintf(host, host_cap, "%s", at);
            *port_out = p->port;
            found = true;
        }
        if (!found && http_get_within(at, p->port, "/instance", body, V1_MODELS_BODY, 5000)) {
            char st[16] = "", mid[sizeof(g_reload_model)] = "", role[32] = "";
            json_field(body, "state", st, sizeof(st));
            json_field(body, "modelId", mid, sizeof(mid));
            json_field(body, "role", role, sizeof(role));
            if (strcmp(role, "null") == 0) role[0] = '\0';
            if (run_state_from_name(st) == RUN_READY && strcmp(mid, asked) == 0 &&
                (!role[0] || strcmp(role, "coordinator") == 0)) {
                snprintf(node_id, node_cap, "%s", p->node_id);
                snprintf(name, name_cap, "%s", p->name[0] ? p->name : p->host);
                snprintf(host, host_cap, "%s", at);
                *port_out = p->port;
                found = true;
            }
        }
    }
    free(body);
    free(snap);
    return found;
}

bool peer_remembering(const char *asked, char *node_id, size_t node_cap,
                             char *name, size_t name_cap,
                             char *host, size_t host_cap, int *port_out, double *at_out) {
    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    if (!snap) return false;
    bool found = false;
    *at_out = 0;
    for (int i = 0; i < peerc; i++) {
        const peer *p = &snap[i];
        if (!p->answered || p->offline || !p->member || p->port <= 0 || !p->node_id[0]) continue;
        const char *at = p->ip[0] ? p->ip : p->host;
        char body[4096];
        if (!http_get_within(at, p->port, "/reload", body, sizeof(body), 5000)) continue;
        if (!strstr(body, "\"canStart\":true")) continue;
        if (!strstr(body, "\"armed\":true") && !strstr(body, "\"running\":true"))
            continue;
        char model[RELOAD_SERVED_ID] = "";
        json_field(body, "model", model, sizeof(model));
        bool named = model[0] && strcmp(model, asked) == 0;
        const char *list = strstr(body, "\"served\":");
        if (!named && list && (list = strchr(list, '['))) {
            char quoted[RELOAD_SERVED_ID + 2];
            snprintf(quoted, sizeof(quoted), "\"%s\"", asked);
            const char *end = strchr(list, ']');
            const char *hit = strstr(list, quoted);
            named = hit && end && hit < end;
        }
        if (!named) continue;
        const char *launched = strstr(body, "\"launchedAt\":");
        const double launched_at = launched ? strtod(launched + 13, NULL) : 0;
        if (found && launched_at <= *at_out) continue;
        snprintf(node_id, node_cap, "%s", p->node_id);
        snprintf(name, name_cap, "%s", p->name[0] ? p->name : p->host);
        snprintf(host, host_cap, "%s", at);
        *port_out = p->port;
        *at_out = launched_at;
        found = true;
    }
    free(snap);
    return found;
}

bool machine_address(const char *node, char *host, size_t hcap, int *port, bool *self) {
    *self = strcmp(node, g_node.node_id) == 0;
    if (*self) { snprintf(host, hcap, "%s", bench_self_ip()); *port = g_cfg.port; return true; }
    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    bool found = false;
    for (int i = 0; snap && i < peerc && !found; i++) {
        const peer *p = &snap[i];
        if (strcmp(p->node_id, node) != 0 || !p->answered || p->offline || p->port <= 0) continue;
        snprintf(host, hcap, "%s", p->ip[0] ? p->ip : p->host);
        *port = p->port;
        found = true;
    }
    free(snap);
    return found;
}

void peers_supervisor_now(void) {
    int count = 0;
    peer *snap = peers_snapshot(&count);
    char *body = malloc(PEER_SUPERVISOR_BODY);
    for (int i = 0; snap && body && i < count; i++) {
        const peer *p = &snap[i];
        if (!p->answered || p->offline || p->port <= 0) continue;
        if (!http_get_within(p->ip[0] ? p->ip : p->host, p->port, "/supervisor", body,
                             PEER_SUPERVISOR_BODY, 3000) || !json_object_whole(body)) continue;
        pthread_mutex_lock(&g_peers_mu);
        for (int k = 0; k < g_peer_count; k++)
            if (g_peers[k].port == p->port && strcmp(g_peers[k].host, p->host) == 0)
                snprintf(g_peers[k].supervisor, sizeof(g_peers[k].supervisor), "%s", body);
        pthread_mutex_unlock(&g_peers_mu);
    }
    free(body);
    free(snap);
}

static bool peer_endpoint_find(const char *node_id, char *host, size_t host_cap,
                               int *port_out, bool member_only) {
    if (!node_id || !node_id[0]) return false;
    bool found = false;
    pthread_mutex_lock(&g_peers_mu);
    for (int i = 0; i < g_peer_count && !found; i++) {
        const peer *p = &g_peers[i];
        if (p->port <= 0 || strcmp(p->node_id, node_id) != 0) continue;
        if (member_only && (!p->answered || p->offline || !p->member)) continue;
        snprintf(host, host_cap, "%s", p->ip[0] ? p->ip : p->host);
        *port_out = p->port;
        found = host[0] != '\0';
    }
    pthread_mutex_unlock(&g_peers_mu);
    return found;
}

bool peer_endpoint(const char *node_id, char *host, size_t host_cap, int *port_out) {
    return peer_endpoint_find(node_id, host, host_cap, port_out, false);
}

bool peer_member_endpoint(const char *node_id, char *host, size_t host_cap, int *port_out) {
    return peer_endpoint_find(node_id, host, host_cap, port_out, true);
}

static int peer_addr_push(char hosts[][128], int *ports, int count, int cap,
                          const char *addr, int port) {
    if (!addr || !addr[0] || port <= 0 || count >= cap) return count;
    for (int i = 0; i < count; i++)
        if (strcmp(hosts[i], addr) == 0 && ports[i] == port) return count;
    snprintf(hosts[count], 128, "%s", addr);
    ports[count] = port;
    return count + 1;
}

int peer_member_addresses(const char *node_id, char hosts[][128], int *ports, int cap) {
    if (!node_id || !node_id[0] || cap <= 0) return 0;
    uint8_t key[32];
    const bool keyed = cluster_key(key);
    memset(key, 0, sizeof(key));
    int n = 0;
    pthread_mutex_lock(&g_peers_mu);
    for (int pass = 0; pass < 2 && n < cap; pass++) {
        for (int i = 0; i < g_peer_count && n < cap; i++) {
            const peer *p = &g_peers[i];
            if (p->port <= 0 || strcmp(p->node_id, node_id) != 0) continue;
            if (keyed && p->member_seen && !p->member) continue;
            const bool live_member = p->answered && !p->offline && (!keyed || p->member);
            if ((pass == 0) != live_member) continue;
            n = peer_addr_push(hosts, ports, n, cap, p->route.addr, p->port);
            n = peer_addr_push(hosts, ports, n, cap, p->ip, p->port);
            for (int a = 0; a < p->alt_count; a++)
                n = peer_addr_push(hosts, ports, n, cap, p->alt[a], p->port);
            n = peer_addr_push(hosts, ports, n, cap, p->host, p->port);
        }
    }
    pthread_mutex_unlock(&g_peers_mu);
    return n;
}

void peer_endpoint_adopt(const char *node_id, const char *addr, int port) {
    if (!node_id || !node_id[0] || !addr || !addr[0]) return;
    struct in_addr quad;
    const bool is_ip = inet_pton(AF_INET, addr, &quad) == 1;
    pthread_mutex_lock(&g_peers_mu);
    for (int i = 0; i < g_peer_count; i++) {
        peer *p = &g_peers[i];
        if (strcmp(p->node_id, node_id) != 0) continue;
        if (port > 0 && p->port > 0 && p->port != port) continue;
        if (is_ip) {
            snprintf(p->ip, sizeof(p->ip), "%s", addr);
            p->ip_at = now_sec();
        }
        p->offline = false;
        p->answered = true;
    }
    pthread_mutex_unlock(&g_peers_mu);
}

int local_ipv4_list(char out[][64], int cap) {
    if (!out || cap <= 0) return 0;
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) return 0;
    struct { char text[64]; unsigned long long bps; } found[32];
    int n = 0;
    for (struct ifaddrs *ifa = ifs; ifa && n < 32; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
        if (ifa->ifa_flags & IFF_LOOPBACK) continue;
        if (!(ifa->ifa_flags & IFF_UP)) continue;
        char text[64] = "";
        const struct sockaddr_in *in = (const struct sockaddr_in *)ifa->ifa_addr;
        if (!inet_ntop(AF_INET, &in->sin_addr, text, sizeof(text))) continue;
        bool dup = false;
        for (int i = 0; i < n && !dup; i++) dup = strcmp(found[i].text, text) == 0;
        if (dup) continue;
        snprintf(found[n].text, sizeof(found[n].text), "%s", text);
        const unsigned int index = if_nametoindex(ifa->ifa_name);
        found[n].bps = index ? iface_speed_bps(index) : 0;
        n++;
    }
    freeifaddrs(ifs);
    for (int i = 1; i < n; i++) {
        for (int j = i; j > 0 && found[j].bps > found[j - 1].bps; j--) {
            const __typeof__(found[0]) t = found[j];
            found[j] = found[j - 1];
            found[j - 1] = t;
        }
    }
    const int kept = n < cap ? n : cap;
    for (int i = 0; i < kept; i++) snprintf(out[i], 64, "%s", found[i].text);
    return kept;
}

void hardware_port_name(const char *ifname, char *out, size_t cap) {
    out[0] = '\0';
    CFArrayRef all = SCNetworkInterfaceCopyAll();
    if (!all) return;
    CFStringRef want = CFStringCreateWithCString(NULL, ifname, kCFStringEncodingUTF8);
    for (CFIndex i = 0; want && i < CFArrayGetCount(all); i++) {
        SCNetworkInterfaceRef itf = (SCNetworkInterfaceRef)CFArrayGetValueAtIndex(all, i);
        CFStringRef bsd = SCNetworkInterfaceGetBSDName(itf);
        if (!bsd || CFStringCompare(bsd, want, 0) != kCFCompareEqualTo) continue;
        CFStringRef name = SCNetworkInterfaceGetLocalizedDisplayName(itf);
        if (name) CFStringGetCString(name, out, (CFIndex)cap, kCFStringEncodingUTF8);
        break;
    }
    if (want) CFRelease(want);
    CFRelease(all);
}

static void put_link_addresses(buf *b) {
    struct ifaddrs *ifs = NULL;
    if (getifaddrs(&ifs) != 0) return;
    struct { char text[INET_ADDRSTRLEN]; unsigned long long bps; } found[16];
    int n = 0;
    for (struct ifaddrs *ifa = ifs; ifa && n < (int)(sizeof(found) / sizeof(found[0]));
         ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
        if (ifa->ifa_flags & IFF_LOOPBACK) continue;
        if (!(ifa->ifa_flags & IFF_UP)) continue;
        const struct sockaddr_in *in = (const struct sockaddr_in *)ifa->ifa_addr;
        const uint32_t a = ntohl(in->sin_addr.s_addr);
        if ((a >> 16) != 0xA9FE) continue;
        inet_ntop(AF_INET, &in->sin_addr, found[n].text, sizeof(found[n].text));
        const unsigned int index = if_nametoindex(ifa->ifa_name);
        found[n].bps = index ? iface_speed_bps(index) : 0;
        n++;
    }
    freeifaddrs(ifs);
    for (int i = 1; i < n; i++) {
        for (int j = i; j > 0 && found[j].bps > found[j - 1].bps; j--) {
            const __typeof__(found[0]) t = found[j];
            found[j] = found[j - 1];
            found[j - 1] = t;
        }
    }
    const int sent = n < PEER_ALT_MAX ? n : PEER_ALT_MAX;
    for (int i = 0; i < sent; i++) {
        buf_puts(b, i ? "," : ",\"links\":[");
        json_escape(b, found[i].text);
    }
    if (sent) buf_puts(b, "]");
}

static bool model_query_file_part(const char *query, const char *key, char *out, size_t cap) {
    char encoded[3 * 256 + 1];
    query_value(query, key, encoded, sizeof(encoded));
    if (strlen(encoded) >= sizeof(encoded) - 1) return false;
    size_t d = 0;
    for (size_t i = 0; encoded[i]; i++) {
        if (d + 1 >= cap) return false;
        if (encoded[i] == '%' && isxdigit((unsigned char)encoded[i + 1]) &&
            isxdigit((unsigned char)encoded[i + 2])) {
            char hex[3] = { encoded[i + 1], encoded[i + 2], '\0' };
            const long value = strtol(hex, NULL, 16);
            if (!value) return false;
            out[d++] = (char)value;
            i += 2;
        } else {
            out[d++] = encoded[i];
        }
    }
    out[d] = '\0';
    return true;
}

static void model_file_stamp(const struct stat *st, char out[COMPANION_SOURCE_ID_SIZE]) {
    const uint64_t props[] = { st->st_dev, st->st_ino, st->st_size,
        st->st_mtimespec.tv_sec, st->st_mtimespec.tv_nsec, st->st_ctimespec.tv_sec, st->st_ctimespec.tv_nsec };
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(props, sizeof(props), digest);
    for (size_t i = 0; i < sizeof(digest); i++) snprintf(out + 2 * i, 3, "%02x", digest[i]);
}

static int slice_interval_cmp(const void *a, const void *b) {
    const slice_range *x = a, *y = b;
    return x->off < y->off ? -1 : x->off > y->off ? 1 : x->end < y->end ? -1 : x->end > y->end ? 1 : 0;
}

static void slice_merged_ranges_json(buf *b, const slice_manifest *m) {
    buf_puts(b, ",\"ranges\":[");
    if (m && m->count > 0) {
        slice_range *tmp = malloc((size_t)m->count * sizeof(*tmp));
        if (tmp) {
            memcpy(tmp, m->r, (size_t)m->count * sizeof(*tmp));
            qsort(tmp, (size_t)m->count, sizeof(*tmp), slice_interval_cmp);
            bool first = true;
            for (int i = 0; i < m->count; ) {
                const unsigned long long off = tmp[i].off;
                unsigned long long end = tmp[i++].end;
                while (i < m->count && tmp[i].off <= end) {
                    if (tmp[i].end > end) end = tmp[i].end;
                    i++;
                }
                if (end <= off) continue;
                buf_printf(b, "%s[%llu,%llu]", first ? "" : ",", off, end);
                first = false;
            }
            free(tmp);
        }
    }
    buf_puts(b, "]");
}

static bool model_file_qualified_ex(const char *query, const char *file, const struct stat *opened,
                                    bool *metadata, bool allow_slice,
                                    unsigned long long range_off, unsigned long long range_end) {
    char id[128], main[256], key[64], identity[SLICE_IDENTITY_SIZE];
    if (!model_query_file_part(query, "id", id, sizeof(id)) ||
        !model_query_file_part(query, "main", main, sizeof(main)) ||
        !model_query_file_part(query, "companion", key, sizeof(key)) ||
        !model_query_file_part(query, "identity", identity, sizeof(identity))) return false;
    if (metadata) *metadata = id[0] || main[0] || key[0];
    if (!id[0] && !main[0] && !key[0]) return !allow_slice && !identity[0];
    if (!allow_slice && !metadata) {
        char current[COMPANION_SOURCE_ID_SIZE];
        model_file_stamp(opened, current);
        if (strcmp(current, identity) != 0) return false;
    }
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const reg_entry *entry = registry_get(&reg, id);
    const char *value = registry_value(entry, key);
    const bool found_key = allow_slice ? strcmp(key, "model") == 0
                                       : (strcmp(key, "model") == 0 || entry_companion_key(key));
    bool found = entry && main[0] && found_key &&
        strcmp(main, base_name(registry_value(entry, "model"))) == 0 &&
        strcmp(file, base_name(value)) == 0;
    char configured[MAX_PATH_LEN] = "";
    if (found) {
        entry_file_path(value, configured, sizeof(configured));
        struct stat st;
        const bool is_slice = slice_present(configured);
        found = (allow_slice ? is_slice : !is_slice) && stat(configured, &st) == 0 &&
            opened->st_dev == st.st_dev && opened->st_ino == st.st_ino;
    }
    registry_free(&reg);
    if (!found && allow_slice && !metadata && found_key && main[0] && strcmp(main, file) == 0 &&
        slice_identity_is_content(identity)) {
        bool active_relay = false;
        pthread_mutex_lock(&g_dl.mu);
        active_relay = g_dl.active && g_dl.split && strcmp(g_dl.id, id) == 0 && strcmp(g_dl.label, file) == 0;
        pthread_mutex_unlock(&g_dl.mu);
        if (active_relay) {
            snprintf(configured, sizeof(configured), "%s/%s", g_cfg.models_dir, file);
            struct stat st;
            found = slice_present(configured) && stat(configured, &st) == 0 &&
                opened->st_dev == st.st_dev && opened->st_ino == st.st_ino;
        }
    }
    if (found && allow_slice && !metadata) {
        slice_manifest *m = calloc(1, sizeof(*m));
        found = m && identity[0] && slice_load(configured, m) &&
            m->identity[0] && strcmp(m->identity, identity) == 0 &&
            m->size == (unsigned long long)opened->st_size &&
            slice_range_covered(m, range_off, range_end);
        free(m);
    }
    return found;
}

static bool model_file_qualified(const char *query, const char *file, const struct stat *opened, bool *metadata) {
    return model_file_qualified_ex(query, file, opened, metadata, false, 0, 0);
}

bool model_file_pin(buf *url, const char *id, const char *name, const char *key, const char *identity) {
    if (!id[0] || !slice_identity_is_pinned(identity)) return false;
    buf_puts(url, "&id=");
    url_escape_name(url, id);
    buf_puts(url, "&main=");
    url_escape_name(url, name);
    buf_puts(url, "&companion=");
    url_escape_name(url, key);
    buf_puts(url, "&identity=");
    url_escape_name(url, identity);
    return true;
}

void serve_model_metadata(int cfd, const char *query) {
    char file[256], path[MAX_PATH_LEN], allow_slice_s[8] = "";
    query_value(query, "allowSlice", allow_slice_s, sizeof(allow_slice_s));
    const bool allow_slice = strcmp(allow_slice_s, "1") == 0;
    struct stat st;
    bool qualified = false;
    bool found = model_query_file_part(query, "name", file, sizeof(file)) &&
        model_export_readable(file, path) && stat(path, &st) == 0 &&
        model_file_qualified(query, file, &st, &qualified);
    bool sliced = false;
    slice_manifest *m = NULL;
    gguf_header gh;
    memset(&gh, 0, sizeof(gh));
    if (!found && allow_slice && file[0] && model_export_path(file, path) &&
        slice_present(path) && stat(path, &st) == 0 && S_ISREG(st.st_mode) &&
        model_file_qualified_ex(query, file, &st, &qualified, true, 0, 0) && qualified) {
        gguf_read_cached(path, &gh);
        m = calloc(1, sizeof(*m));
        if (m && gh.readable && gh.data_start > 0 && slice_load(path, m) &&
            m->identity[0] && m->size == (unsigned long long)st.st_size && m->count > 0) {
            found = true;
            sliced = true;
        }
    }
    if (found) {
        if (!sliced) gguf_read_cached(path, &gh);
        buf body = {0};
        buf_puts(&body, "{\"readable\":true");
        if (sliced) buf_puts(&body, ",\"sliced\":true");
        buf_puts(&body, ",\"name\":");
        json_escape(&body, file);
        buf_printf(&body, ",\"fileBytes\":%lld", (long long)st.st_size);
        if (gh.readable && gh.data_start > 0)
            buf_printf(&body, ",\"headerBytes\":%llu", (unsigned long long)gh.data_start);
        if (sliced) {
            buf_puts(&body, ",\"identity\":");
            json_escape(&body, m->identity);
            slice_merged_ranges_json(&body, m);
        } else if (qualified) {
            char identity[COMPANION_SOURCE_ID_SIZE];
            model_file_stamp(&st, identity);
            buf_puts(&body, ",\"identity\":");
            json_escape(&body, identity);
        }
        buf_puts(&body, "}");
        respond_json(cfd, 200, &body);
        buf_free(&body);
    } else {
        respond_error(cfd, 404, "no_file", "No such model file is available on this machine.");
    }
    free(m);
}

void serve_model_file(int cfd, const char *query) {
    char base[256], path[MAX_PATH_LEN];
    struct stat fst;
    if (!model_query_file_part(query, "name", base, sizeof(base)) || !model_export_path(base, path) ||
        stat(path, &fst) != 0 || !S_ISREG(fst.st_mode)) {
        respond_error(cfd, 404, "no_file", "No such model on this machine.");
        return;
    }
    const bool sliced = slice_present(path);
    if (sliced && (request_range_from < 0 || request_range_to < request_range_from)) {
        respond_error(cfd, 404, "no_file", "This machine holds only part of that model.");
        return;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        respond_error(cfd, 404, "no_file", "No such model on this machine.");
        return;
    }
    struct stat st;
    if (fstat(fileno(f), &st) != 0 || fst.st_dev != st.st_dev || fst.st_ino != st.st_ino) {
        fclose(f);
        respond_error(cfd, 404, "no_file", "No such model on this machine.");
        return;
    }
    const long long size = (long long)st.st_size;
    const long long from = request_range_from;
    long long to = request_range_to;
    if (to >= size) to = size - 1;
    const bool bad_range = from >= 0 && (from >= size || (request_range_to >= 0 && to < from));
    const int read_slot = (sliced && !bad_range) ? slice_reads_in_flight_enter(base) : -2;
    const unsigned long long q_from = (!bad_range && from >= 0) ? (unsigned long long)from : 0;
    const unsigned long long q_end = (!bad_range && from >= 0 && to >= from) ? (unsigned long long)to + 1 : 0;
    const bool allowed = sliced
        ? model_file_qualified_ex(query, base, &st, NULL, true, q_from, q_end)
        : model_file_qualified(query, base, &st, NULL);
    if (!allowed) {
        if (read_slot != -2) slice_reads_in_flight_leave(read_slot);
        fclose(f);
        respond_error(cfd, 404, "no_file",
                      sliced ? "This machine holds only part of that model." : "No such model on this machine.");
        return;
    }
    if (bad_range) {
        if (read_slot != -2) slice_reads_in_flight_leave(read_slot);
        fclose(f);
        char head416[256];
        const int m = snprintf(head416, sizeof(head416),
                               "HTTP/1.0 416 Range Not Satisfiable\r\nContent-Range: bytes */%lld\r\n"
                               "Content-Length: 0\r\nConnection: close\r\n\r\n", size);
        send_all(cfd, head416, (size_t)m);
        return;
    }
    char head[512];
    int n;
    long long want_bytes = size - (from > 0 ? from : 0);
    if (from >= 0 && request_range_to >= 0) {
        if (fseeko(f, (off_t)from, SEEK_SET) != 0) {
            if (sliced) slice_reads_in_flight_leave(read_slot);
            fclose(f);
            respond_error(cfd, 500, "seek_failed", "The file could not be read from there.");
            return;
        }
        want_bytes = to - from + 1;
        n = snprintf(head, sizeof(head),
                     "HTTP/1.0 206 Partial Content\r\nContent-Type: application/octet-stream\r\n"
                     "Content-Range: bytes %lld-%lld/%lld\r\nContent-Length: %lld\r\n"
                     "Cache-Control: no-store\r\nConnection: close\r\n\r\n",
                     from, to, size, want_bytes);
    } else if (from > 0) {
        if (fseeko(f, (off_t)from, SEEK_SET) != 0) {
            if (sliced) slice_reads_in_flight_leave(read_slot);
            fclose(f);
            respond_error(cfd, 500, "seek_failed", "The file could not be read from there.");
            return;
        }
        n = snprintf(head, sizeof(head),
                     "HTTP/1.0 206 Partial Content\r\nContent-Type: application/octet-stream\r\n"
                     "Content-Range: bytes %lld-%lld/%lld\r\nContent-Length: %lld\r\n"
                     "Cache-Control: no-store\r\nConnection: close\r\n\r\n",
                     from, size - 1, size, size - from);
        log_line("model file: %s from byte %lld of %lld", base, from, size);
    } else {
        n = snprintf(head, sizeof(head),
                     "HTTP/1.0 200 OK\r\nContent-Type: application/octet-stream\r\n"
                     "Content-Length: %lld\r\nCache-Control: no-store\r\n"
                     "Connection: close\r\n\r\n", size);
    }
    send_all(cfd, head, (size_t)n);
    char chunk[65536];
    size_t got;
    long long sent = 0;
    while (sent < want_bytes &&
           (got = fread(chunk, 1, (size_t)(want_bytes - sent < (long long)sizeof(chunk)
                                              ? want_bytes - sent : (long long)sizeof(chunk)), f)) > 0)
        sent += (long long)send_all(cfd, chunk, got);
    fclose(f);
    if (sliced) slice_reads_in_flight_leave(read_slot);
    const long long want = want_bytes;
    if (sent < want) {
        log_line("model file: sent %lld/%lld bytes of %s; peer disconnected",
                 sent, want, base);
    }
}

bool cluster_key_write(const uint8_t key[32]) {
    char path[MAX_PATH_LEN], tmp[MAX_PATH_LEN + 48];
    cluster_key_path(path, sizeof(path));
    if (!tmp_path_for(path, tmp, sizeof(tmp))) return false;
    char line[66];
    for (int i = 0; i < 32; i++) snprintf(line + 2 * i, 3, "%02x", key[i]);
    line[64] = '\n';
    const int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return false;
    size_t at = 0;
    while (at < 65) {
        const ssize_t n = write(fd, line + at, 65 - at);
        if (n <= 0) break;
        at += (size_t)n;
    }
    bool wrote = at == 65 && fsync(fd) == 0;
    if (close(fd) != 0) wrote = false;
    memset(line, 0, sizeof(line));
    if (!wrote) { unlink(tmp); return false; }
    if (link(tmp, path) == 0) { unlink(tmp); return true; }
    const int link_errno = errno;
    if (link_errno != EEXIST) { unlink(tmp); return false; }
    uint8_t existing[32];
    const bool valid = cluster_key(existing);
    memset(existing, 0, sizeof(existing));
    if (valid) { unlink(tmp); return false; }
    if (rename(tmp, path) != 0) { unlink(tmp); return false; }
    return true;
}

void resolve_engine(void) {
    char dir[MAX_PATH_LEN] = "";
    if (g_cfg.self_cmd[0]) {
        char named[MAX_PATH_LEN];
        snprintf(named, sizeof(named), "%s", g_cfg.self_cmd);
        char *slash = strrchr(named, '/');
        if (slash) {
            *slash = '\0';
            snprintf(dir, sizeof(dir), "%s", named);
        }
    } else {
        char exe[MAX_PATH_LEN];
        uint32_t size = sizeof(exe);
        if (_NSGetExecutablePath(exe, &size) != 0) return;
        char real[MAX_PATH_LEN];
        if (!realpath(exe, real)) return;
        char *slash = strrchr(real, '/');
        if (!slash) return;
        *slash = '\0';
        snprintf(dir, sizeof(dir), "%s", real);

        char cand[MAX_PATH_LEN];
        snprintf(cand, sizeof(cand), "%s/%s", real, engine_server_program);
        if (access(cand, X_OK) != 0) {
            snprintf(cand, sizeof(cand), "%s/../%s", real, engine_server_program);
            if (access(cand, X_OK) != 0) {
                snprintf(cand, sizeof(cand), "%s", engine_server_program);
                if (access(cand, X_OK) != 0) {
                    log_line("no engine found at %s/%s; launches will fail",
                             real, engine_server_program);
                    return;
                }
            }
        }
        char resolved[MAX_PATH_LEN];
        snprintf(g_engine, sizeof(g_engine), "%s",
                 realpath(cand, resolved) ? resolved : cand);
        if (!g_cfg.chdir_to[0]) {
            char *s = strrchr(g_engine, '/');
            if (s) {
                *s = '\0';
                snprintf(g_cfg.chdir_to, sizeof(g_cfg.chdir_to), "%s", g_engine);
                *s = '/';
            }
        }
        log_line("engine %s (working directory %s)", g_engine,
                 g_cfg.chdir_to[0] ? g_cfg.chdir_to : ".");
    }
    const char *dirs[3];
    int dir_count = 0;
    static char engine_dir[MAX_PATH_LEN];
    if (g_engine[0]) {
        snprintf(engine_dir, sizeof(engine_dir), "%s", g_engine);
        char *s = strrchr(engine_dir, '/');
        if (s) {
            *s = '\0';
            dirs[dir_count++] = engine_dir;
        }
    }
    if (dir[0]) dirs[dir_count++] = dir;
    for (int i = 0; i < dir_count && !g_engine_cli[0]; i++) {
        char ccand[MAX_PATH_LEN];
        snprintf(ccand, sizeof(ccand), "%s/%s", dirs[i], engine_worker_program);
        if (!cli_is_program(ccand)) {
            snprintf(ccand, sizeof(ccand), "%s/../%s", dirs[i], engine_worker_program);
            if (!cli_is_program(ccand)) ccand[0] = '\0';
        }
        if (ccand[0]) {
            char resolved[MAX_PATH_LEN];
            snprintf(g_engine_cli, sizeof(g_engine_cli), "%s",
                     realpath(ccand, resolved) ? resolved : ccand);
        }
    }
    if (!g_engine_cli[0] && cli_is_program(engine_worker_program))
        snprintf(g_engine_cli, sizeof(g_engine_cli), "%s", engine_worker_program);
    if (!g_engine_cli[0])
        log_line("no %s found beside engine; tensor-parallel workers will fail",
                 engine_worker_program);
}
