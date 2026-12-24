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
#include "plan.h"

#include "launch.h"

#include "cluster.h"
#include "pages.h"

#include "metrics.h"

#include "relay.h"

#include "settings.h"

#include "status.h"

#include "supervisor.h"

#include "tensor.h"

#include "update.h"

#include "util.h"

static char g_launch_model[4][64];

static char g_launch_body[4][8192];

static double g_launch_at[4];
static pthread_mutex_t g_reload_record_mu = PTHREAD_MUTEX_INITIALIZER;

node g_node;

#define MEMORY_GUARD_RESERVE_BALANCED   (6ull * 1024ull * 1024ull * 1024ull)

#define MEMORY_GUARD_RESERVE_AGGRESSIVE (4ull * 1024ull * 1024ull * 1024ull)

#define MEMORY_GUARD_UNWIRED_BALANCED  (10ull * 1024ull * 1024ull * 1024ull)

uint64_t g_system_wired;

uint64_t g_system_app;

uint64_t g_system_compressor;

static double g_engines_seen_at;

static bool any_peer_cable_up(void);
static bool env_has_name(const char *const *names, int count, const char *want);

typedef struct {
    bool given;
    unsigned long long physical, usable, wired, app, compressor, gpu_budget;
} test_host_memory;

extern void *MTLCreateSystemDefaultDevice(void);

instance g_instance;

pthread_mutex_t g_instance_mu = PTHREAD_MUTEX_INITIALIZER;

#define RUN_STOP_WAIT_TICKS 1500

bench_state g_bench = { .mu = PTHREAD_MUTEX_INITIALIZER, .telemetry_cv = PTHREAD_COND_INITIALIZER };

extra_rank g_extra[EXTRA_RANK_MAX];

static int g_extra_count;

static double g_reload_frozen_until = 0;

pid_t g_child_pid = 0;

static int g_child_out = -1;

char g_engine_last_line[512];

pthread_mutex_t g_engine_line_mu = PTHREAD_MUTEX_INITIALIZER;

char g_engine[MAX_PATH_LEN];

char g_engine_cli[MAX_PATH_LEN];

char g_child_pid_path[MAX_PATH_LEN];

char g_extra_pids_path[MAX_PATH_LEN];

volatile bool g_engine_persisting = false;


sup_g_tp_link g_tp_link;

sup_g_pipe_link g_pipe_link;

sup_g_dl g_dl = {PTHREAD_MUTEX_INITIALIZER, "idle", false, "", "", "", "", "", 0, false, 0, 0, 0, 0, false, 0, 0,
          {0}, {0}, 0, 0, 0, 0, 0, {{0}, 0},
          false, false, false, "", "", 0, 0, "", false};

#define SLICE_READ_SLOTS 32
typedef struct {
    char name[256];
    int count;
} slice_read_slot;
static pthread_mutex_t g_slice_reads_mu = PTHREAD_MUTEX_INITIALIZER;
static slice_read_slot g_slice_reads[SLICE_READ_SLOTS];
static int g_slice_reads_overflow = 0;

int slice_reads_in_flight_for(const char *path) {
    const char *bn = base_name(path);
    if (!bn || !bn[0]) return 0;
    int total = 0;
    pthread_mutex_lock(&g_slice_reads_mu);
    for (int i = 0; i < SLICE_READ_SLOTS; i++) {
        if (g_slice_reads[i].count > 0 && strcmp(g_slice_reads[i].name, bn) == 0) {
            total = g_slice_reads[i].count;
            break;
        }
    }
    total += g_slice_reads_overflow;
    pthread_mutex_unlock(&g_slice_reads_mu);
    return total;
}

int slice_reads_in_flight_enter(const char *path) {
    const char *bn = base_name(path);
    if (!bn || !bn[0]) return -2;
    pthread_mutex_lock(&g_slice_reads_mu);
    int free_idx = -1;
    for (int i = 0; i < SLICE_READ_SLOTS; i++) {
        if (g_slice_reads[i].count > 0 && strcmp(g_slice_reads[i].name, bn) == 0) {
            g_slice_reads[i].count++;
            pthread_mutex_unlock(&g_slice_reads_mu);
            return i;
        }
        if (free_idx < 0 && g_slice_reads[i].count <= 0) free_idx = i;
    }
    if (free_idx >= 0) {
        snprintf(g_slice_reads[free_idx].name, sizeof(g_slice_reads[free_idx].name), "%s", bn);
        g_slice_reads[free_idx].count = 1;
        pthread_mutex_unlock(&g_slice_reads_mu);
        return free_idx;
    }
    g_slice_reads_overflow++;
    pthread_mutex_unlock(&g_slice_reads_mu);
    return -1;
}

void slice_reads_in_flight_leave(int slot) {
    if (slot == -2) return;
    pthread_mutex_lock(&g_slice_reads_mu);
    if (slot == -1) {
        if (g_slice_reads_overflow > 0) g_slice_reads_overflow--;
    } else if (slot >= 0 && slot < SLICE_READ_SLOTS && g_slice_reads[slot].count > 0) {
        g_slice_reads[slot].count--;
        if (g_slice_reads[slot].count <= 0) {
            g_slice_reads[slot].count = 0;
            g_slice_reads[slot].name[0] = '\0';
        }
    }
    pthread_mutex_unlock(&g_slice_reads_mu);
}

volatile double g_engine_line_at;

static host_metrics g_host_sampled;

static double g_host_at = 0.0;

#define GGUF_CACHE_SLOTS 128

#define GGUF_CACHE_SECONDS 60.0

typedef struct {
    char path[MAX_PATH_LEN];
    long long size;
    long long mtime_sec;
    long mtime_nsec;
    double read_at;
    gguf_header header;
} gguf_cache_slot;

static pthread_mutex_t g_gguf_cache_mu = PTHREAD_MUTEX_INITIALIZER;

static gguf_cache_slot g_gguf_cache[GGUF_CACHE_SLOTS];

static int g_gguf_cache_next = 0;

#define PARTIAL_QUIET_SECONDS 120.0

static const char *const g_partial_suffixes[] = {".part1", ".part2", ".part", ".assembling", ".partial", NULL};

sup_g_metrics g_metrics = {.mu = PTHREAD_MUTEX_INITIALIZER};

typedef struct {
    int fd;
    unsigned session;
    bool quiet_steps;
} engine_output;

static unsigned long g_stop_generation;

static unsigned ordinary_claims;
static _Atomic bool proof_occupancy;

bool engine_activity_begin(void) {
    pthread_mutex_lock(&g_instance_mu);
    const bool allowed = !proof_occupancy;
    if (allowed) ordinary_claims++;
    pthread_mutex_unlock(&g_instance_mu);
    return allowed;
}

void engine_activity_end(const bool *held) {
    if (!*held) return;
    pthread_mutex_lock(&g_instance_mu);
    ordinary_claims--;
    pthread_mutex_unlock(&g_instance_mu);
}

bool engine_proof_claim(void) {
    pthread_mutex_lock(&g_instance_mu);
    bool idle = !proof_occupancy && !ordinary_claims && g_child_pid == 0 &&
                (g_instance.state == RUN_OFF || g_instance.state == RUN_FAILED);
    for (int i = 0; idle && i < EXTRA_RANK_MAX; i++)
        idle = !g_extra[i].pid && g_extra[i].state != RUN_STARTING;
    if (idle) proof_occupancy = true;
    pthread_mutex_unlock(&g_instance_mu);
    return idle;
}

void engine_proof_release(void) {
    pthread_mutex_lock(&g_instance_mu);
    proof_occupancy = false;
    pthread_mutex_unlock(&g_instance_mu);
}

typedef struct {
    run_state state;
    char run_id[sizeof(g_instance.run_id)];
    char bench_id[sizeof(g_instance.bench_id)];
    char model_id[sizeof(g_instance.model_id)];
    char last_error[sizeof(g_instance.last_error)];
    char lost_machine[sizeof(g_instance.lost_machine)];
    char stopped_run[sizeof(g_instance.stopped_run)];
    char failover_lost[sizeof(g_instance.failover_lost)];
} launch_claim;

typedef struct { int fd; int slot; } extra_pump_arg;

pthread_mutex_t g_serving_mu = PTHREAD_MUTEX_INITIALIZER;

char g_serving_ids[RELOAD_SERVED_MAX][RELOAD_SERVED_ID];

int g_serving_count = 0;

pid_t g_serving_pid = 0;

void sysctl_str(const char *name, char *out, size_t cap);
static uint64_t sysctl_u64(const char *name);
static bool vm_available_bytes(uint64_t page_size, uint64_t *out, uint64_t *wired_out,
                               uint64_t *app_out, uint64_t *compressor_out);
static const test_host_memory *test_memory(void);
uint64_t metal_working_set_bytes(void);
static double memory_guard_app_reclaim(void);
uint64_t memory_ceiling_bytes(const host_metrics *m);
uint64_t memory_guard_available_bytes(const host_metrics *m);
static void host_read(host_metrics *m);
const char *run_state_name(run_state state);
run_state run_state_from_name(const char *name);
bool run_state_up(run_state state);
static bool run_move_allowed(run_state from, run_state to);
void run_state_once_stopped(void);
bool run_move(run_state to);
int extra_ranks_live(void);
static size_t sig_put(char *dst, size_t at, size_t cap, const char *src);
static size_t sig_put_uint(char *dst, size_t at, size_t cap, unsigned long v, int width);
void on_signal(int sig);
void instance_clear_wait(void);
static void new_run_id(char *out, size_t cap);
void host_read_cached(host_metrics *m);
void gguf_read_cached(const char *path, gguf_header *out);
bool memory_guard_aggressive(void);
static bool engines_running(void);
static uint64_t memory_ceiling_now(void);
uint64_t rank_memory_ceiling(int ranks_here, int ceiling_permille);
const char *partial_suffix(const char *name, char *base, size_t cap);
bool partial_catalog_id(const char *base, char *id, size_t cap);
bool partial_writing(const char *base, const char *partial_path);
int partial_remove(const char *name, char *why, size_t why_cap);
const char *machine_holds_install(void);
bool machine_is_idle(void);
long long partial_file_bytes(const catalog_item *it);
long long download_package_bytes(const catalog_item *items, int count, const catalog_item *it, long long *total_out);
long long process_phys_footprint(pid_t pid);
double metrics_worker_quiet_limit_locked(void);
static void *pump_child(void *arg);
bool child_serving(int port);
void stopped_run_info_capture(int slot, stopped_run_info *out);
void model_stopped_sentence(run_state was, int slot, int code, const stopped_run_info *info, char *out, size_t cap);
static void *watch_child(void *arg);
static void worker_rehome(char host[128], int *port, const char *node) {
    char probe[512];
    if (!node[0] || !host[0] || *port <= 0 || host_is_local(host) || strcmp(node, g_node.node_id) == 0 ||
        http_get_within(host, *port, "/health", probe, sizeof(probe), 1500)) return;
    char cand_host[16][128];
    int cand_port[16];
    const int nc = peer_member_addresses(node, cand_host, cand_port, 16);
    for (int i = 0; i < nc; i++) {
        const int alt_port = cand_port[i] > 0 ? cand_port[i] : *port;
        if (strcmp(cand_host[i], host) == 0 && alt_port == *port) continue;
        if (http_get_within(cand_host[i], alt_port, "/health", probe, sizeof(probe), 1500)) {
            peer_endpoint_adopt(node, cand_host[i], alt_port);
            log_line("launch: %s:%d not responding; retrying at %s",
                     host, *port, cand_host[i]);
            snprintf(host, 128, "%s", cand_host[i]);
            *port = alt_port;
            return;
        }
    }
}
static void start_workers(buf *b, const placement *pl, const char *run_id, const char *model_path,
                          const char *ctx, bool streamed, bool helper_streams,
                          bool respect_load_hold, bool require_rank_guard, bool allow_topup,
                          char *refused, size_t refused_cap);
static bool launch_companion_missing(const engine_launch *el, const reg_entry *entry,
                                     char *missing, size_t cap);
static void launch_claim_keep(launch_claim *was);
static void launch_give_back(const launch_claim *was, const char *run);
static void extra_label(int slot, char *out, size_t cap);
static void *pump_extra(void *arg);
static void *watch_extra(void *arg);
static void extra_slot_failed(int slot, const char *why);
static void extra_pids_write(void);
static int extra_rank_launch(const char *model_id, const char *model_path, int seat, int world,
                             const char *layers, const char *listen,
                             const char *coordinator, const char *transport, const char *tp_shares,
                             const char *tp_dense, const char *tp_pf, const char *tp_pf_dense, const char *tp_pf_rows,
                             const char *tp_windows, bool tp_follow, bool tp_decode_leader, bool tp_rows_home,
                             bool tp_tcp_fallback,
                             const char *run_id, const char *ctx_override, bool stream_set, bool stream,
                             int ranks_here, int ceiling_permille, int sessions, int sessions_cap,
                             const placement *placed, const launch_settings_snapshot *expected,
                             const atomic_bool *cancelled, const unsigned long *transfer_guard,
                             bool respect_load_hold, bool *hold_refused, char *why, size_t why_cap);
void extra_ranks_stop(void);
static void argv_launch_json(const argv_list *cmd, char *out, size_t cap);
void extra_ranks_json(buf *b);
static bool extra_rank_wanted(const char *run_id, const char *role, bool tensor, const char *layers);
static bool launch_files_match(const launch_settings_snapshot *expected, const reg_entry *entry,
                               const placement *pl, const char *arch);
static int engine_refused_word(const char *program, const argv_list *words,
                               char *refused, size_t refused_cap);
static void engine_drop_refused_words(argv_list *cmd, const char *program, const char *text);
static const char *engine_lock_path(void);
static pid_t process_parent(pid_t pid);
static bool engine_lock_freed(int fd, int ticks);
static bool engine_clear_stale_lock(long *holder);
static void engine_wait_reaped(pid_t pid, const char *what);
int launch(const char *model_id, const char *model_path, const char *ctx,
                  const placement *pl, const char *replaces, char *why, size_t why_cap);
void *pump_download(void *arg);
void stop_launched_workers(const char hosts[][128], const int *ports, int count);
void stop_model(const char *reason);
bool stop_model_run(const char *only_run, const char *reason);
bool ttl_digits(const char *s);
void *ttl_loop(void *arg);
bool serving_name_matches(const char *asked, const char *loaded);
bool machine_instance(const char *node, machine_inst *mi);
void machine_name(const char *node, char *out, size_t cap);
static void reload_remember(const char *body, const char *model_id, const placement *pl,
                            const char *ctx, const char *run, uint64_t owner);
static void reload_keep_last_locked(const char *body, const char *model_id, uint64_t owner);
static void reload_change_locked(void);
void reload_restore_last(const char *model_id);
static void reload_forget(const char *bench);
bool reload_superseded(uint64_t generation, const char *model_id, const char *by);
void reload_arm(void);
void reload_freeze(bool test_round);
bool reload_name_matches(const char *asked);
bool reload_worker_busy(const char *body, const char *reserved_run, char *why, size_t cap);
static void reload_record_path(char *out, size_t cap);
void reload_record_write(void);
void reload_record_load(void);
static bool ceiling_pin_bad(const char *pin, char *why, size_t why_cap);
int instance_launch(const char *body_in, const char *from_ip, buf *reply,
                           char *why, size_t why_cap);
void slice_manifest_path(const char *model_path, char *out, size_t cap);
bool slice_present(const char *model_path);
static int slice_ranges_parse(const char *json, slice_range *out, int cap);
bool slice_load(const char *model_path, slice_manifest *m);
static int slice_range_cmp(const void *a, const void *b);
bool slice_save(const char *model_path, slice_manifest *m);
static int slice_missing(const slice_manifest *m, const slice_range *need, int nneed,
                         slice_range *out, int cap, unsigned long long *bytes);
static int slice_run_capture(char *const *argv, const char **names, const char **values,
                             int nenv, buf *out, char *said, size_t said_cap);
static int slice_spans(const char *model_id, const char *model_path, const placement *pl,
                       slice_range *out, int cap, char *why, size_t why_cap);
bool slice_in_use(const char *model_path);
long long slice_punch(const char *model_path, unsigned long long off,
                             unsigned long long end);
void slice_remove_whole(const char *model_path);
long long slice_make_room(unsigned long long want, const char *keep_path,
                          const slice_range *keep, int nkeep);
int slice_fetch_range(const char *host, int port, unsigned ifindex, const char *url_path,
                      int file_fd, unsigned long long off, unsigned long long end,
                      unsigned long long size, long long *have, bool compare);
void *slice_pull_worker(void *arg);
static int slice_start_status(const reg_entry *entry, const char *model_path, const placement *pl,
                              const char *arch, bool *whole, char *why, size_t why_cap);
void slice_layers_text(const slice_manifest *m, buf *b);
void stop_request_reason(int fd, const char *body, char *out, size_t cap);
bool cli_is_program(const char *path);
static bool pid_is_engine(pid_t pid);
static void stop_stale_engine(pid_t pid);
void stop_stale_engines(void);

void sysctl_str(const char *name, char *out, size_t cap) {
    size_t len = cap;
    if (sysctlbyname(name, out, &len, NULL, 0) != 0) out[0] = '\0';
    else if (len > 0) out[len - 1 < cap ? len - 1 : cap - 1] = '\0';
}

static uint64_t sysctl_u64(const char *name) {
    uint64_t value = 0;
    size_t len = sizeof(value);
    if (sysctlbyname(name, &value, &len, NULL, 0) != 0) return 0;
    return value;
}

static bool vm_available_bytes(uint64_t page_size, uint64_t *out, uint64_t *wired_out,
                               uint64_t *app_out, uint64_t *compressor_out) {
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    uint64_t pages = 0;
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS) {
        const uint64_t physical = sysctl_u64("hw.memsize");
        const uint64_t app = vm.internal_page_count > vm.purgeable_count ?
            (uint64_t)vm.internal_page_count - (uint64_t)vm.purgeable_count : 0;
        pages = app + (uint64_t)vm.wire_count + (uint64_t)vm.compressor_page_count;
        const uint64_t used = pages * page_size;
        *out = physical > used ? physical - used : 0;
        *wired_out = (uint64_t)vm.wire_count * page_size;
        *app_out = app * page_size;
        if (compressor_out) *compressor_out = (uint64_t)vm.compressor_page_count * page_size;
        mach_port_deallocate(mach_task_self(), host);
        return true;
    }
    mach_port_deallocate(mach_task_self(), host);
    return false;
}

static const test_host_memory *test_memory(void) {
    static test_host_memory t;
    static bool read;
    if (!read) {
        const char *v = getenv("JUCEE_TEST_HOST_MEMORY");
        read = true;
        if (!v) return &t;
        unsigned long long physical, usable, wired, app, gpu;
        int n = 0;
        char why[160];
        bool ok = false;
        if (sscanf(v, "%llu %llu %llu %llu %llu%n", &physical, &usable, &wired, &app, &gpu, &n) == 5) {
            const char *rest = v + n;
            while (*rest == ' ' || *rest == '\t') rest++;
            if (*rest)
                snprintf(why, sizeof(why), "trailing text after five numbers");
            else if (usable == 0)
                snprintf(why, sizeof(why), "usable is 0");
            else if (usable > physical)
                snprintf(why, sizeof(why), "usable %llu is greater than physical %llu", usable, physical);
            else if (wired == 0)
                snprintf(why, sizeof(why), "wired is 0");
            else if (physical < wired || physical - wired < app)
                snprintf(why, sizeof(why), "wired %llu plus app %llu is greater than physical %llu",
                         wired, app, physical);
            else {
                t.physical = physical;
                t.usable = usable;
                t.wired = wired;
                t.app = app;
                t.compressor = 0;
                const char *comp_env = getenv("JUCEE_TEST_HOST_COMPRESSOR");
                if (comp_env && comp_env[0] >= '0' && comp_env[0] <= '9') {
                    char *end = NULL;
                    errno = 0;
                    const unsigned long long comp = strtoull(comp_env, &end, 10);
                    if (errno == 0 && end && !*end && comp <= physical - wired - app)
                        t.compressor = comp;
                }
                t.gpu_budget = gpu;
                t.given = true;
                ok = true;
                log_line("JUCEE_TEST_HOST_MEMORY is in effect: physical %llu, usable %llu, wired %llu, app %llu, gpu %llu",
                         physical, usable, wired, app, gpu);
            }
        } else
            snprintf(why, sizeof(why), "fewer than five numbers");
        if (!ok)
            log_line("JUCEE_TEST_HOST_MEMORY ignored: %s (reading actual machine memory)", why);
    }
    return &t;
}

const char *restore_thermal_state(void) {
    static const char *const states[] = {"nominal", "fair", "serious", "critical", "unknown"};
    const char *sample = getenv("JUCEE_TEST_RESTORE_THERMAL");
    if (sample && g_cfg.self_cmd[0] && !strcmp(g_cfg.host, "127.0.0.1") && test_memory()->given)
        for (size_t i = 0; i < sizeof(states) / sizeof(states[0]); i++)
            if (!strcmp(sample, states[i])) return states[i];

    const Class class = (Class)objc_getClass("NSProcessInfo");
    const SEL get = sel_registerName("processInfo"), state = sel_registerName("thermalState");
    if (!class || !class_getInstanceMethod(class, state)) return "unknown";
    void *info = ((void *(*)(Class, SEL))objc_msgSend)(class, get);
    if (!info) return "unknown";
    const long value = ((long (*)(void *, SEL))objc_msgSend)(info, state);
    return value >= 0 && value < 4 ? states[value] : "unknown";
}

uint64_t metal_working_set_bytes(void) {
    static uint64_t cached;
    static bool read;
    if (test_memory()->given) return test_memory()->gpu_budget;
    if (read) return cached;
    read = true;
    void *dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 0;
    cached = (uint64_t)((unsigned long long (*)(void *, SEL))objc_msgSend)(
        dev, sel_registerName("recommendedMaxWorkingSetSize"));
    ((void (*)(void *, SEL))objc_msgSend)(dev, sel_registerName("release"));
    return cached;
}

static double memory_guard_app_reclaim(void) {
    return memory_guard_aggressive() ? 0.8 : 0.5;
}

static bool host_has_mte(void) {
    static int cached = -1;
    if (cached >= 0) return cached == 1;
    if (test_memory()->given) {
        const char *v = getenv("JUCEE_TEST_HOST_MTE");
        cached = (v && (strcmp(v, "1") == 0 || strcmp(v, "true") == 0)) ? 1 : 0;
        return cached == 1;
    }
    int mte = 0;
    size_t len = sizeof(mte);
    cached = (sysctlbyname("hw.optional.arm.FEAT_MTE", &mte, &len, NULL, 0) == 0 && mte == 1) ? 1 : 0;
    return cached == 1;
}

static uint64_t mte_unwireable_bytes(uint64_t physical) {
    return host_has_mte() ? physical / 32ull : 0;
}

static bool memory_ceiling_ignore_compressor(void) {
    const char *v = getenv("JUCEE_MEMORY_CEILING_IGNORE_COMPRESSOR");
    return v && (strcmp(v, "1") == 0 || strcmp(v, "true") == 0);
}

void memory_ceilings_bytes(const host_metrics *m,
                           uint64_t *gpu_out, uint64_t *ram_out) {
    if (gpu_out) *gpu_out = 0;
    if (ram_out) *ram_out = 0;
    const uint64_t base = __atomic_load_n(&g_system_wired, __ATOMIC_RELAXED);
    if (!m->usable || !base) return;
    const bool aggressive = memory_guard_aggressive();
    const uint64_t app = __atomic_load_n(&g_system_app, __ATOMIC_RELAXED);
    const uint64_t comp = memory_ceiling_ignore_compressor() ? 0 :
        __atomic_load_n(&g_system_compressor, __ATOMIC_RELAXED);
    const uint64_t base_used = base > UINT64_MAX - comp ? UINT64_MAX : base + comp;
    const uint64_t kept = app - (uint64_t)((double)app * memory_guard_app_reclaim());
    const uint64_t margin = aggressive ? MEMORY_GUARD_RESERVE_AGGRESSIVE : MEMORY_GUARD_RESERVE_BALANCED;
    uint64_t reserve = margin + kept;
    if (!aggressive && reserve < MEMORY_GUARD_UNWIRED_BALANCED) reserve = MEMORY_GUARD_UNWIRED_BALANCED;
    uint64_t room = m->usable > base_used && m->usable - base_used > reserve
        ? m->usable - base_used - reserve : 0;
    if (ram_out) *ram_out = room;
    if (!gpu_out) return;
    const uint64_t mte = mte_unwireable_bytes(m->physical ? m->physical : m->usable);
    if (mte) {
        const uint64_t wireable = m->usable > mte ? m->usable - mte : 0;
        const uint64_t wireable_room = wireable > base_used && wireable - base_used > margin
            ? wireable - base_used - margin : 0;
        if (wireable_room < room) room = wireable_room;
    }
    const uint64_t limit = m->gpu_budget ? m->gpu_budget : metal_working_set_bytes();
    *gpu_out = limit && limit < room ? limit : room;
}

uint64_t memory_ceiling_bytes(const host_metrics *m) {
    uint64_t gpu = 0;
    memory_ceilings_bytes(m, &gpu, NULL);
    return gpu;
}

uint64_t streaming_memory_budget_bytes(const host_metrics *m) {
    if (!m || !m->have_memory || !m->usable) return 0;
    const uint64_t gib = 1024ull * 1024ull * 1024ull;
    uint64_t cap = metal_working_set_bytes();
    const uint64_t ceiling = memory_ceiling_bytes(m);
    if (ceiling != 0 && (cap == 0 || ceiling < cap)) cap = ceiling;
    const uint64_t mte = mte_unwireable_bytes(m->physical ? m->physical : m->usable);
    const uint64_t mte_usable = m->usable > mte ? m->usable - mte : 0;
    if (mte != 0 && mte_usable != 0) {
        const uint64_t base_reserve = m->wired != 0 ?
            (m->wired > UINT64_MAX - 4ull * gib ? UINT64_MAX : m->wired + 4ull * gib) :
            8ull * gib;
        const uint64_t mte_cap = mte_usable > base_reserve ? mte_usable - base_reserve : 0;
        if (cap == 0 || mte_cap < cap) cap = mte_cap;
    }
    const uint64_t user_wire = sysctl_u64("vm.user_wire_limit");
    const uint64_t global_wire = sysctl_u64("vm.global_user_wire_limit");
    uint64_t wire_cap = 0;
    if (user_wire != 0) wire_cap = user_wire > 2ull * gib ? user_wire - 2ull * gib : 0;
    if (global_wire != 0) {
        const uint64_t room = global_wire > m->wired ? global_wire - m->wired : 0;
        const uint64_t g = room > 2ull * gib ? room - 2ull * gib : 0;
        if (wire_cap == 0 || g < wire_cap) wire_cap = g;
    }
    if (wire_cap != 0 && (cap == 0 || wire_cap < cap)) cap = wire_cap;
    return cap;
}

uint64_t memory_guard_available_bytes(const host_metrics *m) {
    if (!m->have_memory) return 0;
    uint64_t avail = m->available + (uint64_t)((double)m->app * memory_guard_app_reclaim());
    const uint64_t phys = m->physical ? m->physical : m->usable;
    const uint64_t usable = m->usable ? m->usable : m->physical;
    const uint64_t mte = mte_unwireable_bytes(phys);
    if (mte && usable) {
        const uint64_t wireable = usable > mte ? usable - mte : 0;
        const uint64_t comp = memory_ceiling_ignore_compressor() ? 0 : m->compressor;
        const uint64_t unwire_used = m->wired > UINT64_MAX - comp ? UINT64_MAX : m->wired + comp;
        const uint64_t wireable_free = wireable > unwire_used ? wireable - unwire_used : 0;
        if (wireable_free < avail) avail = wireable_free;
    }
    return avail;
}

uint64_t memory_guard_available_now(void) {
    const test_host_memory *given = test_memory();
    uint64_t physical = 0, usable = 0, available = 0, wired = 0, app = 0, compressor = 0;
    if (given->given) {
        physical = given->physical;
        usable = given->usable;
        wired = given->wired;
        app = given->app;
        compressor = given->compressor;
        available = given->physical - given->wired - given->app - given->compressor;
        const char *live = getenv("JUCEE_TEST_RESTORE_LIVE_BYTES");
        if (live && *live >= '0' && *live <= '9') {
            char *end;
            const unsigned long long bytes = strtoull(live, &end, 10);
            if (!*end && bytes < available) available = bytes;
        }
    } else {
        const uint64_t page = sysctl_u64("hw.pagesize");
        if (!page || !vm_available_bytes(page, &available, &wired, &app, &compressor)) return 0;
        physical = sysctl_u64("hw.memsize");
        usable = sysctl_u64("hw.memsize_usable");
        if (!usable || usable > physical) usable = physical;
    }
    const host_metrics m = {.have_memory = true, .available = available, .physical = physical,
                            .usable = usable, .wired = wired, .app = app, .compressor = compressor};
    return memory_guard_available_bytes(&m);
}

uint64_t memory_wired_now(void) {
    const test_host_memory *given = test_memory();
    if (given->given) return given->wired;
    uint64_t available = 0, wired = 0, app = 0;
    const uint64_t page = sysctl_u64("hw.pagesize");
    if (page && vm_available_bytes(page, &available, &wired, &app, NULL) && wired) return wired;
    return __atomic_load_n(&g_system_wired, __ATOMIC_RELAXED);
}

uint64_t memory_physical_now(void) {
    const test_host_memory *given = test_memory();
    return given->given ? given->physical : sysctl_u64("hw.memsize");
}

static void host_read(host_metrics *m) {
    memset(m, 0, sizeof(*m));
    uint64_t page_size = sysctl_u64("hw.pagesize");
    if (!page_size) page_size = 16384;
    const test_host_memory *given = test_memory();
    m->physical = given->given ? given->physical : sysctl_u64("hw.memsize");
    m->usable = given->given ? given->usable : sysctl_u64("hw.memsize_usable");
    if (!m->usable || m->usable > m->physical) m->usable = m->physical;
    uint64_t available = 0;
    if (given->given) {
        m->wired = given->wired;
        m->app = given->app;
        m->compressor = given->compressor;
        available = given->physical - given->wired - given->app - given->compressor;
        m->have_memory = true;
    } else {
        m->have_memory = m->physical > 0 && vm_available_bytes(page_size, &available, &m->wired, &m->app, &m->compressor);
    }
    if (m->have_memory) {
        m->available = available > m->physical ? m->physical : available;
        m->used = m->physical - m->available;
        const double at = now_sec();
        if (engines_running()) g_engines_seen_at = at;
        else if (at - g_engines_seen_at >= 30.0 && m->wired) {
            __atomic_store_n(&g_system_wired, m->wired, __ATOMIC_RELAXED);
            __atomic_store_n(&g_system_app, m->app, __ATOMIC_RELAXED);
            __atomic_store_n(&g_system_compressor, m->compressor, __ATOMIC_RELAXED);
        }
    }

    double load = 0.0;
    if (getloadavg(&load, 1) == 1) m->load1 = load;

    struct statvfs vfs;
    if (statvfs("/", &vfs) == 0) {
        m->disk_free = (uint64_t)vfs.f_bavail * vfs.f_frsize;
        m->disk_total = (uint64_t)vfs.f_blocks * vfs.f_frsize;
    }
    uint64_t wired_mb = sysctl_u64("iogpu.wired_limit_mb");
    m->gpu_budget = given->given ? given->gpu_budget : wired_mb * 1024ULL * 1024ULL;
    m->cpu_pct = cpu_usage_percent();
    m->gpu_pct = gpu_usage_percent();
    sensor_readings sensors;
    sensors_read(&sensors);
    m->power_w = sensors.power_w;
    m->cpu_power_w = sensors.cpu_w;
    m->gpu_power_w = sensors.gpu_w;
    m->cpu_temp_c = sensors.cpu_temp_c;
    m->gpu_temp_c = sensors.gpu_temp_c;
    m->gpu_clock_mhz = sensors.gpu_clock_mhz;
}

const char *run_state_name(run_state state) {
    switch (state) {
    case RUN_OFF: return "off";
    case RUN_STARTING: return "starting";
    case RUN_READY: return "ready";
    case RUN_STOPPING: return "stopping";
    case RUN_FAILED: return "failed";
    }
    return "off";
}

run_state run_state_from_name(const char *name) {
    for (run_state state = RUN_OFF; state <= RUN_FAILED; state++)
        if (name && strcmp(name, run_state_name(state)) == 0) return state;
    return RUN_OFF;
}

bool run_state_up(run_state state) {
    return state == RUN_STARTING || state == RUN_READY;
}

static bool run_move_allowed(run_state from, run_state to) {
    switch (to) {
    case RUN_OFF: return from != RUN_READY;
    case RUN_STARTING: return from == RUN_OFF || from == RUN_FAILED || from == RUN_STARTING;
    case RUN_READY: return from == RUN_STARTING || from == RUN_READY;
    case RUN_STOPPING: return true;
    case RUN_FAILED: return from != RUN_STOPPING;
    }
    return false;
}

void run_state_once_stopped(void) {
    for (int waited = 0; waited < RUN_STOP_WAIT_TICKS; waited++) {
        pthread_mutex_lock(&g_instance_mu);
        const run_state state = g_instance.state;
        pthread_mutex_unlock(&g_instance_mu);
        if (state != RUN_STOPPING) return;
        usleep(100000);
    }
}

bool run_move(run_state to) {
    const run_state from = g_instance.state;
    if (!run_move_allowed(from, to)) {
        log_line("run state: %s to %s refused", run_state_name(from), run_state_name(to));
        return false;
    }
    g_instance.state = to;
    return true;
}

int extra_ranks_live(void) {
    int n = 0;
    for (int i = 0; i < g_extra_count && i < EXTRA_RANK_MAX; i++)
        if (g_extra[i].pid > 0) n++;
    return n;
}

static size_t sig_put(char *dst, size_t at, size_t cap, const char *src) {
    while (*src && at + 1 < cap) dst[at++] = *src++;
    return at;
}

static size_t sig_put_uint(char *dst, size_t at, size_t cap, unsigned long v, int width) {
    char digits[24];
    int n = 0;
    do { digits[n++] = (char)('0' + v % 10); v /= 10; } while (v && n < 20);
    while (n < width && n < 20) digits[n++] = '0';
    while (n > 0 && at + 1 < cap) dst[at++] = digits[--n];
    return at;
}

void on_signal(int sig) {
    pid_t pid = g_child_pid;
    if (pid > 0) {
        char line[256];
        size_t at = 0;
        const long day = (long)((time(NULL) + g_log_utc_offset) % 86400);
        at = sig_put_uint(line, at, sizeof(line), (unsigned long)(day / 3600), 2);
        at = sig_put(line, at, sizeof(line), ":");
        at = sig_put_uint(line, at, sizeof(line), (unsigned long)(day / 60 % 60), 2);
        at = sig_put(line, at, sizeof(line), ":");
        at = sig_put_uint(line, at, sizeof(line), (unsigned long)(day % 60), 2);
        at = sig_put(line, at, sizeof(line), " " SUP_NAME ": the model stopped: supervisor received signal ");
        at = sig_put_uint(line, at, sizeof(line), (unsigned long)sig, 1);
        at = sig_put(line, at, sizeof(line), "\n");
        (void)!write(STDOUT_FILENO, line, at);
        if (g_log_fd >= 0) (void)!write(g_log_fd, line, at);
        kill(pid, SIGTERM);
    }
    for (int i = 0; i < g_extra_count && i < EXTRA_RANK_MAX; i++) {
        const pid_t extra = g_extra[i].pid;
        if (extra > 0) kill(extra, SIGTERM);
    }
    _exit(0);
}

void instance_clear_wait(void) {
    g_instance.wait_label[0] = '\0';
    g_instance.wait_name[0] = '\0';
    g_instance.wait_layers[0] = '\0';
}

static void new_run_id(char *out, size_t cap) {
    if (cap < 17) { out[0] = '\0'; return; }
    snprintf(out, cap, "%08x%08x", arc4random(), arc4random());
}

void host_read_cached(host_metrics *m) {
    const double at = now_sec();
    pthread_mutex_lock(&g_inventory_mu);
    if (g_host_at == 0.0 || at - g_host_at >= INVENTORY_SECONDS) {
        host_read(&g_host_sampled);
        g_host_at = at;
    }
    *m = g_host_sampled;
    pthread_mutex_unlock(&g_inventory_mu);
}

void gguf_read_cached(const char *path, gguf_header *out) {
    struct stat st;
    const bool have_stat = path && path[0] && stat(path, &st) == 0;
#if defined(__APPLE__)
    const long nsec = have_stat ? st.st_mtimespec.tv_nsec : 0;
#else
    const long nsec = have_stat ? st.st_mtim.tv_nsec : 0;
#endif
    const double at = now_sec();
    if (have_stat) {
        pthread_mutex_lock(&g_gguf_cache_mu);
        for (int i = 0; i < GGUF_CACHE_SLOTS; i++) {
            const gguf_cache_slot *s = &g_gguf_cache[i];
            if (s->path[0] && strcmp(s->path, path) == 0
                && s->size == (long long)st.st_size
                && s->mtime_sec == (long long)st.st_mtime && s->mtime_nsec == nsec
                && at - s->read_at < GGUF_CACHE_SECONDS) {
                *out = s->header;
                pthread_mutex_unlock(&g_gguf_cache_mu);
                return;
            }
        }
        pthread_mutex_unlock(&g_gguf_cache_mu);
    }
    gguf_read(path, out);
    if (have_stat && strlen(path) < sizeof(g_gguf_cache[0].path)) {
        pthread_mutex_lock(&g_gguf_cache_mu);
        gguf_cache_slot *s = &g_gguf_cache[g_gguf_cache_next++ % GGUF_CACHE_SLOTS];
        snprintf(s->path, sizeof(s->path), "%s", path);
        s->size = (long long)st.st_size;
        s->mtime_sec = (long long)st.st_mtime;
        s->mtime_nsec = nsec;
        s->read_at = at;
        s->header = *out;
        pthread_mutex_unlock(&g_gguf_cache_mu);
    }
}

bool memory_guard_aggressive(void) {
    char v[16];
    engine_setting_copy("memory_guard_aggressive", v, sizeof(v));
    return strcmp(v, "true") == 0 || strcmp(v, "1") == 0;
}

static bool engines_running(void) {
    if (proof_occupancy) return true;
    if (__atomic_load_n(&g_instance.pid, __ATOMIC_RELAXED) > 0) return true;
    for (int i = 0; i < EXTRA_RANK_MAX; i++)
        if (__atomic_load_n(&g_extra[i].pid, __ATOMIC_RELAXED) > 0) return true;
    return false;
}

static uint64_t memory_ceiling_now(void) {
    host_metrics m;
    host_read_cached(&m);
    return memory_ceiling_bytes(&m);
}

static uint64_t rank_budget_share(uint64_t total, int ranks_here, int ceiling_permille) {
    if (ceiling_permille >= 1 && ceiling_permille <= 1000) {
        const uint64_t pin = (uint64_t)ceiling_permille;
        return total / 1000u * pin + (total % 1000u) * pin / 1000u;
    }
    return total / (uint64_t)(ranks_here > 1 ? ranks_here : 1);
}

uint64_t rank_memory_ceiling(int ranks_here, int ceiling_permille) {
    return rank_budget_share(memory_ceiling_now(), ranks_here, ceiling_permille);
}

uint64_t rank_streaming_budget(int ranks_here, int ceiling_permille) {
    host_metrics m;
    host_read_cached(&m);
    return rank_budget_share(streaming_memory_budget_bytes(&m), ranks_here, ceiling_permille);
}

void rank_memory_ceilings(int ranks_here, int ceiling_permille,
                          uint64_t *gpu_out, uint64_t *ram_out) {
    host_metrics m;
    host_read_cached(&m);
    uint64_t gpu = 0, ram = 0;
    memory_ceilings_bytes(&m, &gpu, &ram);
    if (gpu_out) *gpu_out = rank_budget_share(gpu, ranks_here, ceiling_permille);
    if (ram_out) *ram_out = rank_budget_share(ram, ranks_here, ceiling_permille);
}

const char *partial_suffix(const char *name, char *base, size_t cap) {
    const size_t len = strlen(name);
    for (int i = 0; g_partial_suffixes[i]; i++) {
        const size_t sl = strlen(g_partial_suffixes[i]);
        if (len > sl && strcmp(name + len - sl, g_partial_suffixes[i]) == 0) {
            snprintf(base, cap, "%.*s", (int)(len - sl), name);
            return g_partial_suffixes[i];
        }
    }
    return NULL;
}

bool partial_catalog_id(const char *base, char *id, size_t cap) {
    int count = 0;
    const catalog_item *items = catalog_lock(&count);
    bool found = false;
    for (int i = 0; items && i < count && !found; i++) {
        if (strcmp(items[i].model, base) == 0) found = true;
        else {
            const char *at = strstr(items[i].extras, base);
            const size_t bl = strlen(base);
            if (at && (at == items[i].extras || at[-1] == ' ' || at[-1] == ',')
                && (at[bl] == '\0' || at[bl] == ' ' || at[bl] == ',')) found = true;
        }
        if (found) snprintf(id, cap, "%s", items[i].id);
    }
    catalog_unlock();
    return found;
}

bool partial_writing(const char *base, const char *partial_path) {
    bool busy = false;
    char fetch_id[128] = "";
    pthread_mutex_lock(&g_dl.mu);
    if (g_dl.active) snprintf(fetch_id, sizeof(fetch_id), "%s", g_dl.id);
    pthread_mutex_unlock(&g_dl.mu);
    if (fetch_id[0]) {
        char id[128] = "";
        if (partial_catalog_id(base, id, sizeof(id)) && strcmp(id, fetch_id) == 0) busy = true;
    }
    pthread_mutex_lock(&g_pull.mu);
    if (g_pull.active && strcmp(g_pull.file, base) == 0) busy = true;
    pthread_mutex_unlock(&g_pull.mu);
    struct stat st;
    if (stat(partial_path, &st) == 0 && now_sec() - (double)st.st_mtime < PARTIAL_QUIET_SECONDS) busy = true;
    return busy;
}

int partial_remove(const char *name, char *why, size_t why_cap) {
    if (name && name[0] && !strchr(name, '/') && !strstr(name, "..")) {
        const size_t nlen = strlen(name);
        if (nlen > 6 && strcmp(name + nlen - 6, ".split") == 0)
            return split_partial_remove(name, why, why_cap);
    }
    char base[512];
    const char *suffix = name ? partial_suffix(name, base, sizeof(base)) : NULL;
    if (!name || !name[0] || strchr(name, '/') || strstr(name, "..") || !suffix || !base[0]) {
        snprintf(why, why_cap, "That is not an unfinished download: %s", name ? name : "");
        return 400;
    }
    char path[MAX_PATH_LEN];
    snprintf(path, sizeof(path), "%s/%s", g_cfg.models_dir, name);
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
        snprintf(why, why_cap, "%s is not in the models folder.", name);
        return 404;
    }
    if (partial_writing(base, path)) {
        snprintf(why, why_cap, "%s is still being written.", name);
        return 409;
    }
    if (unlink(path) != 0) {
        snprintf(why, why_cap, "%s could not be removed.", name);
        return 500;
    }
    static const char *const sidecars[] = {".total", ".resume.json", ".json", NULL};
    for (int i = 0; sidecars[i]; i++) {
        char side[MAX_PATH_LEN];
        snprintf(side, sizeof(side), "%s%s", path, sidecars[i]);
        unlink(side);
    }
    log_line("models: removed unfinished %s (%lld bytes) and sidecars", name, (long long)st.st_size);
    return 200;
}

const char *machine_holds_install(void) {
    pthread_mutex_lock(&g_bench.mu);
    const bool benching = g_bench.active;
    pthread_mutex_unlock(&g_bench.mu);
    if (benching) return "a benchmark is running";
    pthread_mutex_lock(&g_instance_mu);
    const run_state state = g_instance.state;
    const bool engine = g_child_pid > 0;
    const bool occupied = proof_occupancy;
    pthread_mutex_unlock(&g_instance_mu);
    if (occupied) return "a private engine has reserved this machine";
    if (state != RUN_OFF && state != RUN_FAILED) return "a model is loaded";
    if (engine) return "a model's engine is still exiting";
    if (answers_in_flight() > 0) return "an answer is in flight through this machine";
    pthread_mutex_lock(&g_pull.mu);
    const bool pulling = g_pull.active, app = g_pull.app;
    pthread_mutex_unlock(&g_pull.mu);
    if (pulling) return app ? "a newer build is arriving" : "a model is arriving";
    pthread_mutex_lock(&g_dl.mu);
    const bool downloading = g_dl.active;
    pthread_mutex_unlock(&g_dl.mu);
    if (downloading) return "a model is downloading";
    if (sends_in_flight() > 0) return "a transfer to another machine is under way";
    return NULL;
}

bool machine_is_idle(void) {
    pull_staged_follow_disk();
    if (machine_holds_install()) return false;
    pthread_mutex_lock(&g_pull.mu);
    const bool staged = g_pull.staged;
    pthread_mutex_unlock(&g_pull.mu);
    return !staged;
}

static bool shard_name_matches(const char *name, const char *stem, size_t stem_len) {
    if (strncmp(name, stem, stem_len) != 0 || name[stem_len] != '-') return false;
    const char *p = name + stem_len + 1;
    for (int i = 0; i < 5; i++) if (!isdigit((unsigned char)p[i])) return false;
    if (strncmp(p + 5, "-of-", 4) != 0) return false;
    for (int i = 9; i < 14; i++) if (!isdigit((unsigned char)p[i])) return false;
    return strcmp(p + 14, ".gguf") == 0 || strcmp(p + 14, ".gguf.part") == 0;
}

static long long model_file_or_parts_bytes(const char *rel) {
    if (!rel || !rel[0]) return 0;
    char path[MAX_PATH_LEN];
    path_join(path, sizeof(path), g_cfg.models_dir, rel);
    struct stat st;
    if (stat(path, &st) == 0 && S_ISREG(st.st_mode)) return st.st_size;
    static const char *const suffixes[] = {".part", ".part1", ".part2", ".assembling", ".partial", NULL};
    long long sum = 0;
    for (int s = 0; suffixes[s]; s++) {
        snprintf(path, sizeof(path), "%s/%s%s", g_cfg.models_dir, rel, suffixes[s]);
        if (stat(path, &st) == 0 && S_ISREG(st.st_mode)) sum += st.st_size;
    }
    const size_t rlen = strlen(rel);
    if (!strchr(rel, '/') && rlen > 5 && strcmp(rel + rlen - 5, ".gguf") == 0) {
        const size_t stem_len = rlen - 5;
        DIR *d = opendir(g_cfg.models_dir);
        if (d) {
            struct dirent *de;
            while ((de = readdir(d)) != NULL) {
                if (!shard_name_matches(de->d_name, rel, stem_len)) continue;
                snprintf(path, sizeof(path), "%s/%s", g_cfg.models_dir, de->d_name);
                if (stat(path, &st) == 0 && S_ISREG(st.st_mode)) sum += st.st_size;
            }
            closedir(d);
        }
    }
    return sum;
}

long long partial_file_bytes(const catalog_item *it) {
    if (!it || !it->model[0]) return 0;
    return model_file_or_parts_bytes(it->model);
}

long long download_package_bytes(const catalog_item *items, int count, const catalog_item *it, long long *total_out) {
    if (!it) {
        if (total_out) *total_out = 0;
        return 0;
    }
    long long total = human_bytes(it->size);
    long long sum = model_file_or_parts_bytes(it->model);
    char extras[8192];
    snprintf(extras, sizeof(extras), "%s", it->extras);
    char *save = NULL;
    for (char *f = strtok_r(extras, " ", &save); f; f = strtok_r(NULL, " ", &save))
        sum += model_file_or_parts_bytes(f);
    const package_meta *meta = package_for(it->id);
    if (meta && items && count > 0) {
        const catalog_item *beside[2] = {
            meta->companion[0] ? catalog_find(items, count, meta->companion) : NULL,
            meta->support[0] ? catalog_find(items, count, meta->support) : NULL,
        };
        for (int p = 0; p < 2; p++) {
            if (!beside[p] || catalog_has_extra(it, beside[p]->model)) continue;
            if (total > 0) total += human_bytes(beside[p]->size);
            sum += model_file_or_parts_bytes(beside[p]->model);
        }
    }
    if (total_out) *total_out = total;
    return sum;
}

long long process_phys_footprint(pid_t pid) {
    if (pid <= 0) return 0;
    struct rusage_info_v2 info;
    memset(&info, 0, sizeof(info));
    if (proc_pid_rusage(pid, RUSAGE_INFO_V2, (rusage_info_t *)&info) != 0) return 0;
    return (long long)info.ri_phys_footprint;
}

double metrics_worker_quiet_limit_locked(void) {
    return g_metrics.worker_decoding ? 5.0 : 600.0;
}

static void *pump_child(void *arg) {
    const engine_output output = *(engine_output *)arg;
    free(arg);
    const int fd = output.fd;
    char line[4096];
    size_t used = 0;
    char chunk[1024];
    for (;;) {
        ssize_t n = read(fd, chunk, sizeof(chunk));
        if (n <= 0) break;
        for (ssize_t i = 0; i < n; i++) {
            if (chunk[i] == '\n' || used + 1 >= sizeof(line)) {
                line[used] = '\0';
                if (used) {
                    g_engine_line_at = now_sec();
                    log_line("%s", line);
                    pthread_mutex_lock(&g_engine_line_mu);
                    snprintf(g_engine_last_line, sizeof(g_engine_last_line), "%s", line);
                    pthread_mutex_unlock(&g_engine_line_mu);
                }
                used = 0;
            } else {
                line[used++] = chunk[i];
            }
        }
    }
    if (used) {
        line[used] = '\0';
        g_engine_line_at = now_sec();
        log_line("%s", line);
        pthread_mutex_lock(&g_engine_line_mu);
        snprintf(g_engine_last_line, sizeof(g_engine_last_line), "%s", line);
        pthread_mutex_unlock(&g_engine_line_mu);
    }
    metrics_engine_gone(output.session);
    close(fd);
    return NULL;
}

bool child_serving(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    struct timeval tv = {0, 300000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    bool serving = false;
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
        static const char req[] = "GET /v1/models HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n";
        if (send(fd, req, sizeof(req) - 1, 0) > 0) {
            char head[64];
            ssize_t n = recv(fd, head, sizeof(head) - 1, 0);
            if (n > 0) {
                head[n] = '\0';
                serving = strncmp(head, "HTTP/1.1 200", 12) == 0 ||
                          strncmp(head, "HTTP/1.0 200", 12) == 0;
            }
        }
    }
    close(fd);
    return serving;
}

void stopped_run_info_capture(int slot, stopped_run_info *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    const bool extra = slot > 0 && slot <= EXTRA_RANK_MAX;
    snprintf(out->model_id, sizeof(out->model_id), "%s", g_instance.model_id);
    snprintf(out->layers, sizeof(out->layers), "%s",
             extra ? g_extra[slot - 1].layers : g_instance.layers);
    snprintf(out->role, sizeof(out->role), "%s", slot > 0 ? "worker" : g_instance.role);
    out->ctx = g_instance.ctx;
    out->tensor = extra ? !g_extra[slot - 1].layers[0] : g_instance.tensor_parallel;
    out->streamed = strstr(g_instance.ran_with, "SSD streaming") != NULL;
}

void model_stopped_sentence(run_state was, int slot, int code, const stopped_run_info *info,
                            char *out, size_t cap) {
    double need = 0.0, room = 0.0;
    char engine[32] = "";
    pthread_mutex_lock(&g_engine_status_mu);
    if (slot >= 0 && slot < 1 + EXTRA_RANK_MAX) {
        need = g_engine_status[slot].refused_needs_gib;
        room = g_engine_status[slot].refused_allows_gib;
        snprintf(engine, sizeof engine, "%s", g_engine_status[slot].state);
    }
    pthread_mutex_unlock(&g_engine_status_mu);
    if (need > 0.0 && room > 0.0 && info) {
        plan_engine_refused_sentence(info->model_id, info->layers, info->role, (double)info->ctx,
                                     info->tensor, info->streamed, need, room, out, cap);
        return;
    }
    const char *phase = was == RUN_STARTING ? "loading" : was == RUN_READY ? "serving" : NULL;
    if (!phase) {
        snprintf(out, cap, "The model stopped.");
        return;
    }
    const char *last = engine[0] ? engine : "nothing";
    if (code >= 128)
        snprintf(out, cap, "The model stopped while %s; its engine last said %s, and it was killed by signal %d.",
                 phase, last, code - 128);
    else if (code > 0)
        snprintf(out, cap, "The model stopped while %s; its engine last said %s, and it exited %d.",
                 phase, last, code);
    else
        snprintf(out, cap, "The model stopped while %s; its engine last said %s.", phase, last);
}

static void *watch_child(void *arg) {
    const pid_t pid = (pid_t)(intptr_t)arg;
    int status = 0;
    for (;;) {
        if (waitpid(pid, &status, 0) == pid) break;
        if (errno != EINTR) return NULL;
    }
    pthread_mutex_lock(&g_instance_mu);
    const bool current = g_child_pid == pid;
    const bool deliberate = g_instance.state == RUN_OFF ||
                            g_instance.state == RUN_STOPPING;
    const bool had_served = g_instance.state == RUN_READY;
    const run_state was = g_instance.state;
    char run_id[sizeof(g_instance.run_id)] = "";
    snprintf(run_id, sizeof(run_id), "%s", g_instance.run_id);
    if (current && !deliberate) {
        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
        stopped_run_info info = {0};
        stopped_run_info_capture(0, &info);
        g_child_pid = 0;
        g_instance.pid = 0;
        g_instance.port = 0;
        g_instance.last_uptime = g_instance.started_at > 0
            ? now_sec() - g_instance.started_at : 0.0;
        g_instance.started_at = 0;
        if (g_child_pid_path[0]) unlink(g_child_pid_path);
        pthread_mutex_unlock(&g_instance_mu);
        usleep(200000);
        if (run_id[0] && code == 0 && engine_status_leader_finished(0)) {
            if (stop_model_run(run_id, "the leader finished")) {
                log_line("the model stopped: the leader finished");
            }
            return NULL;
        }
        char said[sizeof(g_instance.last_error)] = "";
        pthread_mutex_lock(&g_engine_line_mu);
        snprintf(said, sizeof(said), "%s", g_engine_last_line);
        pthread_mutex_unlock(&g_engine_line_mu);
        char stopped_err[sizeof(g_instance.last_error)] = "";
        model_stopped_sentence(was, 0, code, &info, stopped_err, sizeof(stopped_err));
        pthread_mutex_lock(&g_instance_mu);
        const bool overtaken = g_instance.state == RUN_OFF ||
                               g_instance.state == RUN_STOPPING ||
                               g_child_pid != 0 ||
                               strcmp(g_instance.run_id, run_id) != 0;
        if (!overtaken) {
            snprintf(g_instance.last_error, sizeof(g_instance.last_error), "%s", stopped_err);
            run_move(RUN_FAILED);
            instance_clear_wait();
            g_expected.count = 0;
            g_tp_workers.count = 0;
        }
        pthread_mutex_unlock(&g_instance_mu);
        if (!overtaken)
            log_line("the engine exited with code %d%s%s", code,
                     said[0] ? ": " : "", said);
        if (!overtaken && had_served) reload_arm();
        if (!overtaken) extra_ranks_stop();
        return NULL;
    }
    pthread_mutex_unlock(&g_instance_mu);
    return NULL;
}

static void start_workers(buf *b, const placement *pl, const char *run_id, const char *model_path,
                          const char *ctx, bool streamed, bool helper_streams,
                          bool respect_load_hold, bool require_rank_guard, bool allow_topup,
                          char *refused, size_t refused_cap) {
    refused[0] = '\0';
    if (!pl->worker_count) return;
    const unsigned long stop_epoch = transfer_epoch();
    const int stream_sessions = streamed ? atoi(pl->sessions_asked) : 0;
    int group_port = 9911;
    if (pl->listen[0]) {
        const char *sp = strrchr(pl->listen, ' ');
        if (sp && atoi(sp + 1) > 0) group_port = atoi(sp + 1);
    }
    int tp_world = atoi(pl->tp_workers);
    if (tp_world < 2) {
        tp_world = 1;
        for (int i = 0; i < pl->worker_count; i++) tp_world += pl->workers[i].tensor;
        if (tp_world < 2) tp_world = 2;
    }
    int tp_seat = 0, stage_here = 0;
    char *leader_plan = failover_leader_entry_raw(run_id);
    buf_puts(b, ",\"workers\":[");
    bool first = true;
    for (int i = 0; i < pl->worker_count && !refused[0]; i++) {
        const placement_worker *part = &pl->workers[i];
        char host[128], ip[128];
        snprintf(host, sizeof(host), "%s", part->host);
        int port = part->port;
        worker_rehome(host, &port, part->node);
        if (strcmp(host, part->host) == 0 && port == part->port && part->address[0])
            snprintf(ip, sizeof(ip), "%s", part->address);
        else if (!peer_ip(host, port, ip, sizeof(ip)))
            snprintf(ip, sizeof(ip), "%s", host);
        const char *id = part->model_id, *role = part->role, *layers = part->layers;
        const char *listen = part->listen, *transport = part->transport;
        const int ranks_here = part->ranks_here;
        const int pin = atoi(part->ceiling_permille);
        const bool tensor = part->tensor;
        char coord[256];
        snprintf(coord, sizeof(coord), "%s", part->coordinator);
        int seat = 0;
        if (tensor && strcmp(role, "coordinator") != 0 && tp_seat + 1 < tp_world) seat = ++tp_seat;
        const bool worker_streams = streamed && (!part->helper || helper_streams);

        if (!first) buf_putc_write(b, ',');
        first = false;
        buf_puts(b, "{\"host\":");
        json_escape(b, host);
        buf_printf(b, ",\"port\":%d", port);
        if (!host[0] || port <= 0) {
            buf_puts(b, ",\"ok\":false,\"detail\":\"no address\"}");
            log_line("launch: skipped machine with no address");
            if (!refused[0])
                snprintf(refused, refused_cap, "A machine of the run was named with no address, so its part was "
                         "not started");
            continue;
        }
        char gone[sizeof(g_instance.last_error)] = "";
        pthread_mutex_lock(&g_instance_mu);
        if (run_id[0] && strcmp(g_instance.run_id, run_id) != 0)
            snprintf(gone, sizeof(gone), "%s", g_instance.last_error[0] ? g_instance.last_error :
                     "The run was stopped.");
        else if (run_id[0] && g_instance.state == RUN_FAILED)
            snprintf(gone, sizeof(gone), "%s", g_instance.last_error[0] ? g_instance.last_error :
                     "The model stopped.");
        else if (run_id[0] && (g_instance.state == RUN_STOPPING || g_instance.state == RUN_OFF))
            snprintf(gone, sizeof(gone), "The run was stopped.");
        pthread_mutex_unlock(&g_instance_mu);
        if (gone[0]) {
            buf_puts(b, ",\"ok\":false,\"detail\":\"The run had already stopped, so this machine was not asked\"}");
            log_line("launch: skipping %s:%d for %s (local engine stopped first: %s)",
                     host, port, id[0] ? id : "model", gone);
            continue;
        }
        if (seat && part->local) {
            char coord_local[64], why[256] = "";
            placement extra_pl = {0};
            if (pl->tp_engram_masks[0]) {
                const char *at = pl->tp_engram_masks;
                for (int r = 0; r < seat && *at; r++) {
                    const char *comma = strchr(at, ',');
                    at = comma ? comma + 1 : "";
                }
                if (*at >= '0' && *at <= '3')
                    snprintf(extra_pl.tp_engram_mask, sizeof(extra_pl.tp_engram_mask), "%c", *at);
            }
            snprintf(coord_local, sizeof(coord_local), "127.0.0.1 %d", group_port);
            const int st = extra_rank_launch(id, model_path, seat, tp_world, "", "", coord_local, transport,
                                             pl->tp_shares, pl->tp_dense, pl->tp_pf, pl->tp_pf_dense,
                                             pl->tp_pf_rows, pl->tp_windows, pl->tp_follow, pl->tp_decode_leader,
                                             pl->tp_rows_home, pl->tp_tcp_fallback, run_id, ctx, true, worker_streams,
                                             ranks_here, pin, stream_sessions, 0,
                                             extra_pl.tp_engram_mask[0] ? &extra_pl : NULL, NULL, NULL,
                                             respect_load_hold ? &stop_epoch : NULL, respect_load_hold, NULL, why, sizeof(why));
            log_line("launch: local rank %d: %s", seat,
                     st == 202 ? "started" : why);
            buf_printf(b, ",\"status\":%d,\"ok\":%s,\"local\":true", st, st == 202 ? "true" : "false");
            if (st != 202) {
                buf_puts(b, ",\"detail\":");
                json_escape(b, why);
                if (!refused[0]) snprintf(refused, refused_cap, "This machine's rank %d did not start: %s", seat, why);
            }
            buf_puts(b, "}");
            continue;
        }
        if (!tensor && strcmp(role, "coordinator") != 0 && !part->helper && part->local) {
            char coord_local[64], why[256] = "";
            snprintf(coord_local, sizeof(coord_local), "127.0.0.1 %d", group_port);
            const int st = extra_rank_launch(id, model_path, ++stage_here, 0, layers, listen, coord_local, transport,
                                             "", "", "", "", "", "", false, false, false, false, run_id, ctx,
                                             true, worker_streams, ranks_here, pin, stream_sessions, 0,
                                             NULL, NULL, NULL, respect_load_hold ? &stop_epoch : NULL,
                                             respect_load_hold, NULL, why, sizeof(why));
            log_line("launch: local stage (layers %s): %s", layers,
                     st == 202 ? "started" : why);
            buf_printf(b, ",\"status\":%d,\"ok\":%s,\"local\":true", st, st == 202 ? "true" : "false");
            if (st != 202) {
                buf_puts(b, ",\"detail\":");
                json_escape(b, why);
                if (!refused[0])
                    snprintf(refused, refused_cap, "This machine's stage at layers %s did not start: %s", layers, why);
            }
            buf_puts(b, "}");
            continue;
        }
        if (!coord[0] && strcmp(role, "coordinator") != 0) {
            char me[128] = "";
            if (!local_peer_name(me, sizeof(me)))
                local_addr_for(ip, port, me, sizeof(me));
            char addrs[8][64];
            int naddrs = 0;
            peer_route r;
            if (me[0] && (peer_route_now(host, port, NULL, &r) ||
                          peer_route_now(ip, port, NULL, &r)) && r.mine[0]) {
                char via_port[64] = "", said[200];
                const char *via = r.ifname;
                hardware_port_name(via, via_port, sizeof(via_port));
                route_describe(&r, said, sizeof(said));
                log_line("launch: fastest route to %s is %s (dialing %s first)",
                         host, said, r.mine);
                snprintf(addrs[naddrs++], sizeof(addrs[0]), "%s", r.mine);
                pthread_mutex_lock(&g_instance_mu);
                if (!tensor && g_pipe_link.count < EXPECTED_WORKERS_MAX) {
                    const int n = g_pipe_link.count++;
                    snprintf(g_pipe_link.peer_host[n], sizeof(g_pipe_link.peer_host[n]), "%s", host);
                    snprintf(g_pipe_link.via[n], sizeof(g_pipe_link.via[n]), "%s", via);
                    snprintf(g_pipe_link.port[n], sizeof(g_pipe_link.port[n]), "%s",
                             via_port[0] ? via_port : via);
                }
                pthread_mutex_unlock(&g_instance_mu);
            }
            if (!host_is_local(ip)) {
                char locals[8][64];
                const int nl = local_ipv4_list(locals, 8);
                for (int k = 0; k < nl && naddrs < 7; k++) {
                    bool dup = me[0] && strcmp(locals[k], me) == 0;
                    for (int j = 0; j < naddrs && !dup; j++) dup = strcmp(addrs[j], locals[k]) == 0;
                    if (!dup) snprintf(addrs[naddrs++], sizeof(addrs[0]), "%s", locals[k]);
                }
            }
            char list[224] = "";
            for (int k = 0; k < naddrs; k++) {
                const size_t used = strlen(list);
                if (used + strlen(addrs[k]) + 2 >= sizeof(list)) break;
                snprintf(list + used, sizeof(list) - used, "%s%s", used ? "," : "", addrs[k]);
            }
            if (me[0]) {
                const size_t used = strlen(list);
                if (used + strlen(me) + 2 < sizeof(list))
                    snprintf(list + used, sizeof(list) - used, "%s%s", used ? "," : "", me);
                else if (!used)
                    snprintf(list, sizeof(list), "%s", me);
            }
            if (list[0]) snprintf(coord, sizeof(coord), "%s %d", list, group_port);
        }
        buf full = {0};
        buf_puts(&full, "{\"modelId\":");
        json_escape(&full, id);
        buf_puts(&full, ",\"role\":");
        json_escape(&full, role);
        buf_puts(&full, ",\"layers\":");
        json_escape(&full, layers);
        buf_puts(&full, ",\"listen\":");
        json_escape(&full, listen);
        buf_puts(&full, ",\"coordinator\":");
        json_escape(&full, coord);
        buf_puts(&full, ",\"transport\":");
        json_escape(&full, transport);
        buf_puts(&full, tensor ? ",\"tensorParallel\":true" : "");
        if (!tensor && ranks_here > 1)
            buf_printf(&full, ",\"ranksHere\":\"%d\"", ranks_here);
        if (pin > 0) buf_printf(&full, ",\"ceilingPermille\":\"%d\"", pin);
        if (seat) {
            buf_printf(&full, ",\"tpWorkers\":\"%d\",\"tpRank\":\"%d\",\"ranksHere\":\"%d\"",
                       tp_world, seat, ranks_here);
            if (pl->tp_shares[0]) {
                buf_puts(&full, ",\"tpShares\":");
                json_escape(&full, pl->tp_shares);
            }
            if (pl->tp_pf[0]) {
                buf_puts(&full, ",\"tpPrefillShares\":");
                json_escape(&full, pl->tp_pf);
            }
            if (pl->tp_pf_dense[0]) {
                buf_puts(&full, ",\"tpPrefillDenseShares\":");
                json_escape(&full, pl->tp_pf_dense);
            }
            if (pl->tp_pf_rows[0]) {
                buf_puts(&full, ",\"tpPrefillRowsShares\":");
                json_escape(&full, pl->tp_pf_rows);
            }
            if (pl->tp_windows[0]) {
                buf_puts(&full, ",\"tpWindows\":");
                json_escape(&full, pl->tp_windows);
            }
            if (pl->tp_engram_masks[0]) {
                const char *at = pl->tp_engram_masks;
                for (int r = 0; r < seat && *at; r++) {
                    const char *comma = strchr(at, ',');
                    at = comma ? comma + 1 : "";
                }
                if (*at >= '0' && *at <= '3')
                    buf_printf(&full, ",\"tpEngramLocalMask\":\"%c\"", *at);
            }
            if (pl->tp_follow) buf_puts(&full, ",\"tpFollow\":true");
            if (pl->tp_decode_leader) buf_puts(&full, ",\"tpDecodeLeader\":true");
            if (pl->tp_rows_home) buf_puts(&full, ",\"tpRowsHome\":true");
            if (pl->tp_tcp_fallback) buf_puts(&full, ",\"tpTcpFallback\":true");
            if (pl->tp_shared_world) buf_puts(&full, ",\"tpSharedWorld\":true");
            if (pl->tp_named) buf_puts(&full, ",\"tpNamed\":true");
            if (pl->tp_dense[0]) {
                buf_puts(&full, ",\"tpDenseShares\":");
                json_escape(&full, pl->tp_dense);
            }
        }
        if (run_id[0]) {
            buf_puts(&full, ",\"runId\":");
            json_escape(&full, run_id);
        }
        if (pl->bench[0]) {
            buf_puts(&full, ",\"benchmark\":");
            json_escape(&full, pl->bench);
        }
        buf_puts(&full, ",\"ctx\":");
        json_escape(&full, ctx);
        if (pl->ngram_tables[0])
            buf_printf(&full, ",\"ngramTables\":\"%s\"", pl->ngram_tables);
        if (worker_streams && stream_sessions > 0) {
            buf_printf(&full, ",\"batchedSessions\":%d", stream_sessions);
        } else {
            if (atoi(pl->sessions_asked) > 0)
                buf_printf(&full, ",\"batchedSessions\":%d", atoi(pl->sessions_asked));
            if (atoi(pl->sessions_fit) > 0)
                buf_printf(&full, ",\"sessionsFit\":%d", atoi(pl->sessions_fit));
        }
        buf_puts(&full, worker_streams ? ",\"ssdStreaming\":true" : ",\"ssdStreaming\":false");
        if (run_id[0] && coord[0] && strcmp(role, "coordinator") != 0) {
            char hosts[256];
            snprintf(hosts, sizeof(hosts), "%s", coord);
            char *sp = strrchr(hosts, ' ');
            if (sp) *sp = '\0';
            buf_puts(&full, ",\"leaderWatch\":{\"hosts\":");
            json_escape(&full, hosts);
            buf_printf(&full, ",\"port\":%d,\"node\":", g_cfg.port);
            json_escape(&full, g_node.node_id);
            buf_puts(&full, ",\"name\":");
            json_escape(&full, g_node.friendly_name[0] ? g_node.friendly_name : g_node.node_id);
            buf_puts(&full, "}");
            if (leader_plan) {
                buf_puts(&full, ",\"failover\":[");
                buf_puts(&full, leader_plan);
                buf_puts(&full, "]");
            }
        }
        {
            buf section = {0};
            registry_sync_section(&section, id);
            if (section.len) {
                buf_puts(&full, ",\"entry\":");
                json_escape(&full, section.ptr);
            }
            buf_free(&section);
        }
        bool guarded_rank = false;
        char legacy_loopback[INET_ADDRSTRLEN] = "";
        if (respect_load_hold && peer_auto_rank_allowed(ip, port, require_rank_guard, &guarded_rank,
                                                      legacy_loopback, refused, refused_cap) &&
            transfer_epoch() != stop_epoch)
            snprintf(refused, refused_cap, "The run was stopped before its next part could start.");
        if (guarded_rank) buf_puts(&full, ",\"automaticRank\":true");
        buf_puts(&full, "}");
        buf reply = {0};
        int status = 409;
        if (!refused[0] && transfer_epoch() != stop_epoch)
            snprintf(refused, refused_cap, "The run was stopped before its next part could start.");
        if (!refused[0]) {
            log_line("launch: asking %s:%d to run %s as %s (%s)", host, port, id, role, layers);
            status = legacy_loopback[0] ? peer_post_loopback_instance(legacy_loopback, port, full.ptr ? full.ptr : "", &reply) :
                peer_post(ip, port, "/instance", full.ptr ? full.ptr : "", &reply);
        }
        log_line("launch: %s:%d returned HTTP %d%s", host, port, status,
                 status == 202 ? " (started)" : " (not started)");
        buf_printf(b, ",\"status\":%d,\"ok\":%s", status, status == 202 ? "true" : "false");
        bool coming = status == 202 || status <= 0;
        if (status <= 0)
            log_line("launch: %s:%d timed out responding; watching it as starting",
                     host, port);
        if (!legacy_loopback[0] &&
            (status == 404 || (status == 422 && json_top_bool(reply.ptr, "missingMain") == 1) ||
             (status == 409 && json_top_bool(reply.ptr, "mainPreparing") == 1))) {
            const bool companion_only = json_top_value(reply.ptr, "missingCompanions", NULL) != NULL;
            const bool pipe_stream_slice = worker_streams && !tensor &&
                strcmp(role, "worker") == 0 && layers[0] && strcmp(layers, "0:output") != 0;
            const bool whole_main = (worker_streams && !pipe_stream_slice) ||
                (launch_refusal_proven(reply.ptr) && json_top_bool(reply.ptr, "wholeMain") == 1);
            const bool slice = role_is_slice(role) && !companion_only && !whole_main;
            if (tensor && slice)
                log_line("launch: %s:%d missing %s; sending tensor share as a slice",
                         host, port, id);
            coming = send_model_then_start(b, host, port, ip, id, model_path,
                                           full.ptr ? full.ptr : "", reply.ptr, slice, allow_topup, stop_epoch, refused, refused_cap);
        } else if (status != 202) {
            buf_puts(b, ",\"detail\":\"that machine did not start it\"");
        }
        if (!coming && !refused[0]) worker_refusal(host, port, status, reply.ptr, refused, refused_cap);
        buf_puts(b, "}");
        buf_free(&reply);
        buf_free(&full);
    }
    buf_puts(b, "]");
    free(leader_plan);
}

static void launch_claim_keep(launch_claim *was) {
    was->state = g_instance.state;
    memcpy(was->run_id, g_instance.run_id, sizeof(was->run_id));
    memcpy(was->bench_id, g_instance.bench_id, sizeof(was->bench_id));
    memcpy(was->model_id, g_instance.model_id, sizeof(was->model_id));
    memcpy(was->last_error, g_instance.last_error, sizeof(was->last_error));
    memcpy(was->lost_machine, g_instance.lost_machine, sizeof(was->lost_machine));
    memcpy(was->stopped_run, g_instance.stopped_run, sizeof(was->stopped_run));
    memcpy(was->failover_lost, g_instance.failover_lost, sizeof(was->failover_lost));
}

static void launch_begin_locked(const char *run_id, const char *model_id, const placement *pl) {
    run_move(RUN_STARTING);
    snprintf(g_instance.run_id, sizeof(g_instance.run_id), "%s", run_id);
    snprintf(g_instance.bench_id, sizeof(g_instance.bench_id), "%s", pl ? pl->bench : "");
    snprintf(g_instance.model_id, sizeof(g_instance.model_id), "%s", model_id ? model_id : "");
    g_instance.last_error[0] = '\0';
    g_instance.lost_machine[0] = '\0';
    g_instance.stopped_run[0] = '\0';
    g_instance.stopped_reason[0] = '\0';
    g_instance.watches_name[0] = '\0';
    g_instance.watches_hosts[0] = '\0';
    g_instance.watches_port = 0;
    g_instance.failover_lost[0] = '\0';
    g_instance.failover_said[0] = '\0';
}

void launch_reserve_companions_locked(launch_settings_snapshot *expected, const placement *pl, const char *failover) {
    new_run_id(expected->reserved_run, sizeof(expected->reserved_run));
    launch_begin_locked(expected->reserved_run, expected->id, pl);
    g_instance.port = 0;
    g_instance.pid = 0;
    g_instance.started_at = 0;
    snprintf(g_instance.role, sizeof(g_instance.role), "%s", pl->role);
    snprintf(g_instance.layers, sizeof(g_instance.layers), "%s", pl->layers);
    instance_clear_wait();
    snprintf(g_instance.wait_label, sizeof(g_instance.wait_label), "Waiting for the required companion files");
    if (failover) {
        json_top_field(failover, "lost", g_instance.failover_lost, sizeof(g_instance.failover_lost));
        json_top_field(failover, "said", g_instance.failover_said, sizeof(g_instance.failover_said));
    }
}

static void launch_give_back(const launch_claim *was, const char *run) {
    pthread_mutex_lock(&g_instance_mu);
    if (g_child_pid == 0) {
        if (g_instance.state == RUN_STARTING && strcmp(g_instance.run_id, run) == 0) {
            run_move(was->state);
            memcpy(g_instance.run_id, was->run_id, sizeof(was->run_id));
            memcpy(g_instance.bench_id, was->bench_id, sizeof(was->bench_id));
            memcpy(g_instance.model_id, was->model_id, sizeof(was->model_id));
            memcpy(g_instance.last_error, was->last_error, sizeof(was->last_error));
            memcpy(g_instance.lost_machine, was->lost_machine, sizeof(was->lost_machine));
            memcpy(g_instance.stopped_run, was->stopped_run, sizeof(was->stopped_run));
            memcpy(g_instance.failover_lost, was->failover_lost, sizeof(was->failover_lost));
            g_instance.port = 0;
            g_instance.pid = 0;
        }
    }
    pthread_mutex_unlock(&g_instance_mu);
}

char **engine_envp_build(const char **set_names, const char **set_values, int set_n) {
    extern char **environ;
    const char *def_names[4], *def_values[4];
    const int def_n = engine_child_environment(def_names, def_values, 4);
    int have = 0;
    while (environ && environ[have]) have++;
    char **envp = calloc((size_t)(have + def_n + set_n + 1), sizeof(char *));
    if (!envp) return NULL;
    int k = 0;
    for (int i = 0; i < have; i++) {
        if (!strncmp(environ[i], "DS4_RESTORE_DIAG_RUN_ID=", sizeof("DS4_RESTORE_DIAG_RUN_ID=") - 1) ||
            !strncmp(environ[i], "DS4_RESTORE_DIAG_DIR=", sizeof("DS4_RESTORE_DIAG_DIR=") - 1) ||
            !strncmp(environ[i], "DS4_RESTORE_DIAG_PARENT_PID=", sizeof("DS4_RESTORE_DIAG_PARENT_PID=") - 1)) continue;
        bool replaced = false;
        for (int j = 0; j < set_n && !replaced; j++) {
            const size_t len = strlen(set_names[j]);
            replaced = !strncmp(environ[i], set_names[j], len) && environ[i][len] == '=';
        }
        if (!replaced) {
            envp[k] = strdup(environ[i]);
            if (!envp[k++]) goto failed;
        }
    }
    for (int d = 0; d < def_n; d++) {
        bool present = getenv(def_names[d]) != NULL;
        for (int j = 0; j < set_n && !present; j++) present = !strcmp(set_names[j], def_names[d]);
        if (present) continue;
        char *pair = NULL;
        if (asprintf(&pair, "%s=%s", def_names[d], def_values[d]) < 0) goto failed;
        envp[k++] = pair;
    }
    for (int j = 0; j < set_n; j++) {
        char *pair = NULL;
        if (!set_values[j]) continue;
        if (asprintf(&pair, "%s=%s", set_names[j], set_values[j]) < 0) goto failed;
        envp[k++] = pair;
    }
    envp[k] = NULL;
    return envp;
failed:
    engine_envp_free(envp);
    return NULL;
}

void engine_envp_free(char **envp) {
    if (!envp) return;
    for (int i = 0; envp[i]; i++) free(envp[i]);
    free(envp);
}

static _Noreturn void engine_execve(const char *program, argv_list *cmd, char **envp);

_Noreturn void engine_exec_child(const char *program, argv_list *cmd, char **envp,
                                 int output_fd, int status_fd) {
    setsid();
    if (g_cfg.chdir_to[0]) chdir(g_cfg.chdir_to);
    dup2(output_fd, STDOUT_FILENO);
    dup2(output_fd, STDERR_FILENO);
    if (status_fd >= 0) {
        if (status_fd != 3) dup2(status_fd, 3);
        else (void)fcntl(status_fd, F_SETFD, 0);
        close_extra_fds_except(3);
    } else {
        close_extra_fds();
    }
    engine_execve(program, cmd, envp);
}

_Noreturn void engine_exec_proof_child(const char *program, argv_list *cmd, char **envp,
                                       int output_fd, int status_fd, const int weights[2]) {
    const int source[] = {status_fd, weights[0], weights[1]};
    int mapped[3];
    for (int i = 0; i < 3; i++) {
        mapped[i] = fcntl(source[i], F_DUPFD_CLOEXEC, 6);
        if (mapped[i] < 0) _exit(125);
    }
    setsid();
    if (g_cfg.chdir_to[0]) chdir(g_cfg.chdir_to);
    if (dup2(output_fd, STDOUT_FILENO) < 0 || dup2(output_fd, STDERR_FILENO) < 0) _exit(125);
    for (int i = 0; i < 3; i++) if (dup2(mapped[i], i + 3) < 0) _exit(125);
    const int max = getdtablesize();
    for (int fd = 6; fd < max; fd++) close(fd);
    engine_execve(program, cmd, envp);
}

static _Noreturn void engine_execve(const char *program, argv_list *cmd, char **envp) {
    cmd->word[cmd->count] = NULL;
    execve(program, cmd->word, envp);
    if (errno == ENOEXEC) {
        char *fallback[ARGV_MAX + 2];
        fallback[0] = (char *)"/bin/sh";
        fallback[1] = (char *)program;
        for (int i = 1; i < cmd->count; i++) fallback[i + 1] = cmd->word[i];
        fallback[cmd->count + 1] = NULL;
        execve("/bin/sh", fallback, envp);
    }
    _exit(127);
}

static void extra_label(int slot, char *out, size_t cap) {
    if (g_extra[slot].layers[0]) snprintf(out, cap, "the stage at layers %s", g_extra[slot].layers);
    else snprintf(out, cap, "rank %d", g_extra[slot].seat);
}

static void *pump_extra(void *arg) {
    extra_pump_arg a = *(extra_pump_arg *)arg;
    free(arg);
    char line[4096];
    size_t used = 0;
    char chunk[1024];
    for (;;) {
        ssize_t n = read(a.fd, chunk, sizeof(chunk));
        if (n <= 0) break;
        for (ssize_t i = 0; i < n; i++) {
            if (chunk[i] == '\n' || used + 1 >= sizeof(line)) {
                line[used] = '\0';
                if (used) {
                    pthread_mutex_lock(&g_instance_mu);
                    char who[96];
                    extra_label(a.slot, who, sizeof(who));
                    snprintf(g_extra[a.slot].last_error, sizeof(g_extra[a.slot].last_error), "%s", line);
                    pthread_mutex_unlock(&g_instance_mu);
                    log_line("%s: %s", who, line);
                }
                used = 0;
            } else {
                line[used++] = chunk[i];
            }
        }
    }
    close(a.fd);
    return NULL;
}

static void *watch_extra(void *arg) {
    const int slot = (int)(intptr_t)arg;
    pid_t pid;
    pthread_mutex_lock(&g_instance_mu);
    pid = g_extra[slot].pid;
    pthread_mutex_unlock(&g_instance_mu);
    int status = 0;
    for (;;) {
        if (waitpid(pid, &status, 0) == pid) break;
        if (errno != EINTR) return NULL;
    }
    pthread_mutex_lock(&g_instance_mu);
    const bool current = g_extra[slot].pid == pid;
    const bool deliberate = g_instance.state == RUN_OFF ||
                            g_instance.state == RUN_STOPPING ||
                            g_extra[slot].state == RUN_OFF;
    char run[48], reason[400] = "", who[96];
    snprintf(run, sizeof(run), "%s", g_extra[slot].run_id);
    extra_label(slot, who, sizeof(who));
    if (current) g_extra[slot].pid = 0;
    if (current && !deliberate) {
        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
        const run_state was = g_extra[slot].state;
        stopped_run_info info = {0};
        stopped_run_info_capture(1 + slot, &info);
        pthread_mutex_unlock(&g_instance_mu);
        usleep(200000);
        if (run[0] && code == 0 && engine_status_leader_finished(1 + slot)) {
            pthread_mutex_lock(&g_instance_mu);
            if (strcmp(g_extra[slot].run_id, run) == 0 && g_extra[slot].pid == 0 &&
                g_extra[slot].state != RUN_OFF)
                g_extra[slot].state = RUN_OFF;
            pthread_mutex_unlock(&g_instance_mu);
            extra_pids_write();
            if (stop_model_run(run, "the leader finished")) {
                log_line("the model stopped: the leader finished");
            }
            return NULL;
        }
        char stopped_err[sizeof(g_extra[slot].last_error)] = "";
        model_stopped_sentence(was, 1 + slot, code, &info, stopped_err, sizeof(stopped_err));
        pthread_mutex_lock(&g_instance_mu);
        const bool overtaken = g_instance.state == RUN_OFF ||
                               g_instance.state == RUN_STOPPING ||
                               g_extra[slot].state == RUN_OFF ||
                               strcmp(g_extra[slot].run_id, run) != 0 ||
                               g_extra[slot].pid != 0;
        if (!overtaken) {
            snprintf(g_extra[slot].last_error, sizeof(g_extra[slot].last_error), "%s", stopped_err);
            g_extra[slot].state = RUN_FAILED;
            snprintf(reason, sizeof(reason), "%s: %s", who, g_extra[slot].last_error);
            log_line("%s stopped with code %d", who, code);
        }
    }
    pthread_mutex_unlock(&g_instance_mu);
    if (current) extra_pids_write();
    if (reason[0]) {
        log_line("%s", reason);
        stop_model_run(run[0] ? run : NULL, reason);
    }
    return NULL;
}

static void extra_slot_failed(int slot, const char *why) {
    pthread_mutex_lock(&g_instance_mu);
    g_extra[slot].pid = 0;
    g_extra[slot].state = RUN_FAILED;
    snprintf(g_extra[slot].last_error, sizeof(g_extra[slot].last_error), "%s", why);
    pthread_mutex_unlock(&g_instance_mu);
}

static void extra_pids_write(void) {
    if (!g_extra_pids_path[0]) return;
    pid_t pids[EXTRA_RANK_MAX];
    int n = 0;
    pthread_mutex_lock(&g_instance_mu);
    for (int i = 0; i < g_extra_count && i < EXTRA_RANK_MAX; i++)
        if (g_extra[i].pid > 0) pids[n++] = g_extra[i].pid;
    pthread_mutex_unlock(&g_instance_mu);
    char text[EXTRA_RANK_MAX * 12];
    size_t at = 0;
    for (int i = 0; i < n; i++) {
        const int wrote = snprintf(text + at, sizeof(text) - at, "%d\n", (int)pids[i]);
        if (wrote > 0 && (size_t)wrote < sizeof(text) - at) at += (size_t)wrote;
    }
    (void)write_file_atomic_mode(g_extra_pids_path, text, at, 0600);
}

static long long context_tokens(const char *ctx) {
    return ctx ? strtoll(ctx, NULL, 10) : 0;
}

static const char *launch_context(const char *saved, const char *asked) {
    return context_tokens(asked) > 0 ? asked : saved;
}

static bool hy4_context_refused(const char *arch, const char *ctx) {
    return gguf_arch_is_hy4(arch) && context_tokens(ctx) > HY4_MAX_CONTEXT;
}

static bool stage_memory_guard_refusal(const char *id, const char *layers, const char *role,
                                       const char *ctx, int ranks_here, int ceiling_permille,
                                       buf *reply, char *why, size_t why_cap) {
    const double launch_ctx = (double)context_tokens(ctx);
    const uint64_t ceiling = rank_memory_ceiling(ranks_here, ceiling_permille);
    const uint64_t live_free = !engines_running()
        ? rank_budget_share(memory_guard_available_now(), ranks_here, ceiling_permille) : 0;
    const bool aggressive = memory_guard_aggressive();
    const uint64_t wired = memory_wired_now();
    planner_launch_guard guard;
    if (!plan_launch_memory_guard(id, layers, role, launch_ctx, (double)ceiling, (double)live_free,
                                  aggressive, (double)wired, &guard) || !guard.refused)
        return false;
    snprintf(why, why_cap, "%s", guard.message);
    if (reply) {
        reply->len = 0;
        if (reply->ptr) reply->ptr[0] = '\0';
        buf_printf(reply, "{\"memoryGuard\":true,\"requestedCtx\":%.0f,\"bestFitCtx\":", guard.requested_ctx);
        if (guard.best_fit_ctx > 0.0) buf_printf(reply, "%.0f", guard.best_fit_ctx);
        else buf_puts(reply, "null");
        buf_printf(reply, ",\"needBytes\":%.0f,\"ceilingBytes\":%.0f,\"wiredBytes\":%.0f}",
                   guard.need_bytes, guard.ceiling_bytes, guard.wired_bytes);
    }
    const char *scope = layers && layers[0] ? layers : "the full model";
    const char *limit_kind = guard.by_live_free ? "live available memory" : "memory ceiling";
    const double room = guard.by_live_free ? guard.live_free_bytes : guard.ceiling_bytes;
    log_line("launch refused (memory guard): %s (%s, ctx %.0f) needs %.2f GiB on this machine, above its %.2f GiB %s. "
             "(cost %.2f GiB, exact %.2f GiB, ceiling %.2f GiB, liveFree %.2f GiB, guard %s)",
             id, scope, guard.requested_ctx, guard.need_bytes / 1073741824.0, room / 1073741824.0, limit_kind,
             guard.cost_bytes / 1073741824.0, guard.exact_bytes / 1073741824.0,
             guard.ceiling_bytes / 1073741824.0, guard.live_free_bytes / 1073741824.0,
             aggressive ? "aggressive" : "balanced");
    return true;
}

static uint64_t pipeline_worker_kv_mem_bytes(const placement *pl) {
    uint64_t best = 0;
    for (int i = 0; i < pl->worker_count; i++) {
        const placement_worker *w = &pl->workers[i];
        if (w->tensor || w->helper || !w->host[0]) continue;
        if (host_is_local(w->host) && (w->port <= 0 || w->port == g_cfg.port)) continue;
        char sup_kv[64] = "";
        const bool ours = local_address_is_ours(w->host);
        pthread_mutex_lock(&g_peers_mu);
        for (int j = 0; j < g_peer_count; j++) {
            const peer *p = &g_peers[j];
            if (!p->answered || p->offline) continue;
            const bool id_match = w->node[0] && p->node_id[0] && strcmp(w->node, p->node_id) == 0;
            const bool host_match = peer_named_by(p, w->host, ours) && (w->port <= 0 || p->port == w->port);
            if (!id_match && !host_match) continue;
            if (p->supervisor[0]) json_top_field(p->supervisor, "kvMemCache", sup_kv, sizeof(sup_kv));
            break;
        }
        pthread_mutex_unlock(&g_peers_mu);
        const uint64_t bytes = kv_mem_size_bytes(sup_kv);
        if (bytes > best) best = bytes;
    }
    return best;
}

static void resolve_pipeline_kv_mem_cache(const char *id, const char *ctx, bool streamed, placement *pl) {
    pl->inherited_kv_mem_cache[0] = '\0';
    if (streamed || pl->tensor || pl->bench[0] || strcmp(pl->role, "coordinator") != 0 || pl->worker_count <= 0)
        return;

    char local_kv[64] = "", local_disk[256] = "";
    engine_setting_copy("kv_mem_cache", local_kv, sizeof(local_kv));
    engine_setting_copy("kv_disk_dir", local_disk, sizeof(local_disk));
    if (local_kv[0] || local_disk[0]) return;

    uint64_t asked = 0;
    if (pl->kv_mem_cache[0]) asked = kv_mem_size_bytes(pl->kv_mem_cache);
    else asked = pipeline_worker_kv_mem_bytes(pl);
    if (!asked) return;

    const int ranks_here = atoi(pl->ranks_here);
    const int ceiling_permille = atoi(pl->ceiling_permille);
    uint64_t gpu_ceiling = 0, ram_ceiling = 0;
    rank_memory_ceilings(ranks_here, ceiling_permille, &gpu_ceiling, &ram_ceiling);
    const uint64_t live_free = !engines_running()
        ? rank_budget_share(memory_guard_available_now(), ranks_here, ceiling_permille) : 0;
    uint64_t limit = ram_ceiling;
    if (live_free > 0 && (!limit || live_free < limit)) limit = live_free;
    if (!limit) return;

    const uint64_t quarter = limit / 4;
    const uint64_t reserve = 512ull << 20;
    uint64_t safe_room = 0;
    planner_launch_guard guard;
    memset(&guard, 0, sizeof(guard));
    (void)plan_launch_memory_guard(id, pl->layers, pl->role, (double)context_tokens(ctx),
                                   (double)gpu_ceiling, (double)live_free,
                                   memory_guard_aggressive(), (double)memory_wired_now(), &guard);
    if (guard.need_bytes > 0.0) {
        const uint64_t need = (uint64_t)guard.need_bytes;
        safe_room = (limit > reserve && limit - reserve > need) ? (limit - reserve - need) : 0;
    } else {
        const uint64_t fallback_cap = 4ull << 30;
        safe_room = limit > (2ull << 30) ? (quarter < fallback_cap ? quarter : fallback_cap) : 0;
    }
    if (safe_room > quarter) safe_room = quarter;

    const uint64_t chosen = asked < safe_room ? asked : safe_room;
    const uint64_t chosen_mb = chosen / (1024ull * 1024ull);
    if (chosen_mb < 256) {
        log_line("launch: skipped inheriting pipeline kv_mem_cache (%.0f MiB safe headroom on coordinator: need %.2f GiB, limit %.2f GiB)",
                 (double)safe_room / (1024.0 * 1024.0),
                 guard.need_bytes / 1073741824.0, (double)limit / 1073741824.0);
        return;
    }
    if (chosen_mb % 1024 == 0)
        snprintf(pl->inherited_kv_mem_cache, sizeof(pl->inherited_kv_mem_cache), "%lluGB",
                 (unsigned long long)(chosen_mb / 1024));
    else
        snprintf(pl->inherited_kv_mem_cache, sizeof(pl->inherited_kv_mem_cache), "%lluMB",
                 (unsigned long long)chosen_mb);
    if (chosen < asked)
        log_line("launch: pipeline coordinator inherits kv_mem_cache %s (capped from %.1f GiB to fit coordinator RAM headroom)",
                 pl->inherited_kv_mem_cache, (double)asked / 1073741824.0);
    else
        log_line("launch: pipeline coordinator inherits kv_mem_cache %s (local kv_mem_cache is unset)",
                 pl->inherited_kv_mem_cache);
}

static bool load_held_locked(char *why, size_t cap) {
    if (g_load_hold_until <= time(NULL)) return false;
    snprintf(why, cap, "The machines are held by %s until its job ends.",
             g_load_hold_by[0] ? g_load_hold_by : "a queue job");
    return true;
}

static int extra_rank_launch(const char *model_id, const char *model_path, int seat, int world,
                             const char *layers, const char *listen,
                             const char *coordinator, const char *transport, const char *tp_shares,
                             const char *tp_dense, const char *tp_pf, const char *tp_pf_dense, const char *tp_pf_rows,
                             const char *tp_windows, bool tp_follow, bool tp_decode_leader, bool tp_rows_home,
                             bool tp_tcp_fallback,
                             const char *run_id, const char *ctx_override, bool stream_set, bool stream,
                             int ranks_here, int ceiling_permille, int sessions, int sessions_cap,
                             const placement *placed, const launch_settings_snapshot *expected,
                             const atomic_bool *cancelled, const unsigned long *transfer_guard,
                             bool respect_load_hold, bool *hold_refused, char *why, size_t why_cap) {
    const bool occupancy __attribute__((cleanup(engine_activity_end))) = engine_activity_begin();
    if (!occupancy) { snprintf(why, why_cap, "A private engine has reserved this machine."); return 409; }
    const bool stage = layers && layers[0];
    if (stage && (!listen || !listen[0] || seat < 1)) {
        snprintf(why, why_cap, "The next part of the model needs a port to listen on.");
        return 400;
    }
    if (!stage && (seat < 1 || world < 2 || seat >= world)) {
        snprintf(why, why_cap, "Part %d of a model split across %d machines cannot start on this machine.", seat, world);
        return 400;
    }
    if (!g_engine_cli[0]) {
        snprintf(why, why_cap, "The model cannot start on this machine: a program it needs is missing.");
        return 500;
    }
    if (!model_path || !model_path[0]) {
        snprintf(why, why_cap, "No model given.");
        return 400;
    }
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const reg_entry *e = model_id && model_id[0] ? registry_get(&reg, model_id) : NULL;
    const char *ctx = launch_context(kv(e, "ctx"), ctx_override);
    gguf_header gh;
    gguf_read_cached(model_path, &gh);
    if (expected && !launch_files_match(expected, e, placed, gh.arch)) {
        registry_free(&reg);
        snprintf(why, why_cap, "The local model or its companions changed while the launch was pending.");
        return 409;
    }
    if (hy4_context_refused(gh.arch, ctx)) {
        registry_free(&reg);
        snprintf(why, why_cap, "%s", HY4_CONTEXT_REFUSAL);
        return 409;
    }
    if (!stage && gguf_arch_is_hy4(gh.arch) && engine_hy4_per_row_experts(kv(e, "extra_env"))) {
        registry_free(&reg);
        snprintf(why, why_cap, "%s", HY4_PER_ROW_TENSOR_REFUSAL);
        return 409;
    }
    char ctx_default[32];
    if (!ctx || !ctx[0] || atoi(ctx) <= 0) {
        snprintf(ctx_default, sizeof(ctx_default), "%d", SUP_DEFAULT_CONTEXT);
        ctx = ctx_default;
    }
    const bool extra_stream_asked = stream_set ? stream : engine_setting_on(registry_value(e, "ssd_streaming"));
    const engine_launch pre_el = {
        .arch = gh.arch, .role = "worker", .layers = stage ? layers : "", .tensor = !stage,
        .stream = extra_stream_asked, .stream_set = true, .model_value = model_setting, .model_ctx = (void *)e,
    };
    if (stage && !engine_streams(&pre_el) &&
        stage_memory_guard_refusal(model_id, layers, "worker", ctx, ranks_here, ceiling_permille, NULL, why, why_cap)) {
        registry_free(&reg);
        return 409;
    }
    int slot = -1;
    pthread_mutex_lock(&g_instance_mu);
    if (expected && (atomic_load(cancelled) || strcmp(g_instance.run_id, run_id) != 0 ||
                     !run_state_up(g_instance.state))) {
        pthread_mutex_unlock(&g_instance_mu);
        registry_free(&reg);
        snprintf(why, why_cap, "This run stopped before the next part could start.");
        return 409;
    }
    for (int i = 0; i < EXTRA_RANK_MAX && slot < 0; i++)
        if (i >= g_extra_count || (g_extra[i].pid == 0 && g_extra[i].state != RUN_STARTING))
            slot = i;
    if (slot >= 0) {
        memset(&g_extra[slot], 0, sizeof(g_extra[slot]));
        g_extra[slot].seat = seat;
        if (stage) snprintf(g_extra[slot].layers, sizeof(g_extra[slot].layers), "%s", layers);
        g_extra[slot].state = RUN_STARTING;
        snprintf(g_extra[slot].run_id, sizeof(g_extra[slot].run_id), "%s", run_id ? run_id : "");
        if (slot >= g_extra_count) g_extra_count = slot + 1;
    }
    pthread_mutex_unlock(&g_instance_mu);
    if (slot < 0) {
        registry_free(&reg);
        snprintf(why, why_cap, "This machine is already running %d other parts of the model.", EXTRA_RANK_MAX);
        return 409;
    }
    char world_text[8], seat_text[8];
    snprintf(world_text, sizeof(world_text), "%d", world);
    snprintf(seat_text, sizeof(seat_text), "%d", seat);
    engine_launch el = {
        .model_path = model_path,
        .ctx = ctx,
        .port = "",
        .role = "worker",
        .layers = stage ? layers : "",
        .listen = stage ? listen : "",
        .coordinator = coordinator ? coordinator : "",
        .transport = transport ? transport : "",
        .tp_workers = stage ? "" : world_text,
        .tp_rank = stage ? "" : seat_text,
        .tp_shares = !stage && tp_shares ? tp_shares : "",
        .tp_dense = !stage && tp_dense ? tp_dense : "",
        .tp_pf = !stage && tp_pf ? tp_pf : "",
        .tp_pf_dense = !stage && tp_pf_dense ? tp_pf_dense : "",
        .tp_pf_rows = !stage && tp_pf_rows ? tp_pf_rows : "",
        .tp_windows = !stage && tp_windows ? tp_windows : "",
        .tp_engram_mask = !stage && placed ? placed->tp_engram_mask : "",
        .tp_follow = !stage && tp_follow,
        .tp_decode_leader = !stage && tp_decode_leader,
        .tp_rows_home = !stage && tp_rows_home,
        .tp_tcp_fallback = !stage && tp_tcp_fallback,
        .tensor = !stage,
        .beside = stage,
        .stream = stream,
        .stream_set = stream_set,
        .sessions_asked = sessions,
        .sessions_cap = sessions_cap,
        .arch = gh.arch,
        .model_value = model_setting,
        .machine_value = machine_setting_locked,
        .model_ctx = (void *)e,
        .memory_ceiling_bytes = rank_memory_ceiling(ranks_here, ceiling_permille),
    };
    if (engine_streams(&el))
        el.memory_ceiling_bytes = rank_streaming_budget(ranks_here, ceiling_permille);
    char missing[256];
    if (launch_companion_missing(&el, e, missing, sizeof(missing))) {
        registry_free(&reg);
        snprintf(why, why_cap, "%s is not on this machine.", missing);
        extra_slot_failed(slot, why);
        return 404;
    }
    if (engine_streams(&el) && !el.memory_ceiling_bytes) {
        registry_free(&reg);
        snprintf(why, why_cap, "This rank has no memory left under its share of the streaming limit.");
        extra_slot_failed(slot, why);
        return 409;
    }
    int fds[2];
    if (pipe(fds) != 0) {
        registry_free(&reg);
        snprintf(why, why_cap, "The model could not start on this machine.");
        extra_slot_failed(slot, why);
        return 500;
    }
    argv_list cmd = {0};
    argv_add(&cmd, g_engine_cli);
    const char *env_names[ENGINE_LAUNCH_ENV_CAP], *env_values[ENGINE_LAUNCH_ENV_CAP];
    char env_buf[ENGINE_LAUNCH_ENV_BYTES];
    pthread_mutex_lock(&g_engine_mu);
    engine_command_line(&cmd, &el);
    pthread_mutex_unlock(&g_engine_mu);
    int env_count = engine_launch_environment(&el, env_buf, sizeof(env_buf),
                                              env_names, env_values, ENGINE_LAUNCH_ENV_CAP);
    registry_free(&reg);
    char lock_path[64], who[96];
    if (stage) snprintf(lock_path, sizeof(lock_path), "/tmp/ds4-stage%d.lock", seat);
    else snprintf(lock_path, sizeof(lock_path), "/tmp/ds4-rank%d.lock", seat);
    pthread_mutex_lock(&g_instance_mu);
    extra_label(slot, who, sizeof(who));
    pthread_mutex_unlock(&g_instance_mu);
    if (env_count < 32) {
        env_names[env_count] = "DS4_LOCK_FILE";
        env_values[env_count] = lock_path;
        env_count++;
    }
    char run_token[65] = "";
    if (env_count < 32 && cluster_run_token(run_id, run_token)) {
        env_names[env_count] = "DS4_TP_TOKEN";
        env_values[env_count] = run_token;
        env_count++;
    }
    if (!stage && !any_peer_cable_up() && env_count < 32 &&
        !env_has_name(env_names, env_count, "DS4_TP_GATE_TIMEOUT_MS")) {
        env_names[env_count] = "DS4_TP_GATE_TIMEOUT_MS";
        env_values[env_count] = "8000";
        env_count++;
    }
    const int status_child = engine_status_attach(1 + slot);
    if (status_child >= 0 && env_count < 31) {
        env_names[env_count] = "DS4_STATUS_FD";
        env_values[env_count] = "3";
        env_count++;
    }
    {
        buf line = {0};
        for (int w = 0; w < cmd.count; w++) {
            if (w) buf_putc_write(&line, ' ');
            buf_puts(&line, cmd.word[w]);
        }
        log_line("launch: %s command line: %s", who, line.ptr ? line.ptr : "");
        buf_free(&line);
    }
    char launch[sizeof(g_extra[0].launch)];
    argv_launch_json(&cmd, launch, sizeof(launch));
    char **envp = engine_envp_build(env_names, env_values, env_count);
    if (!envp) {
        if (status_child >= 0) close(status_child);
        close(fds[0]);
        close(fds[1]);
        argv_free(&cmd);
        snprintf(why, why_cap, "The model could not start on this machine: out of memory");
        extra_slot_failed(slot, why);
        return 500;
    }
    fflush(stdout);
    const bool coordinator_gone = expected && expected->leader && !atomic_load(cancelled) &&
        !companion_run_current(expected->leader, expected->leader_port, run_id);
    bool changed = false;
    if (expected && !coordinator_gone) {
        registry current;
        registry_load(&current, g_cfg.registry);
        changed = !launch_files_match(expected, registry_get(&current, model_id), placed, gh.arch);
        registry_free(&current);
    }
    pthread_mutex_lock(&g_instance_mu);
    if (respect_load_hold) pthread_mutex_lock(&g_load_hold_mu);
    const bool held = respect_load_hold && load_held_locked(why, why_cap);
    const bool stopped = (transfer_guard && transfer_epoch() != *transfer_guard) ||
        ((expected || respect_load_hold) && ((cancelled && atomic_load(cancelled)) ||
            strcmp(g_instance.run_id, run_id) != 0 || !run_state_up(g_instance.state) ||
            g_extra[slot].state != RUN_STARTING || strcmp(g_extra[slot].run_id, run_id) != 0));
    const pid_t pid = changed || stopped || held || coordinator_gone ? -1 : fork();
    if (respect_load_hold && pid != 0) pthread_mutex_unlock(&g_load_hold_mu);
    if (held && !stopped) {
        g_extra[slot].state = RUN_FAILED;
        snprintf(g_extra[slot].last_error, sizeof(g_extra[slot].last_error), "%s", why);
    }
    if (pid > 0) {
        g_extra[slot].pid = pid;
        g_extra[slot].started_at = now_sec();
        snprintf(g_extra[slot].launch, sizeof(g_extra[slot].launch), "%s", launch);
    }
    if (pid != 0) pthread_mutex_unlock(&g_instance_mu);
    if (pid < 0) {
        engine_envp_free(envp);
        if (status_child >= 0) close(status_child);
        close(fds[0]);
        close(fds[1]);
        argv_free(&cmd);
        if (stopped) {
            snprintf(why, why_cap, "This run stopped before the next part could start.");
            return 409;
        }
        if (held) {
            if (hold_refused) *hold_refused = true;
            return 409;
        }
        if (changed) {
            snprintf(why, why_cap, "The local model or its companions changed while the launch was pending.");
            return 409;
        }
        if (coordinator_gone) {
            snprintf(why, why_cap, "The coordinator is no longer answering for this run.");
            return 409;
        }
        snprintf(why, why_cap, "The model could not start on this machine.");
        extra_slot_failed(slot, why);
        return 500;
    }
    if (pid == 0) engine_exec_child(g_engine_cli, &cmd, envp, fds[1], status_child);
    engine_envp_free(envp);
    argv_free(&cmd);
    close(fds[1]);
    if (status_child >= 0) close(status_child);
    extra_pids_write();
    log_line("starting local %s (pid %d)", who, (int)pid);
    extra_pump_arg *pa = malloc(sizeof(*pa));
    if (pa) {
        pa->fd = fds[0];
        pa->slot = slot;
        pthread_t pump;
        if (pthread_create(&pump, NULL, pump_extra, pa) == 0) pthread_detach(pump);
        else { close(fds[0]); free(pa); }
    } else {
        close(fds[0]);
    }
    pthread_t watcher;
    if (pthread_create(&watcher, NULL, watch_extra, (void *)(intptr_t)slot) == 0) pthread_detach(watcher);
    return 202;
}

void extra_ranks_stop(void) {
    for (int i = 0; i < EXTRA_RANK_MAX; i++) {
        pid_t pid;
        char who[96];
        pthread_mutex_lock(&g_instance_mu);
        pid = g_extra[i].pid;
        extra_label(i, who, sizeof(who));
        if (pid > 0) g_extra[i].state = RUN_OFF;
        pthread_mutex_unlock(&g_instance_mu);
        if (pid <= 0) continue;
        log_line("stopping local %s (pid %d)", who, (int)pid);
        kill(pid, SIGTERM);
        bool exited = false;
        for (int t = 0; t < 100; t++) {
            int st = 0;
            const pid_t reaped = waitpid(pid, &st, WNOHANG);
            if (reaped == pid || (reaped < 0 && errno == ECHILD)) {
                exited = true;
                break;
            }
            usleep(100000);
        }
        if (!exited) {
            log_line("stop: %s didn't exit after 10s; sent SIGKILL", who);
            kill(pid, SIGKILL);
            engine_wait_reaped(pid, who);
        }
        engine_status_mark_stopped(1 + i);
        pthread_mutex_lock(&g_instance_mu);
        g_extra[i].pid = 0;
        pthread_mutex_unlock(&g_instance_mu);
    }
    pthread_mutex_lock(&g_instance_mu);
    memset(g_extra, 0, sizeof(g_extra));
    g_extra_count = 0;
    pthread_mutex_unlock(&g_instance_mu);
    extra_pids_write();
}

static void argv_launch_json(const argv_list *cmd, char *out, size_t cap) {
    buf words = {0};
    buf_putc_write(&words, '[');
    for (int w = 0; w < cmd->count; w++) {
        if (w) buf_putc_write(&words, ',');
        json_escape(&words, cmd->word[w]);
    }
    buf_putc_write(&words, ']');
    snprintf(out, cap, "%s", words.ptr && words.len < cap ? words.ptr : "");
    buf_free(&words);
}

void extra_ranks_json(buf *b) {
    bool any = false;
    for (int i = 0; i < g_extra_count; i++)
        if (g_extra[i].pid > 0 || g_extra[i].state == RUN_STARTING ||
            g_extra[i].state == RUN_FAILED) any = true;
    if (!any) return;
    buf_puts(b, ",\"ranks\":[");
    bool first = true;
    for (int i = 0; i < g_extra_count; i++) {
        const bool failed = g_extra[i].state == RUN_FAILED;
        if (!(g_extra[i].pid > 0 || g_extra[i].state == RUN_STARTING || failed)) continue;
        if (!first) buf_putc_write(b, ',');
        first = false;
        buf_printf(b, "{\"seat\":%d", g_extra[i].seat);
        if (g_extra[i].layers[0]) {
            buf_puts(b, ",\"layers\":");
            json_escape(b, g_extra[i].layers);
        }
        buf_puts(b, ",\"state\":");
        json_escape(b, run_state_name(g_extra[i].state));
        buf_printf(b, ",\"processId\":%d", (int)g_extra[i].pid);
        if (g_extra[i].launch[0]) buf_printf(b, ",\"launch\":%s", g_extra[i].launch);
        engine_status_json(b, 1 + i);
        if (failed && g_extra[i].last_error[0]) {
            buf_puts(b, ",\"lastError\":");
            json_escape(b, g_extra[i].last_error);
        }
        buf_puts(b, "}");
    }
    buf_puts(b, "]");
}

static bool any_peer_cable_up(void) {
    bool up = false;
    pthread_mutex_lock(&g_peers_mu);
    for (int i = 0; i < g_peer_count && !up; i++)
        if (!g_peers[i].offline && g_peers[i].cable_count > 0) up = true;
    pthread_mutex_unlock(&g_peers_mu);
    return up;
}

static bool env_has_name(const char *const *names, int count, const char *want) {
    for (int i = 0; i < count; i++)
        if (names[i] && strcmp(names[i], want) == 0) return true;
    return false;
}

static bool extra_rank_wanted(const char *run_id, const char *role, bool tensor, const char *layers) {
    if (!run_id || !run_id[0] || !role || strcmp(role, "worker") != 0) return false;
    if (!tensor && (!layers || !layers[0])) return false;
    pthread_mutex_lock(&g_instance_mu);
    bool held = strcmp(g_instance.run_id, run_id) == 0 && g_instance.tensor_parallel == tensor &&
                run_state_up(g_instance.state);
    if (held && !tensor) {
        held = strcmp(g_instance.layers, layers) != 0;
        for (int i = 0; held && i < g_extra_count && i < EXTRA_RANK_MAX; i++)
            if ((g_extra[i].pid > 0 || g_extra[i].state == RUN_STARTING) &&
                strcmp(g_extra[i].layers, layers) == 0) held = false;
    }
    pthread_mutex_unlock(&g_instance_mu);
    return held;
}

static int engine_refused_word(const char *program, const argv_list *words,
                               char *refused, size_t refused_cap) {
    refused[0] = '\0';
    argv_list probe = {0};
    argv_add(&probe, program);
    for (int i = 0; i < words->count; i++) argv_add(&probe, words->word[i]);
    argv_add(&probe, "--help");
    argv_add(&probe, "--help");
    int fds[2];
    if (pipe(fds) != 0) { argv_free(&probe); return 0; }
    fflush(stdout);
    const pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); argv_free(&probe); return 0; }
    if (pid == 0) {
        dup2(fds[1], STDOUT_FILENO);
        dup2(fds[1], STDERR_FILENO);
        close(fds[0]);
        close(fds[1]);
        close_extra_fds();
        probe.word[probe.count] = NULL;
        execv(program, probe.word);
        _exit(127);
    }
    close(fds[1]);
    argv_free(&probe);
    buf out = {0};
    char chunk[8192];
    const double until = now_sec() + 10.0;
    bool timed_out = false;
    for (;;) {
        const double left = until - now_sec();
        if (left <= 0) { timed_out = true; break; }
        struct pollfd pfd = {fds[0], POLLIN, 0};
        const int r = poll(&pfd, 1, (int)(left * 1000.0) + 1);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { timed_out = r == 0; break; }
        const ssize_t got = read(fds[0], chunk, sizeof(chunk) - 1);
        if (got <= 0) break;
        chunk[got] = '\0';
        if (out.len < 65536) buf_puts(&out, chunk);
    }
    close(fds[0]);
    if (timed_out) kill(pid, SIGKILL);
    int status = 0;
    waitpid(pid, &status, 0);
    int rc = 0;
    char *held = NULL;
    jv *doc = timed_out ? NULL : json_object_with(out.ptr, "t", "refused_option", &held);
    if (!timed_out && WIFEXITED(status) && WEXITSTATUS(status) == 2 && doc) {
        const jv *opt = jv_get(doc, "option");
        if (jv_is_str(opt) && jv_str(opt)[0]) {
            snprintf(refused, refused_cap, "%s", jv_str(opt));
            rc = 1;
        }
    }
    if (doc) jv_free(doc);
    free(held);
    buf_free(&out);
    return rc;
}

static void engine_drop_refused_words(argv_list *cmd, const char *program, const char *text) {
    argv_list extra = {0};
    argv_add_words(&extra, text);
    for (int round = 0; round < 8 && extra.count > 0; round++) {
        char refused[256];
        if (engine_refused_word(program, &extra, refused, sizeof(refused)) != 1) break;
        if (!argv_remove_last(&extra, refused)) break;
        argv_remove_last(cmd, refused);
        log_line("launch: ignoring unknown extra arg %s (leaving setting unchanged)",
                 refused);
    }
    argv_free(&extra);
}

static const char *engine_lock_path(void) {
    const char *path = getenv("DS4_LOCK_FILE");
    return path && path[0] ? path : "/tmp/ds4.lock";
}

static pid_t process_parent(pid_t pid) {
    struct proc_bsdinfo info;
    if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, sizeof(info)) <= 0) return 0;
    return (pid_t)info.pbi_ppid;
}

static bool engine_lock_freed(int fd, int ticks) {
    for (int i = 0; i < ticks; i++) {
        if (!file_lock_held(fd)) return true;
        usleep(100000);
    }
    return false;
}

static bool engine_clear_stale_lock(long *holder) {
    *holder = 0;
    const char *lock = engine_lock_path();
    int fd = open(lock, O_RDWR | O_CREAT, 0600);
    if (fd < 0) return true;
    if (!file_lock_held(fd)) {
        close(fd);
        return true;
    }
    char buf[64] = "";
    const ssize_t n = pread(fd, buf, sizeof(buf) - 1, 0);
    const long owner = n > 0 ? strtol(buf, NULL, 10) : 0;
    *holder = owner;
    char name[64] = "";
    const bool engine = owner > 0 && proc_name((int)owner, name, sizeof(name)) > 0 &&
        strncmp(name, "ds4", 3) == 0;
    const bool started_here = engine && process_parent((pid_t)owner) == getpid();
    bool freed;
    if (!started_here) {
        log_line("launch: %s is locked by pid %ld (%s), not started by us; leaving it alone",
                 lock, owner, name[0] ? name : "unknown");
        freed = engine_lock_freed(fd, ENGINE_LOCK_FOREIGN_TICKS);
    } else {
        log_line("launch: stale engine from earlier run still holding lock (pid %ld); stopping it",
                 owner);
        kill((pid_t)owner, SIGKILL);
        freed = engine_lock_freed(fd, ENGINE_LOCK_KILLED_TICKS);
    }
    close(fd);
    return freed;
}

static void engine_wait_reaped(pid_t pid, const char *what) {
    for (int i = 0; i < ENGINE_REAP_TICKS; i++) {
        int status = 0;
        const pid_t reaped = waitpid(pid, &status, WNOHANG);
        if (reaped == pid || (reaped < 0 && errno == ECHILD)) return;
        usleep(100000);
    }
    log_line("stop: %s (pid %d) still alive %ds after SIGKILL", what, (int)pid,
             ENGINE_REAP_TICKS / 10);
}

static bool launch_files_match(const launch_settings_snapshot *expected, const reg_entry *entry,
                               const placement *pl, const char *arch) {
    if (!entry || strcmp(entry->id, expected->id) != 0) return false;
    const unsigned files = placement_companion_files(pl, entry, arch);
    if (files != expected->companions) return false;
    for (size_t i = 0; i < expected->count; i++) {
        const launch_file_snapshot *file = &expected->files[i];
        if (strcmp(kv(entry, file->key), file->path) != 0) return false;
        if (!file->path[0]) continue;
        char path[MAX_PATH_LEN];
        struct stat st;
        entry_file_path(file->path, path, sizeof(path));
        if (stat(path, &st) != 0 || st.st_dev != file->identity.st_dev ||
            st.st_ino != file->identity.st_ino || st.st_size != file->identity.st_size ||
            st.st_mtimespec.tv_sec != file->identity.st_mtimespec.tv_sec ||
            st.st_mtimespec.tv_nsec != file->identity.st_mtimespec.tv_nsec ||
            (i == 0 && slice_present(path) != expected->sliced)) return false;
    }
    return true;
}

static int launch_with_cancel(const char *model_id, const char *model_path, const char *ctx,
                              const placement *pl, const char *replaces, const atomic_bool *cancelled,
                              const unsigned long *transfer_guard, const launch_settings_snapshot *expected,
                              bool respect_load_hold, uint64_t replay_owner,
                              bool *hold_refused, char *started_run, char *why, size_t why_cap) {
    const bool occupancy __attribute__((cleanup(engine_activity_end))) = engine_activity_begin();
    if (!occupancy) { snprintf(why, why_cap, "A private engine has reserved this machine."); return 409; }
    {
        char benching[48] = "";
        pthread_mutex_lock(&g_bench.mu);
        if (g_bench.active) snprintf(benching, sizeof(benching), "%s", g_bench.id);
        pthread_mutex_unlock(&g_bench.mu);
        if (benching[0] && !(pl && strcmp(pl->bench, benching) == 0)) {
            snprintf(why, why_cap, "A benchmark is running on this machine.");
            return 409;
        }
    }
    if (!model_path || !model_path[0]) {
        snprintf(why, why_cap, "No model given.");
        return 400;
    }
    struct stat st;
    if (stat(model_path, &st) != 0) {
        snprintf(why, why_cap, "%s is not on this machine.", model_path);
        return 409;
    }
    if (replaces && replaces[0]) {
        pthread_mutex_lock(&g_instance_mu);
        const bool holding = strcmp(g_instance.run_id, replaces) == 0 &&
                             g_instance.state != RUN_OFF &&
                             g_instance.state != RUN_FAILED;
        pthread_mutex_unlock(&g_instance_mu);
        if (holding) stop_model_run(replaces, "this machine is wanted by the run that replaces it");
    }
    char launch_run_id[sizeof(g_instance.run_id)];
    const bool reserved = expected && expected->reserved_run[0];
    if (reserved) snprintf(launch_run_id, sizeof(launch_run_id), "%s", expected->reserved_run);
    else if (pl && pl->run_id[0]) snprintf(launch_run_id, sizeof(launch_run_id), "%s", pl->run_id);
    else new_run_id(launch_run_id, sizeof(launch_run_id));
    unsigned long launch_generation = 0;
    launch_claim was = {0};
    pthread_mutex_lock(&g_instance_mu);
    if ((cancelled && atomic_load(cancelled)) || (transfer_guard && transfer_epoch() != *transfer_guard)) {
        pthread_mutex_unlock(&g_instance_mu);
        snprintf(why, why_cap, "The launch was stopped before the model started.");
        return 409;
    }
    const bool busy = g_child_pid > 0 || (reserved ?
        (g_instance.state != RUN_STARTING || strcmp(g_instance.run_id, launch_run_id) != 0) :
        (g_instance.state != RUN_OFF && g_instance.state != RUN_FAILED));
    if (!busy) {
        launch_claim_keep(&was);
        if (!reserved) launch_begin_locked(launch_run_id, model_id, pl);
        launch_generation = g_stop_generation;
    }
    pthread_mutex_unlock(&g_instance_mu);
    if (busy) {
        snprintf(why, why_cap, "A model is already running.");
        return 409;
    }
    registry_default_drafts();
    {
        double frac = 0.0;
        if (pl && pl->tensor && pl->tp_dense[0]) {
            const int seat = strcmp(pl->role, "coordinator") == 0 ? 0 : atoi(pl->tp_rank);
            double sum = 0.0, mine = 0.0;
            int i = 0;
            for (const char *p = pl->tp_dense; *p; i++) {
                char *end = NULL;
                const double w = strtod(p, &end);
                if (end == p) break;
                sum += w;
                if (i == seat) mine = w;
                p = *end == ',' ? end + 1 : end;
            }
            if (sum > 0.0) frac = mine / sum;
        }
        pthread_mutex_lock(&g_tp_balance_mu);
        g_tp_run_dense_frac = frac;
        g_tp_run_follow = pl && pl->tensor && pl->tp_follow;
        g_tp_run_named = pl && pl->tensor && pl->tp_named;
        g_tp_run_shared_world = pl && pl->tensor && pl->tp_shared_world;
        pthread_mutex_unlock(&g_tp_balance_mu);
    }
    char ctx_default[32];
    if (!ctx || !ctx[0] || atoi(ctx) <= 0) {
        snprintf(ctx_default, sizeof(ctx_default), "%d", SUP_DEFAULT_CONTEXT);
        ctx = ctx_default;
    }
    gguf_header gh;
    gguf_read_cached(model_path, &gh);
    char port_text[16] = "";
    engine_launch el;
    placement_engine_launch(&el, model_path, ctx, pl, gh.arch, port_text);
    if (pl && pl->stream_set && pl->stream && !el.memory_ceiling_bytes) {
        launch_give_back(&was, launch_run_id);
        snprintf(why, why_cap, "This rank has no memory left under its share of the streaming limit.");
        return 409;
    }
    const bool worker_program = engine_uses_worker_program(&el);
    const char *program = g_cfg.self_cmd[0] ? g_cfg.self_cmd : g_engine;
    if (worker_program) program = g_engine_cli;
    if (!program[0]) {
        launch_give_back(&was, launch_run_id);
        if (worker_program)
            snprintf(why, why_cap, "The model cannot start on this machine: a program it needs is missing.");
        else
            snprintf(why, why_cap, "The model cannot start on this machine: a program it needs is missing.");
        return 500;
    }
    int port_held = -1;
    int port = free_port(&port_held);
    if (!port) {
        launch_give_back(&was, launch_run_id);
        snprintf(why, why_cap, "No free port is left on this machine.");
        return 500;
    }
    snprintf(port_text, sizeof(port_text), "%d", port);

    int fds[2];
    if (pipe(fds) != 0) {
        launch_give_back(&was, launch_run_id);
        if (port_held >= 0) close(port_held);
        snprintf(why, why_cap, "The model could not start on this machine.");
        return 500;
    }
    argv_list cmd = {0};
    argv_add(&cmd, program);
    const char *env_names[ENGINE_LAUNCH_ENV_CAP], *env_values[ENGINE_LAUNCH_ENV_CAP];
    char env_buf[ENGINE_LAUNCH_ENV_BYTES];
    int env_count = 0;
    char run_token[65] = "";
    char extra_text[4096] = "";
    char ttl_text[sizeof(g_instance.ttl)] = "";
    bool quiet_steps = false;
    {
        registry reg2;
        registry_load(&reg2, g_cfg.registry);
        const reg_entry *e2 = model_id ? registry_get(&reg2, model_id) : NULL;
        if (expected && !launch_files_match(expected, e2, pl, gh.arch)) {
            registry_free(&reg2);
            close(fds[0]);
            close(fds[1]);
            argv_free(&cmd);
            launch_give_back(&was, launch_run_id);
            if (port_held >= 0) close(port_held);
            snprintf(why, why_cap, "The local model or its companions changed while the launch was pending.");
            return 409;
        }
        el.model_ctx = (void *)e2;
        pthread_mutex_lock(&g_engine_mu);
        engine_command_line(&cmd, &el);
        pthread_mutex_unlock(&g_engine_mu);
        snprintf(extra_text, sizeof(extra_text), "%s", registry_value(e2, "extra_args"));
        env_count = engine_launch_environment(&el, env_buf, sizeof(env_buf),
                                              env_names, env_values, ENGINE_LAUNCH_ENV_CAP);
        if (pl && (pl->role[0] || pl->helper[0]) && env_count < 32 && cluster_run_token(launch_run_id, run_token)) {
            env_names[env_count] = "DS4_TP_TOKEN";
            env_values[env_count] = run_token;
            env_count++;
        }
        if (pl && pl->tensor && !any_peer_cable_up() && env_count < 32 &&
            !env_has_name(env_names, env_count, "DS4_TP_GATE_TIMEOUT_MS")) {
            env_names[env_count] = "DS4_TP_GATE_TIMEOUT_MS";
            env_values[env_count] = "8000";
            env_count++;
        }
        snprintf(ttl_text, sizeof(ttl_text), "%s", registry_value(e2, "ttl"));
        quiet_steps = engine_batch_log_quiet(&el);
        registry_free(&reg2);
    }
    const int status_child = engine_status_attach(0);
    if (status_child >= 0 && env_count < 31) {
        env_names[env_count] = "DS4_STATUS_FD";
        env_values[env_count] = "3";
        env_count++;
    }
    if (extra_text[0]) engine_drop_refused_words(&cmd, program, extra_text);
    char ran_with[sizeof(g_instance.ran_with)];
    engine_settings_given(&cmd, ran_with, sizeof(ran_with));
    {
        buf line = {0};
        for (int w = 0; w < cmd.count; w++) {
            if (w) buf_putc_write(&line, ' ');
            buf_puts(&line, cmd.word[w]);
        }
        log_line("launch: engine command line: %s", line.ptr ? line.ptr : "");
        buf_free(&line);
    }

    char **envp = engine_envp_build(env_names, env_values, env_count);
    if (!envp) {
        close(fds[0]);
        close(fds[1]);
        if (status_child >= 0) close(status_child);
        argv_free(&cmd);
        launch_give_back(&was, launch_run_id);
        if (port_held >= 0) close(port_held);
        snprintf(why, why_cap, "The model could not start on this machine: out of memory");
        return 500;
    }
    pthread_mutex_lock(&g_instance_mu);
    bool stopped = g_stop_generation != launch_generation || g_instance.state == RUN_STOPPING ||
        strcmp(g_instance.run_id, launch_run_id) != 0 || (cancelled && atomic_load(cancelled)) ||
        (transfer_guard && transfer_epoch() != *transfer_guard);
    pthread_mutex_unlock(&g_instance_mu);
    fflush(stdout);
    long lock_holder = 0;
    const bool freed = !stopped && engine_clear_stale_lock(&lock_holder);
    char *launch = freed ? malloc(sizeof(g_instance.launch)) : NULL;
    if (launch) argv_launch_json(&cmd, launch, sizeof(g_instance.launch));
    const bool tensor_lead = pl && pl->tensor && strcmp(pl->role, "coordinator") == 0;
    bool local_rank[EXPECTED_WORKERS_MAX];
    if (freed && tensor_lead) {
        for (int i = 0; i < pl->worker_count && i < EXPECTED_WORKERS_MAX; i++)
            local_rank[i] = pl->workers[i].port == g_cfg.port && host_is_local(pl->workers[i].host);
    }
    const bool coordinator_gone = freed && expected && expected->leader && !atomic_load(cancelled) &&
        !companion_run_current(expected->leader, expected->leader_port, launch_run_id);
    bool settings_changed = false;
    if (freed && expected && !coordinator_gone) {
        registry current;
        registry_load(&current, g_cfg.registry);
        settings_changed = !launch_files_match(expected, registry_get(&current, expected->id), pl, gh.arch);
        registry_free(&current);
    }
    pthread_mutex_lock(&g_instance_mu);
    stopped = stopped || g_stop_generation != launch_generation || g_instance.state == RUN_STOPPING ||
        strcmp(g_instance.run_id, launch_run_id) != 0 || (cancelled && atomic_load(cancelled)) ||
        (transfer_guard && transfer_epoch() != *transfer_guard);
    if (respect_load_hold) pthread_mutex_lock(&g_load_hold_mu);
    const bool held = respect_load_hold && load_held_locked(why, why_cap);
    if (replay_owner) pthread_mutex_lock(&g_reload_mu);
    const bool stale_replay = replay_owner && g_reload_owner != replay_owner;
    const bool expired = expected && expected->deadline && time(NULL) >= expected->deadline;
    const pid_t pid = stopped || held || stale_replay || expired || !freed || settings_changed || coordinator_gone ? -1 : fork();
    if (replay_owner && pid != 0) pthread_mutex_unlock(&g_reload_mu);
    if (respect_load_hold && pid != 0) pthread_mutex_unlock(&g_load_hold_mu);
    if (pid < 0) {
        pthread_mutex_unlock(&g_instance_mu);
        free(launch);
        engine_envp_free(envp);
        close(fds[0]);
        close(fds[1]);
        if (status_child >= 0) close(status_child);
        argv_free(&cmd);
        launch_give_back(&was, launch_run_id);
        if (port_held >= 0) close(port_held);
        if (stopped) {
            snprintf(why, why_cap, "The launch was stopped before the model started.");
            return 409;
        }
        if (held) {
            if (hold_refused) *hold_refused = true;
            return 409;
        }
        if (stale_replay) {
            snprintf(why, why_cap, "The remembered launch is no longer current.");
            return 409;
        }
        if (expired) {
            snprintf(why, why_cap, "The companion files took too long for this launch.");
            return 409;
        }
        if (settings_changed) {
            snprintf(why, why_cap, "The local model or its companions changed while the launch was pending.");
            return 409;
        }
        if (coordinator_gone) {
            snprintf(why, why_cap, "The coordinator is no longer answering for this run.");
            return 409;
        }
        if (!freed) {
            snprintf(why, why_cap, "An earlier model is still running on this machine (process %ld).", lock_holder);
            log_line("launch: refused: %s", why);
            return 409;
        }
        snprintf(why, why_cap, "The model could not start on this machine.");
        return 500;
    }
    if (pid == 0) {
        if (port_held >= 0) close(port_held);
        engine_exec_child(program, &cmd, envp, fds[1], status_child);
    }
    run_move(RUN_STARTING);
    snprintf(g_instance.model_id, sizeof(g_instance.model_id), "%s",
             model_id ? model_id : "");
    g_instance.port = port;
    g_instance.pid = pid;
    g_instance.started_at = now_sec();
    g_instance.last_error[0] = '\0';
    snprintf(g_instance.ttl, sizeof(g_instance.ttl), "%s", ttl_text);
    g_instance.idle_since = 0.0;
    instance_clear_wait();
    g_worker_connected = false;
    g_route_reported = false;
    g_route_complete = false;
    snprintf(g_instance.role, sizeof(g_instance.role), "%s", pl ? pl->role : "");
    snprintf(g_instance.layers, sizeof(g_instance.layers), "%s", pl ? pl->layers : "");
    g_instance.tensor_parallel = pl ? pl->tensor : false;
    g_instance.decode_leader = false;
    g_instance.helper = pl && pl->helper[0];
    g_instance.vision = el.vision;
    if (el.vision_why[0])
        snprintf(g_instance.vision_why, sizeof(g_instance.vision_why), "%s", el.vision_why);
    else if (!el.vision)
        snprintf(g_instance.vision_why, sizeof(g_instance.vision_why),
                 "This model does not take images.");
    else
        g_instance.vision_why[0] = '\0';
    g_instance.ctx = atoi(ctx);
    snprintf(g_instance.ran_with, sizeof(g_instance.ran_with), "%s", ran_with);
    snprintf(g_instance.launch, sizeof(g_instance.launch), "%s", launch ? launch : "");
    g_instance.table_count = 0;
    snprintf(g_instance.arch, sizeof(g_instance.arch), "%s", el.arch ? el.arch : "");
    memset(&g_tp_link, 0, sizeof(g_tp_link));
    g_stage_run_model[0] = '\0';
    g_stage_run_workers = 0;
    if (pl && !pl->tensor && pl->role[0] && strcmp(pl->role, "coordinator") == 0 && pl->worker_count >= 1) {
        for (int w = 0; w < pl->worker_count && w < EXPECTED_WORKERS_MAX; w++) {
            unsigned start = 0;
            if (!pl->workers[w].node[0] || sscanf(pl->workers[w].layers, "%u:", &start) != 1) { g_stage_run_workers = 0; break; }
            g_stage_run_start[g_stage_run_workers] = start;
            snprintf(g_stage_run_node[g_stage_run_workers++], sizeof(g_stage_run_node[0]), "%s", pl->workers[w].node);
        }
        if (g_stage_run_workers > 0) snprintf(g_stage_run_model, sizeof(g_stage_run_model), "%s", model_id);
    }
    memset(&g_pipe_link, 0, sizeof(g_pipe_link));
    if (pl && !pl->tensor && pl->coordinator[0]) {
        char hosts[256];
        snprintf(hosts, sizeof(hosts), "%s", pl->coordinator);
        char *sp = strrchr(hosts, ' ');
        if (sp) *sp = '\0';
        const char *last = strrchr(hosts, ',');
        snprintf(g_pipe_link.leader, sizeof(g_pipe_link.leader), "%s", last ? last + 1 : hosts);
        if (g_pipe_link.count < EXPECTED_WORKERS_MAX) {
            const int n = g_pipe_link.count++;
            snprintf(g_pipe_link.peer_host[n], sizeof(g_pipe_link.peer_host[n]), "%s", g_pipe_link.leader);
        }
    }
    if (pl && pl->tensor) {
        g_tp_link.active = true;
        if (tensor_lead) {
            for (int i = 0; i < pl->worker_count && i < EXPECTED_WORKERS_MAX; i++) {
                if (local_rank[i]) continue;
                snprintf(g_tp_link.peer_host[g_tp_link.peer_count++],
                         sizeof(g_tp_link.peer_host[0]), "%s", pl->workers[i].host);
            }
        } else if (pl->coordinator[0]) {
            char hosts[256];
            snprintf(hosts, sizeof(hosts), "%s", pl->coordinator);
            char *sp = strrchr(hosts, ' ');
            if (sp) *sp = '\0';
            const char *last = strrchr(hosts, ',');
            snprintf(g_tp_link.peer_host[0], sizeof(g_tp_link.peer_host[0]), "%s",
                     last ? last + 1 : hosts);
            g_tp_link.peer_count = 1;
        }
    }
    g_tp_workers.count = 0;
    if (tensor_lead) {
        int n = 0;
        for (int i = 0; i < pl->worker_count && i < EXPECTED_WORKERS_MAX; i++) {
            if (local_rank[i]) continue;
            snprintf(g_tp_workers.host[n], sizeof(g_tp_workers.host[n]), "%s",
                     pl->workers[i].host);
            g_tp_workers.port[n] = pl->workers[i].port;
            g_tp_workers.count = ++n;
        }
    }
    g_expected.count = 0;
    g_helper.count = 0;
    for (int i = 0; pl && pl->helper[0] && i < pl->worker_count && g_helper.count < EXPECTED_WORKERS_MAX; i++)
        if (pl->workers[i].helper) {
            const int hk = g_helper.count++;
            snprintf(g_helper.host[hk], sizeof(g_helper.host[hk]), "%s", pl->workers[i].host);
            g_helper.port[hk] = pl->workers[i].port;
        }
    if (pl && !pl->tensor && pl->worker_count > 0 && pl->role[0] &&
        strcmp(pl->role, "coordinator") == 0) {
        g_expected.count = pl->worker_count;
        for (int i = 0; i < pl->worker_count; i++) {
            snprintf(g_expected.host[i], sizeof(g_expected.host[i]), "%s",
                     pl->workers[i].host);
            g_expected.port[i] = pl->workers[i].port;
            snprintf(g_expected.layers[i], sizeof(g_expected.layers[i]), "%s",
                     pl->workers[i].layers);
            snprintf(g_expected.model_id[i], sizeof(g_expected.model_id[i]), "%s",
                     pl->workers[i].model_id);
        }
    }
    g_child_pid = pid;
    g_child_out = fds[0];
    if (started_run) memcpy(started_run, g_instance.run_id, sizeof(g_instance.run_id));
    pthread_mutex_unlock(&g_instance_mu);
    engine_envp_free(envp);
    free(launch);
    argv_free(&cmd);
    close(fds[1]);
    if (status_child >= 0) close(status_child);
    if (pl && pl->bench[0]) reload_forget(pl->bench);

    if (port_held >= 0) close(port_held);

    if (g_child_pid_path[0]) {
        char pid_line[32];
        const int pid_len = snprintf(pid_line, sizeof(pid_line), "%d\n", (int)pid);
        if (pid_len > 0 && (size_t)pid_len < sizeof(pid_line))
            (void)write_file_atomic(g_child_pid_path, pid_line, (size_t)pid_len);
    }
    const unsigned session = metrics_begin_session();
    log_line("starting %s on port %d", model_id ? model_id : model_path, port);
    engine_output *out = malloc(sizeof(*out));
    if (out) {
        *out = (engine_output){.fd = fds[0], .session = session, .quiet_steps = quiet_steps};
        pthread_t pump;
        if (pthread_create(&pump, NULL, pump_child, out) == 0) pthread_detach(pump);
        else { close(fds[0]); free(out); }
    } else {
        close(fds[0]);
    }
    pthread_t ready;
    if (pthread_create(&ready, NULL, await_ready, NULL) == 0) pthread_detach(ready);
    pthread_t watcher;
    if (pthread_create(&watcher, NULL, watch_child, (void *)(intptr_t)pid) == 0) {
        pthread_detach(watcher);
    }
    return 202;
}

int launch(const char *model_id, const char *model_path, const char *ctx,
           const placement *pl, const char *replaces, char *why, size_t why_cap) {
    return launch_with_cancel(model_id, model_path, ctx, pl, replaces, NULL, NULL, NULL, false, 0, NULL, NULL, why, why_cap);
}

void *pump_download(void *arg) {
    int fd = *(int *)arg;
    free(arg);
    char line[2048];
    size_t used = 0;
    char chunk[512];
    for (;;) {
        ssize_t n = read(fd, chunk, sizeof(chunk));
        if (n <= 0) break;
        for (ssize_t i = 0; i < n; i++) {
            if (chunk[i] == '\r' || chunk[i] == '\n' || used + 1 >= sizeof(line)) {
                line[used] = '\0';
                if (used) {
                    char *pct = strchr(line, '%');
                    char *start = pct;
                    if (pct) {
                        while (start > line && start[-1] >= '0' && start[-1] <= '9') start--;
                    }
                    if (pct && start < pct) {
                        int value = atoi(start);
                        pthread_mutex_lock(&g_dl.mu);
                        g_dl.percent = value;
                        g_dl.have_percent = true;
                        pthread_mutex_unlock(&g_dl.mu);
                    } else {
                        pthread_mutex_lock(&g_dl.mu);
                        snprintf(g_dl.stage, sizeof(g_dl.stage), "%.60s", line);
                        snprintf(g_dl.last_line, sizeof(g_dl.last_line), "%s", line);
                        pthread_mutex_unlock(&g_dl.mu);
                        log_line("%s", line);
                    }
                }
                used = 0;
            } else {
                line[used++] = chunk[i];
            }
        }
    }
    return NULL;
}

void stop_launched_workers(const char hosts[][128], const int *ports, int count) {
    buf who = {0};
    buf_puts(&who, "{\"by\":");
    json_escape(&who, g_node.friendly_name[0] ? g_node.friendly_name : g_node.node_id);
    buf_puts(&who, "}");
    for (int w = 0; w < count; w++) {
        if (!hosts[w][0] || ports[w] <= 0) continue;
        char ip[64] = "";
        if (!peer_ip(hosts[w], ports[w], ip, sizeof(ip)))
            snprintf(ip, sizeof(ip), "%s", hosts[w]);
        buf reply = {0};
        const int status = peer_send("DELETE", ip, ports[w], "/instance",
                                     who.ptr ? who.ptr : "", &reply);
        buf_free(&reply);
        if (status == 200)
            log_line("stop: asked %s:%d to stop", hosts[w], ports[w]);
        else if (status == 0)
            log_line("stop: %s:%d did not respond", hosts[w], ports[w]);
        else
            log_line("stop: %s:%d refused (HTTP %d)", hosts[w], ports[w], status);
    }
    buf_free(&who);
}

void stop_model(const char *reason) {
    stop_model_run(NULL, reason);
}

bool stop_model_run(const char *only_run, const char *reason) {
    if (!reason || !reason[0]) reason = "no reason was given";
    pthread_mutex_lock(&g_instance_mu);
    if (only_run && (strcmp(g_instance.run_id, only_run) != 0 ||
                     g_instance.state == RUN_STOPPING ||
                     g_instance.state == RUN_OFF)) {
        pthread_mutex_unlock(&g_instance_mu);
        return false;
    }
    pid_t pid = g_child_pid;
    double ran = g_instance.started_at > 0 ? now_sec() - g_instance.started_at : 0.0;
    run_move(RUN_STOPPING);
    g_stop_generation++;
    pthread_mutex_unlock(&g_instance_mu);
    if (pid > 0) {
        log_line("stopping %s (pid %d): %s", g_instance.model_id[0] ? g_instance.model_id : "the model",
                 (int)pid, reason);
        g_engine_persisting = false;
        kill(pid, SIGTERM);
        bool exited = false;
        const double asked_at = now_sec();
        double deadline = asked_at + 10.0;
        for (;;) {
            int status = 0;
            const pid_t reaped = waitpid(pid, &status, WNOHANG);
            if (reaped == pid || (reaped < 0 && errno == ECHILD)) {
                exited = true;
                break;
            }
            if (g_engine_persisting && deadline < asked_at + 120.0) deadline = asked_at + 120.0;
            if (now_sec() >= deadline) break;
            usleep(100000);
        }
        if (!exited)
            log_line("stop: engine didn't exit %s; sent SIGKILL",
                     g_engine_persisting ? "after 2m persisting KV cache"
                                         : "after 10s");
        kill(pid, SIGKILL);
        engine_wait_reaped(pid, "the engine");
    }
    extra_ranks_stop();
    pthread_mutex_lock(&g_instance_mu);
    g_child_pid = 0;
    g_instance.pid = 0;
    g_instance.port = 0;
    if (ran > 0.0) g_instance.last_uptime = ran;
    g_instance.started_at = 0;
    g_instance.role[0] = '\0';
    g_instance.layers[0] = '\0';
    g_instance.vision = false;
    g_instance.vision_why[0] = '\0';
    g_instance.ran_with[0] = '\0';
    g_instance.launch[0] = '\0';
    g_instance.arch[0] = '\0';
    g_instance.ctx = 0;
    g_instance.table_count = 0;
    if (g_instance.run_id[0])
        snprintf(g_instance.stopped_run, sizeof(g_instance.stopped_run), "%s", g_instance.run_id);
    snprintf(g_instance.stopped_reason, sizeof(g_instance.stopped_reason), "%s", reason ? reason : "");
    g_instance.run_id[0] = '\0';
    g_instance.model_id[0] = '\0';
    g_instance.watches_name[0] = '\0';
    g_instance.watches_hosts[0] = '\0';
    g_instance.watches_port = 0;
    g_instance.tensor_parallel = false;
    g_instance.decode_leader = false;
    g_instance.helper = false;
    g_instance.ttl[0] = '\0';
    g_instance.idle_since = 0.0;
    instance_clear_wait();
    char w_host[2 * EXPECTED_WORKERS_MAX][128];
    int w_port[2 * EXPECTED_WORKERS_MAX];
    int w_count = 0;
    for (int w = 0; w < g_expected.count && w < EXPECTED_WORKERS_MAX; w++) {
        snprintf(w_host[w_count], sizeof(w_host[0]), "%s", g_expected.host[w]);
        w_port[w_count++] = g_expected.port[w];
    }
    for (int w = 0; w < g_tp_workers.count && w < EXPECTED_WORKERS_MAX; w++) {
        snprintf(w_host[w_count], sizeof(w_host[0]), "%s", g_tp_workers.host[w]);
        w_port[w_count++] = g_tp_workers.port[w];
    }
    for (int w = 0; w < g_helper.count && w < EXPECTED_WORKERS_MAX && w_count < 2 * EXPECTED_WORKERS_MAX; w++) {
        snprintf(w_host[w_count], sizeof(w_host[0]), "%s", g_helper.host[w]);
        w_port[w_count++] = g_helper.port[w];
    }
    g_helper.count = 0;
    g_expected.count = 0;
    g_tp_workers.count = 0;
    run_move(RUN_OFF);
    if (g_child_pid_path[0]) unlink(g_child_pid_path);
    pthread_mutex_unlock(&g_instance_mu);
    engine_status_mark_stopped(0);
    if (pid > 0) log_line("the model stopped: %s", reason);
    stop_launched_workers((const char (*)[128])w_host, w_port, w_count);
    return true;
}

bool ttl_digits(const char *s) {
    if (!s || !s[0]) return false;
    for (const char *p = s; *p; p++)
        if (*p < '0' || *p > '9') return false;
    return true;
}

void *ttl_loop(void *arg) {
    (void)arg;
    long was_requests = -1, was_errors = -1;
    long long was_prompt = -1, was_completion = -1, was_steps = -1;
    for (;;) {
        sleep(1);
        const double now = now_sec();
        char model_ttl[sizeof(g_instance.ttl)];
        char model_id[sizeof(g_instance.model_id)];
        bool ready = false, slice = false;
        pthread_mutex_lock(&g_instance_mu);
        ready = g_child_pid > 0 && g_instance.state == RUN_READY;
        slice = role_is_slice(g_instance.role);
        snprintf(model_ttl, sizeof(model_ttl), "%s", g_instance.ttl);
        snprintf(model_id, sizeof(model_id), "%s", g_instance.model_id);
        pthread_mutex_unlock(&g_instance_mu);
        int ttl = ttl_effective_seconds(model_ttl);
        const int waiting_idle = load_hold_waiting_idle();
        const bool cut = waiting_idle && (ttl == 0 || waiting_idle < ttl);
        if (cut) ttl = waiting_idle;
        if (!ready || ttl == 0 || slice) continue;
        bool moved = false, holding = false;
        pthread_mutex_lock(&g_metrics.mu);
        holding = g_metrics.open_requests > 0
            || (g_metrics.worker_open &&
                now - g_metrics.worker_last < metrics_worker_quiet_limit_locked());
        moved = g_metrics.requests_total != was_requests
            || g_metrics.requests_errors != was_errors
            || g_metrics.prompt_tokens_total != was_prompt
            || g_metrics.completion_tokens_total != was_completion
            || g_metrics.worker_steps != was_steps;
        was_requests = g_metrics.requests_total;
        was_errors = g_metrics.requests_errors;
        was_prompt = g_metrics.prompt_tokens_total;
        was_completion = g_metrics.completion_tokens_total;
        was_steps = g_metrics.worker_steps;
        pthread_mutex_unlock(&g_metrics.mu);
        pthread_mutex_lock(&g_instance_mu);
        if (moved || holding || !g_instance.idle_since) {
            g_instance.idle_since = now;
            pthread_mutex_unlock(&g_instance_mu);
            continue;
        }
        const double idle = now - g_instance.idle_since;
        if (idle < (double)ttl) {
            pthread_mutex_unlock(&g_instance_mu);
            continue;
        }
        g_instance.idle_since = 0.0;
        pthread_mutex_unlock(&g_instance_mu);
        if (cut) {
            char by[128] = "";
            load_hold_until(by, sizeof(by));
            log_line("unloading %s: idle for %.0f s while %s waits for this machine",
                     model_id[0] ? model_id : "model", idle, by[0] ? by : "a queue job");
        } else {
            log_line("unloading %s: idle for %.0f s",
                     model_id[0] ? model_id : "model", idle);
        }
        reload_arm();
        char why[96];
        snprintf(why, sizeof(why), "idle for %.0f s (ttl %d s)", idle, ttl);
        stop_model(why);
    }
    return NULL;
}

static bool serving_ids_has(const char ids[][RELOAD_SERVED_ID], int count, const char *want) {
    for (int i = 0; i < count; i++)
        if (strcmp(ids[i], want) == 0) return true;
    return false;
}

static bool serving_family_alias_matches(const char *asked, const char *arch,
                                         const char ids[][RELOAD_SERVED_ID], int count) {
    if (!asked || !asked[0]) return false;
    const char *fam = arch && arch[0] ? gguf_arch_family(arch) : "";
    const bool any_ds = serving_ids_has(ids, count, "deepseek-v4-flash") ||
                        serving_ids_has(ids, count, "deepseek-v4-pro") ||
                        serving_ids_has(ids, count, "deepseek-v4.1-flash") ||
                        (count == 0 && (strcmp(fam, "deepseek4") == 0 || strcmp(fam, "deepseek41") == 0));
    if (any_ds) {
        if (strcmp(asked, "deepseek-chat") == 0 || strcmp(asked, "deepseek-reasoner") == 0)
            return true;
        if (count == 0 && strcmp(fam, "deepseek4") == 0 &&
            (strcmp(asked, "deepseek-v4-flash") == 0 || strcmp(asked, "deepseek-v4-pro") == 0))
            return true;
        if (count == 0 && strcmp(fam, "deepseek41") == 0 &&
            strcmp(asked, "deepseek-v4.1-flash") == 0)
            return true;
    }
    if (serving_ids_has(ids, count, "qwen3.8-flash-next") ||
        (count == 0 && strcmp(fam, "qwen4exp") == 0)) {
        if (strcmp(asked, "qwen3.8-flash-next") == 0 ||
            strcmp(asked, "qwen3.8-flash-next-chat") == 0 ||
            strcmp(asked, "qwen3.8-flash-next-reasoner") == 0 ||
            strcmp(asked, "qwen3.8-flash-next-no-think") == 0 ||
            strcmp(asked, "qwen3.8-flash-next-nothink") == 0 ||
            strcmp(asked, "qwen/qwen3.8-flash-next") == 0 ||
            strcmp(asked, "qwen/qwen3.8-flash-next-chat") == 0 ||
            strcmp(asked, "qwen/qwen3.8-flash-next-reasoner") == 0)
            return true;
    }
    if (serving_ids_has(ids, count, "glm-5.2") ||
        (count == 0 && strcmp(fam, "glm-dsa") == 0)) {
        if (strcmp(asked, "glm-5.2") == 0 ||
            strcmp(asked, "glm-5.2-chat") == 0 ||
            strcmp(asked, "glm-5.2-reasoner") == 0 ||
            strcmp(asked, "glm-5.2-no-think") == 0 ||
            strcmp(asked, "glm-5.2-nothink") == 0 ||
            strcmp(asked, "zai/glm-5.2") == 0 ||
            strcmp(asked, "zai/glm-5.2-chat") == 0 ||
            strcmp(asked, "zai/glm-5.2-reasoner") == 0)
            return true;
    }
    if (serving_ids_has(ids, count, "glm-5.3") ||
        (count == 0 && strcmp(fam, "glm-dsa") == 0)) {
        if (strcmp(asked, "glm-5.3") == 0 ||
            strcmp(asked, "glm-5.3-chat") == 0 ||
            strcmp(asked, "glm-5.3-reasoner") == 0 ||
            strcmp(asked, "glm-5.3-no-think") == 0 ||
            strcmp(asked, "glm-5.3-nothink") == 0 ||
            strcmp(asked, "zai/glm-5.3") == 0 ||
            strcmp(asked, "zai/glm-5.3-chat") == 0 ||
            strcmp(asked, "zai/glm-5.3-reasoner") == 0)
            return true;
    }
    if (serving_ids_has(ids, count, "glm-5.3-flash") ||
        (count == 0 && strcmp(fam, "glm5-next") == 0)) {
        if (strcmp(asked, "glm-5.3-flash") == 0 ||
            strcmp(asked, "glm-5.3-flash-chat") == 0 ||
            strcmp(asked, "glm-5.3-flash-reasoner") == 0 ||
            strcmp(asked, "glm-5.3-flash-no-think") == 0 ||
            strcmp(asked, "glm-5.3-flash-nothink") == 0 ||
            strcmp(asked, "zai/glm-5.3-flash") == 0 ||
            strcmp(asked, "zai/glm-5.3-flash-chat") == 0 ||
            strcmp(asked, "zai/glm-5.3-flash-reasoner") == 0)
            return true;
    }
    if (serving_ids_has(ids, count, "muse-spark") ||
        (count == 0 && strcmp(fam, "muse-spark") == 0)) {
        if (strcmp(asked, "muse-spark") == 0 || strcmp(asked, "muse-spark-open") == 0)
            return true;
    }
    if (count == 0 && gguf_arch_is_hy4(fam) && strcmp(asked, "hy4-flash") == 0)
        return true;
    if (count == 0 && strcmp(fam, "ergo") == 0 && strcmp(asked, "amazon-ergo") == 0)
        return true;
    if (serving_ids_has(ids, count, "mistral-5-nano") ||
        (count == 0 && strcmp(fam, "mistral5") == 0)) {
        if (strcmp(asked, "mistral-5") == 0 || strcmp(asked, "mistral-5-nano") == 0 ||
            strcmp(asked, "mistral5-nano") == 0)
            return true;
    }
    return false;
}

bool serving_name_matches(const char *asked, const char *loaded) {
    if (loaded[0] && strcmp(asked, loaded) == 0) return true;
    char arch[sizeof(g_instance.arch)] = "";
    run_state state = RUN_OFF;
    pthread_mutex_lock(&g_instance_mu);
    const pid_t child = g_child_pid;
    state = g_instance.state;
    snprintf(arch, sizeof(arch), "%s", g_instance.arch);
    pthread_mutex_unlock(&g_instance_mu);
    char ids[RELOAD_SERVED_MAX][RELOAD_SERVED_ID];
    int count = 0;
    bool have = false;
    pthread_mutex_lock(&g_serving_mu);
    if (child > 0 && g_serving_pid == child) {
        have = true;
        count = g_serving_count;
        memcpy(ids, g_serving_ids, sizeof(ids));
    }
    pthread_mutex_unlock(&g_serving_mu);
    if (!have && child > 0 && state == RUN_READY) {
        char *body = malloc(V1_MODELS_BODY);
        if (body && models_own_fetch(body, V1_MODELS_BODY))
            count = models_ids(body, ids, RELOAD_SERVED_MAX);
        free(body);
        pthread_mutex_lock(&g_instance_mu);
        const bool same = g_child_pid == child;
        pthread_mutex_unlock(&g_instance_mu);
        if (same && count > 0) {
            pthread_mutex_lock(&g_serving_mu);
            memcpy(g_serving_ids, ids, sizeof(ids));
            g_serving_count = count;
            g_serving_pid = child;
            pthread_mutex_unlock(&g_serving_mu);
        }
    }
    if (serving_ids_has(ids, count, asked)) return true;
    return serving_family_alias_matches(asked, arch, ids, count);
}

bool machine_instance(const char *node, machine_inst *mi) {
    memset(mi, 0, sizeof(*mi));
    if (strcmp(node, g_node.node_id) == 0) {
        pthread_mutex_lock(&g_instance_mu);
        snprintf(mi->state, sizeof(mi->state), "%s", run_state_name(g_instance.state));
        snprintf(mi->role, sizeof(mi->role), "%s", g_instance.role);
        snprintf(mi->run_id, sizeof(mi->run_id), "%s", g_instance.run_id);
        snprintf(mi->model, sizeof(mi->model), "%s", g_instance.model_id);
        snprintf(mi->last_error, sizeof(mi->last_error), "%s", g_instance.last_error);
        mi->bench = g_instance.bench_id[0] != '\0';
        pthread_mutex_unlock(&g_instance_mu);
        mi->in_flight = answers_in_flight();
        return true;
    }
    char host[256];
    int port = 0;
    bool self = false;
    if (!machine_address(node, host, sizeof(host), &port, &self)) return false;
    char *body = malloc(PEER_SUPERVISOR_BODY);
    if (!body) return false;
    bool ok = http_get_within(host, port, "/supervisor", body, PEER_SUPERVISOR_BODY, 5000);
    if (ok) {
        jv *sup = jv_parse(body);
        const jv *inst = jv_get(sup, "instance");
        snprintf(mi->state, sizeof(mi->state), "%s", jv_s(jv_get(inst, "state")));
        snprintf(mi->role, sizeof(mi->role), "%s", jv_s(jv_get(inst, "role")));
        snprintf(mi->run_id, sizeof(mi->run_id), "%s", jv_s(jv_get(inst, "runId")));
        snprintf(mi->model, sizeof(mi->model), "%s", jv_s(jv_get(inst, "modelId")));
        snprintf(mi->last_error, sizeof(mi->last_error), "%s", jv_s(jv_get(inst, "lastError")));
        mi->in_flight = (int)jv_num(jv_get(inst, "answersInFlight"), 0);
        mi->bench = jv_truthy(jv_get(inst, "benchmark"));
        ok = sup != NULL;
        jv_free(sup);
    }
    free(body);
    return ok;
}

void machine_name(const char *node, char *out, size_t cap) {
    if (strcmp(node, g_node.node_id) == 0) { snprintf(out, cap, "this machine"); return; }
    snprintf(out, cap, "%s", node);
    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    for (int i = 0; snap && i < peerc; i++)
        if (!strcmp(snap[i].node_id, node) && snap[i].name[0]) { snprintf(out, cap, "%s", snap[i].name); break; }
    free(snap);
}

static void reload_remember(const char *body, const char *model_id, const placement *pl,
                            const char *ctx, const char *run, uint64_t owner) {
    if (!body || !model_id || !model_id[0]) return;
    {
        char by[96] = "";
        json_field(body, "by", by, sizeof(by));
        if (strcmp(by, "jucee-test") == 0) return;
    }
    char held_by[128] = "";
    const bool held = load_hold_until(held_by, sizeof(held_by)) != 0;
    if (role_is_slice(pl->role)) {
        char was[sizeof(g_reload_model)] = "";
        pthread_mutex_lock(&g_reload_mu);
        if (g_reload_body[0] && held) {
            snprintf(was, sizeof(was), "%s", g_reload_model);
            pthread_mutex_unlock(&g_reload_mu);
            log_line("reload: running as a slice while %s has machines reserved; keeping %s for auto-reload",
                     held_by, was);
            return;
        }
        if (g_reload_body[0]) {
            reload_change_locked();
            snprintf(was, sizeof(was), "%s", g_reload_model);
            g_reload_body[0] = '\0';
            g_reload_model[0] = '\0';
            g_reload_at = 0;
            g_reload_served_count = 0;
            g_reload_armed = false;
        }
        pthread_mutex_unlock(&g_reload_mu);
        if (!was[0]) return;
        reload_record_write();
        log_line("reload: now running as a slice of another machine's run; cleared auto-reload for %s", was);
        return;
    }
    if (owner) pthread_mutex_lock(&g_instance_mu);
    pthread_mutex_lock(&g_reload_mu);
    if (owner) {
        const bool current = g_reload_owner == owner && strcmp(g_instance.run_id, run) == 0 &&
            run_state_up(g_instance.state);
        pthread_mutex_unlock(&g_instance_mu);
        if (!current) {
            pthread_mutex_unlock(&g_reload_mu);
            return;
        }
    }
    if (held) {
        char kept[sizeof(g_reload_model)];
        snprintf(kept, sizeof(kept), "%s", g_reload_model);
        pthread_mutex_unlock(&g_reload_mu);
        if (kept[0])
            log_line("reload: launched %s while %s has machines reserved; keeping %s for auto-reload",
                     model_id, held_by, kept);
        else
            log_line("reload: launched %s while %s has machines reserved; won't remember for auto-reload",
                     model_id, held_by);
        return;
    }
    static const char *const drop_topup[] = { "allowTopup" };
    char *stripped = strip_top_keys(body, drop_topup, 1);
    const char *save_body = stripped ? stripped : body;
    reload_keep_last_locked(save_body, model_id, owner);
    const bool frozen = g_reload_frozen_until > (double)time(NULL);
    if (frozen) {
        if (!g_reload_body[0] || strcmp(save_body, g_reload_body) == 0) {
            g_reload_frozen_until = (double)time(NULL) + 1800.0;
        } else {
            char kept[sizeof(g_reload_model)];
            snprintf(kept, sizeof(kept), "%s", g_reload_model);
            pthread_mutex_unlock(&g_reload_mu);
            free(stripped);
            log_line("reload: launched %s while %s is saved for auto-reload; keeping %s",
                     model_id, kept, kept);
            return;
        }
    }
    if (!owner) reload_change_locked();
    if (strcmp(model_id, g_reload_model) != 0) g_reload_served_count = 0;
    if (strlen(save_body) < sizeof(g_reload_body)) {
        if (strncmp(save_body, "{\"ctx\"", 6) == 0)
            snprintf(g_reload_body, sizeof(g_reload_body), "%s", save_body);
        else
            snprintf(g_reload_body, sizeof(g_reload_body), "{\"ctx\":\"%s\",%s", ctx, save_body + 1);
        snprintf(g_reload_model, sizeof(g_reload_model), "%s", model_id);
        if (!owner || g_reload_at == 0) g_reload_at = (double)time(NULL);
        g_reload_armed = false;
    } else {
        g_reload_body[0] = '\0';
        g_reload_model[0] = '\0';
        g_reload_at = 0;
        log_line("reload: launch config for %s is too large to save for auto-reload", model_id);
    }
    pthread_mutex_unlock(&g_reload_mu);
    free(stripped);
    reload_record_write();
}

static void reload_keep_last_locked(const char *body, const char *model_id, uint64_t owner) {
    if (!body || !model_id || !model_id[0]) return;
    if (strlen(body) >= sizeof(g_launch_body[0])) return;
    int slot = -1;
    for (int i = 0; i < 4; i++) {
        if (g_launch_model[i][0] && strcmp(g_launch_model[i], model_id) == 0) { slot = i; break; }
        if (!g_launch_model[i][0] && slot < 0) slot = i;
    }
    if (slot < 0) slot = 0;
    snprintf(g_launch_model[slot], sizeof(g_launch_model[slot]), "%s", model_id);
    snprintf(g_launch_body[slot], sizeof(g_launch_body[slot]), "%s", body);
    g_launch_at[slot] = owner && g_reload_at != 0 ? g_reload_at : (double)time(NULL);
}

void reload_restore_last(const char *model_id) {
    if (!model_id || !model_id[0]) return;
    const bool held = load_hold_until(NULL, 0) != 0;
    pthread_mutex_lock(&g_reload_mu);
    for (int i = 0; i < 4; i++) {
        if (strcmp(g_launch_model[i], model_id) != 0 || !g_launch_body[i][0]) continue;
        if (strcmp(g_reload_model, model_id) != 0 && !(held && g_reload_body[0])) {
            reload_change_locked();
            snprintf(g_reload_body, sizeof(g_reload_body), "%s", g_launch_body[i]);
            snprintf(g_reload_model, sizeof(g_reload_model), "%s", model_id);
            g_reload_at = g_launch_at[i];
            g_reload_served_count = 0;
            g_reload_armed = false;
            log_line("reload: restored saved auto-reload launch for %s after stopping", model_id);
        }
        break;
    }
    log_line("reload: stopped %s (saved: %s, %s, %s, %s; auto-reload: %s)",
             model_id,
             g_launch_model[0][0] ? g_launch_model[0] : "none",
             g_launch_model[1][0] ? g_launch_model[1] : "none",
             g_launch_model[2][0] ? g_launch_model[2] : "none",
             g_launch_model[3][0] ? g_launch_model[3] : "none",
             g_reload_model[0] ? g_reload_model : "none");
    pthread_mutex_unlock(&g_reload_mu);
    reload_record_write();
}

static void reload_change_locked(void) {
    g_reload_generation++;
    g_reload_owner = 0;
}

void reload_finish(uint64_t owner, bool retry) {
    if (!owner) return;
    pthread_mutex_lock(&g_reload_mu);
    const bool current = g_reload_owner == owner;
    if (current) {
        g_reload_owner = 0;
        if (retry) g_reload_armed = true;
    }
    pthread_mutex_unlock(&g_reload_mu);
    if (current && retry) reload_record_write();
}

static void reload_forget(const char *bench) {
    char was[sizeof(g_reload_model)] = "";
    pthread_mutex_lock(&g_reload_mu);
    if (g_reload_body[0]) {
        reload_change_locked();
        snprintf(was, sizeof(was), "%s", g_reload_model);
        g_reload_body[0] = '\0';
        g_reload_model[0] = '\0';
        g_reload_at = 0;
        g_reload_served_count = 0;
        g_reload_armed = false;
    }
    pthread_mutex_unlock(&g_reload_mu);
    if (!was[0]) return;
    reload_record_write();
    log_line("reload: benchmark %s taking this machine; cleared auto-reload for %s",
             bench, was);
}

bool reload_superseded(uint64_t generation, const char *model_id, const char *by) {
    pthread_mutex_lock(&g_reload_mu);
    if (g_reload_generation != generation || !g_reload_armed || g_reload_owner ||
        strcmp(g_reload_model, model_id) != 0) {
        pthread_mutex_unlock(&g_reload_mu);
        return false;
    }
    reload_change_locked();
    g_reload_body[0] = '\0';
    g_reload_model[0] = '\0';
    g_reload_at = 0;
    g_reload_served_count = 0;
    g_reload_armed = false;
    pthread_mutex_unlock(&g_reload_mu);
    reload_record_write();
    log_line("reload: %s was launched more recently on %s; clearing local auto-reload", model_id, by);
    return true;
}

void reload_arm(void) {
    char served[RELOAD_SERVED_MAX][RELOAD_SERVED_ID];
    int served_count = 0;
    char body[8192];
    const bool answered = models_own_fetch(body, sizeof(body));
    if (answered) served_count = models_ids(body, served, RELOAD_SERVED_MAX);
    char running[sizeof(g_instance.model_id)];
    pthread_mutex_lock(&g_instance_mu);
    snprintf(running, sizeof(running), "%s", g_instance.model_id);
    pthread_mutex_unlock(&g_instance_mu);
    const bool held = load_hold_until(NULL, 0) != 0;
    pthread_mutex_lock(&g_reload_mu);
    if (g_reload_body[0]) {
        if (!g_reload_armed && !g_reload_owner) g_reload_generation++;
        g_reload_armed = true;
        if (answered && (!held || strcmp(running, g_reload_model) == 0)) {
            memcpy(g_reload_served, served, sizeof(served));
            g_reload_served_count = served_count;
        }
    }
    pthread_mutex_unlock(&g_reload_mu);
    reload_record_write();
}

void reload_freeze(bool test_round) {
    pthread_mutex_lock(&g_reload_mu);
    g_reload_frozen_until = test_round ? (double)time(NULL) + 1800.0 : 0;
    pthread_mutex_unlock(&g_reload_mu);
    reload_record_write();
}

bool reload_name_matches(const char *asked) {
    if (strcmp(asked, g_reload_model) == 0) return true;
    for (int i = 0; i < g_reload_served_count; i++)
        if (strcmp(asked, g_reload_served[i]) == 0) return true;
    return false;
}

bool reload_worker_busy(const char *body, const char *reserved_run, char *why, size_t cap) {
    placement pl;
    placement_read(body, &pl);
    for (int i = 0; i < pl.worker_count; i++) {
        const placement_worker *w = &pl.workers[i];
        if (!w->host[0] || w->port <= 0) continue;
        char answer[16384];
        if (!http_get_within(w->host, w->port, "/instance", answer, sizeof(answer), 1500)) continue;
        char state[32] = "", model[128] = "";
        json_top_field(answer, "state", state, sizeof(state));
        json_top_field(answer, "modelId", model, sizeof(model));
        if (!state[0] || run_state_from_name(state) == RUN_OFF || run_state_from_name(state) == RUN_FAILED) continue;
        if (reserved_run) {
            char run[48] = "";
            json_top_field(answer, "runId", run, sizeof(run));
            if (strcmp(run, reserved_run) == 0) continue;
        }
        snprintf(why, cap, "The remembered launch needs %s:%d, which now runs %s.",
                 w->host, w->port, model[0] ? model : "another model");
        return true;
    }
    return false;
}

static void reload_record_path(char *out, size_t cap) {
    const char *at = strrchr(g_cfg.registry, '/');
    if (!at) { snprintf(out, cap, "reload.json"); return; }
    snprintf(out, cap, "%.*s/reload.json", (int)(at - g_cfg.registry), g_cfg.registry);
}

void reload_record_write(void) {
    char body[sizeof(g_reload_body)];
    char model[sizeof(g_reload_model)];
    char served[RELOAD_SERVED_MAX][RELOAD_SERVED_ID];
    int served_count;
    bool armed;
    double frozen, launched;
    char last_model[sizeof(g_launch_model[0])];
    char last_body[sizeof(g_launch_body[0])];
    double last_at;
    pthread_mutex_lock(&g_reload_record_mu);
    pthread_mutex_lock(&g_reload_mu);
    memcpy(body, g_reload_body, sizeof(body));
    memcpy(model, g_reload_model, sizeof(model));
    memcpy(served, g_reload_served, sizeof(served));
    memcpy(last_model, g_launch_model[0], sizeof(last_model));
    memcpy(last_body, g_launch_body[0], sizeof(last_body));
    last_at = g_launch_at[0];
    served_count = g_reload_served_count;
    armed = g_reload_armed;
    frozen = g_reload_frozen_until;
    launched = g_reload_at;
    pthread_mutex_unlock(&g_reload_mu);
    char path[MAX_PATH_LEN];
    reload_record_path(path, sizeof(path));
    if (!model[0] || !body[0]) {
        unlink(path);
        pthread_mutex_unlock(&g_reload_record_mu);
        return;
    }
    buf b = {0};
    buf_puts(&b, "{\"model\":");
    json_escape(&b, model);
    buf_puts(&b, ",\"armed\":");
    buf_puts(&b, armed ? "true" : "false");
    buf_printf(&b, ",\"frozenUntil\":%.0f,\"launchedAt\":%.0f", frozen, launched);
    buf_puts(&b, ",\"served\":[");
    for (int i = 0; i < served_count; i++) {
        if (i) buf_puts(&b, ",");
        json_escape(&b, served[i]);
    }
    buf_puts(&b, "],\"body\":");
    json_escape(&b, body);
    buf_puts(&b, ",\"lastModel\":");
    json_escape(&b, last_model);
    buf_puts(&b, ",\"lastBody\":");
    json_escape(&b, last_body);
    buf_printf(&b, ",\"lastLaunchedAt\":%.0f", last_at);
    buf_puts(&b, "}\n");
    if (!write_file_atomic(path, b.ptr ? b.ptr : "", b.len))
        log_line("reload: failed to write auto-reload state to %s: %s",
                 path, strerror(errno));
    buf_free(&b);
    pthread_mutex_unlock(&g_reload_record_mu);
}

void reload_record_load(void) {
    char path[MAX_PATH_LEN];
    reload_record_path(path, sizeof(path));
    FILE *f = fopen(path, "r");
    if (!f) return;
    char file[4 * sizeof(g_reload_body)];
    size_t n = fread(file, 1, sizeof(file) - 1, f);
    fclose(f);
    file[n] = '\0';
    char model[sizeof(g_reload_model)] = "";
    char body[sizeof(g_reload_body)] = "";
    if (n >= sizeof(file) - 1) {
        log_line("reload: auto-reload state at %s exceeds %zu bytes; ignoring",
                 path, sizeof(file));
        return;
    }
    json_field(file, "model", model, sizeof(model));
    json_field(file, "body", body, sizeof(body));
    char last_model[sizeof(g_launch_model[0])] = "";
    char last_body[sizeof(g_launch_body[0])] = "";
    json_field(file, "lastModel", last_model, sizeof(last_model));
    json_field(file, "lastBody", last_body, sizeof(last_body));
    if (!model[0] || !body[0]) {
        log_line("reload: auto-reload state at %s missing %s; ignoring",
                 path, model[0] ? "body" : "model");
        return;
    }
    pthread_mutex_lock(&g_reload_mu);
    snprintf(g_reload_model, sizeof(g_reload_model), "%s", model);
    snprintf(g_reload_body, sizeof(g_reload_body), "%s", body);
    snprintf(g_launch_model[0], sizeof(g_launch_model[0]), "%s", last_model);
    snprintf(g_launch_body[0], sizeof(g_launch_body[0]), "%s", last_body);
    const char *last_at = strstr(file, "\"lastLaunchedAt\":");
    g_launch_at[0] = last_at ? strtod(last_at + 17, NULL) : 0;
    g_reload_armed = strstr(file, "\"armed\":true") != NULL;
    const char *frozen_at = strstr(file, "\"frozenUntil\":");
    g_reload_frozen_until = frozen_at ? strtod(frozen_at + 14, NULL) : 0;
    const char *launched_at = strstr(file, "\"launchedAt\":");
    g_reload_at = launched_at ? strtod(launched_at + 13, NULL) : 0;
    g_reload_served_count = 0;
    const char *at = strstr(file, "\"served\":");
    if (at && (at = strchr(at, '['))) {
        at++;
        while (g_reload_served_count < RELOAD_SERVED_MAX) {
            while (*at == ' ' || *at == ',') at++;
            if (*at != '"') break;
            char id[RELOAD_SERVED_ID] = "";
            size_t j = 0;
            at++;
            while (*at && *at != '"' && j + 1 < sizeof(id)) id[j++] = *at++;
            if (*at == '"') at++;
            if (!id[0]) break;
            snprintf(g_reload_served[g_reload_served_count++], RELOAD_SERVED_ID,
                     "%s", id);
        }
    }
    pthread_mutex_unlock(&g_reload_mu);
    log_line("reload: restored auto-reload state for %s", model);
}

static bool ceiling_pin_bad(const char *pin, char *why, size_t why_cap) {
    if (!pin[0]) return false;
    char *end = NULL;
    const long v = strtol(pin, &end, 10);
    if (end && *end == '\0' && v >= 1 && v <= 1000) return false;
    snprintf(why, why_cap, "The memory share is a whole number from 1 to 1000.");
    return true;
}

static bool worker_identity(const char *addr, int port, char *node, size_t cap) {
    char answer[PEER_SUPERVISOR_BODY];
    node[0] = '\0';
    if (!http_get_within(addr, port, "/supervisor", answer, sizeof(answer), 1500)) return false;
    json_top_field(answer, "nodeId", node, cap);
    return node[0] != '\0';
}

static void worker_address(placement_worker *w) {
    if (!peer_ip(w->host, w->port, w->address, sizeof(w->address)) &&
        !resolve_v4(w->host, w->address, sizeof(w->address)))
        snprintf(w->address, sizeof(w->address), "%s", w->host);
}

static void host_list_append(char *list, size_t cap, const char *host) {
    if (!list || !cap || !host || !host[0]) return;
    const size_t hlen = strlen(host);
    for (const char *p = list; *p; ) {
        const char *comma = strchr(p, ',');
        const size_t len = comma ? (size_t)(comma - p) : strlen(p);
        if (len == hlen && strncmp(p, host, len) == 0) return;
        if (!comma) break;
        p = comma + 1;
    }
    const size_t used = strlen(list);
    const size_t need = (used ? 1u : 0u) + hlen + 1u;
    if (used + need > cap) return;
    snprintf(list + used, cap - used, "%s%s", used ? "," : "", host);
}

static bool same_worker_node(const placement_worker *a, const placement_worker *b, bool streamed) {
    if (streamed) return strcmp(a->node, b->node) == 0;
    return a->port == b->port && strcmp(a->host, b->host) == 0;
}

static bool prepare_worker_shares(placement *pl, bool streamed, char *why, size_t why_cap) {
    const char *where[EXPECTED_WORKERS_MAX + 1] = { "this machine" };
    int sums[EXPECTED_WORKERS_MAX + 1] = {0}, unpinned[EXPECTED_WORKERS_MAX + 1] = {0};
    int ranks[EXPECTED_WORKERS_MAX + 1] = {0}, group[EXPECTED_WORKERS_MAX] = {0}, n = 1;
    const char *top = pl->ceiling_permille;
    if (ceiling_pin_bad(top, why, why_cap)) return false;
    sums[0] = atoi(top);
    unpinned[0] = !top[0];
    ranks[0] = 1;
    for (int i = 0; i < pl->worker_count; i++) {
        placement_worker *w = &pl->workers[i];
        const char *pin = w->ceiling_permille;
        if (ceiling_pin_bad(pin, why, why_cap)) return false;
        if (!w->host[0] || w->port <= 0) {
            snprintf(why, why_cap, "A machine of the run was named with no address.");
            return false;
        }
        char named[64];
        snprintf(named, sizeof(named), "%s", w->node);
        w->node[0] = '\0';
        worker_address(w);
        w->local = w->port == g_cfg.port && host_is_local(w->address) &&
            (!named[0] || strcmp(named, g_node.node_id) == 0);
        if (w->local) {
            snprintf(w->node, sizeof(w->node), "%s", g_node.node_id);
        } else if (streamed || named[0]) {
            for (int j = 0; j < i; j++) {
                const placement_worker *earlier = &pl->workers[j];
                if (earlier->port == w->port && strcmp(earlier->address, w->address) == 0) {
                    snprintf(w->node, sizeof(w->node), "%s", earlier->node);
                    break;
                }
            }
            if (!w->node[0]) worker_identity(w->address, w->port, w->node, sizeof(w->node));
            bool redirected = false;
            if (named[0] && strcmp(named, w->node) != 0) {
                char cand_host[16][128], recovered[64];
                int cand_port[16];
                const int nc = peer_member_addresses(named, cand_host, cand_port, 16);
                for (int ci = 0; ci < nc && !redirected; ci++) {
                    const int port = cand_port[ci] > 0 ? cand_port[ci] : w->port;
                    if (strcmp(cand_host[ci], w->address) == 0 && port == w->port) continue;
                    recovered[0] = '\0';
                    if (worker_identity(cand_host[ci], port, recovered, sizeof(recovered)) &&
                        strcmp(named, recovered) == 0) {
                        peer_endpoint_adopt(named, cand_host[ci], port);
                        log_line("launch: %s:%d returned wrong machine identity; retrying at %s:%d",
                                 w->host, w->port, cand_host[ci], port);
                        snprintf(w->host, sizeof(w->host), "%s", cand_host[ci]);
                        snprintf(w->address, sizeof(w->address), "%s", cand_host[ci]);
                        snprintf(w->node, sizeof(w->node), "%s", recovered);
                        w->port = port;
                        w->local = w->port == g_cfg.port && host_is_local(w->address);
                        redirected = true;
                    }
                }
            }
            if (streamed && (!w->node[0] || (named[0] && strcmp(named, w->node) != 0))) {
                snprintf(why, why_cap, "%s:%d did not answer as the requested machine; its memory share cannot be set.",
                         w->host, w->port);
                return false;
            }
            if ((!streamed && named[0] && !redirected) || !w->node[0])
                snprintf(w->node, sizeof(w->node), "%s", named);
        }
        if (strcmp(w->role, "coordinator") == 0) continue;
        int k = 0;
        if (!w->local && !(streamed && strcmp(w->node, g_node.node_id) == 0)) {
            int j = 0;
            while (j < i && (strcmp(pl->workers[j].role, "coordinator") == 0 ||
                             !same_worker_node(&pl->workers[j], w, streamed))) j++;
            k = j < i ? group[j] : n++;
            if (!where[k]) where[k] = w->host;
        }
        group[i] = k;
        ranks[k]++;
        if (pin[0]) sums[k] += atoi(pin);
        else unpinned[k]++;
    }
    for (int k = 0; k < n; k++) {
        if (sums[k] > 1000) {
            snprintf(why, why_cap, "The parts of the model pinned on %s ask for %d of 1000 parts of memory. "
                     "A pin divides a machine's memory limit and cannot raise it.", where[k], sums[k]);
            return false;
        }
        if (streamed && sums[k] * ranks[k] + 1000 * unpinned[k] > 1000 * ranks[k]) {
            snprintf(why, why_cap, "The parts of the model on %s ask for more than its memory limit when "
                     "the parts without a pin take their equal share.", where[k]);
            return false;
        }
    }
    for (int i = 0; i < pl->worker_count; i++) pl->workers[i].ranks_here = ranks[group[i]];
    if (pl->worker_count || strcmp(pl->role, "coordinator") == 0)
        snprintf(pl->ranks_here, sizeof(pl->ranks_here), "%d", ranks[0]);
    for (int k = 0; k < n; k++) if (ranks[k] > 1) pl->tp_shared_world = true;
    {
        typedef struct { unsigned start, first; int idx; int port; } resolved_helper_item;
        resolved_helper_item hitems[EXPECTED_WORKERS_MAX];
        int nh = 0;
        for (int i = 0; i < pl->worker_count && nh < EXPECTED_WORKERS_MAX; i++) {
            const placement_worker *w = &pl->workers[i];
            if (!w->helper) continue;
            char listen_host[128];
            unsigned start = 0, last = 0;
            int port = 0;
            if (sscanf(w->layers, "%u:%u", &start, &last) == 2 && start <= last &&
                sscanf(w->listen, "%127s %d", listen_host, &port) == 2 && port > 0) {
                hitems[nh++] = (resolved_helper_item){ start, last + 1u, i, port };
            }
        }
        if (nh > 0) {
            for (int i = 1; i < nh; i++) {
                resolved_helper_item cur = hitems[i];
                int j = i - 1;
                while (j >= 0 && hitems[j].start > cur.start) { hitems[j + 1] = hitems[j]; j--; }
                hitems[j + 1] = cur;
            }
            size_t hat = 0;
            pl->helper[0] = '\0';
            for (int i = 0; i < nh; i++) {
                const placement_worker *w = &pl->workers[hitems[i].idx];
                char hlist[160] = "";
                peer_route r;
                if (!w->local &&
                    (peer_route_now(w->host, w->port, NULL, &r) ||
                     (w->address[0] && peer_route_now(w->address, w->port, NULL, &r))) &&
                    r.addr[0])
                    host_list_append(hlist, sizeof(hlist), r.addr);
                if (w->address[0]) host_list_append(hlist, sizeof(hlist), w->address);
                if (w->node[0]) {
                    char cand_host[16][128];
                    int cand_port[16];
                    const int nc = peer_member_addresses(w->node, cand_host, cand_port, 16);
                    for (int ci = 0; ci < nc; ci++) host_list_append(hlist, sizeof(hlist), cand_host[ci]);
                }
                if (w->host[0]) host_list_append(hlist, sizeof(hlist), w->host);
                char one[224];
                if (hitems[i].start > 0u)
                    snprintf(one, sizeof(one), "%s:%d:%u:%u", hlist, hitems[i].port,
                             hitems[i].start, hitems[i].first);
                else
                    snprintf(one, sizeof(one), "%s:%d:%u", hlist, hitems[i].port, hitems[i].first);
                const size_t need = strlen(one) + (hat ? 1u : 0u);
                if (hat + need + 1u <= sizeof(pl->helper)) {
                    if (hat) pl->helper[hat++] = ';';
                    memcpy(pl->helper + hat, one, strlen(one) + 1u);
                    hat += strlen(one);
                }
            }
        }
    }
    return true;
}

static int planned_stream_sessions(const placement *pl, const reg_entry *entry) {
    int asked = atoi(pl->sessions_asked);
    if (asked < 1) {
        if (strcmp(pl->role, "worker") == 0) asked = 1;
        else {
            char machine[16];
            engine_setting_copy("batched_session", machine, sizeof(machine));
            const char *model = registry_value(entry, "batched_session");
            if (atoi(machine) > 0) asked = atoi(machine);
            else if (atoi(model) > 0) asked = atoi(model);
            else asked = machine[0] ? 1 : SESSIONS_BY_DEFAULT;
        }
    }
    const int fit = atoi(pl->sessions_fit);
    return fit > 0 && fit < asked ? fit : asked;
}

static bool launch_companion_missing(const engine_launch *el, const reg_entry *entry,
                                     char *missing, size_t cap) {
    for (int k = 0; k < SETTING_COUNT; k++) {
        const setting_def *d = &g_settings[k];
        if (!setting_travels(d) || d->kind != SET_FILE || strcmp(d->key, "model") == 0) continue;
        const char *v = registry_value(entry, d->key);
        if (!v[0] || !engine_uses_companion(el, d->key, v)) continue;
        char path[MAX_PATH_LEN];
        entry_file_path(v, path, sizeof(path));
        struct stat st;
        if (stat(path, &st) == 0) continue;
        snprintf(missing, cap, "%s", base_name(path));
        return true;
    }
    return false;
}

static bool streamed_dspark_stage_invalid(const placement *pl, const reg_entry *entry, const char *id,
                                         uint32_t blocks, char *why, size_t cap) {
    if (!engine_setting_on(registry_value(entry, "dspark"))) return false;
    const char *v = registry_value(entry, "mtp_model");
    if (!v[0]) return false;
    const char *slices[EXPECTED_WORKERS_MAX + 1];
    int n = 0;
    if (pl->role[0] && strstr(pl->layers, ":output")) slices[n++] = pl->layers;
    for (int i = 0; i < pl->worker_count; i++) {
        const placement_worker *w = &pl->workers[i];
        if (!w->tensor && !w->helper && strcmp(id, w->model_id) == 0 && strstr(w->layers, ":output"))
            slices[n++] = w->layers;
    }
    if (n == 0) return false;
    char path[MAX_PATH_LEN];
    entry_file_path(v, path, sizeof(path));
    struct stat st;
    if (stat(path, &st) != 0) return false;
    gguf_header support;
    gguf_read_cached(path, &support);
    if (support.dspark_targets == 0 || support.dspark_targets >
        sizeof(support.dspark_capture) / sizeof(support.dspark_capture[0])) {
        snprintf(why, cap, "The DeepSeek V4 DSpark support file does not identify its capture layers.");
        return true;
    }
    for (int i = 0; i < n; i++) {
        unsigned first;
        if (sscanf(slices[i], "%u:", &first) != 1) continue;
        for (uint32_t j = 0; j < support.dspark_targets; j++) {
            const uint32_t layer = support.dspark_capture[j];
            if (layer >= first && layer < blocks) continue;
            snprintf(why, cap, "DeepSeek V4's output stage %s must hold DSpark capture layer %u.", slices[i], layer);
            return true;
        }
    }
    return false;
}

static int instance_launch_impl(const char *body_in, const char *from_ip, const atomic_bool *cancelled,
                                const launch_settings_snapshot *expected, bool automatic, uint64_t replay_owner,
                                bool allow_slice_recover, buf *reply, char *why, size_t why_cap) {
    char *source = json_top_raw(body_in, "companionSource");
    const unsigned long stop_epoch = transfer_epoch();
    char source_main[256] = "";
    const bool guarded = source || json_top_value(body_in, "launchEpoch", NULL);
    if (guarded) {
        char epoch[32] = "", current[32];
        json_top_field(source ? source : body_in, source ? "epoch" : "launchEpoch", epoch, sizeof(epoch));
        snprintf(current, sizeof(current), "%lu", stop_epoch);
        if (!from_ip || !from_ip[0] || strcmp(epoch, current) != 0) {
            free(source);
            snprintf(why, why_cap, "The pending launch was stopped before its files arrived.");
            return 409;
        }
        if (source) json_top_field(source, "main", source_main, sizeof(source_main));
    }
    char *table = json_top_raw(body_in, "failover");
    char *from = json_top_raw(body_in, "failoverFrom");
    char *watch = json_top_raw(body_in, "leaderWatch");
    char *before_source = source ? json_without(body_in, "companionSource") : NULL;
    char *before_epoch = guarded ? json_without(before_source ? before_source : body_in, "launchEpoch") : NULL;
    char *kept = json_without(before_epoch ? before_epoch : before_source ? before_source : body_in, "failoverFrom");
    free(before_epoch);
    free(before_source);
    char *no_table = json_without(kept, "failover");
    char *body = json_without(no_table, "leaderWatch");
    free(no_table);
    char from_run[48] = "", from_lost[160] = "", from_said[256] = "";
    if (from) {
        json_field(from, "run", from_run, sizeof(from_run));
        json_field(from, "lost", from_lost, sizeof(from_lost));
        json_field(from, "said", from_said, sizeof(from_said));
    }
    char id[128] = "";
    const char *at = strstr(body, "\"modelId\"");
    if (at) {
        at = strchr(at, ':');
        if (at) {
            at = strchr(at, '"');
            if (at) {
                at++;
                size_t j = 0;
                while (*at && *at != '"' && j + 1 < sizeof(id)) id[j++] = *at++;
                id[j] = '\0';
            }
        }
    }
    placement pl;
    placement_read(body, &pl);
    const bool respect_load_hold = expected ? expected->respect_load_hold : automatic ||
        (from_ip && from_ip[0] && pl.run_id[0] && role_is_slice(pl.role) &&
         json_top_bool(body, "automaticRank") == 1);
    const bool checking_workers = expected && expected->reserved_run[0] && respect_load_hold;
    bool held = false;
    if (respect_load_hold) {
        pthread_mutex_lock(&g_load_hold_mu);
        held = load_held_locked(why, why_cap);
        pthread_mutex_unlock(&g_load_hold_mu);
    }
    char entry_model_base[256] = "";
    char entry_vision_base[256] = "";
    bool entry_vision_mismatch = false;
    char local_vision_base[256] = "";
    if (!held && !source && !cancelled && g_cfg.allow_control && strstr(body, "\"entry\"")) {
        const size_t cap = strlen(body) + 1;
        char *entry = malloc(cap);
        if (entry) {
            json_field(body, "entry", entry, cap);
            if (entry[0]) {
                const char *mod_at = strstr(entry, "\nmodel = ");
                if (mod_at) {
                    char raw_mod[MAX_PATH_LEN] = "";
                    size_t j = 0;
                    for (const char *p = mod_at + 9; *p && *p != '\n' && *p != '\r' && j + 1 < sizeof(raw_mod); p++)
                        raw_mod[j++] = *p;
                    raw_mod[j] = '\0';
                    if (raw_mod[0])
                        snprintf(entry_model_base, sizeof(entry_model_base), "%s", base_name(raw_mod));
                }
                const char *vis_at = strstr(entry, "\nvision = ");
                if (vis_at) {
                    char raw_vis[MAX_PATH_LEN] = "";
                    size_t j = 0;
                    for (const char *p = vis_at + 10; *p && *p != '\n' && *p != '\r' && j + 1 < sizeof(raw_vis); p++)
                        raw_vis[j++] = *p;
                    raw_vis[j] = '\0';
                    if (raw_vis[0] && strcmp(raw_vis, "false") != 0)
                        snprintf(entry_vision_base, sizeof(entry_vision_base), "%s", base_name(raw_vis));
                }
                bool skip_merge_conflict = false;
                if (id[0] && (entry_model_base[0] || entry_vision_base[0])) {
                    registry pre_reg;
                    if (registry_load(&pre_reg, g_cfg.registry)) {
                        const reg_entry *pe = registry_get(&pre_reg, id);
                        if (pe) {
                            const char *pm = kv(pe, "model");
                            if (entry_model_base[0] && pm[0] &&
                                strcmp(entry_model_base, base_name(pm)) != 0) {
                                char pm_path[MAX_PATH_LEN] = "";
                                struct stat pm_st;
                                entry_file_path(pm, pm_path, sizeof(pm_path));
                                if (pm_path[0] && stat(pm_path, &pm_st) == 0)
                                    skip_merge_conflict = true;
                            }
                            const char *pv = kv(pe, "vision");
                            if (!skip_merge_conflict && pv[0] &&
                                strcmp(pv, "false") != 0 &&
                                ((entry_vision_base[0] &&
                                  strcmp(entry_vision_base, base_name(pv)) != 0 &&
                                  (package_replaces_file(id, "vision", pv) ||
                                   package_replaces_file(id, "vision", entry_vision_base))) ||
                                 (!entry_vision_base[0] && package_replaces_file(id, "vision", pv)))) {
                                char pv_path[MAX_PATH_LEN] = "";
                                struct stat pv_st;
                                entry_file_path(pv, pv_path, sizeof(pv_path));
                                if (pv_path[0] && stat(pv_path, &pv_st) == 0) {
                                    skip_merge_conflict = true;
                                    entry_vision_mismatch = true;
                                    snprintf(local_vision_base, sizeof(local_vision_base), "%s", base_name(pv));
                                }
                            }
                        }
                        registry_free(&pre_reg);
                    }
                }
                char from[64] = "";
                const char *rev_at = strstr(entry, "\nrev = ");
                if (rev_at) {
                    const char *dash = strchr(rev_at + 7, '-');
                    size_t j = 0;
                    if (dash) for (dash++; *dash && *dash != '\n' && j + 1 < sizeof(from); dash++) from[j++] = *dash;
                    from[j] = '\0';
                }
                if (!skip_merge_conflict)
                    registry_merge(entry, from, "the leader", false);
            }
            free(entry);
        }
    }
    registry reg;
    const bool loaded = registry_load(&reg, g_cfg.registry);
    const reg_entry *e = id[0] ? registry_get(&reg, id) : NULL;
    char model_path[MAX_PATH_LEN] = "";
    if (e && kv(e, "model")[0]) entry_file_path(kv(e, "model"), model_path, sizeof(model_path));
    struct stat here;
    companion_main_pin main_pin = {0};
    char companion[MAX_PATH_LEN] = "";
    char dspark_refusal[192] = "";
    buf missing = {0};
    const bool worker_handoff = !expected && from_ip && source_main[0] && pl.run_id[0] && role_is_slice(pl.role);
    const char *ctx = launch_context(kv(e, "ctx"), pl.ctx);
    char ctx_default[32];
    if (context_tokens(ctx) <= 0) {
        snprintf(ctx_default, sizeof(ctx_default), "%d", SUP_DEFAULT_CONTEXT);
        ctx = ctx_default;
    }
    unsigned companion_files = ENGINE_COMPANION_ALL;
    const bool has_companions = kv(e, "mtp_model")[0] || kv(e, "vision")[0] || kv(e, "spec_prefill_model")[0];
    bool context_refused = false;
    gguf_header gh = {0};
    if (model_path[0]) {
        gguf_read_cached(model_path, &gh);
        context_refused = hy4_context_refused(gh.arch, ctx);
        if (has_companions) companion_files = placement_companion_files(&pl, e, gh.arch);
    }
    const bool v41 = !strcmp(gh.arch, "deepseek41");
    const bool v4 = !strcmp(gh.arch, "deepseek4");
    const bool v41_slice = v41 && pl.role[0] && !pl.tensor;
    const bool stream_asked = pl.stream_set ? pl.stream : engine_setting_on(registry_value(e, "ssd_streaming"));
    const engine_launch el = {
        .arch = gh.arch, .role = pl.role, .layers = pl.layers, .tensor = pl.tensor,
        .stream = stream_asked, .stream_set = true, .tp_workers = pl.tp_workers,
        .model_value = model_setting, .model_ctx = (void *)e,
    };
    const bool streamed = engine_streams(&el);
    const bool streamed_drafters = streamed && engine_streamed_drafters(&el);
    const char *stream_refusal = NULL;
    if (streamed && v4 && (pl.helper[0] || !strcmp(pl.role, "helper")))
        stream_refusal = "DeepSeek V4 doesn't support SSD streaming with Co-Prefill.";
    else if (stream_asked && pl.stream_set && v41_slice)
        stream_refusal = "DeepSeek V4.1 doesn't support SSD streaming in Pipeline or Co-Prefill mode.";
    else if (streamed_drafters && v4 && engine_setting_on(registry_value(e, "mtp")) &&
             !engine_setting_on(registry_value(e, "dspark")) && registry_value(e, "mtp_model")[0])
        stream_refusal = "DeepSeek V4's older MTP drafter needs the full model in memory. Use DSpark with SSD streaming.";
    else if (streamed_drafters && v4 && !pl.tensor &&
             streamed_dspark_stage_invalid(&pl, e, id, gh.block_count, dspark_refusal, sizeof(dspark_refusal)))
        stream_refusal = dspark_refusal;
    else if (streamed_drafters && !registry_value(e, "mtp_model")[0] &&
             engine_uses_companion(&el, "mtp_model", ""))
        stream_refusal = "This drafter is missing the companion file needed for SSD streaming.";
    int status;
    bool whole = false;
    if (held) {
        status = 409;
    } else if (!loaded) {
        snprintf(why, why_cap, "The model settings on this machine could not be read.");
        status = 500;
    } else if (expected && !launch_files_match(expected, e, &pl, gh.arch)) {
        snprintf(why, why_cap, "The local model or its companions changed while the launch was pending.");
        status = 409;
    } else if (source_main[0] && (!e || strcmp(source_main, base_name(model_path)) != 0)) {
        snprintf(why, why_cap, "The local model changed before its companion transfer started.");
        status = 409;
    } else if (entry_model_base[0] && e && model_path[0] && strcmp(entry_model_base, base_name(model_path)) != 0) {
        snprintf(why, why_cap,
                 "This Mac is set to %s while the other Mac is launching %s. Update or resolve the model settings conflict first.",
                 base_name(model_path), entry_model_base);
        status = 409;
    } else if (entry_vision_mismatch) {
        snprintf(why, why_cap,
                 "This Mac has vision encoder %s while the other Mac is launching %s. Update or resolve the model settings conflict first.",
                 local_vision_base, entry_vision_base[0] ? entry_vision_base : "without it");
        status = 409;
    } else if (id[0] && !e) {
        snprintf(why, why_cap, "No model named %s.", id);
        status = 404;
        buf_printf(reply, "{\"missingMain\":true,\"fileOnlyPull\":true,\"launchEpoch\":\"%lu\"}", stop_epoch);
    } else if (!model_path[0]) {
        snprintf(why, why_cap, "No model given.");
        status = 400;
    } else if ((status = launch_main_stat(model_path, &here, worker_handoff ? &main_pin : NULL,
                                          stop_epoch, reply, why, why_cap)) != 200) {
        if (status == 404)
            buf_printf(reply, "{\"missingMain\":true,\"fileOnlyPull\":true,\"launchEpoch\":\"%lu\"}", stop_epoch);
    } else if (stream_refusal) {
        snprintf(why, why_cap, "%s", stream_refusal);
        status = 400;
    } else if (context_refused) {
        snprintf(why, why_cap, "%s", HY4_CONTEXT_REFUSAL);
        status = 409;
    } else if (pl.tensor && gguf_arch_is_hy4(gh.arch) && engine_hy4_per_row_experts(kv(e, "extra_env"))) {
        snprintf(why, why_cap, "%s", HY4_PER_ROW_TENSOR_REFUSAL);
        status = 409;
    } else if (!prepare_worker_shares(&pl, streamed, why, why_cap)) {
        status = 409;
    } else if (!expected && !worker_handoff && pl.run_id[0] && model_transfer_pending(model_path)) {
        snprintf(why, why_cap, "Another placement is still preparing %s on this machine.", base_name(model_path));
        buf_printf(reply, "{\"mainPreparing\":true,\"launchEpoch\":\"%lu\"}", stop_epoch);
        status = 409;
    } else {
        if (streamed) {
            const int sessions = planned_stream_sessions(&pl, e);
            snprintf(pl.sessions_asked, sizeof(pl.sessions_asked), "%d", sessions);
            pl.sessions_fit[0] = '\0';
            pl.stream_set = true;
            pl.stream = true;
        }
        tp_split sp;
        memset(&sp, 0, sizeof(sp));
        const bool tp_lead = pl.tensor && strcmp(pl.role, "coordinator") == 0;
        const bool lead_sliced = tp_lead && slice_present(model_path);
        const int ctx_override = atoi(pl.ctx);
        const unsigned tp_ctx = (unsigned)(ctx_override > 0 ? ctx_override : (ctx && ctx[0] ? atoi(ctx) : 0));
        const bool tp_pinned = pl.tp_shares[0] || pl.tp_dense[0] || pl.tp_pf[0] || pl.tp_pf_dense[0] ||
            pl.tp_pf_rows[0];
        if (tp_lead) pl.tp_named = tp_pinned;
        const bool tp_follow_asked = tp_lead && engine_setting_on(registry_value(e, engine_follow_setting));
        char lead_hosts[8][160];
        const int lead_world = tp_lead && pl.worker_count < 8 ? 1 + pl.worker_count : 0;
        lead_hosts[0][0] = '\0';
        for (int r = 1; r < lead_world; r++)
            snprintf(lead_hosts[r], sizeof(lead_hosts[r]), "%s", pl.workers[r - 1].host);
        const bool tp_decode_leader_asked = lead_world >= 2 &&
            tp_decode_leader_wanted_sessions(id, lead_hosts, lead_world, tp_launch_sessions(id, &pl), true);
        if (tp_lead) {
            pl.tp_follow = false;
            pl.tp_decode_leader = false;
            pl.tp_rows_home = false;
            pl.tp_windows[0] = '\0';
            pl.tp_engram_mask[0] = '\0';
            pl.tp_engram_masks[0] = '\0';
        }
        if (tp_follow_asked && tp_pinned)
            log_line("tensor: using explicit split from launch; ignoring tpFollow");
        if (tp_decode_leader_asked && tp_pinned)
            log_line("tensor: using explicit split from launch; ignoring tpDecodeLeader");
        if (tp_pinned && tp_lead && engine_setting_on(registry_value(e, engine_rows_home_setting)))
            log_line("tensor: using explicit split from launch; ignoring tpRowsHome");
        if (tp_lead && pl.tp_shares[0]) {
            tp_split sized;
            (void)tp_balance_plan(id, model_path, &pl, (uint64_t)here.st_size, tp_ctx, &sized, false);
            if (tp_pinned_short(&sized, pl.tp_shares) || sized.short_seen) {
                sp = sized;
                char said[256];
                tp_split_refusal(&sp, said, sizeof(said));
                log_line("tensor: explicit split %s: %s", pl.tp_shares, said);
            }
        } else if (tp_lead) {
            if (tp_balance_plan(id, model_path, &pl, (uint64_t)here.st_size, tp_ctx, &sp, true)) {
                snprintf(pl.tp_shares, sizeof(pl.tp_shares), "%s", sp.shares);
                if (!pl.tp_dense[0]) snprintf(pl.tp_dense, sizeof(pl.tp_dense), "%s", sp.dense);
                if (!pl.tp_pf[0]) snprintf(pl.tp_pf, sizeof(pl.tp_pf), "%s", sp.pf_shares);
                if (!pl.tp_pf_dense[0]) snprintf(pl.tp_pf_dense, sizeof(pl.tp_pf_dense), "%s", sp.pf_dense);
                if (!pl.tp_pf_rows[0]) snprintf(pl.tp_pf_rows, sizeof(pl.tp_pf_rows), "%s", sp.pf_rows);
                if (sp.engram_mask_set) {
                    size_t mu = 0;
                    for (int r = 0; r < sp.world && mu + 2 < sizeof(pl.tp_engram_masks); r++)
                        mu += (size_t)snprintf(pl.tp_engram_masks + mu, sizeof(pl.tp_engram_masks) - mu,
                                               "%s%u", r ? "," : "", sp.engram_mask[r]);
                    snprintf(pl.tp_engram_mask, sizeof(pl.tp_engram_mask), "%u", sp.engram_mask[0]);
                }
            }
            const bool tp_planned = !tp_pinned && !sp.short_seen;
            if (lead_sliced) {
                if (tp_decode_leader_asked && tp_planned)
                    log_line("tensor: every machine decodes %s (only a slice stored here, cannot decode solo)", id);
            } else {
                if (tp_planned && (tp_follow_asked || tp_decode_leader_asked || sp.rows_home) && sp.windowed)
                    snprintf(pl.tp_windows, sizeof(pl.tp_windows), "%s", sp.windows);
                if (tp_follow_asked && tp_planned) pl.tp_follow = true;
                if (tp_decode_leader_asked && tp_planned) {
                    const bool whole_exp = sp.windowed && sp.window_first[0] == 0u && sp.window_count[0] == sp.experts;
                    if (!sp.leader_alone_arch)
                        log_line("tensor: every machine decodes %s (engine has no single-machine decode for this family)", id);
                    else if (!whole_exp)
                        log_line("tensor: every machine decodes %s (not enough memory for all experts solo)", id);
                    else
                        pl.tp_decode_leader = true;
                }
                if (tp_planned && sp.rows_home_arch) {
                    tp_rows_home_say(&sp, id);
                    pl.tp_rows_home = sp.rows_home;
                }
            }
        }
        if (sp.short_seen && !streamed) {
            tp_split_refusal(&sp, why, why_cap);
            status = 409;
            goto done;
        }
        status = slice_start_status(e, model_path, &pl, gh.arch, &whole, why, why_cap);
        if (status != 200) {
            if (main_pin.path && transfer_epoch() != stop_epoch) {
                snprintf(why, why_cap, "The pending launch was stopped before its files arrived.");
                status = 409;
            } else if (main_pin.path && !companion_main_matches(&main_pin)) {
                snprintf(why, why_cap, "The local main file changed while its ranges were checked.");
                status = 409;
            } else if (status == 404) {
                const bool local_lead_slice = allow_slice_recover && !expected && !whole && !replay_owner &&
                    !pl.run_id[0] && !pl.coordinator[0] &&
                    (!pl.role[0] || strcmp(pl.role, "coordinator") == 0) &&
                    slice_present(model_path);
                if (local_lead_slice) {
                    const bool allow_topup = json_top_bool(body_in, "allowTopup") == 1 &&
                        !from_run[0] && !respect_load_hold;
                    const int rstatus = recover_launch_slice(e, model_path, &pl, body_in, from_ip,
                                                             allow_topup, stop_epoch, respect_load_hold,
                                                             replay_owner, reply, why, why_cap);
                    if (rstatus != 404) {
                        status = rstatus;
                        goto done;
                    }
                }
                buf_printf(reply, "{\"missingMain\":true,\"fileOnlyPull\":true,%s\"launchEpoch\":\"%lu\"}",
                           whole ? "\"wholeMain\":true," : "", stop_epoch);
            }
            goto done;
        }
        if (entry_missing_companions(e, companion_files, &missing, companion, sizeof(companion)) || source) {
            if (missing.len) snprintf(why, why_cap, "%s is not on this machine.", companion);
            char remote[256] = "";
            json_top_field(body, "host", remote, sizeof(remote));
            const bool local_lead = missing.len && !pl.run_id[0] && !pl.coordinator[0] &&
                (!pl.role[0] || strcmp(pl.role, "coordinator") == 0);
            const bool admit_extra = worker_handoff && extra_rank_wanted(pl.run_id, pl.role, pl.tensor, pl.layers);
            const bool trusted_local = !from_ip && !guarded && g_cfg.allow_control && local_lead && !remote[0];
            status = !expected && (trusted_local ||
                (from_ip && ((local_lead && (!remote[0] || source_main[0])) || worker_handoff))) ?
                recover_launch_companions(e, model_path, &here, &main_pin, companion_files, &pl, admit_extra, body_in, source,
                                          from_ip, trusted_local, stop_epoch, respect_load_hold, replay_owner, reply, why, why_cap) : 404;
            if (status == 404 && missing.len) {
                buf_puts(reply, "{\"missingCompanions\":");
                buf_puts(reply, missing.ptr);
                buf_printf(reply, ",\"launchEpoch\":\"%lu\"}", stop_epoch);
            } else if (status == 404) {
                snprintf(why, why_cap, "This machine no longer needs the requested companion transfer. Start the model again.");
                status = 409;
            }
            goto done;
        }
        if (checking_workers) {
            for (int i = 0; i < pl.worker_count; i++) {
                const placement_worker *w = &pl.workers[i];
                if (w->port == g_cfg.port && host_is_local(w->host)) continue;
                char host[sizeof(w->host)], ip[sizeof(w->host)];
                int port = w->port;
                snprintf(host, sizeof(host), "%s", w->host);
                worker_rehome(host, &port, w->node);
                if (!peer_ip(host, port, ip, sizeof(ip))) snprintf(ip, sizeof(ip), "%s", host);
                if (!peer_auto_rank_allowed(ip, port, true, NULL, NULL, why, why_cap)) {
                    status = 409;
                    goto done;
                }
            }
        }
        if (!table && from_run[0] && pl.worker_count > 0 && !pl.bench[0])
            table = failover_replan(id, &pl, ctx);
        if (tp_lead && table && strstr(table, "\"why\"") && !strstr(table, "\"body\""))
            pl.tp_tcp_fallback = true;
        bool extra = false;
        char run_id[sizeof(g_instance.run_id)] = "";
        const bool extra_wanted = extra_rank_wanted(pl.run_id, pl.role, pl.tensor, pl.layers);
        char stage_mem_why[512] = "";
        const bool stage_mem_short = !streamed && !pl.tensor &&
            stage_memory_guard_refusal(id, pl.layers, pl.role, ctx, atoi(pl.ranks_here), atoi(pl.ceiling_permille),
                                       reply, stage_mem_why, sizeof(stage_mem_why));
        if (stage_mem_short) {
            snprintf(why, why_cap, "%s", stage_mem_why);
            status = 409;
        } else if (expected && expected->extra && !extra_wanted) {
            snprintf(why, why_cap, "This run stopped before the next part could start.");
            status = 409;
        } else if (extra_wanted) {
            extra = true;
            int stage_seat = 1;
            pthread_mutex_lock(&g_instance_mu);
            stage_seat += extra_ranks_live();
            pthread_mutex_unlock(&g_instance_mu);
            status = extra_rank_launch(id, model_path, pl.tensor ? atoi(pl.tp_rank) : stage_seat,
                                       atoi(pl.tp_workers), pl.tensor ? "" : pl.layers, pl.tensor ? "" : pl.listen,
                                       pl.coordinator, pl.transport, pl.tp_shares, pl.tp_dense, pl.tp_pf,
                                       pl.tp_pf_dense, pl.tp_pf_rows, pl.tp_windows, pl.tp_follow, pl.tp_decode_leader,
                                       pl.tp_rows_home, pl.tp_tcp_fallback,
                                       pl.run_id, ctx, pl.stream_set, pl.stream,
                                       atoi(pl.ranks_here), atoi(pl.ceiling_permille),
                                       atoi(pl.sessions_asked), atoi(pl.sessions_fit),
                                       &pl, expected, cancelled, guarded ? &stop_epoch : NULL, respect_load_hold, &held, why, why_cap);
        } else {
            resolve_pipeline_kv_mem_cache(id, ctx, streamed, &pl);
            status = launch_with_cancel(id, model_path, ctx, &pl, from_run, cancelled,
                                        guarded ? &stop_epoch : NULL, expected, respect_load_hold, replay_owner,
                                        &held, run_id, why, why_cap);
        }
        if (status == 202 && extra) {
            instance_json(reply);
        } else if (status == 202) {
            pthread_mutex_lock(&g_instance_mu);
            const bool current = strcmp(run_id, g_instance.run_id) == 0 &&
                (!cancelled || !atomic_load(cancelled));
            if (current && from_run[0]) {
                snprintf(g_instance.failover_lost, sizeof(g_instance.failover_lost), "%s", from_lost);
                snprintf(g_instance.failover_said, sizeof(g_instance.failover_said), "%s", from_said);
            }
            pthread_mutex_unlock(&g_instance_mu);
            if (!current) {
                status = 409;
                snprintf(why, why_cap, "The run was stopped.");
                goto done;
            }
            if (from_run[0])
                log_line("failover: this launch replaces run %s, which lost %s", from_run, from_lost);
            char f_host[EXPECTED_WORKERS_MAX][128];
            int f_port[EXPECTED_WORKERS_MAX];
            char f_node[EXPECTED_WORKERS_MAX][64];
            int f_count = 0;
            for (int i = 0; i < pl.worker_count && i < EXPECTED_WORKERS_MAX; i++) {
                snprintf(f_host[i], sizeof(f_host[i]), "%s", pl.workers[i].host);
                f_port[i] = pl.workers[i].port;
                snprintf(f_node[i], sizeof(f_node[i]), "%s", pl.workers[i].node);
                f_count = i + 1;
            }
            failover_store(run_id, table, f_count, (const char (*)[128])f_host, f_port,
                           (const char (*)[64])f_node);
            if (role_is_slice(pl.role) && watch)
                leader_watch_start(run_id, watch, from_ip);
            instance_json(reply);
            char refused[sizeof(g_instance.last_error)] = "";
            if (pl.worker_count) {
                if (reply->len > 0 && reply->ptr && reply->ptr[reply->len - 1] == '}')
                    reply->len--;
                start_workers(reply, &pl, run_id, model_path, ctx, streamed, !v41,
                              respect_load_hold, checking_workers,
                              json_top_bool(body_in, "allowTopup") == 1 && !from_run[0] && !respect_load_hold,
                              refused, sizeof(refused));
                buf_puts(reply, "}");
            }
            if (refused[0]) {
                run_refused(run_id, refused);
                snprintf(why, why_cap, "%s", refused);
                status = 409;
            } else if (!pl.bench[0]) {
                reload_remember(kept, id, &pl, ctx, run_id, replay_owner);
            }
        }
    }
done:
    if (status == 409 && held && role_is_slice(pl.role)) buf_puts(reply, "{\"loadHeld\":true}");
    companion_main_unpin(&main_pin);
    buf_free(&missing);
    registry_free(&reg);
    free(table);
    free(from);
    free(watch);
    free(source);
    free(kept);
    free(body);
    return status;
}

int instance_launch(const char *body, const char *from_ip, buf *reply, char *why, size_t why_cap) {
    return instance_launch_impl(body, from_ip, NULL, NULL, false, 0, true, reply, why, why_cap);
}

int instance_launch_automatic(const char *body, uint64_t replay_owner, buf *reply, char *why, size_t why_cap) {
    if (!g_cfg.allow_control) {
        snprintf(why, why_cap, "This Jucee is read-only.");
        return 403;
    }
    return instance_launch_impl(body, NULL, NULL, NULL, true, replay_owner, false, reply, why, why_cap);
}

int instance_launch_deferred(const char *body, const char *from_ip, const atomic_bool *cancelled,
                             const launch_settings_snapshot *expected, char *why, size_t why_cap) {
    buf reply = {0};
    const int status = instance_launch_impl(body, from_ip, cancelled, expected, false, expected->replay_owner,
                                            false, &reply, why, why_cap);
    buf_free(&reply);
    return status;
}

int instance_launch_recovered(const char *body, const char *from_ip, bool respect_load_hold,
                              uint64_t replay_owner, char *why, size_t why_cap) {
    buf reply = {0};
    const int status = instance_launch_impl(body, from_ip, NULL, NULL, respect_load_hold, replay_owner,
                                            false, &reply, why, why_cap);
    buf_free(&reply);
    return status;
}

void slice_manifest_path(const char *model_path, char *out, size_t cap) {
    snprintf(out, cap, "%s.slice", model_path);
}

bool slice_present(const char *model_path) {
    char mp[MAX_PATH_LEN];
    struct stat st;
    slice_manifest_path(model_path, mp, sizeof(mp));
    return stat(mp, &st) == 0;
}

static bool hex64_ok(const char *s) {
    return s && strlen(s) == 64 && strspn(s, "0123456789abcdef") == 64;
}

bool slice_identity_is_content(const char *id) {
    return id && strncmp(id, "sha256:", 7) == 0 && hex64_ok(id + 7);
}

bool slice_identity_is_pinned(const char *id) {
    return slice_identity_is_content(id) || hex64_ok(id);
}

bool slice_content_identity(const char *const *hashes, int count, unsigned long long joined_size,
                            char out[SLICE_IDENTITY_SIZE]) {
    if (!hashes || count <= 0 || !joined_size || !out) return false;
    for (int i = 0; i < count; i++)
        if (!hex64_ok(hashes[i])) return false;
    if (count == 1) {
        snprintf(out, SLICE_IDENTITY_SIZE, "sha256:%s", hashes[0]);
        return true;
    }
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const char *header = "jucee-split-v1\n";
    CC_SHA256_Update(&ctx, header, (CC_LONG)strlen(header));
    for (int i = 0; i < count; i++) {
        CC_SHA256_Update(&ctx, hashes[i], 64);
        CC_SHA256_Update(&ctx, "\n", 1);
    }
    char tail[64];
    const int n = snprintf(tail, sizeof(tail), "size:%llu\n", joined_size);
    if (n <= 0 || (size_t)n >= sizeof(tail)) return false;
    CC_SHA256_Update(&ctx, tail, (CC_LONG)n);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    memcpy(out, "sha256:", 7);
    for (size_t i = 0; i < sizeof(digest); i++) snprintf(out + 7 + 2 * i, 3, "%02x", digest[i]);
    return true;
}

bool slice_range_covered(const slice_manifest *m, unsigned long long off, unsigned long long end) {
    if (!m || off >= end || end > m->size || m->count <= 0) return false;
    unsigned long long cur = off;
    while (cur < end) {
        unsigned long long best = cur;
        for (int i = 0; i < m->count; i++) {
            if (m->r[i].off <= cur && m->r[i].end > best) best = m->r[i].end;
        }
        if (best <= cur) return false;
        cur = best;
    }
    return true;
}

static int slice_ranges_parse(const char *json, slice_range *out, int cap) {
    char *held = NULL;
    jv *doc = json_object_with(json, "ranges", NULL, &held);
    if (!doc) return -1;
    const jv *ranges = jv_get(doc, "ranges");
    int n = -1;
    if (jv_is_arr(ranges)) {
        n = 0;
        for (int i = 0; i < jv_len(ranges) && n < cap; i++) {
            const jv *r = jv_at(ranges, i);
            if (!jv_is_arr(r) || jv_len(r) < 2) { n = -1; break; }
            slice_range sr;
            memset(&sr, 0, sizeof(sr));
            sr.off = (unsigned long long)jv_num(jv_at(r, 0), 0);
            sr.end = (unsigned long long)jv_num(jv_at(r, 1), 0);
            if (sr.end < sr.off) { n = -1; break; }
            const char *label = jv_len(r) > 2 ? jv_str(jv_at(r, 2)) : NULL;
            if (label) snprintf(sr.label, sizeof(sr.label), "%s", label);
            if (jv_len(r) > 3) sr.used = (long long)jv_num(jv_at(r, 3), 0);
            out[n++] = sr;
        }
    }
    jv_free(doc);
    free(held);
    return n;
}

bool slice_load(const char *model_path, slice_manifest *m) {
    memset(m, 0, sizeof(*m));
    char mp[MAX_PATH_LEN];
    slice_manifest_path(model_path, mp, sizeof(mp));
    FILE *f = fopen(mp, "rb");
    if (!f) return false;
    buf text = {0};
    char chunk[65536];
    size_t got;
    while ((got = fread(chunk, 1, sizeof(chunk) - 1, f)) > 0) {
        chunk[got] = '\0';
        buf_puts(&text, chunk);
    }
    fclose(f);
    char num[32] = "";
    json_field(text.ptr, "model", m->model, sizeof(m->model));
    json_field(text.ptr, "identity", m->identity, sizeof(m->identity));
    json_field(text.ptr, "size", num, sizeof(num));
    m->size = strtoull(num, NULL, 10);
    m->count = slice_ranges_parse(text.ptr, m->r, SLICE_RANGES_MAX);
    buf_free(&text);
    if (m->count < 0) {
        m->count = 0;
        return false;
    }
    return true;
}

static int slice_range_cmp(const void *a, const void *b) {
    const slice_range *x = a, *y = b;
    return x->off < y->off ? -1 : x->off > y->off ? 1 : 0;
}

bool slice_save(const char *model_path, slice_manifest *m) {
    qsort(m->r, (size_t)m->count, sizeof(m->r[0]), slice_range_cmp);
    int out = 0;
    for (int i = 0; i < m->count; i++) {
        if (out && m->r[out - 1].end >= m->r[i].off &&
            strcmp(m->r[out - 1].label, m->r[i].label) == 0) {
            if (m->r[i].end > m->r[out - 1].end) m->r[out - 1].end = m->r[i].end;
            if (m->r[i].used > m->r[out - 1].used) m->r[out - 1].used = m->r[i].used;
        } else {
            m->r[out++] = m->r[i];
        }
    }
    m->count = out;
    buf b = {0};
    buf_puts(&b, "{\"model\":");
    json_escape(&b, m->model);
    buf_printf(&b, ",\"size\":%llu,\"identity\":", m->size);
    json_escape(&b, m->identity);
    buf_puts(&b, ",\"ranges\":[");
    for (int i = 0; i < m->count; i++) {
        buf_printf(&b, "%s[%llu,%llu,", i ? "," : "", m->r[i].off, m->r[i].end);
        json_escape(&b, m->r[i].label);
        buf_printf(&b, ",%lld]", m->r[i].used);
    }
    buf_puts(&b, "]}\n");
    char mp[MAX_PATH_LEN], tmp[MAX_PATH_LEN];
    slice_manifest_path(model_path, mp, sizeof(mp));
    snprintf(tmp, sizeof(tmp), "%s.tmp", mp);
    FILE *f = fopen(tmp, "wb");
    bool ok = f && fwrite(b.ptr, 1, b.len, f) == b.len;
    if (f && fclose(f) != 0) ok = false;
    buf_free(&b);
    if (ok && rename(tmp, mp) != 0) ok = false;
    if (!ok) unlink(tmp);
    return ok;
}

static int slice_missing(const slice_manifest *m, const slice_range *need, int nneed,
                         slice_range *out, int cap, unsigned long long *bytes) {
    *bytes = 0;
    int n = 0;
    for (int i = 0; i < nneed; i++) {
        unsigned long long at = need[i].off;
        while (at < need[i].end) {
            unsigned long long next = need[i].end;
            bool covered = false;
            for (int k = 0; k < m->count; k++) {
                if (m->r[k].off <= at && m->r[k].end > at) {
                    at = m->r[k].end;
                    covered = true;
                    break;
                }
                if (m->r[k].off > at && m->r[k].off < next) next = m->r[k].off;
            }
            if (covered) continue;
            if (n < cap) {
                out[n] = need[i];
                out[n].off = at;
                out[n].end = next;
                n++;
            }
            *bytes += next - at;
            at = next;
        }
    }
    return n;
}

static int slice_run_capture(char *const *argv, const char **names, const char **values,
                             int nenv, buf *out, char *said, size_t said_cap) {
    int fds[2];
    if (pipe(fds) != 0) return -1;
    char err_path[MAX_PATH_LEN];
    snprintf(err_path, sizeof(err_path), "%s.spans-stderr", g_cfg.log_path);
    fflush(stdout);
    const pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); return -1; }
    if (pid == 0) {
        dup2(fds[1], STDOUT_FILENO);
        const int errfd = open(err_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (errfd >= 0) dup2(errfd, STDERR_FILENO);
        close(fds[0]);
        close(fds[1]);
        close_extra_fds();
        for (int i = 0; i < nenv; i++) setenv(names[i], values[i], 1);
        execv(argv[0], argv);
        _exit(127);
    }
    close(fds[1]);
    char chunk[65536];
    const double until = now_sec() + 60.0;
    bool timed_out = false;
    for (;;) {
        const double left = until - now_sec();
        if (left <= 0) { timed_out = true; break; }
        struct pollfd pfd = {fds[0], POLLIN, 0};
        const int r = poll(&pfd, 1, (int)(left * 1000.0) + 1);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { timed_out = r == 0; break; }
        const ssize_t got = read(fds[0], chunk, sizeof(chunk) - 1);
        if (got <= 0) break;
        chunk[got] = '\0';
        buf_puts(out, chunk);
    }
    close(fds[0]);
    if (timed_out) {
        kill(pid, SIGKILL);
        log_line("slices: %s didn't report its byte ranges within 60 s; stopped", argv[0]);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (said && said_cap) {
        said[0] = '\0';
        FILE *ef = fopen(err_path, "r");
        char line[512];
        while (ef && fgets(line, sizeof(line), ef)) {
            line[strcspn(line, "\r\n")] = '\0';
            if (line[0]) snprintf(said, said_cap, "%s", line);
        }
        if (ef) fclose(ef);
    }
    return timed_out ? -1 : WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static const char *slice_model_setting(void *ctx, const char *key) {
    if (entry_companion_key(key) || strcmp(key, "mtp") == 0 || strcmp(key, "dflash") == 0 ||
        strcmp(key, "dspark") == 0 || strcmp(key, "spec_prefill") == 0) return "";
    return model_setting(ctx, key);
}

static int slice_spans(const char *model_id, const char *model_path, const placement *pl,
                       slice_range *out, int cap, char *why, size_t why_cap) {
    gguf_header gh;
    gguf_read(model_path, &gh);
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const reg_entry *e = model_id && model_id[0] ? registry_get(&reg, model_id) : NULL;
    const char *ctx = launch_context(kv(e, "ctx"), pl->ctx);
    if (hy4_context_refused(gh.arch, ctx)) {
        registry_free(&reg);
        snprintf(why, why_cap, "%s", HY4_CONTEXT_REFUSAL);
        return -1;
    }
    char ctx_default[32];
    if (!ctx || !ctx[0] || atoi(ctx) <= 0) {
        snprintf(ctx_default, sizeof(ctx_default), "%d", SUP_DEFAULT_CONTEXT);
        ctx = ctx_default;
    }
    char port_text[16] = "0";
    engine_launch el;
    placement_engine_launch(&el, model_path, ctx, pl, gh.arch, port_text);
    el.quiet = true;
    el.model_ctx = (void *)e;
    el.model_value = slice_model_setting;
    const char *program = g_cfg.self_cmd[0] ? g_cfg.self_cmd : g_engine;
    if (engine_uses_worker_program(&el)) program = g_engine_cli;
    if (!program[0]) {
        registry_free(&reg);
        snprintf(why, why_cap, "This machine cannot work out which parts of %s it needs: the program that does it is missing.", base_name(model_path));
        return -1;
    }
    argv_list cmd = {0};
    argv_add(&cmd, program);
    const char *env_names[32], *env_values[32];
    char env_buf[2048];
    pthread_mutex_lock(&g_engine_mu);
    engine_command_line(&cmd, &el);
    pthread_mutex_unlock(&g_engine_mu);
    for (int i = 0; i + 1 < cmd.count; i++) {
        if (strcmp(cmd.word[i], "--port") != 0) continue;
        free(cmd.word[i]);
        free(cmd.word[i + 1]);
        memmove(&cmd.word[i], &cmd.word[i + 2], (size_t)(cmd.count - i - 2) * sizeof(cmd.word[0]));
        cmd.count -= 2;
        break;
    }
    const int env_count = engine_launch_environment(&el, env_buf, sizeof(env_buf),
                                                    env_names, env_values, 32);
    registry_free(&reg);
    argv_add(&cmd, "--print-spans");
    char *argvp[ARGV_MAX + 1];
    for (int i = 0; i < cmd.count; i++) argvp[i] = cmd.word[i];
    argvp[cmd.count] = NULL;
    buf said = {0};
    char engine_said[512] = "";
    const int rc = slice_run_capture(argvp, env_names, env_values, env_count, &said,
                                     engine_said, sizeof(engine_said));
    argv_free(&cmd);
    const int n = slice_ranges_parse(said.ptr, out, cap);
    buf_free(&said);
    if (rc != 0 || n <= 0) {
        if (engine_said[0]) log_line("slices: %s: %s", base_name(model_path), engine_said);
        snprintf(why, why_cap, "The parts of %s this machine needs could not be worked out.", base_name(model_path));
        return -1;
    }
    return n;
}

int slice_placement_spans(const char *model_id, const char *model_path, const placement *pl,
                          slice_range *out, int cap, char *why, size_t why_cap) {
    int n = slice_spans(model_id, model_path, pl, out, cap, why, why_cap);
    if (n <= 0 || strcmp(pl->role, "coordinator") != 0 || pl->worker_count <= 0)
        return n;
    slice_range *extra = calloc(SLICE_RANGES_MAX, sizeof(*extra));
    placement *wp = calloc(1, sizeof(*wp));
    if (!extra || !wp) {
        free(extra);
        free(wp);
        snprintf(why, why_cap, "Out of memory while checking the local stages of %s.", base_name(model_path));
        return -1;
    }
    int tp_workers_n = 0;
    for (int i = 0; i < pl->worker_count; i++)
        if (!pl->workers[i].helper) tp_workers_n++;
    const int tp_world = pl->tensor && atoi(pl->tp_workers) >= 2 ? atoi(pl->tp_workers) : tp_workers_n + 1;
    int tp_seat = 0;
    for (int i = 0; i < pl->worker_count; i++) {
        const placement_worker *w = &pl->workers[i];
        if (!w->helper) tp_seat++;
        const bool local = w->local || (!w->helper && host_is_local(w->host) && w->port == g_cfg.port &&
            (!w->node[0] || strcmp(w->node, g_node.node_id) == 0));
        if (!local || w->helper) continue;
        if (!pl->tensor && !w->layers[0]) continue;
        *wp = *pl;
        snprintf(wp->role, sizeof(wp->role), "worker");
        if (pl->tensor) {
            wp->layers[0] = '\0';
            snprintf(wp->coordinator, sizeof(wp->coordinator), "%s",
                     w->coordinator[0] ? w->coordinator : "127.0.0.1 9911");
            snprintf(wp->tp_workers, sizeof(wp->tp_workers), "%d", tp_world);
            snprintf(wp->tp_rank, sizeof(wp->tp_rank), "%d", tp_seat);
            if (pl->tp_engram_masks[0]) {
                const char *at = pl->tp_engram_masks;
                for (int r = 0; r < tp_seat && *at; r++) {
                    const char *comma = strchr(at, ',');
                    at = comma ? comma + 1 : "";
                }
                if (*at >= '0' && *at <= '3')
                    snprintf(wp->tp_engram_mask, sizeof(wp->tp_engram_mask), "%c", *at);
                else
                    wp->tp_engram_mask[0] = '\0';
            }
            wp->tp_engram_masks[0] = '\0';
        } else {
            snprintf(wp->layers, sizeof(wp->layers), "%s", w->layers);
            snprintf(wp->coordinator, sizeof(wp->coordinator), "%s",
                     w->coordinator[0] ? w->coordinator : "127.0.0.1 9911");
            snprintf(wp->listen, sizeof(wp->listen), "%s",
                     w->listen[0] ? w->listen : "0.0.0.0 9913");
        }
        wp->helper[0] = '\0';
        wp->worker_count = 0;
        const int m = slice_spans(model_id, model_path, wp, extra, SLICE_RANGES_MAX, why, why_cap);
        if (m <= 0) {
            free(wp);
            free(extra);
            return m;
        }
        for (int k = 0; k < m; k++) {
            bool dup = false;
            for (int j = 0; j < n && !dup; j++)
                dup = out[j].off == extra[k].off && out[j].end == extra[k].end &&
                    strcmp(out[j].label, extra[k].label) == 0;
            if (!dup) {
                if (n >= cap) {
                    snprintf(why, why_cap, "Too many slice ranges are needed for %s.", base_name(model_path));
                    free(wp);
                    free(extra);
                    return -1;
                }
                out[n++] = extra[k];
            }
        }
    }
    free(wp);
    free(extra);
    return n;
}

bool slice_in_use(const char *model_path) {
    char id[128] = "";
    pthread_mutex_lock(&g_instance_mu);
    if (g_instance.state != RUN_OFF && g_instance.state != RUN_FAILED)
        snprintf(id, sizeof(id), "%s", g_instance.model_id);
    pthread_mutex_unlock(&g_instance_mu);
    if (!id[0]) return false;
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const reg_entry *e = registry_get(&reg, id);
    char path[MAX_PATH_LEN] = "";
    if (e) entry_file_path(kv(e, "model"), path, sizeof(path));
    registry_free(&reg);
    return path[0] && strcmp(base_name(path), base_name(model_path)) == 0;
}

long long slice_punch(const char *model_path, unsigned long long off,
                             unsigned long long end) {
    const unsigned long long block = 4096;
    const unsigned long long lo = (off + block - 1) / block * block;
    const unsigned long long hi = end / block * block;
    const int fd = open(model_path, O_RDWR);
    if (fd < 0) return 0;
    struct stat before, after;
    fstat(fd, &before);
    static const char zeros[4096];
    const unsigned long long head_end = hi > lo ? lo : end;
    for (unsigned long long at = off; at < head_end; ) {
        const size_t n = (size_t)(head_end - at < sizeof(zeros) ? head_end - at : sizeof(zeros));
        if (pwrite(fd, zeros, n, (off_t)at) != (ssize_t)n) break;
        at += n;
    }
    for (unsigned long long at = hi > lo ? hi : end; at < end; ) {
        const size_t n = (size_t)(end - at < sizeof(zeros) ? end - at : sizeof(zeros));
        if (pwrite(fd, zeros, n, (off_t)at) != (ssize_t)n) break;
        at += n;
    }
    if (hi <= lo) {
        close(fd);
        return 0;
    }
    struct fpunchhole ph;
    memset(&ph, 0, sizeof(ph));
    ph.fp_offset = (off_t)lo;
    ph.fp_length = (off_t)(hi - lo);
    if (fcntl(fd, F_PUNCHHOLE, &ph) != 0)
        log_line("slices: %s: cannot free %llu bytes at %llu: %s", base_name(model_path),
                 hi - lo, lo, strerror(errno));
    fstat(fd, &after);
    close(fd);
    return ((long long)before.st_blocks - (long long)after.st_blocks) * 512;
}

void slice_remove_whole(const char *model_path) {
    char mp[MAX_PATH_LEN];
    slice_manifest_path(model_path, mp, sizeof(mp));
    unlink(model_path);
    unlink(mp);
    log_line("slices: removed %s (already empty)", base_name(model_path));
}

static unsigned long long statfs_bytes(uint64_t blocks, uint32_t bsize) {
    if (!blocks || !bsize) return 0;
    if ((unsigned long long)blocks > ULLONG_MAX / (unsigned long long)bsize) return ULLONG_MAX;
    return (unsigned long long)blocks * (unsigned long long)bsize;
}

unsigned long long slice_disk_floor(const struct statfs *fs) {
    const unsigned long long cap = 64ull << 30;
    const unsigned long long total = statfs_bytes(fs->f_blocks, fs->f_bsize);
    if (!total) return 8ull << 30;
    const unsigned long long tenth = total / 10;
    return tenth < cap ? tenth : cap;
}

static bool slice_range_pinned(const slice_range *range, const slice_range *keep, int nkeep) {
    for (int k = 0; k < nkeep; k++) {
        if (strcmp(keep[k].label, range->label) == 0 ||
            (keep[k].off < range->end && range->off < keep[k].end))
            return true;
    }
    return false;
}

unsigned long long slice_reclaimable_bytes(const char *keep_path,
                                           const slice_range *keep, int nkeep) {
    if (!g_cfg.models_dir[0]) return 0;
    DIR *d = opendir(g_cfg.models_dir);
    if (!d) return 0;
    slice_manifest *m = calloc(1, sizeof(*m));
    unsigned long long total = 0;
    struct dirent *de;
    while (m && (de = readdir(d)) != NULL) {
        const size_t len = strlen(de->d_name);
        if (len < 7 || strcmp(de->d_name + len - 6, ".slice") != 0) continue;
        char path[MAX_PATH_LEN];
        const int n = snprintf(path, sizeof(path), "%s/%.*s", g_cfg.models_dir, (int)(len - 6), de->d_name);
        if (n <= 0 || (size_t)n + 6 >= sizeof(path)) continue;
        const bool same = keep_path && strcmp(path, keep_path) == 0;
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_blocks <= 0) continue;
        if (slice_in_use(path) || (!same && model_transfer_pending(path)) || !slice_load(path, m)) continue;
        if (slice_identity_is_content(m->identity)) continue;
        unsigned long long file_reclaim = 0;
        for (int i = 0; i < m->count; i++) {
            if (strcmp(m->r[i].label, "header") == 0) continue;
            if (same) {
                bool pinned = false;
                for (int j = 0; j < m->count && !pinned; j++)
                    if (strcmp(m->r[j].label, m->r[i].label) == 0)
                        pinned = slice_range_pinned(&m->r[j], keep, nkeep);
                if (pinned) continue;
            }
            if (m->r[i].end > m->r[i].off) file_reclaim += m->r[i].end - m->r[i].off;
        }
        const unsigned long long on_disk = (unsigned long long)st.st_blocks * 512ULL;
        if (file_reclaim > on_disk) file_reclaim = on_disk;
        total += file_reclaim;
    }
    free(m);
    closedir(d);
    return total;
}

long long slice_make_room(unsigned long long want, const char *keep_path,
                          const slice_range *keep, int nkeep) {
    struct statfs fs;
    if (statfs(g_cfg.models_dir, &fs) != 0) return 0;
    const char *pull_df = getenv("JUCEE_TEST_PULL_DISK_FREE");
    const bool synthetic = pull_df && pull_df[0];
    const long long free_signed = disk_free_bytes(g_cfg.models_dir);
    const unsigned long long avail = free_signed >= 0 ? (unsigned long long)free_signed
                                                      : statfs_bytes(fs.f_bavail, fs.f_bsize);
    const unsigned long long floor = synthetic ? 0 : slice_disk_floor(&fs);
    const unsigned long long target = want > ULLONG_MAX - floor ? ULLONG_MAX : want + floor;
    if (avail >= target) return 0;
    if (avail < want) {
        const unsigned long long reclaimable = slice_reclaimable_bytes(keep_path, keep, nkeep);
        if (reclaimable < want - avail) {
            log_line("slices: skipping eviction for %llu bytes (free %llu, reclaimable %llu)",
                     want, avail, reclaimable);
            return 0;
        }
    }
    const unsigned long long deficit = target - avail;
    unsigned long long freed = 0;
    unsigned long long best_avail = avail;
    unsigned long long freed_since_growth = 0;
    slice_manifest *m = calloc(1, sizeof(*m));
    if (!m) return 0;
    for (int round = 0; round < 4096 && freed < deficit; round++) {
        DIR *d = opendir(g_cfg.models_dir);
        if (!d) break;
        char best_path[MAX_PATH_LEN] = "", best_label[24] = "";
        long long best_used = LLONG_MAX;
        bool found = false;
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            const size_t len = strlen(de->d_name);
            if (len < 7 || strcmp(de->d_name + len - 6, ".slice") != 0) continue;
            char path[MAX_PATH_LEN];
            snprintf(path, sizeof(path), "%s/%.*s", g_cfg.models_dir, (int)(len - 6), de->d_name);
            const bool same = keep_path && strcmp(path, keep_path) == 0;
            if (!model_mutation_lock(path)) continue;
            model_mutation_unlock();
            if (slice_in_use(path) || (!same && model_transfer_pending(path)) || !slice_load(path, m)) continue;
            if (slice_identity_is_content(m->identity)) continue;
            for (int i = 0; i < m->count; i++) {
                if (strcmp(m->r[i].label, "header") == 0 || (found && m->r[i].used >= best_used)) continue;
                if (same) {
                    bool pinned = false;
                    for (int j = 0; j < m->count && !pinned; j++)
                        if (strcmp(m->r[j].label, m->r[i].label) == 0)
                            pinned = slice_range_pinned(&m->r[j], keep, nkeep);
                    if (pinned) continue;
                }
                found = true;
                best_used = m->r[i].used;
                snprintf(best_path, sizeof(best_path), "%s", path);
                snprintf(best_label, sizeof(best_label), "%s", m->r[i].label);
            }
        }
        closedir(d);
        if (!found) break;
        const bool same = keep_path && strcmp(best_path, keep_path) == 0;
        if (!model_mutation_lock(best_path)) continue;
        if (slice_in_use(best_path) || (!same && model_transfer_pending(best_path)) || !slice_load(best_path, m) ||
            slice_identity_is_content(m->identity)) {
            model_mutation_unlock();
            continue;
        }
        long long got = 0;
        int out = 0;
        for (int i = 0; i < m->count; i++) {
            if (strcmp(m->r[i].label, best_label) == 0 && !(same && slice_range_pinned(&m->r[i], keep, nkeep)))
                got += slice_punch(best_path, m->r[i].off, m->r[i].end);
            else m->r[out++] = m->r[i];
        }
        if (out == m->count) {
            model_mutation_unlock();
            continue;
        }
        m->count = out;
        if (got > 0) freed += (unsigned long long)got;
        log_line("slices: freed layer %s of %s to make room (%.2f GiB)", best_label,
                 base_name(best_path), (double)got / 1073741824.0);
        bool only_header = true;
        for (int i = 0; i < m->count; i++)
            if (strcmp(m->r[i].label, "header") != 0) only_header = false;
        bool persisted = true;
        if (only_header && !same) {
            slice_remove_whole(best_path);
            persisted = !slice_present(best_path);
        } else {
            persisted = slice_save(best_path, m);
        }
        model_mutation_unlock();
        if (!persisted) break;
        if (!synthetic && statfs(g_cfg.models_dir, &fs) == 0) {
            const unsigned long long cur_avail = statfs_bytes(fs.f_bavail, fs.f_bsize);
            if (cur_avail >= target) break;
            if (cur_avail > best_avail + (16ull << 20)) {
                best_avail = cur_avail;
                freed_since_growth = 0;
            } else if (got > 0) {
                freed_since_growth += (unsigned long long)got;
                if (freed_since_growth >= (16ull << 30)) {
                    log_line("slices: stopping eviction after %.2f GiB cleared with no free-space gain "
                             "(macOS local snapshots may be holding freed blocks)",
                             (double)freed_since_growth / 1073741824.0);
                    break;
                }
            }
        }
    }
    free(m);
    return freed > (unsigned long long)LLONG_MAX ? LLONG_MAX : (long long)freed;
}

int slice_fetch_range_ex(const char *host, int port, unsigned ifindex, const char *url_path,
                         int file_fd, unsigned long long off, unsigned long long end,
                         unsigned long long size, long long *have, bool compare, bool track_pull) {
    int fd = connect_on(host, port, ifindex, 4000);
    if (fd < 0) return -1;
    buf req = {0};
    buf_printf(&req, "GET %s HTTP/1.0\r\nHost: %s:%d\r\nRange: bytes=%llu-%llu\r\n", url_path, host, port, off,
               end - 1);
    cluster_sign(&req, "GET", url_path, "", 0);
    buf_puts(&req, "Connection: close\r\n\r\n");
    const size_t asked = req.len;
    if (send_all(fd, req.ptr, req.len) < asked) {
        buf_free(&req);
        close(fd);
        return -1;
    }
    buf_free(&req);
    char head[2048];
    size_t used = 0;
    int head_idle = 0;
    while (used + 1 < sizeof(head)) {
        if (track_pull && g_pull.cancel) { close(fd); return -4; }
        struct pollfd pfd = { fd, POLLIN, 0 };
        const int pr = poll(&pfd, 1, 100);
        if (pr == 0) {
            if (++head_idle >= 300) { close(fd); return -1; }
            continue;
        }
        if (pr < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        head_idle = 0;
        ssize_t n = recv(fd, head + used, 1, 0);
        if (n <= 0) { close(fd); return -1; }
        used += (size_t)n;
        head[used] = '\0';
        if (used >= 4 && strcmp(head + used - 4, "\r\n\r\n") == 0) break;
    }
    if (used < 12 || strncmp(head + 9, "206", 3) != 0) {
        close(fd);
        return (used >= 12 && strncmp(head + 9, "404", 3) == 0) ? -2 : -9;
    }
    const char *cr = strcasestr(head, "Content-Range:");
    unsigned long long a = 0, b = 0, total = 0;
    if (!cr || sscanf(cr + 14, " bytes %llu-%llu/%llu", &a, &b, &total) != 3 ||
        a != off || b != end - 1 || total != size) {
        log_line("slices: %s:%d returned wrong range or file for bytes %llu-%llu (got %llu-%llu/%llu)",
                 host, port, off, end - 1, a, b, total);
        close(fd);
        return -9;
    }
    const size_t chunk_size = 1u << 20;
    char *chunk = malloc(compare ? 2 * chunk_size : chunk_size);
    if (!chunk) { close(fd); return -5; }
    unsigned long long at = off;
    int rc = 0;
    int body_idle = 0;
    while (at < end) {
        if (track_pull && g_pull.cancel) { rc = -4; break; }
        struct pollfd pfd = { fd, POLLIN, 0 };
        const int pr = poll(&pfd, 1, 100);
        if (pr == 0) {
            if (++body_idle >= 300) { rc = -6; break; }
            continue;
        }
        if (pr < 0) {
            if (errno == EINTR) continue;
            rc = -6;
            break;
        }
        body_idle = 0;
        size_t want = (size_t)(end - at < chunk_size ? end - at : chunk_size);
        ssize_t n = recv(fd, chunk, want, 0);
        if (n <= 0) { rc = -6; break; }
        if (compare) {
            char *local = chunk + chunk_size;
            ssize_t got;
            do { got = pread(file_fd, local, (size_t)n, (off_t)at); } while (got < 0 && errno == EINTR);
            if (got < 0) { rc = -5; break; }
            if (got != n || memcmp(local, chunk, (size_t)n) != 0) { rc = -12; break; }
        } else {
            size_t wrote = 0;
            while (wrote < (size_t)n) {
                const ssize_t w = pwrite(file_fd, chunk + wrote, (size_t)n - wrote, (off_t)(at + wrote));
                if (w < 0 && errno == EINTR) continue;
                if (w <= 0) { rc = -5; break; }
                wrote += (size_t)w;
            }
            if (rc != 0) break;
        }
        at += (unsigned long long)n;
        *have += n;
        if (track_pull) {
            pthread_mutex_lock(&g_pull.mu);
            g_pull.have = *have;
            g_pull.percent = g_pull.total > 0 ? (int)((*have * 100) / g_pull.total) : 0;
            snprintf(g_pull.stage, sizeof(g_pull.stage), "%s", compare ? "checking" : "receiving");
            const double now = now_sec();
            if (now - g_pull.rate_at >= 2.0) {
                g_pull.bytes_per_second =
                    (long long)((double)(*have - g_pull.rate_have) / (now - g_pull.rate_at));
                g_pull.rate_at = now;
                g_pull.rate_have = *have;
            }
            pthread_mutex_unlock(&g_pull.mu);
        }
    }
    free(chunk);
    close(fd);
    return rc;
}

int slice_fetch_range(const char *host, int port, unsigned ifindex, const char *url_path,
                      int file_fd, unsigned long long off, unsigned long long end,
                      unsigned long long size, long long *have, bool compare) {
    return slice_fetch_range_ex(host, port, ifindex, url_path, file_fd, off, end, size, have, compare, true);
}

static bool slice_same_local_file(const struct stat *a, const struct stat *b) {
    return a->st_dev == b->st_dev && a->st_ino == b->st_ino && a->st_size == b->st_size &&
        a->st_mtimespec.tv_sec == b->st_mtimespec.tv_sec && a->st_mtimespec.tv_nsec == b->st_mtimespec.tv_nsec &&
        a->st_ctimespec.tv_sec == b->st_ctimespec.tv_sec && a->st_ctimespec.tv_nsec == b->st_ctimespec.tv_nsec;
}

static int slice_compare_retained(const peer_route *route, int port, const char *url_path,
                                 int file_fd, slice_manifest *m) {
    qsort(m->r, (size_t)m->count, sizeof(m->r[0]), slice_range_cmp);
    for (int i = 0; i < m->count; i++)
        if (m->r[i].off >= m->r[i].end || m->r[i].end > m->size) return -12;
    long long checked = 0;
    for (int i = 0; i < m->count; ) {
        const unsigned long long off = m->r[i].off;
        unsigned long long end = m->r[i++].end;
        while (i < m->count && m->r[i].off <= end) {
            if (m->r[i].end > end) end = m->r[i].end;
            i++;
        }
        const int rc = slice_fetch_range(route->addr, port, route->ifindex, url_path, file_fd,
                                         off, end, m->size, &checked, true);
        if (rc != 0) return rc;
    }
    return 0;
}

typedef struct {
    char host[256];
    int port;
    bool sliced;
    buf links_json;
    peer_route route;
    char via_port[64];
    bool route_fast;
    slice_range *ranges;
    int n_ranges;
} slice_pull_source;

static void slice_pull_sources_free(slice_pull_source *sources, int count) {
    for (int i = 0; i < count; i++) {
        buf_free(&sources[i].links_json);
        free(sources[i].ranges);
    }
}

static bool slice_source_covers(const slice_pull_source *src, unsigned long long off,
                                unsigned long long size, unsigned long long *end_out) {
    if (!src || off >= size) return false;
    if (!src->sliced) {
        *end_out = size;
        return true;
    }
    unsigned long long cur = off;
    for (;;) {
        unsigned long long best = cur;
        for (int i = 0; i < src->n_ranges; i++) {
            if (src->ranges[i].off <= cur && src->ranges[i].end > best)
                best = src->ranges[i].end;
        }
        if (best <= cur) break;
        cur = best;
        if (cur >= size) { cur = size; break; }
    }
    if (cur <= off) return false;
    *end_out = cur;
    return true;
}

static int slice_pick_source(const slice_pull_source *sources, int count, const bool *skip,
                             unsigned long long off, unsigned long long want_end,
                             unsigned long long size, unsigned long long *sub_end_out) {
    int best = -1;
    unsigned long long best_end = off;
    for (int i = 0; i < count; i++) {
        if (skip && skip[i]) continue;
        unsigned long long cov = 0;
        if (!slice_source_covers(&sources[i], off, size, &cov)) continue;
        if (cov > want_end) cov = want_end;
        if (cov <= off) continue;
        if (best < 0) {
            best = i;
            best_end = cov;
            continue;
        }
        const bool better_whole = !sources[i].sliced && sources[best].sliced;
        const bool worse_whole = sources[i].sliced && !sources[best].sliced;
        if (worse_whole) continue;
        if (better_whole ||
            (sources[i].route_fast && !sources[best].route_fast) ||
            (sources[i].route_fast == sources[best].route_fast && cov > best_end)) {
            best = i;
            best_end = cov;
        }
    }
    if (best >= 0 && sub_end_out) *sub_end_out = best_end;
    return best;
}

static int slice_parse_sources(const char *body, const char *fallback_host, int fallback_port,
                               unsigned long long size, slice_pull_source *out, int cap,
                               bool *sliced_only_out) {
    int n = 0;
    bool sliced_only = json_top_bool(body, "slicedOnly") == 1;
    jv *doc = body ? jv_parse(body) : NULL;
    const jv *arr = jv_get(doc, "sources");
    if (jv_is_arr(arr) && jv_len(arr) > 0) {
        bool any_whole = false;
        for (int i = 0; i < jv_len(arr) && n < cap; i++) {
            const jv *item = jv_at(arr, i);
            const char *h = jv_str(jv_get(item, "host"));
            const int pt = (int)jv_num(jv_get(item, "port"), 0);
            if (!h || !h[0] || pt <= 0) continue;
            slice_pull_source *s = &out[n];
            memset(s, 0, sizeof(*s));
            snprintf(s->host, sizeof(s->host), "%s", h);
            s->port = pt;
            s->sliced = jv_is_true(jv_get(item, "sliced"));
            const jv *links = jv_get(item, "links");
            if (jv_is_arr(links) && jv_len(links) > 0) {
                bool first_link = true;
                for (int k = 0; k < jv_len(links); k++) {
                    const char *lk = jv_str(jv_at(links, k));
                    if (!lk || !lk[0]) continue;
                    buf_puts(&s->links_json, first_link ? "{\"links\":[" : ",");
                    json_escape(&s->links_json, lk);
                    first_link = false;
                }
                if (!first_link) buf_puts(&s->links_json, "]}");
            }
            const jv *ranges = jv_get(item, "ranges");
            if (jv_is_arr(ranges) && jv_len(ranges) > 0) {
                const int nr = jv_len(ranges) < SLICE_RANGES_MAX ? jv_len(ranges) : SLICE_RANGES_MAX;
                s->ranges = calloc((size_t)nr, sizeof(*s->ranges));
                if (s->ranges) {
                    for (int k = 0; k < nr; k++) {
                        const jv *rg = jv_at(ranges, k);
                        if (!jv_is_arr(rg) || jv_len(rg) < 2) continue;
                        const unsigned long long a = (unsigned long long)jv_num(jv_at(rg, 0), 0);
                        const unsigned long long b = (unsigned long long)jv_num(jv_at(rg, 1), 0);
                        if (b <= a || b > size) continue;
                        s->ranges[s->n_ranges].off = a;
                        s->ranges[s->n_ranges].end = b;
                        s->n_ranges++;
                    }
                }
                if (s->n_ranges > 0) s->sliced = true;
            }
            if (s->sliced && s->n_ranges == 0) {
                buf_free(&s->links_json);
                free(s->ranges);
                memset(s, 0, sizeof(*s));
                continue;
            }
            if (!s->sliced) any_whole = true;
            n++;
        }
        if (n > 0 && !any_whole) sliced_only = true;
    }
    jv_free(doc);
    if (n == 0 && fallback_host && fallback_host[0] && fallback_port > 0 && cap > 0) {
        memset(&out[0], 0, sizeof(out[0]));
        snprintf(out[0].host, sizeof(out[0].host), "%s", fallback_host);
        out[0].port = fallback_port;
        out[0].sliced = false;
        if (body && body[0]) buf_puts(&out[0].links_json, body);
        n = 1;
    }
    if (sliced_only_out) *sliced_only_out = sliced_only;
    return n;
}

void *slice_pull_worker(void *arg) {
    (void)arg;
    char host[256], file[256], id[128];
    int port;
    buf body = {0};
    pthread_mutex_lock(&g_pull.mu);
    g_pull.slice = true;
    pthread_mutex_unlock(&g_pull.mu);
    pthread_mutex_lock(&g_pull.mu);
    snprintf(host, sizeof(host), "%s", g_pull.host);
    snprintf(file, sizeof(file), "%s", g_pull.file);
    snprintf(id, sizeof(id), "%s", g_pull.id);
    port = g_pull.port;
    buf_puts(&body, g_pull.settings.ptr ? g_pull.settings.ptr : "");
    pthread_mutex_unlock(&g_pull.mu);

    char dest[MAX_PATH_LEN];
    snprintf(dest, sizeof(dest), "%s/%s", g_cfg.models_dir, file);
    buf url_path = {0};
    buf_puts(&url_path, "/models/file?name=");
    url_escape_name(&url_path, file);
    char num[32] = "", identity[SLICE_IDENTITY_SIZE] = "";
    json_top_field(body.ptr, "fileBytes", num, sizeof(num));
    const unsigned long long size = strtoull(num, NULL, 10);
    json_top_field(body.ptr, "headerBytes", num, sizeof(num));
    const unsigned long long header = strtoull(num, NULL, 10);
    json_top_field(body.ptr, "identity", identity, sizeof(identity));
    const bool pinned_source = model_file_pin(&url_path, id, file, "model", identity);
    const bool allow_topup = json_top_bool(body.ptr, "allowTopup") == 1;
    char topup_host[256] = "", topup_port_s[16] = "";
    json_top_field(body.ptr, "topupHost", topup_host, sizeof(topup_host));
    json_top_field(body.ptr, "topupPort", topup_port_s, sizeof(topup_port_s));
    const int topup_port = atoi(topup_port_s);
    char *launch_body = malloc(65536);
    if (launch_body) json_top_field(body.ptr, "slice", launch_body, 65536);

    slice_manifest *m = calloc(1, sizeof(*m));
    slice_range *need = calloc(SLICE_RANGES_MAX, sizeof(*need));
    slice_range *miss = calloc(SLICE_RANGES_MAX, sizeof(*miss));
    slice_pull_source sources[SLICE_SOURCES_MAX];
    memset(sources, 0, sizeof(sources));
    int nsources = 0;
    bool sliced_only = false;
    char err[512] = "";
    int rc = 0;
    long long have = 0;
    int out_fd = -1;
    bool whole_instead = false;
    bool header_landed = false;
    struct stat before_st;
    const bool existed = stat(dest, &before_st) == 0;
    bool retained = false;
    if (!m || !need || !miss || !launch_body || !size || !header || header >= size) {
        snprintf(err, sizeof(err), "The part of %s was asked for without its size.", file);
        rc = -2;
        goto done;
    }
    nsources = slice_parse_sources(body.ptr, host, port, size, sources, SLICE_SOURCES_MAX, &sliced_only);
    if (nsources <= 0) {
        snprintf(err, sizeof(err), "No online machine has parts of %s to send.", file);
        rc = -2;
        goto done;
    }
    const bool loaded = slice_load(dest, m);
    retained = loaded && m->size == size && strcmp(m->identity, identity) == 0;
    char trailing;
    unsigned long long legacy_size;
    long long legacy_mtime;
    const bool legacy = loaded && !retained && pinned_source && !slice_identity_is_content(identity) &&
        m->count > 0 && m->size == size &&
        sscanf(m->identity, "%llu:%lld%c", &legacy_size, &legacy_mtime, &trailing) == 2 && legacy_size == size;
    if (loaded && !retained && !legacy) {
        if (slice_in_use(dest)) {
            snprintf(err, sizeof(err), "The running slice of %s is not from the source being sent.", file);
            rc = -3;
            goto done;
        }
        log_line("slices: local %s doesn't match the remote file; restarting", file);
        slice_remove_whole(dest);
        memset(m, 0, sizeof(*m));
    }
    if (m->count > 0 && !file_has_gguf(dest)) {
        if (legacy || slice_in_use(dest)) {
            snprintf(err, sizeof(err), "The slice of %s no longer has a readable header.", file);
            rc = -3;
            goto done;
        }
        char mp[MAX_PATH_LEN];
        slice_manifest_path(dest, mp, sizeof(mp));
        unlink(mp);
        log_line("slices: %s has a manifest but no header; restarting", file);
        memset(m, 0, sizeof(*m));
    }
    peer_route skip_route;
    memset(&skip_route, 0, sizeof(skip_route));
    for (int s = 0; s < nsources; s++) {
        const char *lbody = sources[s].links_json.ptr ? sources[s].links_json.ptr : "";
        if (pull_route(sources[s].host, sources[s].port, lbody, &skip_route, &sources[s].route)) {
            char said[200];
            route_describe(&sources[s].route, said, sizeof(said));
            if (sources[s].route.ifname[0]) {
                hardware_port_name(sources[s].route.ifname, sources[s].via_port, sizeof(sources[s].via_port));
                sources[s].route_fast = true;
            }
            log_line("slices: pulling %s from %s, port %d%s", file, said, sources[s].port,
                     sources[s].sliced ? " (slice peer)" : "");
        } else {
            memset(&sources[s].route, 0, sizeof(sources[s].route));
            snprintf(sources[s].route.addr, sizeof(sources[s].route.addr), "%s", sources[s].host);
            log_line("slices: pulling %s from %s:%d%s", file, sources[s].host, sources[s].port,
                     sources[s].sliced ? " (slice peer)" : "");
        }
    }
    pthread_mutex_lock(&g_pull.mu);
    snprintf(g_pull.over, sizeof(g_pull.over), "%s",
             strcmp(sources[0].route.addr, sources[0].host) ? sources[0].route.addr : "");
    snprintf(g_pull.via, sizeof(g_pull.via), "%s", sources[0].route.ifname);
    snprintf(g_pull.via_port, sizeof(g_pull.via_port), "%s", sources[0].via_port);
    g_pull.route = sources[0].route;
    pthread_mutex_unlock(&g_pull.mu);
    if (legacy) {
        bool header_covered = false;
        for (int i = 0; i < m->count; i++)
            if (m->r[i].off == 0 && m->r[i].end >= header) header_covered = true;
        if (!header_covered) {
            snprintf(err, sizeof(err), "The older slice of %s does not contain the configured source's header.", file);
            rc = -3;
            goto done;
        }
        struct stat local;
        out_fd = open(dest, O_RDWR | O_NONBLOCK | O_NOFOLLOW);
        if (!existed || out_fd < 0 || !S_ISREG(before_st.st_mode) ||
            (unsigned long long)before_st.st_size != size || fstat(out_fd, &local) != 0 ||
            !slice_same_local_file(&before_st, &local)) {
            snprintf(err, sizeof(err), "The older slice of %s could not be opened for verification.", file);
            rc = -3;
            goto done;
        }
        rc = slice_compare_retained(&sources[0].route, sources[0].port, url_path.ptr, out_fd, m);
        if (g_pull.cancel) rc = -4;
        if (rc == 0 && (stat(dest, &local) != 0 || !slice_same_local_file(&before_st, &local))) rc = -12;
        if (rc != 0) {
            snprintf(err, sizeof(err), rc == -12 ?
                "The older slice of %s differs from the configured source and was not changed." :
                "The older slice of %s could not be verified against the configured source.", file);
            goto done;
        }
        retained = true;
    }
    snprintf(m->model, sizeof(m->model), "%s", file);
    snprintf(m->identity, sizeof(m->identity), "%s", identity);
    m->size = size;
    if (!slice_save(dest, m)) {
        snprintf(err, sizeof(err), "The list of parts of %s could not be written.", file);
        rc = -3;
        goto done;
    }
    if (out_fd < 0) out_fd = open(dest, O_RDWR | O_CREAT, 0644);
    if (out_fd < 0 || fstat(out_fd, &before_st) != 0 ||
        ((unsigned long long)before_st.st_size != size && ftruncate(out_fd, (off_t)size) != 0)) {
        snprintf(err, sizeof(err), "This machine could not make room for %s.", file);
        rc = -3;
        goto done;
    }
    pthread_mutex_lock(&g_pull.mu);
    g_pull.total = (long long)header;
    g_pull.rate_at = now_sec();
    g_pull.rate_have = 0;
    snprintf(g_pull.stage, sizeof(g_pull.stage), "receiving");
    pthread_mutex_unlock(&g_pull.mu);
    bool have_header = false;
    for (int i = 0; i < m->count; i++)
        if (m->r[i].off == 0 && m->r[i].end >= header) have_header = true;
    header_landed = have_header;
    if (!have_header) {
        bool tried[SLICE_SOURCES_MAX] = {false};
        rc = -2;
        for (;;) {
            unsigned long long cov = 0;
            const int s = slice_pick_source(sources, nsources, tried, 0, header, size, &cov);
            if (s < 0 || cov < header) break;
            tried[s] = true;
            have = 0;
            rc = slice_fetch_range(sources[s].route.addr, sources[s].port, sources[s].route.ifindex,
                                   url_path.ptr, out_fd, 0, header, size, &have, false);
            if (rc == 0 || g_pull.cancel) break;
        }
        if (rc != 0) {
            snprintf(err, sizeof(err), "The start of %s did not arrive.", file);
            whole_instead = !sliced_only && rc != -4 && (!pinned_source || rc != -2);
            goto done;
        }
        header_landed = true;
        if (m->count < SLICE_RANGES_MAX)
            m->r[m->count++] = (slice_range){0, header, "header", (long long)time(NULL)};
        slice_save(dest, m);
    }
    placement pl;
    placement_read(launch_body, &pl);
    char why[256] = "";
    const int nneed = slice_placement_spans(id, dest, &pl, need, SLICE_RANGES_MAX, why, sizeof(why));
    if (nneed <= 0) {
        snprintf(err, sizeof(err), "%s", why);
        rc = -8;
        whole_instead = !sliced_only;
        goto done;
    }
    unsigned long long missing = 0;
    const int nmiss = slice_missing(m, need, nneed, miss, SLICE_RANGES_MAX, &missing);
    log_line("slices: %s needs %d ranges (%d missing, %.2f GiB)",
             file, nneed, nmiss, (double)missing / 1073741824.0);
    if (missing) {
        slice_make_room(missing, dest, need, nneed);
        struct statfs space;
        if (statfs(g_cfg.models_dir, &space) == 0 &&
            statfs_bytes(space.f_bavail, space.f_bsize) < missing) {
            snprintf(err, sizeof(err), "There is not enough disk space for the remaining parts of %s.", file);
            rc = -3;
            goto done;
        }
    }
    if (!slice_load(dest, m)) {
        snprintf(err, sizeof(err), "The list of parts of %s could not be read again.", file);
        rc = -3;
        goto done;
    }
    pthread_mutex_lock(&g_pull.mu);
    g_pull.total = (long long)missing;
    g_pull.have = have = 0;
    g_pull.rate_at = now_sec();
    g_pull.rate_have = 0;
    pthread_mutex_unlock(&g_pull.mu);
    for (int i = 0; i < nmiss && rc == 0; i++) {
        unsigned long long at = miss[i].off;
        while (at < miss[i].end && rc == 0) {
            bool tried[SLICE_SOURCES_MAX] = {false};
            unsigned long long sub_end = at;
            int piece_rc = -13;
            for (;;) {
                const int s = slice_pick_source(sources, nsources, tried, at, miss[i].end, size, &sub_end);
                if (s < 0 || sub_end <= at) break;
                tried[s] = true;
                int tries = 0;
                const long long before = have;
                do {
                    have = before;
                    piece_rc = slice_fetch_range(sources[s].route.addr, sources[s].port,
                                                 sources[s].route.ifindex, url_path.ptr, out_fd,
                                                 at, sub_end, size, &have, false);
                } while ((piece_rc == -1 || piece_rc == -6) && ++tries < 4 && !g_pull.cancel);
                if (piece_rc == 0 || g_pull.cancel) break;
            }
            if (piece_rc != 0 && piece_rc != -4 && piece_rc != -5 &&
                sliced_only && allow_topup && slice_identity_is_content(identity) && !g_pull.cancel) {
                char top_err[512] = "";
                const char *th = topup_host[0] ? topup_host : host;
                const int tp = topup_port > 0 ? topup_port : port;
                piece_rc = split_topup_range(th, tp, file, identity, out_fd, at, miss[i].end,
                                             &sub_end, &have, top_err, sizeof(top_err));
                if (piece_rc != 0 && top_err[0]) snprintf(err, sizeof(err), "%s", top_err);
            }
            if (piece_rc != 0) {
                rc = piece_rc;
                if (!err[0]) {
                    snprintf(err, sizeof(err), piece_rc == -13 ?
                             "Some parts of %s are not on any online machine." :
                             "The download of %s stopped before it finished.", file);
                }
                break;
            }
            slice_range got = { at, sub_end, "", (long long)time(NULL) };
            snprintf(got.label, sizeof(got.label), "%s", miss[i].label);
            if (m->count >= SLICE_RANGES_MAX) {
                rc = -5;
                snprintf(err, sizeof(err), "Could not save download progress for %s.", file);
                break;
            }
            m->r[m->count++] = got;
            if (!slice_save(dest, m)) {
                rc = -5;
                snprintf(err, sizeof(err), "Could not save download progress for %s.", file);
                break;
            }
            at = sub_end;
        }
    }
    if (rc == 0) {
        const long long now = (long long)time(NULL);
        for (int i = 0; i < m->count; i++)
            for (int k = 0; k < nneed; k++)
                if (strcmp(m->r[i].label, need[k].label) == 0) m->r[i].used = now;
        slice_save(dest, m);
    }
    if (g_pull.cancel) {
        whole_instead = false;
        rc = -4;
    }
done:
    if (out_fd >= 0) close(out_fd);
    if (rc != 0 && !header_landed && !existed) {
        char mp[MAX_PATH_LEN];
        slice_manifest_path(dest, mp, sizeof(mp));
        unlink(dest);
        unlink(mp);
    }
    if (whole_instead && (sliced_only || slice_in_use(dest))) whole_instead = false;
    if (whole_instead) {
        log_line("slices: %s: %s; sending full file instead", file, err);
        char mp[MAX_PATH_LEN];
        slice_manifest_path(dest, mp, sizeof(mp));
        if (!existed || slice_present(dest)) unlink(dest);
        unlink(mp);
        slice_pull_sources_free(sources, nsources);
        free(m);
        free(need);
        free(miss);
        free(launch_body);
        buf_free(&body);
        buf_free(&url_path);
        void *ret = pull_worker(NULL);
        pthread_mutex_lock(&g_pull.mu);
        const bool whole_ok = strcmp(g_pull.stage, "complete") == 0;
        pthread_mutex_unlock(&g_pull.mu);
        if (whole_ok) {
            char sent[MAX_PATH_LEN];
            snprintf(sent, sizeof(sent), "%s.sent", dest);
            FILE *sf = fopen(sent, "w");
            if (sf) { fprintf(sf, "sent whole in place of a slice\n"); fclose(sf); }
        }
        return ret;
    }
    bool registered = false;
    if (rc == 0) {
        if (retained && id[0]) {
            registry reg;
            if (registry_load(&reg, g_cfg.registry)) {
                const char *value = kv(registry_get(&reg, id), "model");
                char path[MAX_PATH_LEN];
                entry_file_path(value, path, sizeof(path));
                struct stat old, landed;
                registered = value[0] && stat(path, &old) == 0 && stat(dest, &landed) == 0 &&
                    old.st_dev == landed.st_dev && old.st_ino == landed.st_ino;
            }
            registry_free(&reg);
        }
        if (!registered) registered = register_model(id[0] ? id : file, dest, body.ptr ? body.ptr : "");
    }
    pthread_mutex_lock(&g_pull.mu);
    g_pull.active = false;
    g_pull.cancel = false;
    g_pull.registered = registered;
    if (rc == 0) {
        g_pull.percent = 100;
        snprintf(g_pull.stage, sizeof(g_pull.stage), "complete");
        g_pull.error[0] = '\0';
    } else {
        snprintf(g_pull.stage, sizeof(g_pull.stage), "failed");
        snprintf(g_pull.error, sizeof(g_pull.error), "%s",
                 rc == -4 ? "The download was cancelled." : err);
    }
    g_pull.generation++;
    pthread_mutex_unlock(&g_pull.mu);
    log_line("slices: pulling %s %s%s%s", file, rc == 0 ? "finished" : "failed",
             rc == 0 ? "" : ": ", rc == 0 ? "" : err);
    slice_pull_sources_free(sources, nsources);
    free(m);
    free(need);
    free(miss);
    free(launch_body);
    buf_free(&body);
    buf_free(&url_path);
    return NULL;
}

static int slice_start_status(const reg_entry *entry, const char *model_path, const placement *pl,
                              const char *arch, bool *whole, char *why, size_t why_cap) {
    const int fd = open(model_path, O_RDONLY | O_NONBLOCK);
    if (fd < 0) {
        snprintf(why, why_cap, "%s cannot be read on this machine.", base_name(model_path));
        return 500;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        snprintf(why, why_cap, "%s is no longer a readable model file on this machine.", base_name(model_path));
        return 500;
    }
    char manifest[MAX_PATH_LEN], magic[4];
    slice_manifest_path(model_path, manifest, sizeof(manifest));
    const bool sliced = stat(manifest, &st) == 0;
    const int manifest_error = errno;
    ssize_t bytes = 0;
    if (!sliced) do { bytes = read(fd, magic, sizeof(magic)); } while (bytes < 0 && errno == EINTR);
    close(fd);
    if (!sliced) {
        if (bytes < 0 || manifest_error != ENOENT) {
            snprintf(why, why_cap, "The storage for %s could not be read.", base_name(model_path));
            return 500;
        }
        if (bytes > 0 && (bytes != (ssize_t)sizeof(magic) || memcmp(magic, "GGUF", sizeof(magic)) != 0)) {
            snprintf(why, why_cap, "The copy of %s on this machine is incomplete.", base_name(model_path));
            return 404;
        }
        return 200;
    }
    slice_manifest *m = calloc(1, sizeof(*m));
    const bool m_loaded = m && slice_load(model_path, m);
    const bool content_sliced = m_loaded && slice_identity_is_content(m->identity);
    if (!placement_can_slice(pl)) {
        free(m);
        if (content_sliced) {
            snprintf(why, why_cap, "This launch needs the whole model on one Mac, and this model is split across Macs.");
            return 422;
        }
        *whole = true;
        snprintf(why, why_cap, "This machine holds only part of %s.", base_name(model_path));
        return 404;
    }
    engine_launch args = {0};
    placement_engine_launch(&args, model_path, "", pl, arch, "0");
    args.model_ctx = (void *)entry;
    if (engine_streams_from_ssd(&args) && !placement_can_stream_slice(pl)) {
        free(m);
        if (content_sliced) {
            snprintf(why, why_cap, "Streaming from disk needs Pipeline mode or the whole model on one Mac, and this model is split across Macs.");
            return 422;
        }
        *whole = true;
        snprintf(why, why_cap, "This placement streams weights and needs the whole of %s.", base_name(model_path));
        return 404;
    }
    slice_range *need = calloc(SLICE_RANGES_MAX, sizeof(*need));
    slice_range *miss = calloc(SLICE_RANGES_MAX, sizeof(*miss));
    int status = 409;
    if (m_loaded && need && miss) {
        char said[256] = "";
        const int nneed = slice_placement_spans(entry->id, model_path, pl, need, SLICE_RANGES_MAX,
                                                said, sizeof(said));
        unsigned long long missing = 0;
        const int nmiss = nneed > 0 ? slice_missing(m, need, nneed, miss, SLICE_RANGES_MAX, &missing) : 0;
        if (nneed <= 0) {
            snprintf(why, why_cap, "%s is not on this machine. %s", base_name(model_path), said);
        } else if (nmiss) {
            char labels[160] = "";
            size_t used = 0;
            for (int i = 0; i < nmiss && used + 12 < sizeof(labels); i++) {
                if (i && strcmp(miss[i - 1].label, miss[i].label) == 0) continue;
                used += (size_t)snprintf(labels + used, sizeof(labels) - used, "%s%s",
                                         used ? ", " : "", miss[i].label);
            }
            snprintf(why, why_cap, "This machine's part of %s is missing layers %s.", base_name(model_path), labels);
            status = 404;
        } else {
            if (model_mutation_lock(model_path)) {
                if (!model_transfer_pending(model_path) && slice_load(model_path, m)) {
                    const long long now = (long long)time(NULL);
                    for (int i = 0; i < m->count; i++)
                        for (int k = 0; k < nneed; k++)
                            if (strcmp(m->r[i].label, need[k].label) == 0) m->r[i].used = now;
                    slice_save(model_path, m);
                }
                model_mutation_unlock();
            }
            status = 200;
        }
    } else {
        snprintf(why, why_cap, "This machine's list of parts of %s cannot be read.",
                 base_name(model_path));
    }
    free(m);
    free(need);
    free(miss);
    return status;
}

void slice_layers_text(const slice_manifest *m, buf *b) {
    bool seen[GGUF_MAX_LAYERS + 1];
    memset(seen, 0, sizeof(seen));
    bool token = false, output = false;
    for (int i = 0; i < m->count; i++) {
        const char *l = m->r[i].label;
        if (l[0] >= '0' && l[0] <= '9') {
            const int n = atoi(l);
            if (n >= 0 && n <= GGUF_MAX_LAYERS) seen[n] = true;
        } else if (strcmp(l, "token") == 0) token = true;
        else if (strcmp(l, "output") == 0) output = true;
    }
    bool first = true;
    if (token) { buf_puts(b, "token"); first = false; }
    for (int n = 0; n <= GGUF_MAX_LAYERS; n++) {
        if (!seen[n]) continue;
        int e = n;
        while (e + 1 <= GGUF_MAX_LAYERS && seen[e + 1]) e++;
        buf_printf(b, "%s%d", first ? "" : ",", n);
        if (e > n) buf_printf(b, ":%d", e);
        first = false;
        n = e;
    }
    if (output) buf_printf(b, "%soutput", first ? "" : ",");
}

void stop_request_reason(int fd, const char *body, char *out, size_t cap) {
    char by[96] = "";
    if (body) json_field(body, "by", by, sizeof(by));
    for (char *p = by; *p; p++)
        if ((unsigned char)*p < 0x20) *p = ' ';
    if (strcmp(by, "console") == 0) {
        snprintf(out, cap, "Stop was pressed in the console");
        return;
    }
    if (by[0]) {
        snprintf(out, cap, "stopped from %s", by);
        return;
    }
    struct sockaddr_storage peer;
    socklen_t plen = sizeof(peer);
    char addr[INET6_ADDRSTRLEN] = "";
    if (getpeername(fd, (struct sockaddr *)&peer, &plen) == 0) {
        if (peer.ss_family == AF_INET)
            inet_ntop(AF_INET, &((struct sockaddr_in *)&peer)->sin_addr, addr, sizeof(addr));
        else if (peer.ss_family == AF_INET6)
            inet_ntop(AF_INET6, &((struct sockaddr_in6 *)&peer)->sin6_addr, addr, sizeof(addr));
    }
    snprintf(out, cap, "a stop request from %s", addr[0] ? addr : "an unknown address");
}

bool cli_is_program(const char *path) {
    struct stat st;
    return path && path[0] && stat(path, &st) == 0 && S_ISREG(st.st_mode)
           && access(path, X_OK) == 0;
}

static bool pid_is_engine(pid_t pid) {
    if (pid <= 0 || pid == getpid()) return false;
    char path[MAX_PATH_LEN] = "";
    if (proc_pidpath(pid, path, sizeof(path)) <= 0) return false;
    char self[MAX_PATH_LEN] = "";
    if (g_cfg.self_cmd[0] && realpath(g_cfg.self_cmd, self) &&
        strcmp(path, self) == 0) return true;
    if ((g_engine[0] && strcmp(path, g_engine) == 0) ||
        (g_engine_cli[0] && strcmp(path, g_engine_cli) == 0)) return true;
    const char *slash = g_engine[0] ? strrchr(g_engine, '/') : NULL;
    if (slash) {
        char legacy[MAX_PATH_LEN];
        const size_t dirlen = (size_t)(slash - g_engine);
        if (dirlen + sizeof("/ds4-server") < sizeof(legacy)) {
            memcpy(legacy, g_engine, dirlen);
            memcpy(legacy + dirlen, "/ds4-server", sizeof("/ds4-server"));
            if (strcmp(path, legacy) == 0) return true;
        }
    }
    return false;
}

static void stop_stale_engine(pid_t pid) {
    if (!pid_is_engine(pid)) return;
    char path[MAX_PATH_LEN] = "";
    proc_pidpath(pid, path, sizeof(path));
    log_line("an engine from an earlier supervisor is still running (pid %d, %s); stopping it",
             (int)pid, path);
    kill(pid, SIGTERM);
    for (int i = 0; i < 100; i++) {
        if (kill(pid, 0) != 0 && errno == ESRCH) return;
        usleep(100000);
    }
    log_line("stop: stale engine didn't exit after 10s; sent SIGKILL");
    kill(pid, SIGKILL);
}

void stop_stale_engines(void) {
    if (g_child_pid_path[0]) {
        FILE *f = fopen(g_child_pid_path, "r");
        if (f) {
            long pid = 0;
            if (fscanf(f, "%ld", &pid) == 1) stop_stale_engine((pid_t)pid);
            fclose(f);
        }
        unlink(g_child_pid_path);
    }
    if (g_extra_pids_path[0]) {
        FILE *f = fopen(g_extra_pids_path, "r");
        if (f) {
            long pid = 0;
            while (fscanf(f, "%ld", &pid) == 1) stop_stale_engine((pid_t)pid);
            fclose(f);
        }
        unlink(g_extra_pids_path);
    }
}
