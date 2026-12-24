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

#ifndef SUP_SHARED_H
#define SUP_SHARED_H
#include "common.h"
#include "json.h"
#include "engine.h"
#include "gguf.h"
#include "registry.h"

#define SUP_NAME "jucee-supervisor"

#define SUP_DEFAULT_CONTEXT 131072

#define SUP_TTL_DEFAULT_SECONDS 1800

#ifndef SUP_BUILD

#define SUP_BUILD "unknown"

#endif

#ifndef SUP_BUILD_EPOCH

#define SUP_BUILD_EPOCH 0

#endif

#define SUP_VERSION SUP_BUILD

#define MAX_PATH_LEN 4096

#define MAX_REQ 65536

#define LOG_ROTATE_BYTES (16L * 1024 * 1024)

typedef struct {
    char host[64];
    int port;
    char console_dir[MAX_PATH_LEN];
    char models_dir[MAX_PATH_LEN];
    char registry[MAX_PATH_LEN];
    char log_path[MAX_PATH_LEN];
    char self_cmd[MAX_PATH_LEN];
    char chdir_to[MAX_PATH_LEN];
    char downloader[MAX_PATH_LEN];
    char app_bundle[MAX_PATH_LEN];
    char install_root[MAX_PATH_LEN];
    char nodes_file[MAX_PATH_LEN];
    char release_base[512];
    char release_requirement[512];
    char service[64];
    bool allow_control;
    bool advertise;
    bool no_peers;
    int ready_timeout;
    int stream_idle_seconds;
    int bench_quiet_seconds;
    int lost_after;
    long log_rotate_bytes;
} config;

typedef struct {
    char *ptr;
    size_t len;
    size_t cap;
} buf;

typedef struct placement placement;

#define STATE_DIR_NAME ".jucee"

#define STATE_DIR_PREVIOUS ".ds4"

typedef struct {
    char node_id[32];
    char friendly_name[128];
    char model_id[64];
    char chip_id[128];
    char os_version[32];
    char product_name[128];
    int gpu_cores;
    double mem_bw_gbs;
    bool identity_persisted;
} node;

typedef struct {
    bool have_memory;
    uint64_t available;
    uint64_t used;
    uint64_t physical;
    uint64_t usable;
    uint64_t wired;
    uint64_t app;
    uint64_t compressor;
    double load1;
    uint64_t disk_free;
    uint64_t disk_total;
    uint64_t gpu_budget;
    double cpu_pct;
    double gpu_pct;
    double power_w;
    double cpu_power_w;
    double gpu_power_w;
    double cpu_temp_c;
    double gpu_temp_c;
    double gpu_clock_mhz;
} host_metrics;

#define GPU_SAMPLE_MIN_SECONDS 1.0

#define IO_MAIN_PORT ((mach_port_t)0)

typedef struct { uint8_t major, minor, build, reserved; uint16_t release; } smc_vers;

typedef struct { uint16_t version, length; uint32_t cpu_limit, gpu_limit, mem_limit; } smc_plimit;

typedef CFTypeRef io_report_subscription;

typedef struct {
    double power_w;
    double cpu_w;
    double gpu_w;
    double cpu_temp_c;
    double gpu_temp_c;
    double gpu_clock_mhz;
} sensor_readings;

typedef enum {
    RUN_OFF,
    RUN_STARTING,
    RUN_READY,
    RUN_STOPPING,
    RUN_FAILED,
} run_state;

typedef struct {
    run_state state;
    char model_id[128];
    char run_id[48];
    int port;
    double started_at;
    double last_uptime;
    pid_t pid;
    int exit_code;
    char last_error[512];
    char role[32];
    char layers[64];
    bool tensor_parallel;
    bool decode_leader;
    bool helper;
    bool vision;
    char vision_why[192];
    int ctx;
    char wait_label[256];
    char wait_name[160];
    char wait_layers[64];
    char ttl[32];
    double idle_since;
    char lost_machine[160];
    char stopped_run[48];
    char stopped_reason[192];
    char watches_name[64];
    char watches_hosts[256];
    int watches_port;
    char failover_lost[160];
    char failover_said[256];
    char bench_id[48];
    char arch[32];
    char ran_with[256];
    char launch[8192];
    struct { char what[48]; char read[16]; double gib; } tables[4];
    int table_count;
} instance;

#define BENCH_SOCKETS_MAX 16

#define EXPECTED_WORKERS_MAX 8

#define BENCH_MACHINES_MAX (EXPECTED_WORKERS_MAX + 1)

typedef struct {
    char node[64];
    char name[160];
    bool has_gpu_clock;
    double gpu_clock_min, gpu_clock_max, gpu_clock_last;
    bool has_cpu_temp;
    double cpu_temp_min, cpu_temp_max, cpu_temp_last;
    bool has_gpu_temp;
    double gpu_temp_min, gpu_temp_max, gpu_temp_last;
} bench_telemetry;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t telemetry_cv;
    bool active;
    bool cancel;
    bool closing;
    bool telemetry_stop;
    char id[48];
    char state[16];
    char step[256];
    int done, total;
    double started_at;
    char model_id[128];
    char strategy[16];
    char leader_name[160];
    char run_id[48];
    char error[512];
    buf machine_names;
    buf machine_ids;
    buf perf;
    buf crowd;
    buf intel;
    buf tests;
    buf answers;
    char cur_set[32];
    char cur_marks[4096];
    bench_telemetry telemetry[BENCH_MACHINES_MAX];
    int telemetry_count;
    int socks[BENCH_SOCKETS_MAX];
    int sock_count;
} bench_state;

#define EXTRA_RANK_MAX 7

typedef struct {
    pid_t pid;
    int seat;
    char layers[64];
    run_state state;
    double started_at;
    char last_error[256];
    char run_id[48];
    char launch[4096];
} extra_rank;

#define RELOAD_SERVED_MAX 16

#define RELOAD_SERVED_ID 128

typedef struct {
    int count;
    char host[EXPECTED_WORKERS_MAX][128];
    int port[EXPECTED_WORKERS_MAX];
    char layers[EXPECTED_WORKERS_MAX][64];
    char model_id[EXPECTED_WORKERS_MAX][128];
} sup_g_expected;

typedef struct {
    int count;
    char host[EXPECTED_WORKERS_MAX][128];
    int port[EXPECTED_WORKERS_MAX];
} sup_g_tp_workers;

typedef struct {
    int count;
    char host[EXPECTED_WORKERS_MAX][128];
    int port[EXPECTED_WORKERS_MAX];
} sup_g_helper;

#define TP_CABLES_MAX 32

typedef struct {
    bool active;
    char transport[8];
    char device[32];
    char layer[24];
    double gbps;
    char fallback[256];
    int peer_count;
    char peer_host[EXPECTED_WORKERS_MAX][128];
    char peer_node[EXPECTED_WORKERS_MAX][64];
    struct { int rank, peer_rank; unsigned index; char device[32]; char mine[64]; char peer[64]; }
        cable[TP_CABLES_MAX];
    int cable_count;
    struct { char device[32]; char layer[24]; double gbps; } port[TP_CABLES_MAX];
    int port_count;
    struct { int rank, peer_rank, index; unsigned found; char mine[64]; char why[128]; }
        unused[TP_CABLES_MAX];
    int unused_count;
    struct {
        bool seen;
        unsigned tokens, rank, world, gates, layer, gate, bound_ms;
        double longest_ms, sum_ms, span_ms;
    } gates;
} sup_g_tp_link;

typedef struct {
    int count;
    char peer_host[EXPECTED_WORKERS_MAX][128];
    char via[EXPECTED_WORKERS_MAX][IFNAMSIZ];
    char port[EXPECTED_WORKERS_MAX][64];
    char leader[128];
    bool rdma;
    unsigned cables;
} sup_g_pipe_link;

typedef struct {
    char addr[64];
    char mine[64];
    char ifname[IFNAMSIZ];
    unsigned ifindex;
    unsigned long long bps;
    double rtt_ms;
} peer_route;

typedef struct {
    pthread_mutex_t mu;
    bool active;
    char file[256];
    char id[128];
    char host[256];
    char build[64];
    int port;
    long long total;
    long long have;
    int percent;
    char stage[64];
    char error[512];
    bool registered;
    bool app;
    bool staged;
    int generation;
    volatile bool cancel;
    buf settings;
    long long bytes_per_second;
    double rate_at;
    long long rate_have;
    char over[64];
    char via[IFNAMSIZ];
    char via_port[64];
    peer_route route;
    volatile bool reroute;
    int step;
    int steps;
    bool slice;
} sup_g_pull;

typedef struct {
    pthread_mutex_t mu;
    char state[16];
    bool active;
    char id[128];
    char label[256];
    char stage[64];
    char last_line[512];
    char error[512];
    int percent;
    bool have_percent;
    double started_at;
    long long have;
    long long total;
    int exit_code;
    bool registered;
    pid_t pid;
    int generation;
    char queue[8][128];
    char queue_body[8][4096];
    int queue_n;
    double rate;
    double sample_at;
    long long sample_bytes;
    long long have_seen;
    argv_list argv;
    bool split;
    bool paused;
    bool cancel;
    char waiting_for[128];
    char split_summary[256];
    long long split_have;
    long long split_total;
    char replace_after_file[256];
    bool replace_cleanup_companions;
} sup_g_dl;

typedef struct {
    pthread_mutex_t mu;
    bool active;
    char id[128];
    char label[256];
    char node_id[64];
    char name[128];
    char host[256];
    int port;
    char reason[256];
    bool split;
} sup_g_handoff;

#define IFACE_MAX 64

#define INVENTORY_SECONDS 5.0

typedef struct { char status[24], cluster[8], proof[65]; } sup_g_account;

typedef struct {
    int fd;
    pthread_t thread;
    bool running;
    bool seen;
    bool served_once;
    bool leader_finished;
    double at;
    char kind[24];
    char state[32];
    char logged_state[32];
    char logged_disagree[32];
    uint64_t work;
    uint64_t prefill_rows;
    uint64_t decode_tokens;
    uint64_t dropped;
    char failed_code[64];
    char failed_said[256];
    double refused_needs_gib;
    double refused_allows_gib;
} engine_status;

typedef enum { SET_FILE, SET_TEXT, SET_NUM, SET_BOOL, SET_ARGS, SET_TTL,
               SET_SAMPLING, SET_SAMPLING_COUNT } set_kind;

typedef struct {
    const char *key;
    const char *body;
    set_kind kind;
} setting_def;

#define SETTING_COUNT ((int)(sizeof(g_settings) / sizeof(g_settings[0])))

typedef struct {
    const char *key;
    const char *body;
    int shape;
} engine_setting;

#define ENGINE_SETTING_COUNT ((int)(sizeof(g_engine_settings) / sizeof(g_engine_settings[0])))

typedef struct {
    char real[MAX_PATH_LEN];
    char name[256];
    long long bytes;
    bool removable;
    char why[160];
} entry_file;

typedef struct {
    const char *id, *name, *quant, *memory, *companion, *support, *requirements;
    int context;
    int mtp, dspark;
    const char *args;
    int rank;
    double resident_gib, file_gib, join_gib;
    const char *ngrams;
    const char *params;
} package_meta;

typedef struct {
    char id[128], label[1024], size[128], repo[256], model[512], extras[8192];
    bool runnable;
} catalog_item;

typedef struct {
    char file[256];
    char arch[64];
    char name[128];
} vision_candidate;

#define LOG_WINDOW (128 * 1024)

#define LOG_TAIL (-1L)

#define LOG_GEN_MAX 24

typedef struct {
    FILE *f;
    long size;
    char gen[LOG_GEN_MAX];
    char path[MAX_PATH_LEN + 4];
} log_file;

#define PEER_MAX 16

#define PEER_LINK_MAX 32

#define PEER_ALT_MAX 8

#define PEER_FORGET_SECONDS (60 * 60)

#define PEER_FOREIGN_FORGET_SECONDS 60

#define PEER_CABLE_MAX 8

typedef struct {
    char via[IFNAMSIZ];
    char addr[64];
} peer_cable;

typedef struct {
    char node_id[64];
    bool answered;
    bool offline;
    double rtt_ms;
    peer_cable cables[PEER_CABLE_MAX];
    int cable_count;
} peer_link;

#define PEER_SUPERVISOR_BODY (128 * 1024)

typedef struct {
    char node_id[64];
    char name[128];
    char host[256];
    int port;
    char model[128];
    double seen_at;
    double discovered_at;
    bool offline;
    bool answered;
    bool member;
    bool member_seen;
    bool ever_member;
    char build[64];
    char supervisor[PEER_SUPERVISOR_BODY];
    double rtt_ms;
    peer_link links[PEER_LINK_MAX];
    int link_count;
    char registry_seen[32];
    char ip[64];
    double ip_at;
    char alt[PEER_ALT_MAX][64];
    int alt_count;
    peer_route route;
    double route_at;
    peer_cable cables[PEER_CABLE_MAX];
    int cable_count;
    double cables_at;
    bool cables_pending;
    unsigned long long ifaces_sig;
} peer;

typedef struct {
    char host[256];
    int port;
    char addr[PEER_ALT_MAX][64];
    int addr_count;
    bool answered;
} found_service;

#define LINK_FACT_MAX 256

typedef struct {
    char a[64];
    char b[64];
    char from[64];
    bool answered;
    bool offline;
    bool has_rtt;
    double rtt_ms;
    peer_cable cables[PEER_CABLE_MAX];
    int cable_count;
} link_fact;

#define METRIC_SAMPLES 60

#define METRIC_CONTEXT_BUCKETS 24

#define METRIC_RECENT 64

#define METRIC_ERRORS 16

#define METRIC_HISTORY_MAX 100000

#define METRIC_WORKER_LINES 256

typedef struct {
    double at;
    int prompt_tokens;
    int completion_tokens;
    double seconds;
    double decode_seconds;
    double tps;
    double prefill_tps;
    double disk_wait_seconds;
    int disk_wait_seen;
    double ttft;
    int spec_prefill;
    double spec_tps;
    double spec_seconds;
    int prompt_raw;
    int prompt_cached;
    int drafts_seen;
    int drafts_steps;
    int drafts_accepted;
    long long drafts_cycles;
    long long drafts_proposed;
    int helper_seen;
    double helper_ms, leader_ms;
    unsigned helper_layers, leader_layers;
    char client[48];
    char agent[128];
    char error[96];
    char id[96];
    char kind[12];
    int ok;
    double decode_step_ms;
    int batch_rows;
    int batch_count;
    char batch_path[24];
} request_record;

typedef struct {
    unsigned long long id;
    double started;
    int prompt_tokens;
    int prompt_cached;
    int prompt_raw;
    int completion_tokens;
    double decode_tps;
    double prefill_tps;
    unsigned long long decode_base;
    unsigned long long prefill_base;
    double decode_started;
    unsigned long long decode_first;
    double disk_wait_seconds;
    int disk_wait_seen;
    int spec_prefill;
    double spec_tps;
    double spec_seconds;
    double ttft;
    int drafts_seen;
    int drafts_steps;
    int drafts_accepted;
    long long drafts_cycles;
    long long drafts_proposed;
    int helper_seen;
    double helper_ms, leader_ms;
    unsigned helper_layers, leader_layers;
    char client[48];
    char agent[128];
    char kind[12];
    char state_id[96];
} open_request;

#define OPEN_REQUESTS_MAX 32
#define BENCH_AT_ONCE_MAX 16

typedef struct {
    pthread_mutex_t mu;
    unsigned session;
    long requests_total;
    long requests_errors;
    int open_requests;
    long long prompt_tokens_total;
    long long completion_tokens_total;
    double tps_sum;
    long tps_count;
    double last_tps;
    double peak_tps;
    double prefill_sum;
    long prefill_count;
    double last_prefill_tps;
    double spec_prefill_sum;
    long spec_prefill_count;
    double last_spec_prefill_tps;
    double ttft_sum;
    long ttft_count;
    double last_ttft;
    double last_latency;
    double peak_latency;
    double samples_at[METRIC_SAMPLES];
    double samples_tps[METRIC_SAMPLES];
    double samples_tokens[METRIC_SAMPLES];
    double samples_seconds[METRIC_SAMPLES];
    int samples_n;
    request_record recent[METRIC_RECENT];
    int recent_n;
    request_record errors[METRIC_ERRORS];
    int errors_n;
    request_record *history;
    int history_n;
    int history_cap;
    long history_first;
    request_record ctx_recent[METRIC_CONTEXT_BUCKETS];
    int ctx_recent_n;
    request_record ctx_spec_recent[METRIC_CONTEXT_BUCKETS];
    int ctx_spec_recent_n;
    long long cur_process_bytes;
    long long peak_process_bytes;
    int peak_process_tokens;
    const char *peak_process_phase;
    double mem_samples_at[METRIC_SAMPLES];
    long long mem_samples_bytes[METRIC_SAMPLES];
    double mem_samples_tokens[METRIC_SAMPLES];
    unsigned char mem_samples_phase[METRIC_SAMPLES];
    int mem_samples_n;
    open_request open[OPEN_REQUESTS_MAX];
    int worker_open;
    double worker_started;
    double worker_last;
    int worker_prompt;
    int worker_completion;
    long long worker_steps;
    double worker_since;
    int worker_decoding;
    double worker_tps;
    unsigned long long resident_bytes;
    int ctx_size;
    long long batch_lines;
    long long batch_together;
    long long batch_rows;
    char batch_turns[160];
    long long batch_count_steps[BENCH_AT_ONCE_MAX + 1];
    long long batch_count_tokens[BENCH_AT_ONCE_MAX + 1];
    double batch_count_ms[BENCH_AT_ONCE_MAX + 1];
    uint64_t state_work;
    uint64_t state_prefill;
    uint64_t state_decode;
} sup_g_metrics;

typedef struct {
    pthread_mutex_t mu;
    int n;
} sup_g_answers;

typedef struct {
    pthread_mutex_t mu;
    int n;
} sup_g_sends;

typedef struct {
    char host[128];
    char address[128];
    char role[32];
    char listen[128];
    char coordinator[256];
    char transport[32];
    char ceiling_permille[16];
    char layers[64];
    char model_id[128];
    char node[64];
    int port;
    int ranks_here;
    bool tensor;
    bool local;
    bool helper;
} placement_worker;

typedef struct placement {
    char role[32];
    char layers[64];
    char listen[128];
    char coordinator[256];
    char transport[32];
    char tp_workers[8];
    char tp_rank[8];
    char ranks_here[8];
    char ceiling_permille[16];
    char tp_shares[96];
    char tp_dense[96];
    char tp_pf[96];
    char tp_pf_dense[96];
    char tp_pf_rows[96];
    char tp_windows[128];
    char tp_engram_mask[8];
    char tp_engram_masks[32];
    bool tp_follow;
    bool tp_decode_leader;
    bool tp_rows_home;
    bool tp_tcp_fallback;
    bool tp_shared_world;
    bool tp_named;
    char run_id[48];
    char bench[48];
    char sessions_fit[8];
    char sessions_asked[8];
    char ngram_tables[8];
    char kv_mem_cache[64];
    char inherited_kv_mem_cache[64];
    char ctx[16];
    bool tensor;
    bool stream;
    bool stream_set;
    bool batch_log;
    placement_worker workers[EXPECTED_WORKERS_MAX];
    int worker_count;
    char helper[2048];
} placement;

typedef struct {
    char addr[64];
    unsigned long long bps;
    bool known;
    bool link;
} route_candidate;

#define ROUTE_CANDIDATE_MAX 24

#define API_KEY_MAX 128

#define C2_SESSION "jucee console session v1\n"

#define C2_LINK "jucee console link v1\n"

typedef struct {
    char shares[96];
    char dense[96];
    char pf_shares[96];
    char pf_dense[96];
    char pf_rows[96];
    bool measured;
    char unmeasured[160];
    bool short_seen, short_every;
    int short_rank;
    double short_need, short_room;
    char short_name[160];
    char short_shares[96];
    char short_dense[96];
    bool sized;
    int world;
    double cap[8], room[8], rank_rest[8], per_expert, rest_bytes;
    char name[8][160];
    char windows[128];
    bool windowed;
    bool leader_alone_arch;
    bool rows_home_arch;
    bool rows_home;
    int rows_home_asked;
    int rows_home_short;
    double rows_home_spare;
    unsigned experts, window_first[8], window_count[8];
    bool engram_mask_set;
    unsigned engram_mask[8];
} tp_split;

typedef struct {
    bool bench_read;
    jv *bench;
    int peers;
    char peer_host[8][160];
    int peer_port[8];
    char *peer_body[8];
} plan_reads;

enum { ENGINE_LOCK_FOREIGN_TICKS = 100, ENGINE_LOCK_KILLED_TICKS = 450, ENGINE_REAP_TICKS = 450 };

#define V1_MODELS_BODY (32 * 1024)

#define KNOWN_RUNS_MAX 32

#define KNOWN_MACHINES_MAX 16

typedef struct {
    char model[128];
    char mode[16];
    char machines[KNOWN_MACHINES_MAX][64];
    int count;
    char served[RELOAD_SERVED_MAX][RELOAD_SERVED_ID];
    int served_count;
} known_run;

typedef struct {
    char state[16], role[32], run_id[48], model[128], last_error[512];
    int in_flight;
    bool bench;
} machine_inst;

#define SLICE_RANGES_MAX 8192
#define SLICE_IDENTITY_SIZE 96
#define SLICE_SOURCES_MAX 16

typedef struct {
    unsigned long long off, end;
    char label[24];
    long long used;
} slice_range;

typedef struct {
    char model[256];
    char identity[SLICE_IDENTITY_SIZE];
    unsigned long long size;
    int count;
    slice_range r[SLICE_RANGES_MAX];
} slice_manifest;

typedef struct {
    bool active, done, ok;
    char host[256], user[64];
    char step[32], said[512];
    char token[33];
    char password[256];
    char keyline[1024];
    char thunderbolt[640];
    int has_jucee;
} wizard_add;

typedef struct {
    pthread_mutex_t mu;
    bool checking;
    char state[16];
    char tag[64];
    char sha256[80];
    long long bytes;
    char zip[MAX_PATH_LEN];
    char base[512];
    char requirement[512];
    bool gatekeeper;
    char off[200];
    char code[32];
    char said[400];
    double checked_at;
    unsigned checks;
} sup_g_release;

#define V1_MODELS_MAX 64

#define V1_MODELS_ID 128

typedef struct {
    char reg[128];
    char id[V1_MODELS_ID];
    char base[V1_MODELS_ID];
    bool running;
    bool vision;
    int ctx;
} v1_row;

#define BENCH_LENGTHS_MAX 16

#define BENCH_SETS_MAX 16

#define BENCH_RESULTS_LISTED 512

#define BENCH_LAUNCH_WAIT_S (3 * 3600)

#define BENCH_REQUEST_WAIT_S 3600

#define BENCH_WATCH_S 15

#define BENCH_FIT_TRIES 24

#define BENCH_DEFAULT_GENERATION 128

#define BENCH_TOKENS_FAILED (-1)

#define BENCH_TOKENS_UNKNOWN (-2)

#define BENCH_TOKENS_TOO_FEW (-3)

typedef struct {
    char id[32];
    char label[64];
    char kind[16];
    int questions;
    char file[128];
    char arch[32];
    int context;
} bench_set;

#endif
