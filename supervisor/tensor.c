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
#include "../engine/ds4_tp.h"
#include "registry.h"
#include "json.h"
#include "planner.h"

#include "tensor.h"

#include "cluster.h"

#include "console.h"

#include "launch.h"

#include "metrics.h"

#include "plan.h"

#include "settings.h"

#include "status.h"

#include "supervisor.h"

#include "util.h"

#define TP_BALANCE_MAX 32

#define TP_ROWS_MIN_TOTAL 2048u

#define TP_ROWS_MIN_WEIGHT 4

#define TP_DENSE_MOVE_RATIO 0.03

#define TP_FIT_SLOPE_LOW 0.5

#define TP_FIT_SLOPE_HIGH 2.0

#define TP_ROWS_FIT_MOVE_64THS 8

#define TP_PF_FIT_APART_DIV 16u

#define TP_PF_STEP_DIV 32u

#define TP_DECODE_STEP_DIV 64u

#define TP_DECODE_JUMP_DIV 4u

#define TP_STEP_MIN 4u

#define TP_DECODE_DEAD_BAND 0.12

#define TP_DECODE_JUMP_BAND 0.25

#define TP_WINDOW_BAND_DIV 8u

#define TP_WINDOW_MIN_PASSES 32u

#define TP_ROWS_WEIGHTS 64.0

#define TP_BATCH_ROWS_PASS_MIN 1.5

typedef struct {
    unsigned world, share, prev_share;
    double compute_us, prev_compute_us, attn_us, prev_attn_us, ffn_us;
    double dense_frac, prev_dense_frac, rows_pass, prev_rows_pass;
    unsigned end_world, end_share;
    double end_dense_frac;
} tp_balance_regime;

#define TP_TOPO_SLOTS 4

typedef struct {
    unsigned world;
    tp_balance_regime single, batch;
    double pf_compute_us, pf_attn_us, pf_ffn_us, pf_rows, prev_pf_compute_us, pf_dense_frac;
    unsigned pf_share, prev_pf_share;
} tp_balance_topo;

typedef struct {
    char model[128];
    unsigned n, topk, layers, share, prev_share;
    double bytes, gbps, compute_us, prev_compute_us, tokens;
    double rows_pass, prev_rows_pass;
    double plan_bytes, plan_kv_bytes;
    unsigned plan_ctx;
    double attn_us, ffn_us, dense_frac;
    double prev_dense_frac, prev_attn_us;
    double attn_block;
    double pf_compute_us, pf_attn_us, pf_ffn_us, pf_rows, prev_pf_compute_us;
    unsigned pf_share, prev_pf_share;
    double pf_dense_frac;
    unsigned world, pf_world;
    unsigned rows_world, rows_experts, prev_rows_experts, rows_tail_min, rows_rank_min, rows_default;
    unsigned rows_layers, prev_rows_layers;
    char rows_switch[48];
    double rows_frac, rows_total, rows_handoff_ms, rows_stage_ms, rows_expert_ms, rows_mix_wait_ms, rows_part_wait_ms;
    double prev_rows_frac, prev_rows_total, prev_rows_handoff_ms, prev_rows_stage_ms, prev_rows_expert_ms;
    unsigned end_world, end_share, end_pf_share;
    double end_dense_frac, end_rows_frac;
    tp_balance_regime single, batch;
    tp_balance_topo topos[TP_TOPO_SLOTS];
} tp_balance_entry;

pthread_mutex_t g_tp_balance_mu = PTHREAD_MUTEX_INITIALIZER;

static tp_balance_entry g_tp_balance[TP_BALANCE_MAX];

static int g_tp_balance_count = -1;

static tp_balance_entry g_tp_balance_run;

static bool g_tp_balance_run_bound;

static bool g_tp_balance_run_first;

static bool g_tp_balance_single_first;

static bool g_tp_balance_batch_first;

static int g_tp_balance_run_regime;

static tp_balance_entry g_tp_balance_rows_before;

static bool g_tp_balance_rows_first;

double g_tp_run_dense_frac;

bool g_tp_run_shared_world;

bool g_tp_run_follow;

bool g_tp_run_named;

typedef struct {
    char model[128];
    bool follow, windowed, prompt_changed, prompt_mixed;
    unsigned rank, world, n, heads_total;
    unsigned map_first, map_count;
    unsigned first, share, head0, heads;
    unsigned pf_first, pf_share, rows_weight;
    unsigned epoch, moves, pf_epoch, pf_moves, prompt_epoch;
    char experts[128], heads_said[128], pf_experts[128], pf_rows[48];
} tp_run_force;

static tp_run_force g_tp_force;

#define STAGE_RATE_MAX 64

typedef struct { char model[128]; char node[64]; double ms; } stage_rate_entry;

static stage_rate_entry g_stage_rates[STAGE_RATE_MAX];

static int g_stage_rate_count = -1;

static pthread_mutex_t g_stage_rate_mu = PTHREAD_MUTEX_INITIALIZER;

char g_stage_run_model[128];

unsigned g_stage_run_start[EXPECTED_WORKERS_MAX];

char g_stage_run_node[EXPECTED_WORKERS_MAX][64];

int g_stage_run_workers;

#define TP_ROOM_RESERVE_BYTES (8.0 * 1073741824.0)

#define TP_ROWS_HOME_SPARE_BYTES (16.0 * 1073741824.0)

static const unsigned qwen_pf_owner_rows_of_64 = 46;

void tp_link_note(const engine_line *ev);
static int tp_rows_class(unsigned layers);
static bool tp_rows_same_class(unsigned a, unsigned b);
static bool tp_table_at(const char *table, unsigned rank, unsigned *first, unsigned *count);
static bool tp_list_at(const char *list, unsigned rank, unsigned *value);
static bool tp_table_absent(const char *table);
static void tp_force_decode(tp_run_force *f, unsigned epoch, const char *experts, const char *heads);
static void tp_force_prefill(tp_run_force *f, unsigned epoch, const char *weights, const char *experts);
static void tp_force_note(const engine_line *ev, const char *model);
void tp_split_json(buf *b, const char *model);
static void stage_rate_path(char *out, size_t cap);
static void stage_rate_load(void);
static void stage_rate_save(void);
static void stage_rate_set(const char *model, const char *node, double ms);
void stage_rate_note(const engine_line *ev);
void stage_rate_json(buf *b, const char *model);
void payload_stage_rates(buf *b);
static void tp_balance_path(char *out, size_t cap);
static void tp_balance_load(void);
static tp_balance_entry *tp_balance_slot(const char *model);
static void tp_balance_save(void);
void tp_balance_note(const engine_line *ev);
bool tp_balance_run_share(const char *model, unsigned *count, unsigned *of);
static void tp_balance_entry_json(buf *b, const tp_balance_entry *e);
void payload_tp_balance(buf *b);
static double tp_balance_number(const char *obj, const char *key);
static bool tp_balance_from_body(const char *body, const char *model, tp_balance_entry *out,
                                 double *budget);
static double tp_room_bytes(double budget, double usable, double reserve);
static unsigned tp_share_step(unsigned n, unsigned div);
static bool tp_shares_apart(unsigned a, unsigned b, unsigned n);
static double tp_share_bounded(double want, unsigned at, unsigned step, bool *held);
static void tp_water_fill(int world, double n, const double *k, const double *f,
                          const double *capx, double *c);
static void tp_windows_plan(tp_split *sp, int world, unsigned n, const unsigned *share, const unsigned *pf_share,
                            const double *capx, bool bands, unsigned rank0_max_cap);
static void tp_windows_whole(tp_split *sp, int world, unsigned n);
static bool tp_follow_set(const char *model);
static bool tp_arch_moves_experts(const gguf_header *g);
static const jv *bench_results_parsed(jv **own);
static bool tp_bench_machines(const jv *r, const char ids[][64], const char names[][160], int world);
static int tp_by_rank_measured_faster(const char *model, const char hosts[][160], int world, int sessions);
int tp_launch_sessions(const char *model, const placement *pl);
bool tp_decode_leader_wanted(const char *model, const char hosts[][160], int world, bool log);
bool tp_decode_leader_wanted_sessions(const char *model, const char hosts[][160], int world, int sessions, bool log);
static bool tp_arch_keeps_rows_home(const gguf_header *g);
static void tp_rows_home_plan(tp_split *sp, const char *model, const gguf_header *g, int world, unsigned n,
                              const double *room, double per_expert);
void tp_rows_home_say(const tp_split *sp, const char *model);
static bool tp_arch_decodes_on_leader(const gguf_header *g);
void tp_split_refusal(const tp_split *sp, char *out, size_t cap);
bool tp_pinned_short(tp_split *sp, const char *shares);
static const char *tp_entry_value(void *ctx, const char *key);
static int tp_entry_env_switch(const char *model, const char *name);
static bool tp_balance_solve(const char *model, const gguf_header *g, uint64_t file_bytes,
                             unsigned ctx, const char hosts[][160], const int ports[], int world,
                             int sessions, int asked_sessions,
                             const char *pinned_shares, const char *pinned_dense,
                             tp_split *sp, bool log);
bool tp_balance_plan(const char *model, const char *model_path, const placement *pl,
                            uint64_t file_bytes, unsigned ctx, tp_split *sp, bool log);
void payload_tensor_shares(buf *b, const char *query);
bool plan_tensor_shares(void *ctx, const char *model, const char *ranks, double runCtx, int sessions, jb *out);

void tp_link_note(const engine_line *ev) {
    if (!ev->tp_transport_seen && !ev->tp_device_seen && !ev->tp_fallback_seen &&
        !ev->tp_cable_seen && !ev->tp_unused_seen && !ev->tp_cable_lost_seen &&
        !ev->tp_gates_seen) return;
    pthread_mutex_lock(&g_instance_mu);
    if (g_tp_link.active) {
        if (ev->tp_link_seen) {
            int k = 0;
            while (k < g_tp_link.port_count && strcmp(g_tp_link.port[k].device, ev->tp_device) != 0) k++;
            if (k < TP_CABLES_MAX) {
                if (k == g_tp_link.port_count) g_tp_link.port_count++;
                snprintf(g_tp_link.port[k].device, sizeof(g_tp_link.port[k].device), "%s", ev->tp_device);
                snprintf(g_tp_link.port[k].layer, sizeof(g_tp_link.port[k].layer), "%s", ev->tp_layer);
                g_tp_link.port[k].gbps = ev->tp_gbps;
            }
        }
        if (ev->tp_cable_seen && g_tp_link.cable_count < TP_CABLES_MAX) {
            __typeof__(g_tp_link.cable[0]) *c = &g_tp_link.cable[g_tp_link.cable_count++];
            c->rank = ev->tp_cable_rank;
            c->peer_rank = ev->tp_cable_peer_rank;
            c->index = ev->tp_cable_index;
            snprintf(c->device, sizeof(c->device), "%s", ev->tp_cable_device);
            snprintf(c->mine, sizeof(c->mine), "%s", ev->tp_cable_mine);
            snprintf(c->peer, sizeof(c->peer), "%s", ev->tp_cable_peer);
        }
        if (ev->tp_cable_lost_seen) {
            char lost_mine[64] = "";
            snprintf(lost_mine, sizeof(lost_mine), "%s", ev->tp_cable_lost_mine);
            int write_at = 0;
            for (int k = 0; k < g_tp_link.cable_count; k++) {
                const __typeof__(g_tp_link.cable[0]) *c = &g_tp_link.cable[k];
                const bool same_pair = c->rank == ev->tp_cable_lost_rank &&
                                       c->peer_rank == ev->tp_cable_lost_peer_rank;
                const bool match_idx = ev->tp_cable_lost_index >= 0 &&
                                       c->index == (unsigned)ev->tp_cable_lost_index;
                const bool match_dev = ev->tp_cable_lost_device[0] &&
                                       strcmp(c->device, ev->tp_cable_lost_device) == 0;
                const bool match_mine = ev->tp_cable_lost_mine[0] &&
                                        strcmp(c->mine, ev->tp_cable_lost_mine) == 0;
                if (same_pair && (match_idx || match_dev || match_mine)) {
                    if (!lost_mine[0] && c->mine[0])
                        snprintf(lost_mine, sizeof(lost_mine), "%s", c->mine);
                    continue;
                }
                if (write_at != k) g_tp_link.cable[write_at] = g_tp_link.cable[k];
                write_at++;
            }
            g_tp_link.cable_count = write_at;
            bool dup = false;
            for (int k = 0; k < g_tp_link.unused_count && !dup; k++) {
                const __typeof__(g_tp_link.unused[0]) *u = &g_tp_link.unused[k];
                dup = u->rank == ev->tp_cable_lost_rank &&
                      u->peer_rank == ev->tp_cable_lost_peer_rank &&
                      ((ev->tp_cable_lost_index >= 0 && u->index == ev->tp_cable_lost_index) ||
                       (lost_mine[0] && strcmp(u->mine, lost_mine) == 0));
            }
            if (!dup && g_tp_link.unused_count < TP_CABLES_MAX) {
                __typeof__(g_tp_link.unused[0]) *u = &g_tp_link.unused[g_tp_link.unused_count++];
                memset(u, 0, sizeof(*u));
                u->rank = ev->tp_cable_lost_rank;
                u->peer_rank = ev->tp_cable_lost_peer_rank;
                u->index = ev->tp_cable_lost_index;
                snprintf(u->mine, sizeof(u->mine), "%s", lost_mine);
                snprintf(u->why, sizeof(u->why), "%s", ev->tp_cable_lost_why);
            }
            if (ev->tp_transport_seen && strcmp(ev->tp_transport, "tcp") == 0) {
                g_tp_link.device[0] = '\0';
                g_tp_link.layer[0] = '\0';
                g_tp_link.gbps = 0.0;
            }
        }
        if (ev->tp_unused_seen && g_tp_link.unused_count < TP_CABLES_MAX) {
            __typeof__(g_tp_link.unused[0]) *u = &g_tp_link.unused[g_tp_link.unused_count++];
            u->rank = ev->tp_unused_rank;
            u->peer_rank = ev->tp_unused_peer_rank;
            u->index = ev->tp_unused_index;
            u->found = ev->tp_unused_found;
            snprintf(u->mine, sizeof(u->mine), "%s", ev->tp_unused_mine);
            snprintf(u->why, sizeof(u->why), "%s", ev->tp_unused_why);
        }
        if (ev->tp_transport_seen)
            snprintf(g_tp_link.transport, sizeof(g_tp_link.transport), "%s", ev->tp_transport);
        if (ev->tp_device_seen && !g_tp_link.device[0])
            snprintf(g_tp_link.device, sizeof(g_tp_link.device), "%s", ev->tp_device);
        if (ev->tp_link_seen && !g_tp_link.layer[0]) {
            snprintf(g_tp_link.layer, sizeof(g_tp_link.layer), "%s", ev->tp_layer);
            g_tp_link.gbps = ev->tp_gbps;
        }
        if (ev->tp_fallback_seen)
            snprintf(g_tp_link.fallback, sizeof(g_tp_link.fallback), "%s", ev->tp_fallback);
        if (ev->tp_gates_seen) {
            g_tp_link.gates.seen = true;
            g_tp_link.gates.tokens = ev->tp_gates_tokens;
            g_tp_link.gates.rank = ev->tp_gates_rank;
            g_tp_link.gates.world = ev->tp_gates_world;
            g_tp_link.gates.gates = ev->tp_gates_count;
            g_tp_link.gates.longest_ms = ev->tp_gates_longest_ms;
            g_tp_link.gates.layer = ev->tp_gates_layer;
            g_tp_link.gates.gate = ev->tp_gates_gate;
            g_tp_link.gates.sum_ms = ev->tp_gates_sum_ms;
            g_tp_link.gates.span_ms = ev->tp_gates_span_ms;
            g_tp_link.gates.bound_ms = ev->tp_gates_bound_ms;
        }
    }
    pthread_mutex_unlock(&g_instance_mu);
}

static int tp_rows_class(unsigned layers) {
    int doublings = -1;
    for (; layers; layers >>= 1) doublings++;
    return doublings;
}

static bool tp_rows_same_class(unsigned a, unsigned b) {
    return a && b && tp_rows_class(a) == tp_rows_class(b);
}

static bool tp_table_at(const char *table, unsigned rank, unsigned *first, unsigned *count) {
    const char *p = table;
    for (unsigned r = 0; p && *p; r++) {
        unsigned f = 0, c = 0;
        if (sscanf(p, "%u+%u", &f, &c) != 2) return false;
        if (r == rank) {
            *first = f;
            *count = c;
            return true;
        }
        p = strchr(p, ',');
        if (p) p++;
    }
    return false;
}

static bool tp_list_at(const char *list, unsigned rank, unsigned *value) {
    const char *p = list;
    for (unsigned r = 0; p && *p; r++) {
        unsigned v = 0;
        if (sscanf(p, "%u", &v) != 1) return false;
        if (r == rank) {
            *value = v;
            return true;
        }
        p = strchr(p, ',');
        if (p) p++;
    }
    return false;
}

static bool tp_table_absent(const char *table) {
    return strcmp(table, "-") == 0;
}

static void tp_force_decode(tp_run_force *f, unsigned epoch, const char *experts, const char *heads) {
    unsigned first = 0, count = 0;
    if (epoch < f->epoch) return;
    f->moves += epoch - f->epoch;
    f->epoch = epoch;
    if (tp_table_at(experts, f->rank, &first, &count) && count) {
        f->first = first;
        f->share = count;
        snprintf(f->experts, sizeof(f->experts), "%s", experts);
    }
    if (tp_table_at(heads, f->rank, &first, &count) && count) {
        f->head0 = first;
        f->heads = count;
        snprintf(f->heads_said, sizeof(f->heads_said), "%s", heads);
    }
}

static void tp_force_prefill(tp_run_force *f, unsigned epoch, const char *weights, const char *experts) {
    unsigned first = 0, count = 0, weight = 0;
    f->follow = true;
    if (epoch < f->pf_epoch) return;
    f->pf_moves += epoch - f->pf_epoch;
    f->pf_epoch = epoch;
    if (!epoch) return;
    if (tp_table_at(experts, f->rank, &first, &count) && count) {
        f->pf_first = first;
        f->pf_share = count;
        snprintf(f->pf_experts, sizeof(f->pf_experts), "%s", experts);
    }
    if (tp_list_at(weights, f->rank, &weight) && weight) {
        f->rows_weight = weight;
        snprintf(f->pf_rows, sizeof(f->pf_rows), "%s", weights);
    }
}

static void tp_force_note(const engine_line *ev, const char *model) {
    if (!ev->tp_bal_bind_seen && !ev->tp_move_seen && !ev->tp_win_seen && !ev->tp_plan_seen &&
        !ev->tp_bal_rows_seen) return;
    pthread_mutex_lock(&g_tp_balance_mu);
    tp_run_force *f = &g_tp_force;
    if (ev->tp_bal_bind_seen) {
        memset(f, 0, sizeof(*f));
        snprintf(f->model, sizeof(f->model), "%s", model);
        f->follow = g_tp_run_follow;
        f->rank = ev->tp_bal_rank;
        f->world = ev->tp_bal_world;
        f->n = ev->tp_bal_n;
        f->first = ev->tp_bal_first;
        f->share = ev->tp_bal_count;
        f->pf_first = ev->tp_bal_pf_count ? ev->tp_bal_pf_first : ev->tp_bal_first;
        f->pf_share = ev->tp_bal_pf_count ? ev->tp_bal_pf_count : ev->tp_bal_count;
        f->head0 = ev->tp_bal_attn_head0;
        f->heads = ev->tp_bal_attn_heads;
        f->heads_total = ev->tp_bal_attn_total;
        const unsigned lo = f->pf_first < f->first ? f->pf_first : f->first;
        const unsigned hi = f->pf_first + f->pf_share > f->first + f->share ? f->pf_first + f->pf_share
                                                                         : f->first + f->share;
        f->map_first = ev->tp_bal_map_count ? ev->tp_bal_map_first : lo;
        f->map_count = ev->tp_bal_map_count ? ev->tp_bal_map_count : hi - lo;
    } else if (strcmp(f->model, model) == 0) {
        if (ev->tp_move_seen) {
            f->follow = true;
            tp_force_decode(f, ev->tp_move_epoch, ev->tp_move_experts, ev->tp_move_heads);
        }
        if (ev->tp_win_seen && ev->tp_win_epoch) f->follow = true;
        if (ev->tp_win_seen && f->follow) {
            tp_force_decode(f, ev->tp_win_epoch, ev->tp_win_experts, ev->tp_win_heads);
            f->windowed = true;
        }
        if (ev->tp_plan_seen) {
            tp_force_prefill(f, ev->tp_plan_epoch, ev->tp_plan_weights, ev->tp_plan_experts);
            f->prompt_changed = true;
        }
        if (ev->tp_bal_rows_seen) {
            const unsigned epoch = ev->tp_bal_rows_plan_seen ? ev->tp_bal_rows_plan_epoch : f->prompt_epoch;
            if (ev->tp_bal_rows_plan_seen)
                tp_force_prefill(f, epoch, ev->tp_bal_rows_plan_weights, ev->tp_bal_rows_plan_experts);
            f->prompt_mixed = f->prompt_changed || epoch != f->prompt_epoch;
            f->prompt_changed = false;
            f->prompt_epoch = epoch;
        }
    }
    pthread_mutex_unlock(&g_tp_balance_mu);
}

void tp_split_json(buf *b, const char *model) {
    pthread_mutex_lock(&g_tp_balance_mu);
    const tp_run_force *f = &g_tp_force;
    if (g_tp_balance_run_bound && model && model[0] && strcmp(f->model, model) == 0 && f->n) {
        buf_printf(b, ",\"tpSplit\":{\"rank\":%u,\"world\":%u,\"of\":%u,\"follows\":%s,"
                      "\"experts\":{\"first\":%u,\"count\":%u},\"prefillExperts\":{\"first\":%u,\"count\":%u},"
                      "\"window\":{\"first\":%u,\"count\":%u},\"epoch\":%u,\"prefillEpoch\":%u,"
                      "\"decodeMoves\":%u,\"prefillMoves\":%u,\"moves\":%u",
                   f->rank, f->world, f->n, f->follow ? "true" : "false", f->first, f->share, f->pf_first,
                   f->pf_share, f->map_first, f->map_count, f->epoch, f->pf_epoch, f->moves, f->pf_moves,
                   f->moves + f->pf_moves);
        if (f->heads_total)
            buf_printf(b, ",\"heads\":{\"first\":%u,\"count\":%u,\"of\":%u}", f->head0, f->heads, f->heads_total);
        if (f->rows_weight)
            buf_printf(b, ",\"prefillRows\":{\"weight\":%u,\"of\":%.0f}", f->rows_weight, TP_ROWS_WEIGHTS);
        if (f->experts[0] || f->heads_said[0] || f->pf_experts[0] || f->pf_rows[0]) {
            buf_puts(b, ",\"tables\":{\"experts\":");
            json_escape(b, f->experts);
            buf_puts(b, ",\"heads\":");
            json_escape(b, f->heads_said);
            buf_puts(b, ",\"prefillExperts\":");
            json_escape(b, f->pf_experts);
            buf_puts(b, ",\"prefillRows\":");
            json_escape(b, f->pf_rows);
            buf_puts(b, "}");
        }
        buf_puts(b, "}");
    }
    pthread_mutex_unlock(&g_tp_balance_mu);
}

static void stage_rate_path(char *out, size_t cap) {
    const char *at = strrchr(g_cfg.registry, '/');
    if (!at) { snprintf(out, cap, "stage-rates.ini"); return; }
    snprintf(out, cap, "%.*s/stage-rates.ini", (int)(at - g_cfg.registry), g_cfg.registry);
}

static void stage_rate_load(void) {
    if (g_stage_rate_count >= 0) return;
    g_stage_rate_count = 0;
    char path[MAX_PATH_LEN];
    stage_rate_path(path, sizeof(path));
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[512];
    while (fgets(line, sizeof(line), f) && g_stage_rate_count < STAGE_RATE_MAX) {
        stage_rate_entry *e = &g_stage_rates[g_stage_rate_count];
        if (line[0] == '#') continue;
        if (sscanf(line, "%127[^\t]\t%63[^\t]\t%lf", e->model, e->node, &e->ms) == 3 && e->ms > 0.0) g_stage_rate_count++;
    }
    fclose(f);
}

static void stage_rate_save(void) {
    char path[MAX_PATH_LEN];
    stage_rate_path(path, sizeof(path));
    buf out = {0};
    buf_puts(&out, "# A pipeline's stages as its leader measured them: model, machine, ms a layer.\n");
    for (int i = 0; i < g_stage_rate_count; i++)
        buf_printf(&out, "%s\t%s\t%.4f\n", g_stage_rates[i].model, g_stage_rates[i].node, g_stage_rates[i].ms);
    if (!write_file_atomic(path, out.ptr ? out.ptr : "", out.len))
        log_line("pipeline: failed to write stage rates to %s: %s", path, strerror(errno));
    buf_free(&out);
}

static void stage_rate_set(const char *model, const char *node, double ms) {
    if (!model[0] || !node[0] || !(ms > 0.0)) return;
    for (int i = 0; i < g_stage_rate_count; i++)
        if (!strcmp(g_stage_rates[i].model, model) && !strcmp(g_stage_rates[i].node, node)) { g_stage_rates[i].ms = ms; return; }
    if (g_stage_rate_count >= STAGE_RATE_MAX) {
        memmove(&g_stage_rates[0], &g_stage_rates[1], (size_t)(STAGE_RATE_MAX - 1) * sizeof(g_stage_rates[0]));
        g_stage_rate_count--;
    }
    stage_rate_entry *e = &g_stage_rates[g_stage_rate_count++];
    snprintf(e->model, sizeof(e->model), "%s", model);
    snprintf(e->node, sizeof(e->node), "%s", node);
    e->ms = ms;
}

void stage_rate_note(const engine_line *ev) {
    if (ev->pipe_rate_count < 2 || !g_stage_run_model[0] || g_stage_run_workers < 1) return;
    pthread_mutex_lock(&g_stage_rate_mu);
    stage_rate_load();
    for (int i = 0; i < ev->pipe_rate_count; i++) {
        const char *node = ev->pipe_rate_start[i] == 0 ? g_node.node_id : NULL;
        for (int w = 0; !node && w < g_stage_run_workers; w++)
            if (g_stage_run_start[w] == ev->pipe_rate_start[i]) node = g_stage_run_node[w];
        if (node) stage_rate_set(g_stage_run_model, node, ev->pipe_rate_ms[i]);
    }
    stage_rate_save();
    pthread_mutex_unlock(&g_stage_rate_mu);
}

void stage_rate_json(buf *b, const char *model) {
    pthread_mutex_lock(&g_stage_rate_mu);
    stage_rate_load();
    int n = 0;
    for (int i = 0; i < g_stage_rate_count; i++) {
        if (strcmp(g_stage_rates[i].model, model) != 0) continue;
        buf_puts(b, n++ ? "," : ",\"stageRates\":{");
        json_escape(b, g_stage_rates[i].node);
        buf_printf(b, ":%.4f", g_stage_rates[i].ms);
    }
    if (n) buf_puts(b, "}");
    pthread_mutex_unlock(&g_stage_rate_mu);
}

void payload_stage_rates(buf *b) {
    pthread_mutex_lock(&g_stage_rate_mu);
    stage_rate_load();
    buf_puts(b, ",\"stageRates\":{");
    int models = 0;
    for (int i = 0; i < g_stage_rate_count; i++) {
        bool first = true;
        for (int j = 0; j < i; j++)
            if (!strcmp(g_stage_rates[j].model, g_stage_rates[i].model)) { first = false; break; }
        if (!first) continue;
        if (models++) buf_putc_write(b, ',');
        json_escape(b, g_stage_rates[i].model);
        buf_puts(b, ":{");
        int n = 0;
        for (int j = i; j < g_stage_rate_count; j++) {
            if (strcmp(g_stage_rates[j].model, g_stage_rates[i].model) != 0) continue;
            if (n++) buf_putc_write(b, ',');
            json_escape(b, g_stage_rates[j].node);
            buf_printf(b, ":%.4f", g_stage_rates[j].ms);
        }
        buf_puts(b, "}");
    }
    buf_puts(b, "}");
    pthread_mutex_unlock(&g_stage_rate_mu);
}

static bool tp_balance_batch_scale_on(void) {
    const char *env = getenv("DS4_TP_BALANCE_BATCH_SCALE");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

static bool tp_balance_regime_split_on(void) {
    const char *env = getenv("DS4_TP_BALANCE_REGIME_SPLIT");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

static bool tp_balance_fast_jump_on(void) {
    const char *env = getenv("DS4_TP_BALANCE_FAST_JUMP");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

static double tp_expected_unique_experts(unsigned n, unsigned topk, double rows_pass) {
    if (!n || !topk) return 0.0;
    if (!(rows_pass > 1.0)) return (double)topk;
    if (topk >= n) return (double)n;
    return (double)n * (1.0 - pow(1.0 - (double)topk / (double)n, rows_pass));
}

static bool tp_rows_pass_match(double a, double b) {
    if (!(a > 0.0) || !(b > 0.0))
        return !(a >= TP_BATCH_ROWS_PASS_MIN) && !(b >= TP_BATCH_ROWS_PASS_MIN);
    const double hi = a > b ? a : b;
    return fabs(a - b) <= 0.1 * hi;
}

static void tp_balance_regime_load(tp_balance_regime *r, const char *sub, double v) {
    if (!strcmp(sub, "world")) r->world = (unsigned)v;
    else if (!strcmp(sub, "share")) r->share = (unsigned)v;
    else if (!strcmp(sub, "prev_share")) r->prev_share = (unsigned)v;
    else if (!strcmp(sub, "compute_us")) r->compute_us = v;
    else if (!strcmp(sub, "prev_compute_us")) r->prev_compute_us = v;
    else if (!strcmp(sub, "attn_us")) r->attn_us = v;
    else if (!strcmp(sub, "prev_attn_us")) r->prev_attn_us = v;
    else if (!strcmp(sub, "ffn_us")) r->ffn_us = v;
    else if (!strcmp(sub, "dense_frac")) r->dense_frac = v;
    else if (!strcmp(sub, "prev_dense_frac")) r->prev_dense_frac = v;
    else if (!strcmp(sub, "rows_pass")) r->rows_pass = v;
    else if (!strcmp(sub, "prev_rows_pass")) r->prev_rows_pass = v;
    else if (!strcmp(sub, "end_world")) r->end_world = (unsigned)v;
    else if (!strcmp(sub, "end_share")) r->end_share = (unsigned)v;
    else if (!strcmp(sub, "end_dense_frac")) r->end_dense_frac = v;
}

static void tp_balance_regime_save(FILE *f, const char *p, const tp_balance_regime *r) {
    if (!r->world || !r->share || !(r->compute_us > 0.0)) return;
    fprintf(f, "%sworld = %u\n%sshare = %u\n%scompute_us = %.3f\n%sattn_us = %.3f\n"
               "%sffn_us = %.3f\n%sdense_frac = %.6f\n",
            p, r->world, p, r->share, p, r->compute_us, p, r->attn_us,
            p, r->ffn_us, p, r->dense_frac);
    if (r->rows_pass > 0.0) fprintf(f, "%srows_pass = %.3f\n", p, r->rows_pass);
    if (r->prev_share)
        fprintf(f, "%sprev_share = %u\n%sprev_compute_us = %.3f\n",
                p, r->prev_share, p, r->prev_compute_us);
    if (r->prev_rows_pass > 0.0) fprintf(f, "%sprev_rows_pass = %.3f\n", p, r->prev_rows_pass);
    if (r->prev_attn_us > 0.0)
        fprintf(f, "%sprev_dense_frac = %.6f\n%sprev_attn_us = %.3f\n",
                p, r->prev_dense_frac, p, r->prev_attn_us);
    if (r->end_world)
        fprintf(f, "%send_world = %u\n%send_share = %u\n%send_dense_frac = %.6f\n",
                p, r->end_world, p, r->end_share, p, r->end_dense_frac);
}

static void tp_balance_regime_snapshot(tp_balance_regime *dst, const tp_balance_entry *e) {
    dst->world = e->world;
    dst->share = e->share;
    dst->prev_share = e->prev_share;
    dst->compute_us = e->compute_us;
    dst->prev_compute_us = e->prev_compute_us;
    dst->attn_us = e->attn_us;
    dst->prev_attn_us = e->prev_attn_us;
    dst->ffn_us = e->ffn_us;
    dst->dense_frac = e->dense_frac;
    dst->prev_dense_frac = e->prev_dense_frac;
    dst->rows_pass = e->rows_pass;
    dst->prev_rows_pass = e->prev_rows_pass;
    dst->end_world = e->end_world;
    dst->end_share = e->end_share;
    dst->end_dense_frac = e->end_dense_frac;
}

static void tp_balance_regime_apply(tp_balance_entry *e, const tp_balance_regime *r) {
    e->world = r->world;
    e->share = r->share;
    e->prev_share = r->prev_share;
    e->compute_us = r->compute_us;
    e->prev_compute_us = r->prev_compute_us;
    e->attn_us = r->attn_us;
    e->prev_attn_us = r->prev_attn_us;
    e->ffn_us = r->ffn_us;
    e->dense_frac = r->dense_frac;
    e->prev_dense_frac = r->prev_dense_frac;
    e->rows_pass = r->rows_pass;
    e->prev_rows_pass = r->prev_rows_pass;
    e->end_world = r->end_world;
    e->end_share = r->end_share;
    e->end_dense_frac = r->end_dense_frac;
}

static bool tp_balance_regime_ready(const tp_balance_regime *r, unsigned world) {
    return r->world == world && r->share != 0 && r->compute_us > 0.0 &&
           r->attn_us >= 0.0 && r->ffn_us > 0.0;
}

static void tp_balance_regime_note(tp_balance_regime *r, unsigned world, unsigned share_at,
                                   double compute_us, double attn_us, double ffn_us,
                                   double run_frac, double rp, bool first, bool attn_block_new,
                                   unsigned end_share, double end_dense_frac) {
    const bool same_world = r->world == world;
    if (first) {
        if (!same_world) {
            r->prev_share = 0;
            r->prev_compute_us = 0.0;
            r->prev_rows_pass = 0.0;
            r->prev_attn_us = 0.0;
            r->prev_dense_frac = 0.0;
        } else if (r->share && r->share != share_at && r->compute_us > 0.0) {
            r->prev_share = r->share;
            r->prev_compute_us = r->compute_us;
            r->prev_rows_pass = r->rows_pass;
        }
        if (same_world) {
            if (attn_block_new) {
                r->prev_dense_frac = 0.0;
                r->prev_attn_us = 0.0;
            } else if (r->attn_us > 0.0 && attn_us > 0.0 &&
                       fabs(r->dense_frac - run_frac) > 1e-6) {
                r->prev_dense_frac = r->dense_frac;
                r->prev_attn_us = r->attn_us;
            }
        }
    }
    r->world = world;
    r->share = share_at;
    r->compute_us = compute_us;
    r->attn_us = attn_us;
    r->ffn_us = ffn_us;
    r->dense_frac = run_frac;
    r->rows_pass = rp;
    r->end_world = world;
    r->end_share = end_share;
    r->end_dense_frac = end_dense_frac;
}

static tp_balance_topo *tp_topo_slot(tp_balance_entry *e, unsigned world, bool create) {
    if (!e || world < 2 || world > 8) return NULL;
    for (int i = 0; i < TP_TOPO_SLOTS; i++)
        if (e->topos[i].world == world) return &e->topos[i];
    if (!create) return NULL;
    for (int i = 0; i < TP_TOPO_SLOTS; i++) {
        if (!e->topos[i].world) {
            memset(&e->topos[i], 0, sizeof(e->topos[i]));
            e->topos[i].world = world;
            return &e->topos[i];
        }
    }
    memmove(&e->topos[0], &e->topos[1], (TP_TOPO_SLOTS - 1) * sizeof(e->topos[0]));
    memset(&e->topos[TP_TOPO_SLOTS - 1], 0, sizeof(e->topos[0]));
    e->topos[TP_TOPO_SLOTS - 1].world = world;
    return &e->topos[TP_TOPO_SLOTS - 1];
}

static void tp_topo_sync_from_entry(tp_balance_entry *e, unsigned world) {
    tp_balance_topo *t = tp_topo_slot(e, world, true);
    if (!t) return;
    if (e->single.world == world) t->single = e->single;
    if (e->batch.world == world) t->batch = e->batch;
    if (e->pf_world == world && e->pf_rows > 0.0 && e->pf_share) {
        t->pf_compute_us = e->pf_compute_us;
        t->pf_attn_us = e->pf_attn_us;
        t->pf_ffn_us = e->pf_ffn_us;
        t->pf_rows = e->pf_rows;
        t->pf_share = e->pf_share;
        t->prev_pf_share = e->prev_pf_share;
        t->prev_pf_compute_us = e->prev_pf_compute_us;
        t->pf_dense_frac = e->pf_dense_frac;
    }
}

static void tp_topo_apply_to_entry(tp_balance_entry *e, unsigned world) {
    const tp_balance_topo *t = tp_topo_slot(e, world, false);
    if (!t) return;
    if (t->single.world == world) e->single = t->single;
    if (t->batch.world == world) e->batch = t->batch;
    if (t->pf_rows > 0.0 && t->pf_share) {
        e->pf_world = world;
        e->pf_compute_us = t->pf_compute_us;
        e->pf_attn_us = t->pf_attn_us;
        e->pf_ffn_us = t->pf_ffn_us;
        e->pf_rows = t->pf_rows;
        e->pf_share = t->pf_share;
        e->prev_pf_share = t->prev_pf_share;
        e->prev_pf_compute_us = t->prev_pf_compute_us;
        e->pf_dense_frac = t->pf_dense_frac;
    }
    if (e->world != world) {
        if (tp_balance_regime_ready(&t->single, world)) tp_balance_regime_apply(e, &t->single);
        else if (tp_balance_regime_ready(&t->batch, world)) tp_balance_regime_apply(e, &t->batch);
    }
}

static void tp_topo_load_field(tp_balance_topo *t, const char *sub, double v) {
    if (!strcmp(sub, "world")) t->world = (unsigned)v;
    else if (!strcmp(sub, "pf_compute_us")) t->pf_compute_us = v;
    else if (!strcmp(sub, "pf_attn_us")) t->pf_attn_us = v;
    else if (!strcmp(sub, "pf_ffn_us")) t->pf_ffn_us = v;
    else if (!strcmp(sub, "pf_rows")) t->pf_rows = v;
    else if (!strcmp(sub, "pf_share")) t->pf_share = (unsigned)v;
    else if (!strcmp(sub, "prev_pf_share")) t->prev_pf_share = (unsigned)v;
    else if (!strcmp(sub, "prev_pf_compute_us")) t->prev_pf_compute_us = v;
    else if (!strcmp(sub, "pf_dense_frac")) t->pf_dense_frac = v;
    else if (strncmp(sub, "single_", 7) == 0) tp_balance_regime_load(&t->single, sub + 7, v);
    else if (strncmp(sub, "batch_", 6) == 0) tp_balance_regime_load(&t->batch, sub + 6, v);
}

static void tp_balance_path(char *out, size_t cap) {
    const char *at = strrchr(g_cfg.registry, '/');
    if (!at) { snprintf(out, cap, "tp-balance.ini"); return; }
    snprintf(out, cap, "%.*s/tp-balance.ini", (int)(at - g_cfg.registry), g_cfg.registry);
}

static void tp_balance_load(void) {
    if (g_tp_balance_count >= 0) return;
    g_tp_balance_count = 0;
    char path[MAX_PATH_LEN];
    tp_balance_path(path, sizeof(path));
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[512];
    tp_balance_entry *e = NULL;
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = '\0';
        if (line[0] == '[') {
            char *close = strchr(line, ']');
            if (!close || g_tp_balance_count >= TP_BALANCE_MAX) { e = NULL; continue; }
            *close = '\0';
            e = &g_tp_balance[g_tp_balance_count++];
            memset(e, 0, sizeof(*e));
            snprintf(e->model, sizeof(e->model), "%s", line + 1);
            continue;
        }
        char key[48];
        double v = 0.0;
        if (e && sscanf(line, "rows_switch = %47[A-Z0-9_]", e->rows_switch) == 1) continue;
        if (!e || sscanf(line, "%47[a-z0-9_] = %lf", key, &v) != 2) continue;
        if (key[0] == 't' && key[1] >= '0' && key[1] < '0' + TP_TOPO_SLOTS && key[2] == '_') {
            tp_topo_load_field(&e->topos[key[1] - '0'], key + 3, v);
            continue;
        }
        if (!strcmp(key, "n")) e->n = (unsigned)v;
        else if (!strcmp(key, "topk")) e->topk = (unsigned)v;
        else if (!strcmp(key, "layers")) e->layers = (unsigned)v;
        else if (!strcmp(key, "share")) e->share = (unsigned)v;
        else if (!strcmp(key, "prev_share")) e->prev_share = (unsigned)v;
        else if (!strcmp(key, "bytes")) e->bytes = v;
        else if (!strcmp(key, "gbps")) e->gbps = v;
        else if (!strcmp(key, "compute_us")) e->compute_us = v;
        else if (!strcmp(key, "prev_compute_us")) e->prev_compute_us = v;
        else if (!strcmp(key, "rows_pass")) e->rows_pass = v;
        else if (!strcmp(key, "prev_rows_pass")) e->prev_rows_pass = v;
        else if (!strcmp(key, "tokens")) e->tokens = v;
        else if (!strcmp(key, "plan_bytes")) e->plan_bytes = v;
        else if (!strcmp(key, "plan_ctx")) e->plan_ctx = (unsigned)v;
        else if (!strcmp(key, "plan_kv_bytes")) e->plan_kv_bytes = v;
        else if (!strcmp(key, "attn_us")) e->attn_us = v;
        else if (!strcmp(key, "ffn_us")) e->ffn_us = v;
        else if (!strcmp(key, "dense_frac")) e->dense_frac = v;
        else if (!strcmp(key, "prev_dense_frac")) e->prev_dense_frac = v;
        else if (!strcmp(key, "prev_attn_us")) e->prev_attn_us = v;
        else if (!strcmp(key, "attn_block")) e->attn_block = v;
        else if (!strcmp(key, "pf_compute_us")) e->pf_compute_us = v;
        else if (!strcmp(key, "pf_attn_us")) e->pf_attn_us = v;
        else if (!strcmp(key, "pf_ffn_us")) e->pf_ffn_us = v;
        else if (!strcmp(key, "pf_rows")) e->pf_rows = v;
        else if (!strcmp(key, "pf_share")) e->pf_share = (unsigned)v;
        else if (!strcmp(key, "prev_pf_share")) e->prev_pf_share = (unsigned)v;
        else if (!strcmp(key, "prev_pf_compute_us")) e->prev_pf_compute_us = v;
        else if (!strcmp(key, "world")) e->world = (unsigned)v;
        else if (!strcmp(key, "pf_world")) e->pf_world = (unsigned)v;
        else if (!strcmp(key, "pf_dense_frac")) e->pf_dense_frac = v;
        else if (!strcmp(key, "rows_world")) e->rows_world = (unsigned)v;
        else if (!strcmp(key, "rows_default")) e->rows_default = (unsigned)v;
        else if (!strcmp(key, "rows_experts")) e->rows_experts = (unsigned)v;
        else if (!strcmp(key, "rows_frac")) e->rows_frac = v;
        else if (!strcmp(key, "rows_total")) e->rows_total = v;
        else if (!strcmp(key, "rows_stage_ms")) e->rows_stage_ms = v;
        else if (!strcmp(key, "rows_handoff_ms")) e->rows_handoff_ms = v;
        else if (!strcmp(key, "rows_tail_min")) e->rows_tail_min = (unsigned)v;
        else if (!strcmp(key, "rows_rank_min")) e->rows_rank_min = (unsigned)v;
        else if (!strcmp(key, "rows_expert_ms")) e->rows_expert_ms = v;
        else if (!strcmp(key, "rows_mix_wait_ms")) e->rows_mix_wait_ms = v;
        else if (!strcmp(key, "rows_part_wait_ms")) e->rows_part_wait_ms = v;
        else if (!strcmp(key, "prev_rows_experts")) e->prev_rows_experts = (unsigned)v;
        else if (!strcmp(key, "prev_rows_frac")) e->prev_rows_frac = v;
        else if (!strcmp(key, "prev_rows_total")) e->prev_rows_total = v;
        else if (!strcmp(key, "prev_rows_stage_ms")) e->prev_rows_stage_ms = v;
        else if (!strcmp(key, "prev_rows_handoff_ms")) e->prev_rows_handoff_ms = v;
        else if (!strcmp(key, "prev_rows_expert_ms")) e->prev_rows_expert_ms = v;
        else if (!strcmp(key, "rows_layers")) e->rows_layers = (unsigned)v;
        else if (!strcmp(key, "prev_rows_layers")) e->prev_rows_layers = (unsigned)v;
        else if (!strcmp(key, "end_world")) e->end_world = (unsigned)v;
        else if (!strcmp(key, "end_share")) e->end_share = (unsigned)v;
        else if (!strcmp(key, "end_pf_share")) e->end_pf_share = (unsigned)v;
        else if (!strcmp(key, "end_dense_frac")) e->end_dense_frac = v;
        else if (!strcmp(key, "end_rows_frac")) e->end_rows_frac = v;
        else if (strncmp(key, "single_", 7) == 0) tp_balance_regime_load(&e->single, key + 7, v);
        else if (strncmp(key, "batch_", 6) == 0) tp_balance_regime_load(&e->batch, key + 6, v);
    }
    fclose(f);
}

static tp_balance_entry *tp_balance_slot(const char *model) {
    for (int i = 0; i < g_tp_balance_count; i++)
        if (!strcmp(g_tp_balance[i].model, model)) return &g_tp_balance[i];
    if (g_tp_balance_count >= TP_BALANCE_MAX) {
        int drop = 0;
        registry reg;
        if (registry_load(&reg, g_cfg.registry)) {
            for (int i = 0; i < g_tp_balance_count; i++)
                if (!registry_get(&reg, g_tp_balance[i].model)) { drop = i; break; }
            registry_free(&reg);
        }
        log_line("tensor: balance cache full (%d models); dropping %s to make room for %s",
                 TP_BALANCE_MAX, g_tp_balance[drop].model, model);
        memmove(&g_tp_balance[drop], &g_tp_balance[drop + 1],
                (size_t)(g_tp_balance_count - drop - 1) * sizeof(g_tp_balance[0]));
        g_tp_balance_count--;
    }
    tp_balance_entry *e = &g_tp_balance[g_tp_balance_count++];
    memset(e, 0, sizeof(*e));
    snprintf(e->model, sizeof(e->model), "%s", model);
    return e;
}

static void tp_balance_save(void) {
    char path[MAX_PATH_LEN], tmp[MAX_PATH_LEN + 8];
    tp_balance_path(path, sizeof(path));
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    fprintf(f, "# Measured by this machine's tensor runs; read by the leader's balance plan.\n");
    for (int i = 0; i < g_tp_balance_count; i++) {
        const tp_balance_entry *e = &g_tp_balance[i];
        fprintf(f, "\n[%s]\nn = %u\ntopk = %u\nlayers = %u\nbytes = %.0f\ngbps = %.3f\n"
                   "share = %u\ncompute_us = %.3f\ntokens = %.0f\n",
                e->model, e->n, e->topk, e->layers, e->bytes, e->gbps,
                e->share, e->compute_us, e->tokens);
        if (e->prev_share)
            fprintf(f, "prev_share = %u\nprev_compute_us = %.3f\n", e->prev_share, e->prev_compute_us);
        if (e->rows_pass > 0.0) fprintf(f, "rows_pass = %.3f\n", e->rows_pass);
        if (e->prev_rows_pass > 0.0) fprintf(f, "prev_rows_pass = %.3f\n", e->prev_rows_pass);
        if (e->plan_bytes > 0.0)
            fprintf(f, "plan_bytes = %.0f\nplan_ctx = %u\nplan_kv_bytes = %.0f\n",
                    e->plan_bytes, e->plan_ctx, e->plan_kv_bytes);
        if (e->attn_us >= 0.0 && e->ffn_us > 0.0)
            fprintf(f, "attn_us = %.3f\nffn_us = %.3f\ndense_frac = %.6f\n",
                    e->attn_us, e->ffn_us, e->dense_frac);
        if (e->prev_attn_us > 0.0)
            fprintf(f, "prev_dense_frac = %.6f\nprev_attn_us = %.3f\n",
                    e->prev_dense_frac, e->prev_attn_us);
        if (e->attn_block > 0.0) fprintf(f, "attn_block = %.6f\n", e->attn_block);
        if (e->pf_rows > 0.0 && e->pf_share)
            fprintf(f, "pf_compute_us = %.3f\npf_attn_us = %.3f\npf_ffn_us = %.3f\npf_rows = %.0f\n"
                       "pf_share = %u\n", e->pf_compute_us, e->pf_attn_us, e->pf_ffn_us, e->pf_rows,
                    e->pf_share);
        if (e->prev_pf_share)
            fprintf(f, "prev_pf_share = %u\nprev_pf_compute_us = %.3f\n",
                    e->prev_pf_share, e->prev_pf_compute_us);
        if (e->world) fprintf(f, "world = %u\n", e->world);
        if (e->pf_world) fprintf(f, "pf_world = %u\n", e->pf_world);
        if (e->pf_dense_frac > 0.0) fprintf(f, "pf_dense_frac = %.6f\n", e->pf_dense_frac);
        if (e->rows_switch[0]) fprintf(f, "rows_switch = %s\nrows_default = %u\n", e->rows_switch, e->rows_default);
        if (e->rows_world && e->rows_frac > 0.0)
            fprintf(f, "rows_world = %u\nrows_experts = %u\nrows_frac = %.6f\nrows_total = %.0f\nrows_layers = %u\n"
                       "rows_tail_min = %u\nrows_rank_min = %u\nrows_handoff_ms = %.3f\nrows_stage_ms = %.3f\n"
                       "rows_expert_ms = %.3f\nrows_mix_wait_ms = %.3f\nrows_part_wait_ms = %.3f\n", e->rows_world,
                    e->rows_experts, e->rows_frac, e->rows_total, e->rows_layers, e->rows_tail_min, e->rows_rank_min,
                    e->rows_handoff_ms, e->rows_stage_ms, e->rows_expert_ms, e->rows_mix_wait_ms,
                    e->rows_part_wait_ms);
        if (e->prev_rows_frac > 0.0)
            fprintf(f, "prev_rows_experts = %u\nprev_rows_frac = %.6f\nprev_rows_total = %.0f\nprev_rows_layers = %u\n"
                       "prev_rows_handoff_ms = %.3f\nprev_rows_stage_ms = %.3f\nprev_rows_expert_ms = %.3f\n",
                    e->prev_rows_experts, e->prev_rows_frac, e->prev_rows_total, e->prev_rows_layers,
                    e->prev_rows_handoff_ms, e->prev_rows_stage_ms, e->prev_rows_expert_ms);
        if (e->end_world)
            fprintf(f, "end_world = %u\nend_share = %u\nend_pf_share = %u\nend_dense_frac = %.6f\n"
                       "end_rows_frac = %.6f\n", e->end_world, e->end_share, e->end_pf_share, e->end_dense_frac,
                    e->end_rows_frac);
        tp_balance_regime_save(f, "single_", &e->single);
        tp_balance_regime_save(f, "batch_", &e->batch);
        for (int ti = 0; ti < TP_TOPO_SLOTS; ti++) {
            const tp_balance_topo *t = &e->topos[ti];
            if (!t->world) continue;
            char pfx[16], spfx[24], bpfx[24];
            snprintf(pfx, sizeof(pfx), "t%d_", ti);
            snprintf(spfx, sizeof(spfx), "t%d_single_", ti);
            snprintf(bpfx, sizeof(bpfx), "t%d_batch_", ti);
            fprintf(f, "%sworld = %u\n", pfx, t->world);
            if (t->pf_rows > 0.0 && t->pf_share) {
                fprintf(f, "%spf_compute_us = %.3f\n%spf_attn_us = %.3f\n%spf_ffn_us = %.3f\n"
                           "%spf_rows = %.0f\n%spf_share = %u\n",
                        pfx, t->pf_compute_us, pfx, t->pf_attn_us, pfx, t->pf_ffn_us,
                        pfx, t->pf_rows, pfx, t->pf_share);
                if (t->prev_pf_share)
                    fprintf(f, "%sprev_pf_share = %u\n%sprev_pf_compute_us = %.3f\n",
                            pfx, t->prev_pf_share, pfx, t->prev_pf_compute_us);
                if (t->pf_dense_frac > 0.0) fprintf(f, "%spf_dense_frac = %.6f\n", pfx, t->pf_dense_frac);
            }
            tp_balance_regime_save(f, spfx, &t->single);
            tp_balance_regime_save(f, bpfx, &t->batch);
        }
    }
    if (fclose(f) == 0) rename(tmp, path); else unlink(tmp);
}

void tp_balance_note(const engine_line *ev) {
    if (!ev->tp_bal_bind_seen && !ev->tp_bal_compute_seen && !ev->plan_seen && !ev->tp_bal_pf_seen &&
        !ev->tp_bal_rows_seen && !ev->tp_move_seen && !ev->tp_win_seen && !ev->tp_plan_seen) return;
    char model[128] = "";
    bool whole = false;
    int ctx = 0, ranks_here = 1;
    pthread_mutex_lock(&g_instance_mu);
    snprintf(model, sizeof(model), "%s", g_instance.model_id);
    whole = !g_instance.layers[0];
    ctx = g_instance.ctx;
    ranks_here = 1 + extra_ranks_live();
    pthread_mutex_unlock(&g_instance_mu);
    if (!model[0]) return;
    tp_force_note(ev, model);
    if ((ranks_here > 1 || g_tp_run_shared_world || g_tp_run_named) &&
        (ev->tp_bal_compute_seen || ev->tp_bal_pf_seen || ev->tp_bal_rows_seen || ev->tp_move_seen ||
         ev->tp_win_seen)) {
        static char said_for[48];
        char run[48];
        pthread_mutex_lock(&g_instance_mu);
        snprintf(run, sizeof(run), "%s", g_instance.run_id);
        pthread_mutex_unlock(&g_instance_mu);
        if (strcmp(said_for, run) != 0) {
            snprintf(said_for, sizeof(said_for), "%s", run);
            if (ranks_here > 1)
                log_line("tensor: %d ranks share this machine's GPU; skipping balance save", ranks_here);
            else if (g_tp_run_shared_world)
                log_line("tensor: another machine runs more than one rank; skipping balance save");
            else
                log_line("tensor: using explicit split from launch; skipping balance save");
        }
        if (!ev->tp_bal_bind_seen && !ev->plan_seen) return;
    }
    pthread_mutex_lock(&g_tp_balance_mu);
    const tp_run_force *force = &g_tp_force;
    const bool run_here = g_tp_balance_run_bound && strcmp(g_tp_balance_run.model, model) == 0;
    unsigned win_first = 0, win_share = 0, win_head0 = 0, win_heads = 0;
    const bool win_ranged = tp_table_at(ev->tp_win_experts, force->rank, &win_first, &win_share) && win_share;
    if (!win_ranged) win_share = tp_table_absent(ev->tp_win_experts) ? force->share : 0u;
    const bool windowed = force->follow && ev->tp_win_seen && ev->tp_win_passes >= TP_WINDOW_MIN_PASSES &&
        ev->tp_win_compute_us > 0.0 && win_share;
    const bool win_cut = windowed && force->heads_total &&
        tp_table_at(ev->tp_win_heads, force->rank, &win_head0, &win_heads) && win_heads;
    const bool lifetime = !force->epoch && !force->windowed && ev->tp_bal_tokens >= 64.0 &&
        ev->tp_bal_compute_us > 0.0;
    if (ev->plan_seen && whole && ctx > 0) {
        tp_balance_load();
        tp_balance_entry *e = tp_balance_slot(model);
        if (e) {
            e->plan_bytes = (ev->plan_kv_gib + ev->plan_buffers_gib) * 1073741824.0;
            e->plan_kv_bytes = ev->plan_kv_gib * 1073741824.0;
            e->plan_ctx = (unsigned)ctx;
            tp_balance_save();
        }
    }
    if (ev->tp_bal_bind_seen) {
        memset(&g_tp_balance_run, 0, sizeof(g_tp_balance_run));
        snprintf(g_tp_balance_run.model, sizeof(g_tp_balance_run.model), "%s", model);
        g_tp_balance_run.n = ev->tp_bal_n;
        g_tp_balance_run.topk = ev->tp_bal_topk;
        g_tp_balance_run.layers = ev->tp_bal_layers;
        g_tp_balance_run.share = ev->tp_bal_count;
        g_tp_balance_run.world = ev->tp_bal_world;
        g_tp_balance_run.pf_share = ev->tp_bal_pf_count;
        g_tp_balance_run.bytes = ev->tp_bal_bytes;
        g_tp_balance_run.gbps = ev->tp_bal_gbps;
        if (ev->tp_bal_attn_total && ev->tp_bal_attn_block) {
            g_tp_balance_run.dense_frac = (double)ev->tp_bal_attn_heads / ev->tp_bal_attn_total;
            g_tp_balance_run.attn_block = (double)ev->tp_bal_attn_block / ev->tp_bal_attn_total;
            g_tp_balance_run.pf_dense_frac = ev->tp_bal_pf_attn_heads ?
                (double)ev->tp_bal_pf_attn_heads / ev->tp_bal_attn_total : g_tp_balance_run.dense_frac;
        }
        if (ev->tp_bal_rows_switch_seen) {
            tp_balance_load();
            tp_balance_entry *formed = tp_balance_slot(model);
            if (formed && (strcmp(formed->rows_switch, ev->tp_bal_rows_switch) != 0 ||
                           formed->rows_default != (ev->tp_bal_rows_default ? 1u : 0u))) {
                snprintf(formed->rows_switch, sizeof(formed->rows_switch), "%s", ev->tp_bal_rows_switch);
                formed->rows_default = ev->tp_bal_rows_default ? 1u : 0u;
                tp_balance_save();
            }
        }
        g_tp_balance_run_bound = true;
        g_tp_balance_run_first = true;
        g_tp_balance_single_first = true;
        g_tp_balance_batch_first = true;
        g_tp_balance_run_regime = 0;
        memset(&g_tp_balance_rows_before, 0, sizeof(g_tp_balance_rows_before));
        g_tp_balance_rows_first = true;
    } else if (run_here && (windowed || lifetime)) {
        tp_balance_load();
        tp_balance_entry *e = tp_balance_slot(model);
        if (e) {
            const double rp = windowed ? ev->tp_win_rows_pass : ev->tp_bal_rows_pass;
            const unsigned share_at = windowed ? win_share : g_tp_balance_run.share;
            const double compute_us = windowed ? ev->tp_win_compute_us : ev->tp_bal_compute_us;
            const double attn_us = windowed ? ev->tp_win_attn_us : ev->tp_bal_attn_us;
            const double ffn_us = windowed ? ev->tp_win_ffn_us : ev->tp_bal_ffn_us;
            const bool first = g_tp_balance_run_first;
            const bool same_world = e->world == g_tp_balance_run.world;
            const bool is_batch = rp >= TP_BATCH_ROWS_PASS_MIN;
            const bool attn_block_new = g_tp_balance_run.attn_block > 0.0 && e->attn_block <= 0.0;
            if (is_batch && !e->single.world && e->world && e->share && e->compute_us > 0.0 &&
                e->ffn_us > 0.0 && !(e->rows_pass >= TP_BATCH_ROWS_PASS_MIN))
                tp_balance_regime_snapshot(&e->single, e);
            else if (!is_batch && !e->batch.world && e->world && e->share && e->compute_us > 0.0 &&
                     e->ffn_us > 0.0 && e->rows_pass >= TP_BATCH_ROWS_PASS_MIN)
                tp_balance_regime_snapshot(&e->batch, e);
            if (first) {
                if (!same_world) {
                    e->prev_share = 0;
                    e->prev_compute_us = 0.0;
                    e->prev_rows_pass = 0.0;
                    e->prev_attn_us = 0.0;
                    e->prev_dense_frac = 0.0;
                } else if (e->share && e->share != share_at && e->compute_us > 0.0) {
                    e->prev_share = e->share;
                    e->prev_compute_us = e->compute_us;
                    e->prev_rows_pass = e->rows_pass;
                }
            }
            e->world = g_tp_balance_run.world;
            const double launch_frac = g_tp_balance_run.attn_block > 0.0 ?
                g_tp_balance_run.dense_frac : g_tp_run_dense_frac;
            const double run_frac = win_cut ? (double)win_heads / force->heads_total : launch_frac;
            const double end_dense = force->heads_total ? (double)force->heads / force->heads_total : launch_frac;
            if (first && same_world) {
                if (attn_block_new) {
                    e->prev_dense_frac = 0.0;
                    e->prev_attn_us = 0.0;
                } else if (e->attn_us > 0.0 && attn_us > 0.0 &&
                           fabs(e->dense_frac - run_frac) > 1e-6) {
                    e->prev_dense_frac = e->dense_frac;
                    e->prev_attn_us = e->attn_us;
                }
            }
            if (is_batch) {
                tp_balance_regime_note(&e->batch, g_tp_balance_run.world, share_at, compute_us,
                                       attn_us, ffn_us, run_frac, rp, g_tp_balance_batch_first,
                                       attn_block_new, force->share, end_dense);
                g_tp_balance_batch_first = false;
                g_tp_balance_run_regime = 2;
            } else {
                tp_balance_regime_note(&e->single, g_tp_balance_run.world, share_at, compute_us,
                                       attn_us, ffn_us, run_frac, rp, g_tp_balance_single_first,
                                       attn_block_new, force->share, end_dense);
                g_tp_balance_single_first = false;
                g_tp_balance_run_regime = 1;
            }
            e->n = g_tp_balance_run.n;
            e->topk = g_tp_balance_run.topk;
            e->layers = g_tp_balance_run.layers;
            e->bytes = g_tp_balance_run.bytes;
            if (g_tp_balance_run.gbps > e->gbps) e->gbps = g_tp_balance_run.gbps;
            e->share = share_at;
            e->compute_us = compute_us;
            e->rows_pass = rp;
            e->tokens = windowed ? (double)ev->tp_win_passes : ev->tp_bal_tokens;
            e->attn_us = attn_us;
            e->ffn_us = ffn_us;
            e->dense_frac = run_frac;
            e->attn_block = g_tp_balance_run.attn_block;
            e->end_world = g_tp_balance_run.world;
            e->end_share = force->share;
            e->end_dense_frac = end_dense;
            tp_topo_sync_from_entry(e, g_tp_balance_run.world);
            tp_balance_save();
            g_tp_balance_run_first = false;
        }
    } else if (run_here && ev->tp_move_seen) {
        tp_balance_load();
        tp_balance_entry *e = tp_balance_slot(model);
        if (e) {
            e->end_world = g_tp_balance_run.world;
            e->end_share = force->share;
            if (force->heads_total) e->end_dense_frac = (double)force->heads / force->heads_total;
            tp_balance_regime *reg = g_tp_balance_run_regime == 2 ? &e->batch
                : g_tp_balance_run_regime == 1 ? &e->single : NULL;
            if (reg && reg->world == g_tp_balance_run.world) {
                reg->end_world = g_tp_balance_run.world;
                reg->end_share = force->share;
                if (force->heads_total) reg->end_dense_frac = (double)force->heads / force->heads_total;
            }
            tp_topo_sync_from_entry(e, g_tp_balance_run.world);
            tp_balance_save();
        }
    } else if (g_tp_balance_run_bound && strcmp(g_tp_balance_run.model, model) == 0 &&
               ev->tp_bal_pf_seen && ev->tp_bal_pf_rows >= 4096.0 && ev->tp_bal_pf_compute_us > 0.0) {
        tp_balance_load();
        tp_balance_entry *e = tp_balance_slot(model);
        if (e) {
            tp_topo_apply_to_entry(e, g_tp_balance_run.world);
            const unsigned pf_at = g_tp_balance_run.pf_share ? g_tp_balance_run.pf_share
                                                             : g_tp_balance_run.share;
            if (e->pf_share && e->pf_share != pf_at && e->pf_compute_us > 0.0 &&
                e->pf_world == g_tp_balance_run.world) {
                e->prev_pf_share = e->pf_share;
                e->prev_pf_compute_us = e->pf_compute_us;
            } else if (e->pf_world != g_tp_balance_run.world) {
                e->prev_pf_share = 0;
                e->prev_pf_compute_us = 0.0;
            }
            e->pf_world = g_tp_balance_run.world;
            if (!e->n) { e->n = g_tp_balance_run.n; e->topk = g_tp_balance_run.topk; e->layers = g_tp_balance_run.layers; }
            e->pf_share = pf_at;
            e->pf_compute_us = ev->tp_bal_pf_compute_us;
            e->pf_attn_us = ev->tp_bal_pf_attn_us;
            e->pf_ffn_us = ev->tp_bal_pf_ffn_us;
            e->pf_rows = ev->tp_bal_pf_rows;
            e->pf_dense_frac = g_tp_balance_run.pf_dense_frac;
            tp_topo_sync_from_entry(e, g_tp_balance_run.world);
            tp_balance_save();
        }
    } else if (g_tp_balance_run_bound && strcmp(g_tp_balance_run.model, model) == 0 && ev->tp_bal_rows_seen &&
               ev->tp_bal_rows_total >= TP_ROWS_MIN_TOTAL && ev->tp_bal_rows_own && ev->tp_bal_rows_stage_ms > 0.0) {
        tp_balance_load();
        tp_balance_entry *e = tp_balance_slot(model);
        if (e && force->prompt_mixed) {
            e->end_world = g_tp_balance_run.world;
            e->end_pf_share = force->pf_share;
            e->end_rows_frac = force->rows_weight ? (double)force->rows_weight / TP_ROWS_WEIGHTS : 0.0;
            tp_balance_save();
        } else if (e) {
            const unsigned experts = force->pf_share ? force->pf_share
                : g_tp_balance_run.pf_share ? g_tp_balance_run.pf_share : g_tp_balance_run.share;
            const double frac = (double)ev->tp_bal_rows_own / ev->tp_bal_rows_total;
            const double total = ev->tp_bal_rows_total;
            tp_balance_entry *before = &g_tp_balance_rows_before;
            if (g_tp_balance_rows_first) {
                g_tp_balance_rows_first = false;
                if (e->rows_world == g_tp_balance_run.world && e->rows_frac > 0.0) {
                    if (fabs(e->rows_frac - frac) * 64.0 >= 1.0 || e->rows_experts != experts) {
                        before->rows_frac = e->rows_frac;
                        before->rows_total = e->rows_total;
                        before->rows_layers = e->rows_layers;
                        before->rows_handoff_ms = e->rows_handoff_ms;
                        before->rows_stage_ms = e->rows_stage_ms;
                        before->rows_experts = e->rows_experts;
                        before->rows_expert_ms = e->rows_expert_ms;
                    } else {
                        before->rows_frac = e->prev_rows_frac;
                        before->rows_total = e->prev_rows_total;
                        before->rows_layers = e->prev_rows_layers;
                        before->rows_handoff_ms = e->prev_rows_handoff_ms;
                        before->rows_stage_ms = e->prev_rows_stage_ms;
                        before->rows_experts = e->prev_rows_experts;
                        before->rows_expert_ms = e->prev_rows_expert_ms;
                    }
                }
            }
            const bool same_chunk = before->rows_total > 0.0 &&
                fabs(total - before->rows_total) <= 0.1 * (total > before->rows_total ? total : before->rows_total);
            if (before->rows_frac > 0.0 && same_chunk &&
                tp_rows_same_class(before->rows_layers, ev->tp_bal_rows_layers)) {
                e->prev_rows_frac = before->rows_frac;
                e->prev_rows_total = before->rows_total;
                e->prev_rows_layers = before->rows_layers;
                e->prev_rows_handoff_ms = before->rows_handoff_ms;
                e->prev_rows_stage_ms = before->rows_stage_ms;
                e->prev_rows_experts = before->rows_experts;
                e->prev_rows_expert_ms = before->rows_expert_ms;
            } else {
                e->prev_rows_frac = e->prev_rows_total = e->prev_rows_handoff_ms = e->prev_rows_stage_ms =
                    e->prev_rows_expert_ms = 0.0;
                e->prev_rows_experts = e->prev_rows_layers = 0;
            }
            if (!e->n) { e->n = g_tp_balance_run.n; e->topk = g_tp_balance_run.topk; e->layers = g_tp_balance_run.layers; }
            e->rows_world = g_tp_balance_run.world;
            e->rows_experts = experts;
            e->rows_frac = frac;
            e->rows_total = total;
            e->rows_layers = ev->tp_bal_rows_layers;
            e->rows_tail_min = ev->tp_bal_rows_tail_min;
            e->rows_rank_min = ev->tp_bal_rows_rank_min;
            e->rows_handoff_ms = ev->tp_bal_rows_handoff_ms;
            e->rows_stage_ms = ev->tp_bal_rows_stage_ms;
            e->rows_expert_ms = ev->tp_bal_rows_expert_ms;
            e->rows_mix_wait_ms = ev->tp_bal_rows_mix_wait_ms;
            e->rows_part_wait_ms = ev->tp_bal_rows_part_wait_ms;
            e->end_world = g_tp_balance_run.world;
            e->end_pf_share = force->pf_share;
            e->end_rows_frac = force->rows_weight ? (double)force->rows_weight / TP_ROWS_WEIGHTS : 0.0;
            tp_balance_save();
        }
    }
    pthread_mutex_unlock(&g_tp_balance_mu);
}

bool tp_balance_run_share(const char *model, unsigned *count, unsigned *of) {
    pthread_mutex_lock(&g_tp_balance_mu);
    const bool ok = g_tp_balance_run_bound && model && model[0] &&
                    strcmp(g_tp_balance_run.model, model) == 0 && g_tp_balance_run.n;
    if (ok) {
        *count = g_tp_force.share && strcmp(g_tp_force.model, model) == 0 ? g_tp_force.share
                                                                         : g_tp_balance_run.share;
        *of = g_tp_balance_run.n;
    }
    pthread_mutex_unlock(&g_tp_balance_mu);
    return ok;
}

static void tp_balance_regime_json(buf *b, const char *p, const tp_balance_regime *r) {
    if (!r->world || !r->share || !(r->compute_us > 0.0)) return;
    buf_printf(b, ",\"%sWorld\":%u,\"%sShare\":%u,\"%sPrevShare\":%u,"
                  "\"%sComputeUs\":%.3f,\"%sPrevComputeUs\":%.3f,"
                  "\"%sAttnUs\":%.3f,\"%sPrevAttnUs\":%.3f,\"%sFfnUs\":%.3f,"
                  "\"%sDenseFrac\":%.6f,\"%sPrevDenseFrac\":%.6f,"
                  "\"%sRowsPass\":%.3f,\"%sPrevRowsPass\":%.3f,"
                  "\"%sEndWorld\":%u,\"%sEndShare\":%u,\"%sEndDenseFrac\":%.6f",
               p, r->world, p, r->share, p, r->prev_share,
               p, r->compute_us, p, r->prev_compute_us,
               p, r->attn_us, p, r->prev_attn_us, p, r->ffn_us,
               p, r->dense_frac, p, r->prev_dense_frac,
               p, r->rows_pass, p, r->prev_rows_pass,
               p, r->end_world, p, r->end_share, p, r->end_dense_frac);
}

static void tp_balance_entry_json(buf *b, const tp_balance_entry *e) {
    buf_printf(b, "{\"n\":%u,\"topk\":%u,\"layers\":%u,\"bytes\":%.0f,\"gbps\":%.3f,"
                  "\"share\":%u,\"computeUs\":%.3f,\"tokens\":%.0f,\"prevShare\":%u,"
                  "\"prevComputeUs\":%.3f,\"planBytes\":%.0f,\"planCtx\":%u,\"planKvBytes\":%.0f,"
                  "\"attnUs\":%.3f,\"ffnUs\":%.3f,\"denseFrac\":%.6f,"
                  "\"prevDenseFrac\":%.6f,\"prevAttnUs\":%.3f,\"attnBlock\":%.6f,"
                  "\"pfComputeUs\":%.3f,\"pfAttnUs\":%.3f,\"pfFfnUs\":%.3f,\"pfRows\":%.0f,"
                  "\"pfShare\":%u,\"prevPfShare\":%u,\"prevPfComputeUs\":%.3f,"
                  "\"world\":%u,\"pfWorld\":%u,\"rowsPass\":%.3f,\"prevRowsPass\":%.3f,"
                  "\"pfDenseFrac\":%.6f,\"rowsWorld\":%u,\"rowsExperts\":%u,\"rowsFrac\":%.6f,"
                  "\"rowsTotal\":%.0f,\"rowsTailMin\":%u,\"rowsRankMin\":%u,\"rowsHandoffMs\":%.3f,\"rowsStageMs\":%.3f,"
                  "\"rowsExpertMs\":%.3f,\"rowsMixWaitMs\":%.3f,"
                  "\"rowsPartWaitMs\":%.3f,\"prevRowsExperts\":%u,\"prevRowsFrac\":%.6f,\"prevRowsTotal\":%.0f,"
                  "\"prevRowsHandoffMs\":%.3f,\"prevRowsStageMs\":%.3f,\"prevRowsExpertMs\":%.3f,"
                  "\"rowsLayers\":%u,\"prevRowsLayers\":%u,\"endWorld\":%u,\"endShare\":%u,\"endPfShare\":%u,"
                  "\"endDenseFrac\":%.6f,\"endRowsFrac\":%.6f",
               e->n, e->topk, e->layers, e->bytes, e->gbps, e->share, e->compute_us,
               e->tokens, e->prev_share, e->prev_compute_us, e->plan_bytes, e->plan_ctx,
               e->plan_kv_bytes, e->attn_us, e->ffn_us, e->dense_frac, e->prev_dense_frac, e->prev_attn_us,
               e->attn_block, e->pf_compute_us, e->pf_attn_us, e->pf_ffn_us, e->pf_rows,
               e->pf_share, e->prev_pf_share, e->prev_pf_compute_us, e->world, e->pf_world,
               e->rows_pass, e->prev_rows_pass, e->pf_dense_frac, e->rows_world, e->rows_experts, e->rows_frac,
               e->rows_total, e->rows_tail_min, e->rows_rank_min, e->rows_handoff_ms, e->rows_stage_ms, e->rows_expert_ms,
               e->rows_mix_wait_ms, e->rows_part_wait_ms,
               e->prev_rows_experts, e->prev_rows_frac, e->prev_rows_total, e->prev_rows_handoff_ms,
               e->prev_rows_stage_ms, e->prev_rows_expert_ms, e->rows_layers, e->prev_rows_layers,
               e->end_world, e->end_share, e->end_pf_share, e->end_dense_frac, e->end_rows_frac);
    tp_balance_regime_json(b, "single", &e->single);
    tp_balance_regime_json(b, "batch", &e->batch);
    for (int ti = 0; ti < TP_TOPO_SLOTS; ti++) {
        const tp_balance_topo *t = &e->topos[ti];
        if (!t->world) continue;
        char pfx[16], spfx[24], bpfx[24];
        snprintf(pfx, sizeof(pfx), "t%d", ti);
        snprintf(spfx, sizeof(spfx), "t%dSingle", ti);
        snprintf(bpfx, sizeof(bpfx), "t%dBatch", ti);
        buf_printf(b, ",\"%sWorld\":%u", pfx, t->world);
        if (t->pf_rows > 0.0 && t->pf_share) {
            buf_printf(b, ",\"%sPfComputeUs\":%.3f,\"%sPfAttnUs\":%.3f,\"%sPfFfnUs\":%.3f,"
                          "\"%sPfRows\":%.0f,\"%sPfShare\":%u,\"%sPrevPfShare\":%u,"
                          "\"%sPrevPfComputeUs\":%.3f,\"%sPfDenseFrac\":%.6f",
                       pfx, t->pf_compute_us, pfx, t->pf_attn_us, pfx, t->pf_ffn_us,
                       pfx, t->pf_rows, pfx, t->pf_share, pfx, t->prev_pf_share,
                       pfx, t->prev_pf_compute_us, pfx, t->pf_dense_frac);
        }
        tp_balance_regime_json(b, spfx, &t->single);
        tp_balance_regime_json(b, bpfx, &t->batch);
    }
    buf_putc_write(b, '}');
}

void payload_tp_balance(buf *b) {
    pthread_mutex_lock(&g_tp_balance_mu);
    tp_balance_load();
    buf_puts(b, ",\"tpBalance\":{");
    for (int i = 0; i < g_tp_balance_count; i++) {
        if (i) buf_putc_write(b, ',');
        json_escape(b, g_tp_balance[i].model);
        buf_putc_write(b, ':');
        tp_balance_entry_json(b, &g_tp_balance[i]);
    }
    buf_puts(b, "}");
    pthread_mutex_unlock(&g_tp_balance_mu);
}

static double tp_balance_number(const char *obj, const char *key) {
    char needle[48];
    snprintf(needle, sizeof(needle), "\"%s\":", key);
    const char *at = strstr(obj, needle);
    return at ? strtod(at + strlen(needle), NULL) : 0.0;
}

static bool tp_balance_string(const char *obj, const char *key, char *out, size_t cap) {
    if (!obj || !key || !out || !cap) return false;
    out[0] = '\0';
    char needle[48];
    snprintf(needle, sizeof(needle), "\"%s\":", key);
    const char *at = strstr(obj, needle);
    if (!at) return false;
    at += strlen(needle);
    while (*at == ' ' || *at == '\t') at++;
    if (*at != '"') return false;
    at++;
    size_t n = 0;
    while (*at && *at != '"' && n + 1 < cap) {
        if (*at == '\\' && at[1]) at++;
        out[n++] = *at++;
    }
    out[n] = '\0';
    return n > 0;
}

static double tp_size_bytes(const char *raw) {
    if (!raw) return 0.0;
    while (*raw == ' ' || *raw == '\t') raw++;
    size_t n = strlen(raw);
    while (n && (raw[n - 1] == ' ' || raw[n - 1] == '\t')) n--;
    if (!n) return 0.0;
    size_t i = 0;
    double v = 0.0;
    while (i < n && raw[i] >= '0' && raw[i] <= '9') v = v * 10.0 + (double)(raw[i++] - '0');
    if (!i || i >= n) return 0.0;
    const char u = (char)(raw[i] & ~0x20);
    const int shift = u == 'K' ? 10 : u == 'M' ? 20 : u == 'G' ? 30 : u == 'T' ? 40 : -1;
    if (shift < 0) return 0.0;
    i++;
    if (i < n && (raw[i] == 'i' || raw[i] == 'I')) i++;
    if (i < n && (raw[i] == 'b' || raw[i] == 'B')) i++;
    if (i != n) return 0.0;
    return v * ldexp(1.0, shift);
}

static double tp_balance_prefixed_number(const char *obj, const char *p, const char *field) {
    char key[48];
    snprintf(key, sizeof(key), "%s%s", p, field);
    return tp_balance_number(obj, key);
}

static void tp_balance_regime_from_json(const char *obj, const char *p, tp_balance_regime *r) {
    r->world = (unsigned)tp_balance_prefixed_number(obj, p, "World");
    if (!r->world) return;
    r->share = (unsigned)tp_balance_prefixed_number(obj, p, "Share");
    r->prev_share = (unsigned)tp_balance_prefixed_number(obj, p, "PrevShare");
    r->compute_us = tp_balance_prefixed_number(obj, p, "ComputeUs");
    r->prev_compute_us = tp_balance_prefixed_number(obj, p, "PrevComputeUs");
    r->attn_us = tp_balance_prefixed_number(obj, p, "AttnUs");
    r->prev_attn_us = tp_balance_prefixed_number(obj, p, "PrevAttnUs");
    r->ffn_us = tp_balance_prefixed_number(obj, p, "FfnUs");
    r->dense_frac = tp_balance_prefixed_number(obj, p, "DenseFrac");
    r->prev_dense_frac = tp_balance_prefixed_number(obj, p, "PrevDenseFrac");
    r->rows_pass = tp_balance_prefixed_number(obj, p, "RowsPass");
    r->prev_rows_pass = tp_balance_prefixed_number(obj, p, "PrevRowsPass");
    r->end_world = (unsigned)tp_balance_prefixed_number(obj, p, "EndWorld");
    r->end_share = (unsigned)tp_balance_prefixed_number(obj, p, "EndShare");
    r->end_dense_frac = tp_balance_prefixed_number(obj, p, "EndDenseFrac");
}

static bool tp_balance_from_body(const char *body, const char *model, tp_balance_entry *out,
                                 double *budget) {
    *budget = tp_balance_number(body ? body : "", "memoryCeilingBytes");
    if (*budget <= 0.0) *budget = tp_balance_number(body ? body : "", "gpuBudgetBytes");
    const char *at = body ? strstr(body, "\"tpBalance\":{") : NULL;
    if (!at) return false;
    char needle[160];
    snprintf(needle, sizeof(needle), "\"%s\":{", model);
    const char *e = strstr(at, needle);
    const char *end = e ? strchr(e, '}') : NULL;
    if (!e || !end) return false;
    const size_t len = (size_t)(end - e) + 1;
    char *obj = malloc(len + 1);
    if (!obj) return false;
    memcpy(obj, e, len);
    obj[len] = '\0';
    memset(out, 0, sizeof(*out));
    snprintf(out->model, sizeof(out->model), "%s", model);
    out->n = (unsigned)tp_balance_number(obj, "n");
    out->topk = (unsigned)tp_balance_number(obj, "topk");
    out->layers = (unsigned)tp_balance_number(obj, "layers");
    out->bytes = tp_balance_number(obj, "bytes");
    out->gbps = tp_balance_number(obj, "gbps");
    out->share = (unsigned)tp_balance_number(obj, "share");
    out->compute_us = tp_balance_number(obj, "computeUs");
    out->prev_share = (unsigned)tp_balance_number(obj, "prevShare");
    out->prev_compute_us = tp_balance_number(obj, "prevComputeUs");
    out->plan_bytes = tp_balance_number(obj, "planBytes");
    out->plan_ctx = (unsigned)tp_balance_number(obj, "planCtx");
    out->plan_kv_bytes = tp_balance_number(obj, "planKvBytes");
    out->attn_us = tp_balance_number(obj, "attnUs");
    out->ffn_us = tp_balance_number(obj, "ffnUs");
    out->dense_frac = tp_balance_number(obj, "denseFrac");
    out->prev_dense_frac = tp_balance_number(obj, "prevDenseFrac");
    out->prev_attn_us = tp_balance_number(obj, "prevAttnUs");
    out->attn_block = tp_balance_number(obj, "attnBlock");
    if (!(out->attn_block > 0.0)) out->attn_block = 0.0;
    out->pf_compute_us = tp_balance_number(obj, "pfComputeUs");
    out->pf_attn_us = tp_balance_number(obj, "pfAttnUs");
    out->pf_ffn_us = tp_balance_number(obj, "pfFfnUs");
    out->pf_rows = tp_balance_number(obj, "pfRows");
    out->pf_share = (unsigned)tp_balance_number(obj, "pfShare");
    out->prev_pf_share = (unsigned)tp_balance_number(obj, "prevPfShare");
    out->prev_pf_compute_us = tp_balance_number(obj, "prevPfComputeUs");
    out->world = (unsigned)tp_balance_number(obj, "world");
    out->pf_world = (unsigned)tp_balance_number(obj, "pfWorld");
    out->pf_dense_frac = tp_balance_number(obj, "pfDenseFrac");
    if (!(out->pf_dense_frac > 0.0)) out->pf_dense_frac = 0.0;
    out->rows_pass = tp_balance_number(obj, "rowsPass");
    out->prev_rows_pass = tp_balance_number(obj, "prevRowsPass");
    out->rows_world = (unsigned)tp_balance_number(obj, "rowsWorld");
    out->rows_experts = (unsigned)tp_balance_number(obj, "rowsExperts");
    out->rows_frac = tp_balance_number(obj, "rowsFrac");
    out->rows_total = tp_balance_number(obj, "rowsTotal");
    out->rows_stage_ms = tp_balance_number(obj, "rowsStageMs");
    out->rows_handoff_ms = tp_balance_number(obj, "rowsHandoffMs");
    out->rows_tail_min = (unsigned)tp_balance_number(obj, "rowsTailMin");
    out->rows_rank_min = (unsigned)tp_balance_number(obj, "rowsRankMin");
    out->rows_expert_ms = tp_balance_number(obj, "rowsExpertMs");
    out->rows_mix_wait_ms = tp_balance_number(obj, "rowsMixWaitMs");
    out->rows_part_wait_ms = tp_balance_number(obj, "rowsPartWaitMs");
    out->prev_rows_experts = (unsigned)tp_balance_number(obj, "prevRowsExperts");
    out->prev_rows_frac = tp_balance_number(obj, "prevRowsFrac");
    out->prev_rows_total = tp_balance_number(obj, "prevRowsTotal");
    out->prev_rows_stage_ms = tp_balance_number(obj, "prevRowsStageMs");
    out->prev_rows_handoff_ms = tp_balance_number(obj, "prevRowsHandoffMs");
    out->prev_rows_expert_ms = tp_balance_number(obj, "prevRowsExpertMs");
    out->rows_layers = (unsigned)tp_balance_number(obj, "rowsLayers");
    out->prev_rows_layers = (unsigned)tp_balance_number(obj, "prevRowsLayers");
    out->end_world = (unsigned)tp_balance_number(obj, "endWorld");
    out->end_share = (unsigned)tp_balance_number(obj, "endShare");
    out->end_pf_share = (unsigned)tp_balance_number(obj, "endPfShare");
    out->end_dense_frac = tp_balance_number(obj, "endDenseFrac");
    out->end_rows_frac = tp_balance_number(obj, "endRowsFrac");
    tp_balance_regime_from_json(obj, "single", &out->single);
    tp_balance_regime_from_json(obj, "batch", &out->batch);
    for (int ti = 0; ti < TP_TOPO_SLOTS; ti++) {
        char pfx[16], spfx[24], bpfx[24];
        snprintf(pfx, sizeof(pfx), "t%d", ti);
        const unsigned tw = (unsigned)tp_balance_prefixed_number(obj, pfx, "World");
        if (!tw) continue;
        tp_balance_topo *t = &out->topos[ti];
        t->world = tw;
        t->pf_compute_us = tp_balance_prefixed_number(obj, pfx, "PfComputeUs");
        t->pf_attn_us = tp_balance_prefixed_number(obj, pfx, "PfAttnUs");
        t->pf_ffn_us = tp_balance_prefixed_number(obj, pfx, "PfFfnUs");
        t->pf_rows = tp_balance_prefixed_number(obj, pfx, "PfRows");
        t->pf_share = (unsigned)tp_balance_prefixed_number(obj, pfx, "PfShare");
        t->prev_pf_share = (unsigned)tp_balance_prefixed_number(obj, pfx, "PrevPfShare");
        t->prev_pf_compute_us = tp_balance_prefixed_number(obj, pfx, "PrevPfComputeUs");
        t->pf_dense_frac = tp_balance_prefixed_number(obj, pfx, "PfDenseFrac");
        snprintf(spfx, sizeof(spfx), "t%dSingle", ti);
        snprintf(bpfx, sizeof(bpfx), "t%dBatch", ti);
        tp_balance_regime_from_json(obj, spfx, &t->single);
        tp_balance_regime_from_json(obj, bpfx, &t->batch);
    }
    free(obj);
    return out->n && ((out->share && out->compute_us > 0.0) || out->topos[0].world != 0);
}

static double tp_room_bytes(double budget, double usable, double reserve) {
    double ceiling = usable;
    if (budget > 0.0 && (ceiling <= 0.0 || budget < ceiling)) ceiling = budget;
    return ceiling * 0.92 - reserve;
}

static unsigned tp_share_step(unsigned n, unsigned div) {
    return n / div > TP_STEP_MIN ? n / div : TP_STEP_MIN;
}

static bool tp_shares_apart(unsigned a, unsigned b, unsigned n) {
    return (a > b ? a - b : b - a) * 32u >= n;
}

static double tp_share_bounded(double want, unsigned at, unsigned step, bool *held) {
    const double bound = (double)step;
    if (want > (double)at + bound) {
        *held = true;
        return (double)at + bound;
    }
    if (want < (double)at - bound) {
        *held = true;
        return (double)at - bound;
    }
    return want;
}

static void tp_water_fill_box(int world, double n, const double *k, const double *f,
                              const double *lo_cap, const double *hi_cap, double *c) {
    double lo = 0.0, hi = 0.0;
    for (int r = 0; r < world; r++) {
        const double rlo = f[r] + k[r] * lo_cap[r];
        const double rhi = f[r] + k[r] * hi_cap[r];
        if (r == 0 || rlo < lo) lo = rlo;
        if (r == 0 || rhi > hi) hi = rhi;
    }
    for (int it = 0; it < 64; it++) {
        const double mid = 0.5 * (lo + hi);
        double s = 0.0;
        for (int r = 0; r < world; r++) {
            double v = (mid - f[r]) / k[r];
            if (v < lo_cap[r]) v = lo_cap[r];
            if (v > hi_cap[r]) v = hi_cap[r];
            s += v;
        }
        if (s < n) lo = mid;
        else hi = mid;
    }
    const double t = 0.5 * (lo + hi);
    for (int r = 0; r < world; r++) {
        double v = (t - f[r]) / k[r];
        if (v <= lo_cap[r] + 1e-9) v = lo_cap[r];
        else if (v >= hi_cap[r] - 1e-9) v = hi_cap[r];
        c[r] = v;
    }
}

static void tp_water_fill(int world, double n, const double *k, const double *f,
                          const double *capx, double *c) {
    bool fixed[8] = {false};
    for (int pass = 0; pass < world; pass++) {
        double left = n, inv = 0.0, fk = 0.0;
        for (int r = 0; r < world; r++) {
            if (fixed[r]) { left -= c[r]; continue; }
            inv += 1.0 / k[r];
            fk += f[r] / k[r];
        }
        if (inv <= 0.0) break;
        const double t = (left + fk) / inv;
        bool clamped = false;
        for (int r = 0; r < world; r++) {
            if (fixed[r]) continue;
            c[r] = (t - f[r]) / k[r];
            if (c[r] > capx[r]) { c[r] = capx[r]; fixed[r] = true; clamped = true; }
        }
        if (!clamped) break;
    }
}

static void tp_windows_plan(tp_split *sp, int world, unsigned n, const unsigned *share, const unsigned *pf_share,
                            const double *capx, bool bands, unsigned rank0_max_cap) {
    const unsigned band = bands ? n / TP_WINDOW_BAND_DIV : 0u;
    unsigned d0 = 0, p0 = 0;
    size_t used = 0;
    for (int r = 0; r < world; r++) {
        const unsigned pf = pf_share ? pf_share[r] : share[r];
        unsigned lo = d0 < p0 ? d0 : p0;
        unsigned hi = d0 + share[r] > p0 + pf ? d0 + share[r] : p0 + pf;
        d0 += share[r];
        p0 += pf;
        const unsigned cap = capx[r] >= (double)n ? n : capx[r] > 0.0 ? (unsigned)capx[r] : 0u;
        if (r == 0) {
            unsigned cap0 = cap < rank0_max_cap ? cap : rank0_max_cap;
            if (bands && hi + band > cap0) cap0 = hi + band < cap ? hi + band : cap;
            if (cap0 > hi) hi = cap0;
        } else if (cap > hi - lo) {
            const unsigned room = cap - (hi - lo);
            unsigned below = lo < band ? lo : band;
            unsigned above = n - hi < band ? n - hi : band;
            if (below + above > room) {
                const unsigned low_part = (unsigned)((uint64_t)room * below / (below + above));
                above = room - low_part < above ? room - low_part : above;
                below = low_part;
            }
            lo -= below;
            hi += above;
        }
        sp->window_first[r] = lo;
        sp->window_count[r] = hi - lo;
        used += (size_t)snprintf(sp->windows + used, used < sizeof(sp->windows) ? sizeof(sp->windows) - used : 0,
                                 "%s%u+%u", r ? "," : "", lo, hi - lo);
    }
    sp->windowed = true;
    sp->experts = n;
}

static void tp_windows_whole(tp_split *sp, int world, unsigned n) {
    size_t used = 0;
    for (int r = 0; r < world; r++) {
        sp->window_first[r] = 0;
        sp->window_count[r] = n;
        used += (size_t)snprintf(sp->windows + used, used < sizeof(sp->windows) ? sizeof(sp->windows) - used : 0,
                                 "%s0+%u", r ? "," : "", n);
    }
    sp->windowed = true;
    sp->experts = n;
}

static bool tp_follow_set(const char *model) {
    registry reg;
    if (!registry_load(&reg, g_cfg.registry)) return false;
    const reg_entry *re = registry_get(&reg, model);
    const bool on = re && engine_setting_on(registry_value(re, engine_follow_setting));
    registry_free(&reg);
    return on;
}

static bool tp_arch_moves_experts(const gguf_header *g) {
    static const char *const moving[] = {"deepseek41", "glm5-next", "qwen4exp", "deepseek4"};
    for (size_t i = 0; g && i < sizeof(moving) / sizeof(moving[0]); i++)
        if (strcmp(g->arch, moving[i]) == 0) return true;
    return false;
}

static const jv *bench_results_parsed(jv **own) {
    *own = NULL;
    plan_reads *r = t_plan_reads;
    if (r && r->bench_read) return r->bench;
    buf list = {0};
    payload_bench_results(&list, true, 0);
    jv *v = list.ptr ? jv_parse(list.ptr) : NULL;
    buf_free(&list);
    if (!r) {
        *own = v;
        return v;
    }
    r->bench = v;
    r->bench_read = true;
    return v;
}

static bool tp_bench_machines(const jv *r, const char ids[][64], const char names[][160], int world) {
    const jv *ms = jv_get(r, "machines");
    if (!jv_is_arr(ms) || jv_len(ms) != world) return false;
    const char *ran_on = jv_s(jv_get(r, "ranOnNode"));
    for (int i = 0; i < world; i++) {
        bool any = false;
        for (int k = 0; k < world && !any; k++) {
            const char *s = jv_s(jv_at(ms, k));
            any = (names[i][0] && strcmp(s, names[i]) == 0) || (ids[i][0] && strcmp(s, ids[i]) == 0) ||
                  (strcmp(s, "this machine") == 0 && ids[i][0] && strcmp(ran_on, ids[i]) == 0);
        }
        if (!any) return false;
    }
    return true;
}

typedef struct {
    double target[64];
    int reqs[64];
    double sum[64];
    int n[64];
    int count;
} tp_batch_decode;

static void tp_bench_batch_decode(const jv *r, int max_sessions, tp_batch_decode *d) {
    memset(d, 0, sizeof(*d));
    const jv *perf = jv_get(r, "performance");
    const int n_perf = jv_len(perf);
    for (int i = 0; i < n_perf; i++) {
        const jv *row = jv_at(perf, i);
        const double tps = jv_num(jv_get(row, "tokensPerSecond"), 0.0);
        const double req_d = jv_num(jv_get(row, "requests"), 0.0);
        if (!isfinite(tps) || !(tps > 0.0) || !isfinite(req_d) || !(req_d >= 2.0) || req_d > 1000000.0) continue;
        const int req = (int)lround(req_d);
        if (req < 2 || (max_sessions >= 2 && req > max_sessions)) continue;
        const double target = jv_num(jv_get(row, "target"), NAN);
        if (!isfinite(target)) continue;
        int at = -1;
        for (int k = 0; k < d->count; k++) {
            if (d->target[k] == target && d->reqs[k] == req) { at = k; break; }
        }
        if (at < 0) {
            if (d->count >= 64) continue;
            at = d->count++;
            d->target[at] = target;
            d->reqs[at] = req;
        }
        d->sum[at] += tps;
        d->n[at]++;
    }
}

static int tp_batch_decode_compare(const tp_batch_decode *by_rank, const jv *single_rec, int max_sessions) {
    tp_batch_decode single;
    tp_bench_batch_decode(single_rec, max_sessions, &single);
    double ma = 0.0, mb = 0.0;
    int common = 0;
    for (int i = 0; i < single.count; i++) {
        for (int k = 0; k < by_rank->count; k++) {
            if (single.target[i] == by_rank->target[k] && single.reqs[i] == by_rank->reqs[k]) {
                ma += single.sum[i] / single.n[i];
                mb += by_rank->sum[k] / by_rank->n[k];
                common++;
            }
        }
    }
    if (!common) return 0;
    return mb / common > ma / common ? 1 : -1;
}

static int tp_by_rank_measured_faster(const char *model, const char hosts[][160], int world, int sessions) {
    char ids[8][64], names[8][160];
    snprintf(ids[0], sizeof(ids[0]), "%s", g_node.node_id);
    snprintf(names[0], sizeof(names[0]), "%s", g_node.friendly_name);
    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    for (int r = 1; r < world; r++) {
        ids[r][0] = names[r][0] = '\0';
        if (!peer_node_for_host(hosts[r], ids[r], sizeof(ids[r]))) continue;
        for (int i = 0; snap && i < peerc; i++)
            if (strcmp(snap[i].node_id, ids[r]) == 0) snprintf(names[r], sizeof(names[r]), "%s", snap[i].name);
    }
    free(snap);
    jv *own;
    const jv *rs = jv_get(bench_results_parsed(&own), "results");
    const int n_rs = jv_len(rs);
    const jv *single = NULL, *by_rank = NULL;
    for (int i = 0; i < n_rs; i++) {
        const jv *r = jv_at(rs, i);
        if (strcmp(jv_s(jv_get(r, "status")), "done") != 0 || strcmp(jv_s(jv_get(r, "modelId")), model) != 0 ||
            !planner_bench_one_at_a_time(r))
            continue;
        const char *strategy = jv_s(jv_get(r, "strategy"));
        if (!single && strcmp(strategy, "single") == 0 && tp_bench_machines(r, ids, names, 1)) single = r;
        if (!by_rank && strcmp(strategy, "tensor") == 0 && !jv_is_true(jv_get(r, "decodeLeader")) &&
            tp_bench_machines(r, ids, names, world)) by_rank = r;
    }
    int win = single && by_rank ? (planner_decode_faster(by_rank, single) ? 1 : -1) : 0;
    if (win <= 0 && sessions > 1) {
        for (int i = 0; i < n_rs && win <= 0; i++) {
            const jv *r = jv_at(rs, i);
            if (strcmp(jv_s(jv_get(r, "status")), "done") != 0 || strcmp(jv_s(jv_get(r, "modelId")), model) != 0 ||
                planner_bench_one_at_a_time(r))
                continue;
            if (strcmp(jv_s(jv_get(r, "strategy")), "tensor") != 0 || jv_is_true(jv_get(r, "decodeLeader")) ||
                !tp_bench_machines(r, ids, names, world))
                continue;
            tp_batch_decode b;
            tp_bench_batch_decode(r, sessions, &b);
            if (!b.count) continue;
            for (int j = 0; j < n_rs; j++) {
                const jv *s = jv_at(rs, j);
                if (strcmp(jv_s(jv_get(s, "status")), "done") != 0 ||
                    strcmp(jv_s(jv_get(s, "modelId")), model) != 0 ||
                    planner_bench_one_at_a_time(s) ||
                    strcmp(jv_s(jv_get(s, "strategy")), "single") != 0 ||
                    !tp_bench_machines(s, ids, names, 1))
                    continue;
                const int cmp = tp_batch_decode_compare(&b, s, sessions);
                if (cmp != 0) {
                    win = cmp > 0 ? 2 : -1;
                    i = n_rs;
                    break;
                }
            }
        }
    }
    jv_free(own);
    return win;
}

static bool tp_all_peers_have_tb_cables(const char hosts[][160], int world) {
    if (world < 2) return false;
    int peerc = 0;
    peer *snap = peers_snapshot(&peerc);
    bool all_tb = true;
    int remote_seen = 0;
    for (int r = 1; r < world && all_tb; r++) {
        const char *h = hosts[r];
        if (!h[0] || strcmp(h, "127.0.0.1") == 0 || strcmp(h, "localhost") == 0 || local_address_is_ours(h)) {
            all_tb = false;
            break;
        }
        remote_seen++;
        if (strncmp(h, "169.254.", 8) == 0) continue;
        bool has_cables = false;
        char pid[64] = "";
        if (peer_node_for_host(h, pid, sizeof(pid))) {
            for (int i = 0; snap && i < peerc; i++) {
                if (strcmp(snap[i].node_id, pid) == 0) {
                    has_cables = snap[i].cable_count > 0;
                    break;
                }
            }
        }
        if (!has_cables) all_tb = false;
    }
    free(snap);
    return all_tb && remote_seen == world - 1;
}

static int tp_asked_sessions(const char *model, const placement *pl) {
    int asked = pl ? atoi(pl->sessions_asked) : 0;
    if (asked < 1) {
        char machine[16] = "";
        engine_setting_copy("batched_session", machine, sizeof(machine));
        const int m_val = atoi(machine);
        if (m_val > 0) {
            asked = m_val;
        } else if (model && model[0]) {
            registry reg;
            if (registry_load(&reg, g_cfg.registry)) {
                const reg_entry *re = registry_get(&reg, model);
                const int e_val = re ? atoi(registry_value(re, "batched_session")) : 0;
                if (e_val > 0) asked = e_val;
                registry_free(&reg);
            }
        }
    }
    return asked < 1 ? 1 : asked;
}

int tp_launch_sessions(const char *model, const placement *pl) {
    const int asked = tp_asked_sessions(model, pl);
    const int fit = pl ? atoi(pl->sessions_fit) : 0;
    return fit > 0 && fit < asked ? fit : asked;
}

bool tp_decode_leader_wanted_sessions(const char *model, const char hosts[][160], int world, int sessions, bool log) {
    registry reg;
    if (!registry_load(&reg, g_cfg.registry)) return false;
    const reg_entry *re = registry_get(&reg, model);
    char said[16] = "";
    if (re) snprintf(said, sizeof(said), "%s", registry_value(re, engine_decode_leader_setting));
    registry_free(&reg);
    if (!re) return false;
    if (said[0]) return engine_setting_on(said);
    const int win = tp_by_rank_measured_faster(model, hosts, world, sessions);
    if (tp_all_peers_have_tb_cables(hosts, world)) {
        if (win < 0) return true;
        if (log) {
            if (win == 2)
                log_line("tensor: every machine decodes %s (saved batched benchmark beat leader alone)", model);
            else if (win == 1)
                log_line("tensor: every machine decodes %s (saved benchmark beat leader alone)", model);
            else
                log_line("tensor: every machine decodes %s (Thunderbolt RDMA links active)", model);
        }
        return false;
    }
    if (win <= 0) return true;
    if (log) {
        if (win == 2)
            log_line("tensor: every machine decodes %s (saved batched benchmark beat leader alone)", model);
        else
            log_line("tensor: every machine decodes %s (saved benchmark beat leader alone)", model);
    }
    return false;
}

bool tp_decode_leader_wanted(const char *model, const char hosts[][160], int world, bool log) {
    return tp_decode_leader_wanted_sessions(model, hosts, world, 1, log);
}

static bool tp_arch_keeps_rows_home(const gguf_header *g) {
    return g && strcmp(g->arch, "qwen4exp") == 0;
}

static void tp_rows_home_plan(tp_split *sp, const char *model, const gguf_header *g, int world, unsigned n,
                              const double *room, double per_expert) {
    sp->rows_home_arch = tp_arch_keeps_rows_home(g);
    sp->rows_home = false;
    sp->rows_home_asked = 0;
    sp->rows_home_short = 0;
    sp->rows_home_spare = room[0] - per_expert * n;
    for (int r = 1; r < world; r++)
        if (room[r] - per_expert * n < sp->rows_home_spare) {
            sp->rows_home_spare = room[r] - per_expert * n;
            sp->rows_home_short = r;
        }
    if (!sp->rows_home_arch || world < 2) return;
    char said[16] = "";
    registry reg;
    if (registry_load(&reg, g_cfg.registry)) {
        const reg_entry *re = registry_get(&reg, model);
        if (re) snprintf(said, sizeof(said), "%s", registry_value(re, engine_rows_home_setting));
        registry_free(&reg);
    }
    if (said[0]) sp->rows_home_asked = engine_setting_on(said) ? 1 : -1;
    sp->rows_home = sp->rows_home_asked ? sp->rows_home_asked > 0 : sp->rows_home_spare >= TP_ROWS_HOME_SPARE_BYTES;
}

void tp_rows_home_say(const tp_split *sp, const char *model) {
    const double gib = 1073741824.0;
    if (sp->rows_home_asked)
        log_line("tensor: %s %s (tpRowsHome is %s)", model,
                 sp->rows_home ? "keeps each machine's prompt rows local"
                               : "routes prompt rows to the machines holding their experts",
                 sp->rows_home ? "on" : "off");
    else if (sp->rows_home)
        log_line("tensor: %s keeps prompt rows local with every expert mapped (least free room: %.1f GiB on %s)",
                 model, sp->rows_home_spare / gib, sp->name[sp->rows_home_short]);
    else
        log_line("tensor: %s routes prompt rows to expert owners (%s only has %.1f GiB free with all experts mapped, below the %.0f GiB needed)",
                 model, sp->name[sp->rows_home_short], sp->rows_home_spare / gib, TP_ROWS_HOME_SPARE_BYTES / gib);
}

static bool tp_arch_decodes_on_leader(const gguf_header *g) {
    static const char *const alone[] = {
        "deepseek41", "glm5-next", "qwen4exp", GGUF_HY4_LEGACY_ARCH, "muse-spark", "deepseek4"
    };
    const char *arch = g ? gguf_arch_family(g->arch) : "";
    for (size_t i = 0; i < sizeof(alone) / sizeof(alone[0]); i++)
        if (strcmp(arch, alone[i]) == 0) return true;
    return false;
}

void tp_split_refusal(const tp_split *sp, char *out, size_t cap) {
    char who[160];
    snprintf(who, sizeof(who), "%s", sp->short_name);
    if (who[0] >= 'a' && who[0] <= 'z') who[0] = (char)(who[0] - 'a' + 'A');
    snprintf(out, cap, "Tensor needs %.1f GiB on %s. %s can hold %.1f GiB.",
             sp->short_need / 1073741824.0,
             sp->short_every ? "every machine" : sp->short_name, who,
             (sp->short_room > 0.0 ? sp->short_room : 0.0) / 1073741824.0);
}

bool tp_pinned_short(tp_split *sp, const char *shares) {
    if (!sp->sized || !shares || !shares[0]) return false;
    const char *p = shares;
    for (int r = 0; r < sp->world && *p; r++) {
        char *end = NULL;
        const long c = strtol(p, &end, 10);
        if (end == p || c < 0) return false;
        if ((double)c > sp->cap[r]) {
            const double rest = sp->rank_rest[r] > 0.0 ? sp->rank_rest[r] : sp->rest_bytes;
            sp->short_seen = true;
            sp->short_every = false;
            sp->short_rank = r;
            sp->short_need = rest + sp->per_expert * (double)c;
            sp->short_room = sp->room[r];
            snprintf(sp->short_name, sizeof(sp->short_name), "%s", sp->name[r]);
            snprintf(sp->short_shares, sizeof(sp->short_shares), "%s", shares);
            sp->short_dense[0] = '\0';
            return true;
        }
        p = *end == ',' ? end + 1 : end;
    }
    return false;
}

static const char *tp_entry_value(void *ctx, const char *key) {
    return registry_value((const reg_entry *)ctx, key);
}

static int tp_entry_env_switch(const char *model, const char *name) {
    registry reg;
    if (!registry_load(&reg, g_cfg.registry)) return -1;
    const reg_entry *re = registry_get(&reg, model);
    int on = -1;
    if (re) {
        engine_launch el;
        memset(&el, 0, sizeof(el));
        el.model_value = tp_entry_value;
        el.model_ctx = (void *)re;
        char buf[2048];
        const char *names[32], *values[32];
        const int n = engine_launch_environment(&el, buf, sizeof(buf), names, values, 32);
        for (int i = 0; i < n; i++)
            if (strcmp(names[i], name) == 0) on = strcmp(values[i], "0") != 0;
    }
    registry_free(&reg);
    return on;
}

static int64_t tp_gguf_shape(const gguf_header *g, const char *key) {
    if (!g || !key) return 0;
    for (uint32_t i = 0; i < g->shape_count; i++)
        if (strcmp(g->shape[i].key, key) == 0) return g->shape[i].value;
    return 0;
}

static uint32_t tp_gguf_shape_array_len(const gguf_header *g, const char *key) {
    if (!g || !key) return 0;
    for (uint32_t i = 0; i < g->shape_array_count; i++)
        if (strcmp(g->shape_array[i].key, key) == 0) return g->shape_array[i].count;
    return 0;
}

static int64_t tp_gguf_arch_shape(const gguf_header *g, const char *suffix) {
    if (!g || !g->arch[0] || !suffix) return 0;
    if (gguf_arch_is_hy4(g->arch)) {
        for (uint32_t i = 0; i < g->shape_count; i++) {
            const char *name = gguf_hy4_shape_name(g, g->shape[i].key);
            if (name && strcmp(name, suffix) == 0) return g->shape[i].value;
        }
        return 0;
    }
    char key[96];
    const int n = snprintf(key, sizeof(key), "%s.%s", g->arch, suffix);
    if (n <= 0 || (size_t)n >= sizeof(key)) return 0;
    return tp_gguf_shape(g, key);
}

static bool tp_gguf_arch_shape_array(const gguf_header *g, const char *suffix,
                                     const int64_t **vals_out, uint32_t *count_out) {
    if (!g || !g->arch[0] || !suffix) return false;
    if (gguf_arch_is_hy4(g->arch)) {
        for (uint32_t i = 0; i < g->shape_array_count; i++) {
            const char *name = gguf_hy4_shape_name(g, g->shape_array[i].key);
            if (name && strcmp(name, suffix) == 0) {
                *vals_out = g->shape_array[i].value;
                *count_out = g->shape_array[i].count;
                return true;
            }
        }
        return false;
    }
    char key[96];
    const int n = snprintf(key, sizeof(key), "%s.%s", g->arch, suffix);
    if (n <= 0 || (size_t)n >= sizeof(key)) return false;
    for (uint32_t i = 0; i < g->shape_array_count; i++) {
        if (strcmp(g->shape_array[i].key, key) == 0) {
            *vals_out = g->shape_array[i].value;
            *count_out = g->shape_array[i].count;
            return true;
        }
    }
    return false;
}

static double tp_swa_layer_rows(const gguf_header *g, int64_t win, double c) {
    if (strcmp(g->arch, "muse-spark") == 0) return 2.0 * (double)win;
    const double cap = c < 2048.0 ? c : 2048.0;
    const double ring = (double)win + cap;
    return ring < c ? ring : c;
}

static double tp_plan_kv_scale(const gguf_header *g, unsigned plan_ctx, unsigned ctx) {
    if (!plan_ctx || ctx <= plan_ctx) return 1.0;
    const double linear = (double)ctx / (double)plan_ctx;
    const int64_t win = tp_gguf_arch_shape(g, "attention.sliding_window");
    if (win <= 0) return linear;
    uint32_t n_swa = 0, n_glob = 0;
    const int64_t *pat = NULL;
    uint32_t pat_len = 0;
    if (tp_gguf_arch_shape_array(g, "attention.sliding_window_pattern", &pat, &pat_len) && pat_len > 0) {
        const uint32_t layers = g->block_count && g->block_count <= pat_len ? g->block_count : pat_len;
        for (uint32_t il = 0; il < layers; il++) {
            if (pat[il] != 0) n_swa++;
            else n_glob++;
        }
    } else if (g->block_count > 0) {
        const int64_t gp = tp_gguf_arch_shape(g, "attention.global_period");
        if (gp > 1) {
            for (uint32_t il = 0; il < g->block_count; il++) {
                if ((uint64_t)(il + 1u) % (uint64_t)gp != 0u) n_swa++;
                else n_glob++;
            }
        }
    }
    if (n_swa == 0) return linear;
    const double c0 = (double)plan_ctx, c1 = (double)ctx;
    const double rows0 = (double)n_swa * tp_swa_layer_rows(g, win, c0) + (double)n_glob * c0;
    const double rows1 = (double)n_swa * tp_swa_layer_rows(g, win, c1) + (double)n_glob * c1;
    if (rows0 <= 0.0 || rows1 <= rows0) return 1.0;
    const double scale = rows1 / rows0;
    return scale < linear ? scale : linear;
}

static double tp_plan_reserve_bytes(const gguf_header *g, const tp_balance_entry *e, int world,
                                    unsigned ctx, int sessions) {
    double reserve = TP_ROOM_RESERVE_BYTES;
    const double extra_sess = sessions > 1 ? (double)(sessions - 1) : 0.0;
    if (!ctx) {
        for (int r = 0; r < world; r++) {
            const double kv = e[r].plan_kv_bytes > 0.0 && e[r].plan_kv_bytes <= e[r].plan_bytes
                ? e[r].plan_kv_bytes : 0.0;
            const double want = e[r].plan_bytes + extra_sess * kv;
            if (want > reserve) reserve = want;
        }
        return reserve;
    }
    unsigned best_ge = 0, best_lt = 0;
    for (int r = 0; r < world; r++) {
        if (e[r].plan_bytes <= 0.0 || !e[r].plan_ctx) continue;
        if (e[r].plan_ctx >= ctx) {
            if (!best_ge || e[r].plan_ctx < best_ge) best_ge = e[r].plan_ctx;
        } else {
            if (e[r].plan_ctx > best_lt) best_lt = e[r].plan_ctx;
        }
    }
    const unsigned chosen_ctx = best_ge ? best_ge : best_lt;
    if (!chosen_ctx) return reserve;
    for (int r = 0; r < world; r++) {
        if (e[r].plan_bytes <= 0.0 || !e[r].plan_ctx || e[r].plan_ctx > chosen_ctx) continue;
        const double kv = e[r].plan_kv_bytes > 0.0 && e[r].plan_kv_bytes <= e[r].plan_bytes
            ? e[r].plan_kv_bytes : 0.0;
        double scale = 1.0;
        if (e[r].plan_ctx == chosen_ctx && ctx > e[r].plan_ctx)
            scale = tp_plan_kv_scale(g, e[r].plan_ctx, ctx);
        const double want = e[r].plan_bytes + kv * (scale - 1.0) + extra_sess * kv * scale;
        if (want > reserve) reserve = want;
    }
    return reserve;
}

typedef struct {
    bool on;
    uint32_t layers, lead_dense, embd, head, head_kv, head_dim;
    uint32_t ff_dense, ff_shared, ff_exp, expert_used, swa, global_period, vocab;
    uint32_t ctx, cap;
    bool attn_split, ffn_split, vocab_split, worker_head;
    double expert_bytes, attn_bytes, ffn_dense_bytes, ffn_shared_bytes, head_bytes, replicated_bytes;
    double kv_full_bytes, ws_bytes, tp_bytes;
    double dspark_bytes, dspark_sess_bytes;
} tp_ergo_model;

static double tp_ergo_ceiling(double budget, double usable) {
    if (budget > 0.0 && usable > 0.0) return budget < usable ? budget : usable;
    return budget > 0.0 ? budget : usable;
}

static double tp_ergo_dspark_bytes(const char *dpath, uint32_t target_embd, uint32_t target_vocab,
                                   uint32_t target_layers, uint32_t ctx, uint32_t cap,
                                   double *sess_out) {
    if (sess_out) *sess_out = 0.0;
    if (!dpath || !dpath[0]) return 0.0;
    gguf_header dg;
    memset(&dg, 0, sizeof(dg));
    gguf_read_cached(dpath, &dg);
    if (!dg.readable || strcmp(dg.arch, "dspark") != 0 || dg.file_bytes == 0) return 0.0;
    const int64_t d_layers = tp_gguf_shape(&dg, "dspark.block_count");
    const int64_t d_embd = tp_gguf_shape(&dg, "dspark.embedding_length");
    const int64_t d_ff = tp_gguf_shape(&dg, "dspark.feed_forward_length");
    const int64_t d_head = tp_gguf_shape(&dg, "dspark.attention.head_count");
    const int64_t d_hkv = tp_gguf_shape(&dg, "dspark.attention.head_count_kv");
    const int64_t d_hd = tp_gguf_shape(&dg, "dspark.attention.key_length");
    const int64_t d_win = tp_gguf_shape(&dg, "dspark.attention.sliding_window");
    const int64_t d_block = tp_gguf_shape(&dg, "dspark.block_size");
    const uint32_t d_targets = tp_gguf_shape_array_len(&dg, "dspark.target_layer_ids");
    int64_t d_mrank = tp_gguf_shape(&dg, "dspark.markov.rank");
    if (d_mrank <= 0) d_mrank = tp_gguf_shape(&dg, "dspark.markov_rank");
    const int64_t d_mask = tp_gguf_shape(&dg, "dspark.mask_token_id");
    if (d_layers < 1 || d_layers > 8 || d_targets < 1 || d_targets > 8 || d_block < 2 || d_block > 15 ||
        d_ff <= 0 || d_embd != (int64_t)target_embd ||
        tp_gguf_shape(&dg, "dspark.target_embedding_length") != (int64_t)target_embd ||
        tp_gguf_shape(&dg, "dspark.vocab_size") != (int64_t)target_vocab ||
        tp_gguf_shape(&dg, "dspark.target_layer_count") != (int64_t)target_layers ||
        d_head <= 0 || d_hkv <= 0 || (d_head % d_hkv) != 0 ||
        d_hd < 64 || d_hd > 1024 || (d_hd % 64) != 0 ||
        d_mrank < 4 || d_mrank > 512 || (d_mrank % 4) != 0 ||
        d_mask < 0 || d_mask >= (int64_t)target_vocab)
        return 0.0;
    const double F = 4.0, E = (double)d_embd, B = (double)d_block, FF = (double)d_ff, V = (double)target_vocab;
    const double kv = (double)d_hkv * (double)d_hd, attn = (double)d_head * (double)d_hd;
    const double win = d_win > 0 ? (double)d_win : 4096.0;
    const double ring = (double)ctx < win ? (double)ctx : win;
    const double n_partial = ceil(V / 64.0);
    const bool flash = d_hd == 64 || d_hd == 128;
    const double ring_elem = flash ? 2.0 : F;
    double sess = (double)cap * (double)d_targets * (double)target_embd * F + 2.0 * (double)d_layers * ring * kv * ring_elem;
    sess += 2.0 * (double)cap * E * F + 2.0 * (double)cap * kv * F + B * 4.0 + 2.0 * B * E * F;
    sess += 2.0 * B * attn * F + 2.0 * B * kv * F + B * E * F + 3.0 * B * FF * F;
    if (!flash) sess += B * (double)d_head * (ring + B) * F;
    sess += B * V * F + 4096.0 + n_partial * 2.0 * F + E * F;
    const double rows = cap < 8u ? (double)cap : 8.0;
    if (rows >= 2.0) sess += 8.0 * rows * V;
    if (sess_out) *sess_out = sess;
    return (double)dg.file_bytes + sess;
}

static bool tp_ergo_prepare(tp_ergo_model *em, const char *model, const gguf_header *g,
                            unsigned ctx, int world) {
    memset(em, 0, sizeof(*em));
    if (!g || strcmp(g->arch, "ergo") != 0 || g->expert_bytes == 0 || g->expert_count == 0 ||
        world < 2 || world > 8)
        return false;
    const int64_t embd = tp_gguf_shape(g, "ergo.embedding_length");
    const int64_t head = tp_gguf_shape(g, "ergo.attention.head_count");
    const int64_t hkv = tp_gguf_shape(g, "ergo.attention.head_count_kv");
    const int64_t hd = tp_gguf_shape(g, "ergo.attention.key_length");
    const int64_t ffd = tp_gguf_shape(g, "ergo.feed_forward_length");
    const int64_t ffs = tp_gguf_shape(g, "ergo.expert_shared_feed_forward_length");
    const int64_t ffe = tp_gguf_shape(g, "ergo.expert_feed_forward_length");
    const int64_t swa = tp_gguf_shape(g, "ergo.attention.sliding_window");
    int64_t gp = tp_gguf_shape(g, "ergo.attention.global_period");
    if (gp <= 0) gp = 4;
    int64_t ld = tp_gguf_shape(g, "ergo.leading_dense_block_count");
    if (ld <= 0) ld = 1;
    if (g->block_count == 0 || ld > (int64_t)g->block_count || embd <= 0 || head <= 0 || hkv <= 0 || hd <= 0 || ffd <= 0 ||
        ffs <= 0 || ffe <= 0 || swa <= 0 || g->token_count == 0 || g->expert_used_count == 0)
        return false;
    em->layers = g->block_count;
    em->lead_dense = (uint32_t)ld;
    em->embd = (uint32_t)embd;
    em->head = (uint32_t)head;
    em->head_kv = (uint32_t)hkv;
    em->head_dim = (uint32_t)hd;
    em->ff_dense = (uint32_t)ffd;
    em->ff_shared = (uint32_t)ffs;
    em->ff_exp = (uint32_t)ffe;
    em->expert_used = g->expert_used_count;
    em->swa = (uint32_t)swa;
    em->global_period = (uint32_t)gp;
    em->vocab = (uint32_t)g->token_count;

    unsigned reg_ctx = 0, prefill_chunk = 0;
    char dpath[MAX_PATH_LEN] = "";
    registry reg;
    if (registry_load(&reg, g_cfg.registry)) {
        const reg_entry *re = registry_get(&reg, model);
        if (re) {
            reg_ctx = (unsigned)atoi(registry_value(re, "ctx"));
            prefill_chunk = (unsigned)atoi(registry_value(re, "prefill_chunk"));
            if (engine_setting_on(registry_value(re, "dspark")) && registry_value(re, "mtp_model")[0])
                entry_file_path(registry_value(re, "mtp_model"), dpath, sizeof(dpath));
        }
        registry_free(&reg);
    }
    em->ctx = ctx ? ctx : (reg_ctx ? reg_ctx : (g->context_length && g->context_length < 131072u ? g->context_length : 131072u));
    if (em->ctx < 1u) em->ctx = 1u;
    em->cap = prefill_chunk ? prefill_chunk : 2048u;
    if (em->cap > 8192u) em->cap = 8192u;
    if (em->cap > em->ctx) em->cap = em->ctx;
    if (em->cap < 1u) em->cap = 1u;

    em->attn_split = tp_entry_env_switch(model, "DS4_ERGO_TP_ATTN_SPLIT") != 0 && (uint32_t)world <= em->head_kv;
    em->ffn_split = tp_entry_env_switch(model, "DS4_ERGO_TP_FFN_SPLIT") != 0 &&
        em->ff_dense >= (uint32_t)world && em->ff_shared >= (uint32_t)world;
    em->vocab_split = tp_entry_env_switch(model, "DS4_ERGO_TP_VOCAB_SPLIT") > 0;
    em->worker_head = tp_entry_env_switch(model, "DS4_TP_WORKER_HEAD") > 0;

    const double E = (double)em->embd, D = (double)em->head_dim;
    const double H = (double)em->head, HK = (double)em->head_kv;
    const double resident = g->resident_bytes ? (double)g->resident_bytes : (double)g->file_bytes;
    em->expert_bytes = (double)g->expert_bytes;
    em->attn_bytes = (double)em->layers * E * (2.0 * H + 2.0 * HK) * D * 2.0;
    em->ffn_dense_bytes = (double)em->lead_dense * 2.0 * E * (double)em->ff_dense * 2.0;
    em->ffn_shared_bytes = (double)(em->layers - em->lead_dense) * 2.0 * E * (double)em->ff_shared * 2.0;
    if (g->ergo_attn_bytes && g->ergo_ffn_dense_bytes && g->ergo_ffn_shared_bytes) {
        em->attn_bytes = (double)g->ergo_attn_bytes;
        em->ffn_dense_bytes = (double)g->ergo_ffn_dense_bytes;
        em->ffn_shared_bytes = (double)g->ergo_ffn_shared_bytes;
    }
    em->head_bytes = E * (double)em->vocab * 2.0;
    const double accounted = em->expert_bytes + em->attn_bytes + em->ffn_dense_bytes +
        em->ffn_shared_bytes + em->head_bytes;
    em->replicated_bytes = resident > accounted ? resident - accounted : 0.0;

    double kv_full = 0.0;
    for (uint32_t il = 0; il < em->layers; il++) {
        const bool sliding = (il + 1u) % em->global_period != 0u;
        const double lcap = sliding && (double)em->swa + (double)em->cap < (double)em->ctx
            ? (double)em->swa + (double)em->cap : (double)em->ctx;
        kv_full += 4.0 * HK * D * lcap;
    }
    em->kv_full_bytes = kv_full;
    double maxmid = (double)em->ff_dense;
    if ((double)em->ff_shared > maxmid) maxmid = (double)em->ff_shared;
    if ((double)em->ff_exp > maxmid) maxmid = (double)em->ff_exp;
    const double ws_floats = 6.0 * E + 3.0 * H * D + 2.0 * HK * D + maxmid +
        (double)em->expert_used * E + 4.0 * (double)em->expert_used + (double)g->expert_count + D;
    em->ws_bytes = (double)em->cap * ws_floats * 4.0 + (double)em->vocab * 4.0;
    const uint64_t ffn_row = em->ffn_split ? 2ull * (uint64_t)em->embd * sizeof(float) : 0u;
    const double slab = (double)ds4_tp_slab_layout_bytes(em->layers, em->embd, ffn_row, (uint32_t)(world - 1)) +
        (double)em->embd * sizeof(float);
    const double bounce_one = (em->ffn_split ? 2.0 : 1.0) * (double)em->cap * E * 4.0;
    em->tp_bytes = slab + (world > 2 ? (double)world : 2.0) * bounce_one;
    em->dspark_bytes = tp_ergo_dspark_bytes(dpath, em->embd, em->vocab, em->layers, em->ctx, em->cap,
                                            &em->dspark_sess_bytes);
    em->on = true;
    return true;
}

static double tp_ergo_rank_bytes(const tp_ergo_model *em, int world, const uint32_t *exp_sh,
                                 const uint32_t *dense_sh, uint32_t n_exp, int r,
                                 double *weights_out, double *buffers_out) {
    const uint32_t *dsh = dense_sh ? dense_sh : exp_sh;
    uint32_t kv0 = 0u, nkv = em->head_kv;
    if (em->attn_split)
        ds4_tp_dense_split_every_inline(dsh, (uint32_t)r, (uint32_t)world, em->head_kv, 1u, &kv0, &nkv);
    uint32_t dc0 = 0u, dnc = em->ff_dense, sc0 = 0u, snc = em->ff_shared;
    if (em->ffn_split) {
        ds4_tp_dense_split_every_inline(dsh, (uint32_t)r, (uint32_t)world, em->ff_dense,
                                        ds4_ergo_tp_ffn_align_inline(em->ff_dense, (uint32_t)world), &dc0, &dnc);
        ds4_tp_dense_split_every_inline(dsh, (uint32_t)r, (uint32_t)world, em->ff_shared,
                                        ds4_ergo_tp_ffn_align_inline(em->ff_shared, (uint32_t)world), &sc0, &snc);
    }
    uint32_t v0 = 0u, nv = em->vocab;
    if (em->vocab_split && r != 0 && !em->worker_head)
        ds4_tp_dense_range_inline(dense_sh, (uint32_t)r, (uint32_t)world, em->vocab, 32u, &v0, &nv);
    const double exp_frac = exp_sh ? (double)exp_sh[r] / (double)n_exp : 1.0 / (double)world;
    double weights = em->replicated_bytes + em->expert_bytes * exp_frac;
    weights += em->attn_split ? em->attn_bytes * (double)nkv / (double)em->head_kv : em->attn_bytes;
    weights += em->ffn_split
        ? em->ffn_dense_bytes * (double)dnc / (double)em->ff_dense +
          em->ffn_shared_bytes * (double)snc / (double)em->ff_shared
        : em->ffn_dense_bytes + em->ffn_shared_bytes;
    if (r == 0 || em->worker_head) weights += em->head_bytes;
    else if (em->vocab_split) weights += em->head_bytes * (double)nv / (double)em->vocab;
    const double kv_r = em->kv_full_bytes * (em->attn_split ? (double)nkv / (double)em->head_kv : 1.0);
    const double buffers = kv_r + em->ws_bytes + em->tp_bytes + (r == 0 ? em->dspark_bytes : 0.0);
    if (weights_out) *weights_out = weights;
    if (buffers_out) *buffers_out = buffers;
    return weights + buffers;
}

static double tp_ergo_further_session_bytes(const tp_ergo_model *em, int world, const uint32_t *exp_sh,
                                            const uint32_t *dense_sh, int r) {
    const uint32_t *dsh = dense_sh ? dense_sh : exp_sh;
    uint32_t kv0 = 0u, nkv = em->head_kv;
    if (em->attn_split)
        ds4_tp_dense_split_every_inline(dsh, (uint32_t)r, (uint32_t)world, em->head_kv, 1u, &kv0, &nkv);
    const double kv_r = em->kv_full_bytes * (em->attn_split ? (double)nkv / (double)em->head_kv : 1.0);
    const double bounce_one = (em->ffn_split ? 2.0 : 1.0) * (double)em->cap * (double)em->embd * 4.0;
    const double bounce = (world > 2 ? (double)world : 2.0) * bounce_one;
    return kv_r + (double)em->vocab * 4.0 + bounce + (r == 0 ? em->dspark_sess_bytes : 0.0);
}

static double tp_ergo_session_eff(const tp_ergo_model *em, const double budget[8], const double usable[8],
                                  int world, const uint32_t *exp_sh, const uint32_t *dense_sh,
                                  uint32_t n_exp, int r, int sessions, double reserve0_bytes) {
    const double lim = tp_ergo_ceiling(budget[r], usable[r]);
    if (!(lim > 0.0)) return (double)sessions;
    const double tot1 = tp_ergo_rank_bytes(em, world, exp_sh, dense_sh, n_exp, r, NULL, NULL);
    if (tot1 > lim) return 0.0;
    const double reserve = r == 0 ? reserve0_bytes : 0.0;
    if (tot1 + reserve >= lim) return 1.0;
    const double further = tp_ergo_further_session_bytes(em, world, exp_sh, dense_sh, r);
    if (!(further > 0.0)) return (double)sessions;
    const double eff = 1.0 + (lim - reserve - tot1) / further;
    return eff < (double)sessions ? eff : (double)sessions;
}

static int tp_ergo_min_sessions_fit(const tp_ergo_model *em, const double budget[8], const double usable[8],
                                    int world, const uint32_t *exp_sh, const uint32_t *dense_sh,
                                    uint32_t n_exp, int sessions) {
    int fit = sessions;
    for (int r = 0; r < world; r++) {
        const double eff = tp_ergo_session_eff(em, budget, usable, world, exp_sh, dense_sh, n_exp, r, sessions, 0.0);
        const int k = eff < 1.0 ? 0 : (int)floor(eff);
        if (k < fit) fit = k;
    }
    return fit;
}

static void tp_ergo_rebalance_sessions(const tp_ergo_model *em, const double budget[8], const double usable[8],
                                       int world, unsigned share[8], const uint32_t *dense_ptr,
                                       unsigned n, int sessions, double reserve0_bytes) {
    for (unsigned step = 0; step < n; step++) {
        int low = -1, cur_tied = 0;
        double cur_min = (double)sessions + 1.0;
        double eff_now[8];
        for (int r = 0; r < world; r++) {
            eff_now[r] = tp_ergo_session_eff(em, budget, usable, world, share, dense_ptr, n, r,
                                             sessions, reserve0_bytes);
            if (eff_now[r] < cur_min) {
                cur_min = eff_now[r];
                low = r;
            }
        }
        if (low < 0 || cur_min >= (double)sessions || share[low] <= 1u) break;
        for (int r = 0; r < world; r++)
            if (eff_now[r] <= cur_min + 1e-6) cur_tied++;
        const double tot0_before = reserve0_bytes > 0.0
            ? tp_ergo_rank_bytes(em, world, share, dense_ptr, n, 0, NULL, NULL) : 0.0;
        int best_to = -1, best_tied = cur_tied;
        double best_min = cur_min;
        double best_to_eff = -1.0;
        for (int r = 0; r < world; r++) {
            if (r == low) continue;
            share[low]--;
            share[r]++;
            bool safe = true;
            int cand_tied = 0;
            double cand_min = (double)sessions + 1.0;
            double eff_cand[8];
            for (int q = 0; q < world; q++) {
                const double lim_q = tp_ergo_ceiling(budget[q], usable[q]);
                const double tot_q = lim_q > 0.0
                    ? tp_ergo_rank_bytes(em, world, share, dense_ptr, n, q, NULL, NULL) : 0.0;
                if (lim_q > 0.0 && tot_q > lim_q) {
                    safe = false;
                    break;
                }
                if (q == 0 && reserve0_bytes > 0.0 && lim_q > 0.0 &&
                    tot_q + reserve0_bytes > lim_q && tot_q > tot0_before) {
                    safe = false;
                    break;
                }
                eff_cand[q] = tp_ergo_session_eff(em, budget, usable, world, share, dense_ptr, n, q,
                                                  sessions, reserve0_bytes);
                if (eff_cand[q] < cand_min) cand_min = eff_cand[q];
            }
            if (safe) {
                for (int q = 0; q < world; q++)
                    if (eff_cand[q] <= cand_min + 1e-6) cand_tied++;
            }
            share[r]--;
            share[low]++;
            if (!safe) continue;
            const bool improves = cand_min > best_min + 1e-6 ||
                (fabs(cand_min - best_min) <= 1e-6 &&
                 (cand_tied < best_tied ||
                  (cand_tied == best_tied && best_to >= 0 && eff_cand[r] > best_to_eff)));
            if (improves) {
                best_min = cand_min;
                best_tied = cand_tied;
                best_to_eff = eff_cand[r];
                best_to = r;
            }
        }
        if (best_to < 0) break;
        share[low]--;
        share[best_to]++;
    }
}

static void tp_format_u32_list(char *out, size_t cap, const uint32_t *vals, int count) {
    out[0] = '\0';
    for (int r = 0; r < count; r++) {
        const size_t at = strlen(out);
        snprintf(out + at, cap - at, "%s%u", r ? "," : "", vals[r]);
    }
}

static bool tp_ergo_resolve_shortfall(const tp_ergo_model *em, const double budget[8],
                                      const double usable[8], const double capx[8],
                                      const char name[][160], int world, unsigned n,
                                      int least, bool one_expert, bool every,
                                      uint32_t fit_share[DS4_TP_SHARE_SLOTS], tp_split *sp) {
    uint32_t share[DS4_TP_SHARE_SLOTS] = {0};
    const uint32_t even_u = (n + (unsigned)world - 1u) / (unsigned)world;
    if (one_expert) {
        share[least] = 1u;
        const uint32_t rem = n > 1u ? n - 1u : 0u;
        const uint32_t others = (uint32_t)(world - 1);
        const uint32_t base = others ? rem / others : 0u;
        uint32_t extra = others ? rem % others : 0u;
        for (int r = 0; r < world; r++) {
            if (r == least) continue;
            share[r] = base + (extra ? 1u : 0u);
            if (extra) extra--;
        }
    } else if (!every) {
        uint32_t sum_other = 0u;
        for (int r = 0; r < world; r++) {
            if (r == least) continue;
            const uint32_t c = capx[r] >= (double)n ? n - 1u
                : (capx[r] > 1.0 ? (uint32_t)capx[r] : 1u);
            share[r] = c;
            sum_other += c;
        }
        while (sum_other >= n) {
            int big = -1;
            for (int r = 0; r < world; r++) {
                if (r == least || share[r] <= 1u) continue;
                if (big < 0 || share[r] > share[big]) big = r;
            }
            if (big < 0) break;
            share[big]--;
            sum_other--;
        }
        share[least] = n > sum_other ? n - sum_other : 1u;
        for (unsigned step = 0; step < n; step++) {
            int over = -1;
            double worst_over = 0.0;
            for (int r = 0; r < world; r++) {
                if (r == least || share[r] <= 1u) continue;
                const double lim = tp_ergo_ceiling(budget[r], usable[r]);
                if (!(lim > 0.0)) continue;
                const double tot = tp_ergo_rank_bytes(em, world, share, NULL, n, r, NULL, NULL);
                if (tot > lim && tot - lim > worst_over) {
                    worst_over = tot - lim;
                    over = r;
                }
            }
            if (over < 0) break;
            share[over]--;
            share[least]++;
        }
        for (unsigned step = 0; step < n && share[least] > 1u; step++) {
            int best_to = -1;
            double best_hr = -1e30;
            for (int r = 0; r < world; r++) {
                if (r == least) continue;
                const double lim = tp_ergo_ceiling(budget[r], usable[r]);
                share[least]--;
                share[r]++;
                const double tot_to = tp_ergo_rank_bytes(em, world, share, NULL, n, r, NULL, NULL);
                bool safe = !(lim > 0.0) || tot_to <= lim;
                for (int q = 0; safe && q < world; q++) {
                    if (q == least || q == r) continue;
                    const double lim_q = tp_ergo_ceiling(budget[q], usable[q]);
                    if (lim_q > 0.0 && tp_ergo_rank_bytes(em, world, share, NULL, n, q, NULL, NULL) > lim_q)
                        safe = false;
                }
                share[r]--;
                share[least]++;
                const double hr = lim > 0.0 ? lim - tot_to : 1e20;
                if (safe && hr > best_hr) {
                    best_hr = hr;
                    best_to = r;
                }
            }
            if (best_to < 0) break;
            share[least]--;
            share[best_to]++;
        }
        bool all_fit = true;
        for (int r = 0; r < world; r++) {
            const double lim = tp_ergo_ceiling(budget[r], usable[r]);
            if (lim > 0.0 && tp_ergo_rank_bytes(em, world, share, NULL, n, r, NULL, NULL) > lim) {
                all_fit = false;
                break;
            }
        }
        if (all_fit) {
            for (int r = 0; r < world; r++) fit_share[r] = share[r];
            return true;
        }
        uint32_t max_other = 0u;
        for (int r = 0; r < world; r++)
            if (r != least && share[r] > max_other) max_other = share[r];
        if (share[least] > even_u || (share[least] == even_u && max_other < even_u)) every = true;
    }
    if (every) {
        share[least] = even_u;
        const uint32_t rem = n > even_u ? n - even_u : 0u;
        const uint32_t others = (uint32_t)(world - 1);
        const uint32_t base = others ? rem / others : 0u;
        uint32_t extra = others ? rem % others : 0u;
        for (int r = 0; r < world; r++) {
            if (r == least) continue;
            share[r] = base + (extra ? 1u : 0u);
            if (extra) extra--;
        }
        bool all_fit = true;
        for (int r = 0; r < world; r++) {
            const double lim = tp_ergo_ceiling(budget[r], usable[r]);
            if (lim > 0.0 && tp_ergo_rank_bytes(em, world, share, NULL, n, r, NULL, NULL) > lim) {
                all_fit = false;
                break;
            }
        }
        if (all_fit) {
            for (int r = 0; r < world; r++) fit_share[r] = share[r];
            return true;
        }
    }
    int report = least;
    double wr = 0.0, br = 0.0;
    const double least_lim = tp_ergo_ceiling(budget[least], usable[least]);
    const double least_tot = tp_ergo_rank_bytes(em, world, share, NULL, n, least, &wr, &br);
    double worst_over = (least_lim > 0.0 && least_tot > least_lim) ? least_tot - least_lim : 0.0;
    if (every || worst_over <= 0.0) {
        for (int r = 0; r < world; r++) {
            const double lim_r = tp_ergo_ceiling(budget[r], usable[r]);
            if (!(lim_r > 0.0)) continue;
            double wr_r = 0.0, br_r = 0.0;
            const double tot_r = tp_ergo_rank_bytes(em, world, share, NULL, n, r, &wr_r, &br_r);
            if (tot_r > lim_r && tot_r - lim_r > worst_over) {
                worst_over = tot_r - lim_r;
                report = r;
                wr = wr_r;
                br = br_r;
            }
        }
    }
    const double lim = tp_ergo_ceiling(budget[report], usable[report]);
    sp->short_seen = true;
    sp->short_every = every;
    sp->short_rank = report;
    sp->short_need = wr;
    sp->short_room = lim > br ? lim - br : 0.0;
    snprintf(sp->short_name, sizeof(sp->short_name), "%s", name[report]);
    tp_format_u32_list(sp->short_shares, sizeof(sp->short_shares), share, world);
    return false;
}

static bool tp_parse_u32_list(const char *s, int world, uint32_t *out) {
    if (!s || !s[0] || world < 1 || world > (int)DS4_TP_SHARE_SLOTS) return false;
    const char *p = s;
    uint64_t sum = 0;
    for (int r = 0; r < world; r++) {
        char *end = NULL;
        const long v = strtol(p, &end, 10);
        if (end == p || v < 0 || v > 1000000L) return false;
        out[r] = (uint32_t)v;
        sum += (uint64_t)out[r];
        if (r + 1 < world) {
            if (*end != ',') return false;
            p = end + 1;
        } else if (*end != '\0') {
            return false;
        }
    }
    return sum > 0;
}

static bool tp_ergo_check_pinned(const tp_ergo_model *em, const double budget[8],
                                 const double usable[8], const char name[][160],
                                 int world, unsigned n, const char *pinned_shares,
                                 const char *pinned_dense, tp_split *sp) {
    uint32_t pin[DS4_TP_SHARE_SLOTS] = {0}, pin_dense[DS4_TP_SHARE_SLOTS] = {0};
    if (!tp_parse_u32_list(pinned_shares, world, pin)) return false;
    const uint32_t *dense_ptr = tp_parse_u32_list(pinned_dense, world, pin_dense) ? pin_dense : NULL;
    uint64_t pin_sum = 0;
    for (int r = 0; r < world; r++) pin_sum += (uint64_t)pin[r];
    uint32_t eff[DS4_TP_SHARE_SLOTS] = {0};
    const uint32_t per = n / (uint32_t)world;
    for (int r = 0; r < world; r++)
        eff[r] = pin_sum == (uint64_t)n ? pin[r]
               : (r == world - 1 ? n - (uint32_t)r * per : per);
    const uint32_t *rank_dense = pin_sum == (uint64_t)n ? dense_ptr : (dense_ptr ? dense_ptr : pin);
    for (int r = 0; r < world; r++) {
        const double lim = tp_ergo_ceiling(budget[r], usable[r]);
        if (!(lim > 0.0)) continue;
        double wr = 0.0, br = 0.0;
        const double tot = tp_ergo_rank_bytes(em, world, eff, rank_dense, n, r, &wr, &br);
        if (tot > lim) {
            sp->sized = false;
            sp->short_seen = true;
            sp->short_every = false;
            sp->short_rank = r;
            sp->short_need = wr;
            sp->short_room = lim > br ? lim - br : 0.0;
            snprintf(sp->short_name, sizeof(sp->short_name), "%s", name[r]);
            snprintf(sp->short_shares, sizeof(sp->short_shares), "%s", pinned_shares);
            if (dense_ptr) snprintf(sp->short_dense, sizeof(sp->short_dense), "%s", pinned_dense);
            else sp->short_dense[0] = '\0';
            return true;
        }
    }
    for (int r = 0; r < world; r++) sp->cap[r] = (double)pin[r];
    sp->short_seen = false;
    return true;
}

static bool tp_balance_solve(const char *model, const gguf_header *g, uint64_t file_bytes,
                             unsigned ctx, const char hosts[][160], const int ports[], int world,
                             int sessions, int asked_sessions,
                             const char *pinned_shares, const char *pinned_dense,
                             tp_split *sp, bool log) {
    const int ergo_sessions = asked_sessions > sessions ? asked_sessions : sessions;
    memset(sp, 0, sizeof(*sp));
    sp->leader_alone_arch = tp_arch_decodes_on_leader(g);
    if (world < 2 || world > 8 || !model || !model[0]) return false;
    tp_balance_entry e[8];
    bool have[8];
    double budget[8], usable[8], ram_budget[8], hw_cores[8], hw_bw[8];
    double leader_kv_bytes = 0.0, leader_unwired_slack = 0.0;
    char name[8][160];
    int self_rank = -1;
    char *body = malloc(PEER_SUPERVISOR_BODY);
    if (!body) return false;
    for (int r = 0; r < world; r++) {
        const char *host = hosts[r];
        have[r] = false;
        budget[r] = usable[r] = ram_budget[r] = hw_cores[r] = hw_bw[r] = 0.0;
        memset(&e[r], 0, sizeof(e[r]));
        const bool self = !host[0] || (ports[r] == g_cfg.port && host_is_local(host));
        if (self && self_rank < 0) self_rank = r;
        if (self) {
            snprintf(name[r], sizeof(name[r]), "this machine");
            pthread_mutex_lock(&g_tp_balance_mu);
            tp_balance_load();
            for (int i = 0; i < g_tp_balance_count && !have[r]; i++)
                if (!strcmp(g_tp_balance[i].model, model)) { e[r] = g_tp_balance[i]; have[r] = true; }
            pthread_mutex_unlock(&g_tp_balance_mu);
            tp_topo_apply_to_entry(&e[r], (unsigned)world);
            host_metrics m;
            host_read_cached(&m);
            uint64_t ceiling = 0, ram_ceiling = 0;
            memory_ceilings_bytes(&m, &ceiling, &ram_ceiling);
            budget[r] = (double)(ceiling ? ceiling : m.gpu_budget);
            ram_budget[r] = (double)(ram_ceiling ? ram_ceiling : (ceiling ? ceiling : m.usable));
            usable[r] = (double)(m.usable ? m.usable : m.physical);
            hw_cores[r] = (double)g_node.gpu_cores;
            hw_bw[r] = g_node.mem_bw_gbs;
            have[r] = have[r] && e[r].compute_us > 0.0;
            if (r == 0) {
                char kv[64] = "";
                engine_setting_copy("kv_mem_cache", kv, sizeof(kv));
                leader_kv_bytes = tp_size_bytes(kv);
                if (ceiling && ram_ceiling > ceiling)
                    leader_unwired_slack = (double)(ram_ceiling - ceiling);
            }
        } else {
            bool found = false;
            snprintf(name[r], sizeof(name[r]), "%s", host);
            if (ports[r] > 0 && peer_supervisor_read(host, ports[r], body))
                found = true;
            const bool ours = local_address_is_ours(host);
            pthread_mutex_lock(&g_peers_mu);
            for (int i = 0; i < g_peer_count; i++) {
                if (!peer_named_by(&g_peers[i], host, ours)) continue;
                if (!found) snprintf(body, PEER_SUPERVISOR_BODY, "%s", g_peers[i].supervisor);
                if (g_peers[i].name[0]) snprintf(name[r], sizeof(name[r]), "%s", g_peers[i].name);
                found = true;
                break;
            }
            pthread_mutex_unlock(&g_peers_mu);
            if (found) {
                const double served = tp_balance_number(body, "memoryUsableBytes");
                usable[r] = served > 0.0 ? served : tp_balance_number(body, "memoryPhysicalBytes");
                have[r] = tp_balance_from_body(body, model, &e[r], &budget[r]);
                tp_topo_apply_to_entry(&e[r], (unsigned)world);
                have[r] = have[r] && e[r].compute_us > 0.0;
                const double peer_ceil = tp_balance_number(body, "memoryCeilingBytes");
                const double peer_ram = tp_balance_number(body, "memoryRamCeilingBytes");
                ram_budget[r] = peer_ram > 0.0 ? peer_ram : (peer_ceil > 0.0 ? peer_ceil : usable[r]);
                double pcores = tp_balance_number(body, "gpuCores");
                double pbw = tp_balance_number(body, "memoryBandwidthGBs");
                char pchip[128] = "";
                (void)tp_balance_string(body, "chipId", pchip, sizeof(pchip));
                int est_c = 0;
                double est_bw = 0.0;
                chip_hw_estimate(pchip, pcores > 0.0 ? (int)lround(pcores) : 0, &est_c, &est_bw);
                hw_cores[r] = pcores > 0.0 ? pcores : (double)est_c;
                hw_bw[r] = pbw > 0.0 ? pbw : est_bw;
                if (r == 0) {
                    char kv[64] = "";
                    if (tp_balance_string(body, "kvMemCache", kv, sizeof(kv)))
                        leader_kv_bytes = tp_size_bytes(kv);
                    if (peer_ceil > 0.0 && peer_ram > peer_ceil)
                        leader_unwired_slack = peer_ram - peer_ceil;
                }
            }
        }
        if (have[r] && e[r].world != (unsigned)world) have[r] = false;
        if (e[r].pf_world != (unsigned)world) {
            e[r].pf_rows = 0.0;
            e[r].pf_compute_us = e[r].pf_attn_us = e[r].pf_ffn_us = 0.0;
            e[r].pf_share = e[r].prev_pf_share = 0;
        }
        if (!have[r] && !sp->unmeasured[0])
            snprintf(sp->unmeasured, sizeof(sp->unmeasured), "%s", name[r]);
    }
    free(body);
    int shared[8];
    for (int r = 0; r < world; r++) {
        int same = 0;
        const bool r_here = !hosts[r][0] || local_address_is_ours(hosts[r]);
        const int r_port = hosts[r][0] ? ports[r] : g_cfg.port;
        for (int q = 0; q < world; q++) {
            const bool q_here = !hosts[q][0] || local_address_is_ours(hosts[q]);
            const int q_port = hosts[q][0] ? ports[q] : g_cfg.port;
            if (r_port != q_port) continue;
            if ((r_here && q_here) || (!r_here && !q_here && strcmp(hosts[r], hosts[q]) == 0)) same++;
        }
        shared[r] = same;
        if (same > 1) {
            budget[r] /= same;
            ram_budget[r] /= same;
            usable[r] /= same;
        }
    }
    bool hetero_hw = false;
    {
        double lo_bw = 0.0, hi_bw = 0.0, lo_c = 0.0, hi_c = 0.0;
        bool all_hw = true;
        for (int r = 0; r < world; r++) {
            const double bw_r = hw_bw[r] / (shared[r] > 1 ? (double)shared[r] : 1.0);
            const double c_r = hw_cores[r] / (shared[r] > 1 ? (double)shared[r] : 1.0);
            if (!(bw_r > 0.0) || !(c_r > 0.0)) { all_hw = false; break; }
            if (r == 0 || bw_r < lo_bw) lo_bw = bw_r;
            if (r == 0 || bw_r > hi_bw) hi_bw = bw_r;
            if (r == 0 || c_r < lo_c) lo_c = c_r;
            if (r == 0 || c_r > hi_c) hi_c = c_r;
        }
        hetero_hw = all_hw && (hi_bw > lo_bw * 1.05 || hi_c > lo_c * 1.05);
    }
    if (leader_unwired_slack > 0.0) {
        if (shared[0] > 1) leader_unwired_slack /= (double)shared[0];
        if (leader_kv_bytes > leader_unwired_slack)
            leader_kv_bytes -= leader_unwired_slack;
        else
            leader_kv_bytes = 0.0;
    }
    if (tp_balance_regime_split_on()) {
        bool all_batch = true, all_single = true;
        for (int r = 0; r < world; r++) {
            if (!e[r].n || !tp_balance_regime_ready(&e[r].batch, (unsigned)world)) all_batch = false;
            if (!e[r].n || !tp_balance_regime_ready(&e[r].single, (unsigned)world)) all_single = false;
        }
        for (int r = 1; all_batch && r < world; r++)
            if (!tp_rows_pass_match(e[r].batch.rows_pass, e[0].batch.rows_pass)) all_batch = false;
        const bool use_batch = sessions > 1 && all_batch;
        const bool use_single = !use_batch && all_single;
        if (use_batch || use_single) {
            sp->unmeasured[0] = '\0';
            for (int r = 0; r < world; r++) {
                tp_balance_regime_apply(&e[r], use_batch ? &e[r].batch : &e[r].single);
                have[r] = true;
            }
        }
    }
    const bool follow_wanted = tp_follow_set(model) && tp_arch_moves_experts(g);
    const bool leader_wanted = sp->leader_alone_arch &&
        tp_decode_leader_wanted_sessions(model, hosts, world, sessions, false);
    unsigned at_share[8], at_pf[8];
    double at_dense[8], at_rows[8];
    bool ended = false, dense_ended = false;
    for (int r = 0; r < world; r++) {
        const bool end = e[r].end_world == (unsigned)world;
        at_share[r] = end && e[r].end_share ? e[r].end_share : e[r].share;
        at_pf[r] = end && e[r].end_pf_share ? e[r].end_pf_share : e[r].rows_experts;
        at_dense[r] = end && e[r].end_dense_frac > 0.0 ? e[r].end_dense_frac : e[r].dense_frac;
        at_rows[r] = end && e[r].end_rows_frac > 0.0 ? e[r].end_rows_frac : e[r].rows_frac;
        if (fabs(at_dense[r] - e[r].dense_frac) > 1e-6) dense_ended = true;
        if (at_share[r] != e[r].share || at_pf[r] != e[r].rows_experts || dense_ended ||
            fabs(at_rows[r] - e[r].rows_frac) * TP_ROWS_WEIGHTS >= 1.0) ended = true;
    }
    bool measured = true;
    for (int r = 0; r < world; r++)
        if (!have[r] || e[r].n != e[0].n || e[r].attn_us < 0.0 || e[r].ffn_us <= 0.0) {
            measured = false;
            if (!sp->unmeasured[0]) snprintf(sp->unmeasured, sizeof(sp->unmeasured), "%s", name[r]);
        }
    for (int r = 1; measured && r < world; r++)
        if (!tp_rows_pass_match(e[r].rows_pass, e[0].rows_pass)) {
            measured = false;
            if (!sp->unmeasured[0]) snprintf(sp->unmeasured, sizeof(sp->unmeasured), "%s", name[r]);
            if (log)
                log_line("tensor: saved balance runs have different batch sizes (%.1f vs %.1f rows/pass); waiting for a matched run",
                         e[0].rows_pass, e[r].rows_pass);
        }
    sp->measured = measured;
    const unsigned n = measured ? e[0].n : (g ? g->expert_count : 0);
    if (!n) return false;
    tp_ergo_model em;
    (void)tp_ergo_prepare(&em, model, g, ctx, world);
    double per_expert = 0.0, rest_bytes = 0.0;
    if (em.on) {
        per_expert = (em.expert_bytes +
                      (em.attn_split ? em.attn_bytes + em.kv_full_bytes : 0.0) +
                      (em.ffn_split ? em.ffn_dense_bytes + em.ffn_shared_bytes : 0.0)) / (double)n;
        rest_bytes = em.replicated_bytes +
                     (!em.attn_split ? em.attn_bytes : 0.0) +
                     (!em.ffn_split ? em.ffn_dense_bytes + em.ffn_shared_bytes : 0.0);
    } else if (g && g->expert_bytes > 0 && g->expert_count == n) {
        const double resident = g->resident_bytes ? (double)g->resident_bytes : (double)g->file_bytes;
        per_expert = (double)g->expert_bytes / n;
        rest_bytes = resident > (double)g->expert_bytes ? resident - (double)g->expert_bytes : 0.0;
    } else if (measured) {
        per_expert = (double)e[0].layers * e[0].bytes;
        const double experts = per_expert * n;
        const double whole = g && g->resident_bytes ? (double)g->resident_bytes : (double)file_bytes;
        rest_bytes = whole > experts ? whole - experts : 0.0;
    }
    if (per_expert <= 0.0) return false;
    {
        unsigned sum_at = 0;
        for (int r = 0; r < world; r++) sum_at += at_share[r];
        if (sum_at != n) {
            for (int r = 0; r < world; r++) at_share[r] = 0;
            ended = false;
        }
    }
    const double reserve = em.on ? TP_ROOM_RESERVE_BYTES : tp_plan_reserve_bytes(g, e, world, ctx, sessions);
    double capx[8], room[8];
    for (int r = 0; r < world; r++) {
        if (em.on) {
            const double lim = tp_ergo_ceiling(budget[r], usable[r]);
            const double head_r = (r == 0 || em.worker_head) ? em.head_bytes
                : (em.vocab_split ? em.head_bytes / (double)world : 0.0);
            const double fixed_w = rest_bytes + head_r;
            const double fixed_b = (!em.attn_split ? em.kv_full_bytes : 0.0) +
                em.ws_bytes + em.tp_bytes + (r == 0 ? em.dspark_bytes : 0.0);
            room[r] = lim - fixed_b - fixed_w;
            capx[r] = lim > 0.0 ? (room[r] > 0.0 ? floor(room[r] / per_expert) : 0.0) : (double)n;
            sp->cap[r] = capx[r];
            sp->room[r] = lim > 0.0 ? lim - fixed_b : 0.0;
            sp->rank_rest[r] = fixed_w;
        } else {
            room[r] = tp_room_bytes(budget[r], usable[r], reserve) - rest_bytes;
            capx[r] = room[r] > 0.0 ? floor(room[r] / per_expert) : 0.0;
            if (budget[r] <= 0.0 && usable[r] <= 0.0) capx[r] = (double)n;
            sp->cap[r] = capx[r];
            sp->room[r] = tp_room_bytes(budget[r], usable[r], reserve);
        }
        snprintf(sp->name[r], sizeof(sp->name[r]), "%s", name[r]);
    }
    tp_rows_home_plan(sp, model, g, world, n, room, per_expert);
    sp->sized = true;
    sp->world = world;
    sp->per_expert = per_expert;
    sp->rest_bytes = rest_bytes;
    if (em.on && pinned_shares && pinned_shares[0] &&
        tp_ergo_check_pinned(&em, budget, usable, name, world, n, pinned_shares, pinned_dense, sp))
        return !sp->short_seen;
    double sum_cap = 0.0;
    int least = 0;
    for (int r = 0; r < world; r++) {
        sum_cap += capx[r] < (double)n ? capx[r] : (double)n;
        if (capx[r] < capx[least]) least = r;
    }
    if (em.on && capx[least] >= 1.0 && sum_cap < (double)n && sum_cap + (double)world >= (double)n) {
        sum_cap = 0.0;
        least = 0;
        for (int r = 0; r < world; r++) {
            const double lim = tp_ergo_ceiling(budget[r], usable[r]);
            if (lim > 0.0 && room[r] > 0.0) capx[r] = ceil(room[r] / per_expert);
            sum_cap += capx[r] < (double)n ? capx[r] : (double)n;
            if (capx[r] < capx[least]) least = r;
        }
    }
    if (capx[least] < 1.0 || sum_cap < (double)n) {
        double other_cap = 0.0, max_other = 0.0;
        for (int r = 0; r < world; r++) {
            if (r == least) continue;
            const double c = capx[r] < (double)n ? capx[r] : (double)n;
            other_cap += c;
            if (c > max_other) max_other = c;
        }
        const double even_share = ceil((double)n / (double)world);
        const double rem = (double)n > other_cap ? (double)n - other_cap : 1.0;
        const bool one_expert = capx[least] < 1.0;
        const bool asymmetric = !one_expert &&
            (rem < even_share || (rem == even_share && max_other >= even_share));
        const bool every = !one_expert && !asymmetric;
        if (em.on) {
            uint32_t fit_share[DS4_TP_SHARE_SLOTS] = {0};
            if (tp_ergo_resolve_shortfall(&em, budget, usable, capx, name, world, n,
                                          least, one_expert, every, fit_share, sp)) {
                sum_cap = 0.0;
                for (int r = 0; r < world; r++) {
                    capx[r] = sp->cap[r] = (double)fit_share[r];
                    sum_cap += capx[r];
                }
            } else {
                if (log) {
                    char said[256];
                    tp_split_refusal(sp, said, sizeof(said));
                    log_line("tensor: %s", said);
                }
                return false;
            }
        } else {
            uint32_t short_sh[DS4_TP_SHARE_SLOTS] = {0};
            if (one_expert || every) {
                const uint32_t base_least = one_expert ? 1u : (uint32_t)even_share;
                short_sh[least] = base_least;
                const uint32_t rem_u = n > base_least ? n - base_least : 0u;
                const uint32_t others = (uint32_t)(world - 1);
                const uint32_t base = others ? rem_u / others : 0u;
                uint32_t extra = others ? rem_u % others : 0u;
                for (int r = 0; r < world; r++) {
                    if (r == least) continue;
                    short_sh[r] = base + (extra ? 1u : 0u);
                    if (extra) extra--;
                }
            } else {
                uint32_t sum_other = 0u;
                for (int r = 0; r < world; r++) {
                    if (r == least) continue;
                    const uint32_t c = capx[r] >= (double)n ? n - 1u
                        : (capx[r] > 1.0 ? (uint32_t)capx[r] : 1u);
                    short_sh[r] = c;
                    sum_other += c;
                }
                while (sum_other >= n) {
                    int big = -1;
                    for (int r = 0; r < world; r++) {
                        if (r == least || short_sh[r] <= 1u) continue;
                        if (big < 0 || short_sh[r] > short_sh[big]) big = r;
                    }
                    if (big < 0) break;
                    short_sh[big]--;
                    sum_other--;
                }
                short_sh[least] = n > sum_other ? n - sum_other : 1u;
            }
            sp->short_seen = true;
            sp->short_every = every;
            sp->short_rank = least;
            sp->short_need = rest_bytes + per_expert *
                (one_expert ? 1.0 : (every ? even_share : rem));
            sp->short_room = tp_room_bytes(budget[least], usable[least], reserve);
            snprintf(sp->short_name, sizeof(sp->short_name), "%s", name[least]);
            tp_format_u32_list(sp->short_shares, sizeof(sp->short_shares), short_sh, world);
            if (log) {
                char said[256];
                tp_split_refusal(sp, said, sizeof(said));
                log_line("tensor: %s", said);
            }
            return false;
        }
    }
    const bool windows_wanted = follow_wanted || (leader_wanted && capx[0] >= (double)n);
    unsigned rank0_max_cap = n;
    if (!leader_wanted && g && strcmp(g->arch, "deepseek41") == 0 && g->disk_only_bytes > 0 && room[0] > 0.0) {
        const double engram_one = 0.5 * (double)g->disk_only_bytes;
        if (room[0] > engram_one + per_expert) {
            const double keep = floor((room[0] - engram_one) / per_expert);
            if (keep >= 1.0 && keep < (double)n) rank0_max_cap = (unsigned)keep;
        }
    }
    double k[8], f[8];
    for (int r = 0; r < world; r++) {
        if (!measured) {
            k[r] = hetero_hw && hw_bw[r] > 0.0 ? (double)(shared[r] > 1 ? shared[r] : 1) / hw_bw[r] : 1.0;
            f[r] = 0.0;
            continue;
        }
        const double eff_topk = tp_balance_batch_scale_on()
            ? tp_expected_unique_experts(n, e[r].topk, e[r].rows_pass)
            : (double)e[r].topk;
        const double read_k = e[r].gbps > 0.0
            ? (double)e[r].layers * eff_topk / (double)n * e[r].bytes / (e[r].gbps * 1e3) : 0.0;
        double fit_k = 0.0;
        const bool one_line = e[r].rows_pass > 0.0 && e[r].prev_rows_pass > 0.0 &&
            fabs(e[r].rows_pass - e[r].prev_rows_pass) <=
                0.1 * (e[r].rows_pass > e[r].prev_rows_pass ? e[r].rows_pass : e[r].prev_rows_pass);
        if (one_line && e[r].prev_share && tp_shares_apart(e[r].share, e[r].prev_share, n) && e[r].prev_compute_us > 0.0)
            fit_k = (e[r].compute_us - e[r].prev_compute_us) /
                    ((double)e[r].share - (double)e[r].prev_share);
        k[r] = fit_k > 0.0 && (read_k <= 0.0 || (fit_k > 0.2 * read_k && fit_k < 5.0 * read_k))
            ? fit_k : read_k;
        if (k[r] <= 0.0) return false;
        f[r] = e[r].compute_us - (double)e[r].share * k[r];
        if (f[r] < 0.0) f[r] = 0.0;
        if (shared[r] > 1) {
            k[r] *= shared[r];
            f[r] *= shared[r];
        }
    }
    const bool halves = measured;
    bool attn_halves = halves;
    for (int r = 0; r < world; r++)
        if (e[r].attn_us <= 0.0) attn_halves = false;
    bool pf_rows = measured && !attn_halves;
    for (int r = 0; r < world && pf_rows; r++)
        if (e[r].pf_compute_us <= 0.0) pf_rows = false;
    if (pf_rows) {
        double want[8], total = 0.0;
        for (int r = 0; r < world; r++) {
            want[r] = 1.0 / e[r].pf_compute_us;
            total += want[r];
        }
        size_t used = 0;
        for (int r = 0; r < world && total > 0.0; r++) {
            long w = lround(64.0 * want[r] / total);
            if (w < 1) w = 1;
            used += (size_t)snprintf(sp->dense + used,
                                     used < sizeof(sp->dense) ? sizeof(sp->dense) - used : 0,
                                     "%s%ld", r ? "," : "", w);
        }
        if (log) log_line("tensor: dense row split from per-row prefill cost: %s", sp->dense);
    }
    if (attn_halves) {
        double fixed[8], per[8];
        bool fit = true;
        for (int r = 0; r < world; r++) {
            const double x1 = e[r].dense_frac > 0.0 ? e[r].dense_frac : 1.0 / world;
            const double x0 = e[r].prev_dense_frac > 0.0 ? e[r].prev_dense_frac : 1.0 / world;
            const bool one_pass = e[r].rows_pass > 0.0 && e[r].prev_rows_pass > 0.0 &&
                fabs(e[r].rows_pass - e[r].prev_rows_pass) <=
                    0.1 * (e[r].rows_pass > e[r].prev_rows_pass ? e[r].rows_pass : e[r].prev_rows_pass);
            per[r] = 0.0;
            if (one_pass && e[r].prev_attn_us > 0.0 && fabs(x1 - x0) > 1e-6)
                per[r] = (e[r].attn_us - e[r].prev_attn_us) / (x1 - x0);
            fixed[r] = e[r].attn_us - per[r] * x1;
            if (per[r] <= 0.0 || fixed[r] < 0.0 || per[r] * x1 > e[r].attn_us) fit = false;
        }
        double want[8], total = 0.0;
        if (fit) {
            double inv = 0.0, fp = 0.0;
            for (int r = 0; r < world; r++) { inv += 1.0 / per[r]; fp += fixed[r] / per[r]; }
            const double t = (1.0 + fp) / inv;
            for (int r = 0; r < world; r++) {
                want[r] = (t - fixed[r]) / per[r];
                if (want[r] < 1.0 / 64.0) want[r] = 1.0 / 64.0;
                total += want[r];
            }
        } else {
            for (int r = 0; r < world; r++) {
                const double frac = e[r].dense_frac > 0.0 ? e[r].dense_frac : 1.0 / world;
                want[r] = frac / e[r].attn_us;
                total += want[r];
            }
        }
        const double blk = e[0].attn_block;
        bool blk_known = blk > 0.0 && blk <= 0.5;
        for (int r = 1; r < world && blk_known; r++)
            if (fabs(e[r].attn_block - blk) > 1e-9) blk_known = false;
        const int blocks = blk_known ? (int)lround(1.0 / blk) : 0;
        if (blocks < world || blocks > 64) blk_known = false;
        const bool on_blocks = fit && blk_known;
        size_t used = 0;
        if (on_blocks) {
            int k[8];
            for (int r = 0; r < world; r++) k[r] = 1;
            for (int left = blocks - world; left > 0; left--) {
                int best = 0;
                double best_t = 0.0;
                for (int r = 0; r < world; r++) {
                    const double t = fixed[r] + per[r] * (double)(k[r] + 1) * blk;
                    if (r == 0 || t < best_t) { best = r; best_t = t; }
                }
                k[best]++;
            }
            for (int r = 0; r < world; r++)
                used += (size_t)snprintf(sp->dense + used,
                                         used < sizeof(sp->dense) ? sizeof(sp->dense) - used : 0,
                                         "%s%ld", r ? "," : "", lround(64.0 * (double)k[r] * blk));
            if (log)
                log_line("tensor: dense split %s in blocks of %d/64 (assigned to the faster attention fit)",
                         sp->dense, (int)lround(64.0 * blk));
        } else if (blk_known) {
            int k[8];
            for (int r = 0; r < world; r++) {
                k[r] = at_dense[r] > 0.0 ? (int)lround(at_dense[r] / blk) : blocks / world;
                if (k[r] < 1) k[r] = 1;
            }
            int ksum = 0;
            for (int r = 0; r < world; r++) ksum += k[r];
            while (ksum > blocks) {
                int most = 0;
                for (int r = 1; r < world; r++)
                    if (k[r] > k[most]) most = r;
                if (k[most] <= 1) break;
                k[most]--;
                ksum--;
            }
            while (ksum < blocks) {
                int few = 0;
                for (int r = 1; r < world; r++)
                    if (k[r] < k[few]) few = r;
                k[few]++;
                ksum++;
            }
            int slow = 0, fast = 0;
            bool prev_dense = false;
            for (int r = 0; r < world; r++) {
                if (e[r].attn_us > e[slow].attn_us) slow = r;
                if (e[r].attn_us < e[fast].attn_us) fast = r;
                if (e[r].prev_attn_us > 0.0) prev_dense = true;
            }
            const bool move = !prev_dense && !dense_ended && slow != fast && k[slow] > 1 &&
                e[slow].attn_us > e[fast].attn_us * (1.0 + TP_DENSE_MOVE_RATIO);
            if (move) {
                k[slow]--;
                k[fast]++;
            }
            for (int r = 0; r < world; r++)
                used += (size_t)snprintf(sp->dense + used,
                                         used < sizeof(sp->dense) ? sizeof(sp->dense) - used : 0,
                                         "%s%ld", r ? "," : "", lround(64.0 * (double)k[r] * blk));
            if (log)
                log_line("tensor: dense split %s in blocks of %d/64 (%s)", sp->dense,
                         (int)lround(64.0 * blk),
                         move ? "shifted one block to the faster attention side"
                              : prev_dense ? "kept previous blocks; no fit to adjust them"
                                           : "not enough data points yet");
        }
        for (int r = 0; r < world && total > 0.0 && !on_blocks && !blk_known; r++) {
            const double ran = at_dense[r] > 0.0 ? at_dense[r] : 1.0 / world;
            long w = lround(64.0 * 0.5 * (want[r] / total + ran));
            if (w < 1) w = 1;
            used += (size_t)snprintf(sp->dense + used,
                                     used < sizeof(sp->dense) ? sizeof(sp->dense) - used : 0,
                                     "%s%ld", r ? "," : "", w);
        }
    }
    if (halves) {
        for (int r = 0; r < world; r++) {
            f[r] = e[r].ffn_us - (double)e[r].share * k[r];
            if (f[r] < 0.0) f[r] = 0.0;
        }
    }
    if (!measured && hetero_hw) {
        double want_c[8], total_c = 0.0;
        for (int r = 0; r < world; r++) {
            want_c[r] = hw_cores[r] / (double)(shared[r] > 1 ? shared[r] : 1);
            total_c += want_c[r];
        }
        long w_c[8], given_c = 0;
        int most_c = 0;
        for (int r = 0; r < world; r++) {
            w_c[r] = total_c > 0.0 ? lround(64.0 * want_c[r] / total_c) : 64 / world;
            if (w_c[r] < 1) w_c[r] = 1;
            given_c += w_c[r];
            if (w_c[r] > w_c[most_c]) most_c = r;
        }
        w_c[most_c] += 64 - given_c;
        if (w_c[most_c] >= 1) {
            size_t du = 0;
            for (int r = 0; r < world; r++)
                du += (size_t)snprintf(sp->dense + du,
                                       du < sizeof(sp->dense) ? sizeof(sp->dense) - du : 0,
                                       "%s%ld", r ? "," : "", w_c[r]);
            snprintf(sp->pf_dense, sizeof(sp->pf_dense), "%s", sp->dense);
        }
    } else if (!measured) {
        bool even_fits = true;
        for (int r = 0; r < world; r++) {
            if (capx[r] < ceil((double)n / world)) even_fits = false;
            if (em.on && even_fits) {
                const double lim = tp_ergo_ceiling(budget[r], usable[r]);
                const double tot = lim > 0.0 ? tp_ergo_rank_bytes(&em, world, NULL, NULL, n, r, NULL, NULL) : 0.0;
                if (lim > 0.0 && tot > lim)
                    even_fits = false;
                else if (ergo_sessions > 1 &&
                         tp_ergo_session_eff(&em, budget, usable, world, NULL, NULL, n, r,
                                             ergo_sessions, leader_kv_bytes) < (double)ergo_sessions) {
                    for (int q = 0; q < world; q++) {
                        const double q_even = q == world - 1
                            ? (double)(n - (n / (unsigned)world) * (unsigned)(world - 1))
                            : (double)(n / (unsigned)world);
                        if (q != r && capx[q] > q_even) { even_fits = false; break; }
                    }
                } else if (r == 0 && leader_kv_bytes > 0.0 && lim > 0.0 && lim - tot < leader_kv_bytes) {
                    for (int q = 1; q < world; q++) {
                        const double q_even = q == world - 1
                            ? (double)(n - (n / (unsigned)world) * (unsigned)(world - 1))
                            : (double)(n / (unsigned)world);
                        if (capx[q] > q_even) { even_fits = false; break; }
                    }
                }
            }
        }
        if (even_fits) {
            if (log)
                log_line("tensor: no saved measurements for %s on %s; splitting experts evenly to measure",
                         sp->unmeasured, model);
            if (sp->rows_home) {
                tp_windows_whole(sp, world, n);
            } else if (windows_wanted) {
                unsigned even_share[8];
                for (int r = 0; r < world; r++)
                    even_share[r] = r == world - 1 ? n - (n / (unsigned)world) * (unsigned)(world - 1)
                                                   : n / (unsigned)world;
                tp_windows_plan(sp, world, n, even_share, NULL, capx, follow_wanted, rank0_max_cap);
                if (log && follow_wanted)
                    log_line("tensor: mapping expert windows %s so the split can rebalance live", sp->windows);
            }
            return false;
        }
    }
    double water_cap[8];
    for (int r = 0; r < world; r++) water_cap[r] = capx[r];
    if (em.on && leader_kv_bytes > 0.0) {
        const double lim0 = tp_ergo_ceiling(budget[0], usable[0]);
        if (lim0 > 0.0) {
            const double kv_room0 = room[0] - leader_kv_bytes;
            double kv_cap0 = kv_room0 > 0.0 ? floor(kv_room0 / per_expert) : 1.0;
            if (kv_cap0 < 1.0) kv_cap0 = 1.0;
            double other_cap = 0.0;
            for (int r = 1; r < world; r++)
                other_cap += capx[r] < (double)n ? capx[r] : (double)n;
            const double min_r0 = (double)n > other_cap ? (double)n - other_cap : 1.0;
            if (kv_cap0 < min_r0) kv_cap0 = min_r0;
            if (kv_cap0 < water_cap[0]) water_cap[0] = kv_cap0;
        }
    }
    double c[8], min_cap[8];
    bool held = false, pf_held = false, band = false;
    unsigned decode_step = tp_share_step(n, TP_DECODE_STEP_DIV);
    for (int r = 0; r < world; r++) min_cap[r] = 1.0;
    if (measured) tp_water_fill_box(world, (double)n, k, f, min_cap, water_cap, c);
    else tp_water_fill(world, (double)n, k, f, water_cap, c);
    bool pf_measured = measured;
    for (int r = 0; r < world; r++)
        if (e[r].pf_rows <= 0.0 || e[r].pf_ffn_us <= 0.0 || e[r].pf_attn_us < 0.0 ||
            !e[r].pf_share) pf_measured = false;
    bool pf_attn_any = false;
    for (int r = 0; r < world; r++)
        if (e[r].pf_attn_us > 0.0) pf_attn_any = true;
    if (!pf_attn_any) pf_measured = false;
    bool pf_table = false;
    double c_pf[8], kp[8];
    if (pf_measured) {
        double fp[8];
        for (int r = 0; r < world; r++) {
            double fit = 0.0;
            if (e[r].prev_pf_share && tp_shares_apart(e[r].pf_share, e[r].prev_pf_share, n) && e[r].prev_pf_compute_us > 0.0)
                fit = (e[r].pf_compute_us - e[r].prev_pf_compute_us) /
                      ((double)e[r].pf_share - (double)e[r].prev_pf_share);
            const double one = e[r].pf_ffn_us / (double)e[r].pf_share;
            kp[r] = fit > 0.0 && fit > 0.2 * one && fit < 5.0 * one ? fit : one;
            fp[r] = e[r].pf_compute_us - (double)e[r].pf_share * kp[r];
            if (fp[r] < 0.0) fp[r] = 0.0;
            if (kp[r] <= 0.0) pf_measured = false;
            if (shared[r] > 1) {
                kp[r] *= shared[r];
                fp[r] *= shared[r];
            }
        }
        if (pf_measured) {
            tp_water_fill(world, (double)n, kp, fp, water_cap, c_pf);
            for (int r = 0; r < world; r++)
                if (e[r].pf_share > 0)
                    c_pf[r] = tp_share_bounded(0.5 * (c_pf[r] + (double)e[r].pf_share), e[r].pf_share,
                                               tp_share_step(n, TP_PF_STEP_DIV), &pf_held);
            pf_table = true;
        }
    } else if (!measured && hetero_hw) {
        double fp_hw[8] = {0};
        for (int r = 0; r < world; r++)
            kp[r] = (double)(shared[r] > 1 ? shared[r] : 1) / hw_cores[r];
        tp_water_fill(world, (double)n, kp, fp_hw, water_cap, c_pf);
        pf_table = true;
    }
    if (measured) {
        double slow = 0.0, fast = 0.0;
        for (int r = 0; r < world; r++) {
            const double half = e[r].ffn_us * (shared[r] > 1 ? shared[r] : 1);
            if (r == 0 || half > slow) slow = half;
            if (r == 0 || half < fast) fast = half;
        }
        const double mean = 0.5 * (slow + fast);
        const double spread = mean > 0.0 ? (slow - fast) / mean : 0.0;
        band = spread < TP_DECODE_DEAD_BAND;
        const bool fast_jump = !band && spread >= TP_DECODE_JUMP_BAND && tp_balance_fast_jump_on();
        decode_step = tp_share_step(n, fast_jump ? TP_DECODE_JUMP_DIV : TP_DECODE_STEP_DIV);
        if (band) {
            for (int r = 0; r < world; r++)
                if (at_share[r]) c[r] = (double)at_share[r];
        } else if (fast_jump) {
            bool over_step = false;
            double lo_b[8], hi_b[8], sum_lo = 0.0, sum_hi = 0.0;
            for (int r = 0; r < world; r++) {
                if (at_share[r] && fabs(c[r] - (double)at_share[r]) > (double)decode_step + 1e-9)
                    over_step = true;
                lo_b[r] = at_share[r] ? fmax(1.0, (double)at_share[r] - (double)decode_step) : 1.0;
                hi_b[r] = at_share[r] ? fmin(water_cap[r], (double)at_share[r] + (double)decode_step)
                                      : water_cap[r];
                if (lo_b[r] > hi_b[r]) lo_b[r] = hi_b[r];
                sum_lo += lo_b[r];
                sum_hi += hi_b[r];
            }
            if (over_step && sum_lo <= (double)n && sum_hi >= (double)n) {
                tp_water_fill_box(world, (double)n, k, f, lo_b, hi_b, c);
                held = true;
            }
        } else {
            for (int r = 0; r < world; r++) {
                if (!at_share[r]) continue;
                c[r] = tp_share_bounded(0.5 * (c[r] + (double)at_share[r]), at_share[r],
                                        decode_step, &held);
            }
        }
    }
    unsigned share[8], sum = 0;
    for (int r = 0; r < world; r++) {
        double v = c[r] < 1.0 ? 1.0 : c[r];
        if (v > water_cap[r]) v = water_cap[r];
        share[r] = (unsigned)(v + 1e-9);
        if ((double)share[r] > water_cap[r]) share[r] = (unsigned)water_cap[r];
        sum += share[r];
    }
    while (sum != n) {
        int best = -1;
        for (int r = 0; r < world; r++) {
            if (sum < n && (double)share[r] + 1.0 > water_cap[r]) continue;
            if (sum > n && share[r] <= 1u) continue;
            if (best < 0 || (sum < n ? k[r] < k[best] : k[r] > k[best])) best = r;
        }
        if (best < 0) return false;
        if (sum < n) { share[best]++; sum++; } else { share[best]--; sum--; }
    }
    if (em.on) {
        uint32_t dsh[DS4_TP_SHARE_SLOTS] = {0};
        const uint32_t *dense_ptr = NULL;
        if (sp->dense[0]) {
            const char *p = sp->dense;
            int got = 0;
            while (*p && got < world) {
                char *end = NULL;
                const long v = strtol(p, &end, 10);
                if (end == p || v < 1) break;
                dsh[got++] = (uint32_t)v;
                p = *end == ',' ? end + 1 : end;
            }
            if (got == world) dense_ptr = dsh;
        }
        for (unsigned step = 0; step < n; step++) {
            int over = -1;
            double worst_over = 0.0;
            for (int r = 0; r < world; r++) {
                const double lim = tp_ergo_ceiling(budget[r], usable[r]);
                if (!(lim > 0.0)) continue;
                const double tot = tp_ergo_rank_bytes(&em, world, share, dense_ptr, n, r, NULL, NULL);
                if (tot > lim && tot - lim > worst_over) {
                    worst_over = tot - lim;
                    over = r;
                }
            }
            if (over < 0 || share[over] <= 1u) break;
            int best_to = -1;
            double best_hr = -1e30;
            for (int r = 0; r < world; r++) {
                if (r == over) continue;
                const double lim = tp_ergo_ceiling(budget[r], usable[r]);
                share[over]--;
                share[r]++;
                const double tot_to = tp_ergo_rank_bytes(&em, world, share, dense_ptr, n, r, NULL, NULL);
                share[r]--;
                share[over]++;
                const double hr = lim > 0.0 ? lim - tot_to : 1e20;
                if (hr >= 0.0 && hr > best_hr) {
                    best_hr = hr;
                    best_to = r;
                }
            }
            if (best_to < 0) break;
            share[over]--;
            share[best_to]++;
        }
        if (leader_kv_bytes > 0.0 && share[0] > 1u) {
            const double lim0 = tp_ergo_ceiling(budget[0], usable[0]);
            for (unsigned step = 0; lim0 > 0.0 && step < n && share[0] > 1u; step++) {
                const double tot0 = tp_ergo_rank_bytes(&em, world, share, dense_ptr, n, 0, NULL, NULL);
                if (lim0 - tot0 >= leader_kv_bytes) break;
                int best_to = -1;
                double best_hr = -1e30;
                for (int r = 1; r < world; r++) {
                    const double lim_r = tp_ergo_ceiling(budget[r], usable[r]);
                    share[0]--;
                    share[r]++;
                    const double tot_r = tp_ergo_rank_bytes(&em, world, share, dense_ptr, n, r, NULL, NULL);
                    const double tot0_after = tp_ergo_rank_bytes(&em, world, share, dense_ptr, n, 0, NULL, NULL);
                    bool safe = (!(lim_r > 0.0) || tot_r <= lim_r) && tot0_after <= lim0;
                    for (int q = 1; safe && q < world; q++) {
                        if (q == r) continue;
                        const double lim_q = tp_ergo_ceiling(budget[q], usable[q]);
                        if (lim_q > 0.0 && tp_ergo_rank_bytes(&em, world, share, dense_ptr, n, q, NULL, NULL) > lim_q)
                            safe = false;
                    }
                    share[r]--;
                    share[0]++;
                    const double hr = lim_r > 0.0 ? lim_r - tot_r : 1e20;
                    if (safe && hr > best_hr) {
                        best_hr = hr;
                        best_to = r;
                    }
                }
                if (best_to < 0) break;
                share[0]--;
                share[best_to]++;
            }
        }
        if (ergo_sessions > 1) {
            tp_ergo_rebalance_sessions(&em, budget, usable, world, share, dense_ptr, n, ergo_sessions, leader_kv_bytes);
            if (ergo_sessions > SESSIONS_BY_DEFAULT && leader_kv_bytes > 0.0) {
                unsigned phase_a[8];
                for (int r = 0; r < world; r++) phase_a[r] = share[r];
                const int fit_a = tp_ergo_min_sessions_fit(&em, budget, usable, world, share, dense_ptr, n, ergo_sessions);
                if (fit_a < ergo_sessions) {
                    tp_ergo_rebalance_sessions(&em, budget, usable, world, share, dense_ptr, n, ergo_sessions, 0.0);
                    const int fit_b = tp_ergo_min_sessions_fit(&em, budget, usable, world, share, dense_ptr, n, ergo_sessions);
                    if (fit_b <= fit_a) {
                        for (int r = 0; r < world; r++) share[r] = phase_a[r];
                    }
                }
            }
        }
        int still_over = -1, over_count = 0;
        double over_w = 0.0, over_b = 0.0, over_lim = 0.0;
        for (int r = 0; r < world; r++) {
            const double lim = tp_ergo_ceiling(budget[r], usable[r]);
            if (!(lim > 0.0)) continue;
            double wr = 0.0, br = 0.0;
            const double tot = tp_ergo_rank_bytes(&em, world, share, dense_ptr, n, r, &wr, &br);
            if (tot > lim) {
                over_count++;
                if (still_over < 0) {
                    still_over = r;
                    over_w = wr;
                    over_b = br;
                    over_lim = lim;
                }
            }
        }
        if (still_over >= 0) {
            const unsigned even_u = (n + (unsigned)world - 1u) / (unsigned)world;
            sp->short_seen = true;
            sp->short_every = over_count == world && share[still_over] >= even_u;
            sp->short_rank = still_over;
            sp->short_need = over_w;
            sp->short_room = over_lim > over_b ? over_lim - over_b : 0.0;
            snprintf(sp->short_name, sizeof(sp->short_name), "%s", name[still_over]);
            tp_format_u32_list(sp->short_shares, sizeof(sp->short_shares), share, world);
            if (dense_ptr) tp_format_u32_list(sp->short_dense, sizeof(sp->short_dense), dense_ptr, world);
            if (log) {
                char said[256];
                tp_split_refusal(sp, said, sizeof(said));
                log_line("tensor: %s", said);
            }
            return false;
        }
        const double exp_unit = em.expert_bytes / (double)n;
        for (int r = 0; r < world; r++) {
            const double lim = tp_ergo_ceiling(budget[r], usable[r]);
            if (!(lim > 0.0) || !(exp_unit > 0.0)) continue;
            const double tot = tp_ergo_rank_bytes(&em, world, share, dense_ptr, n, r, NULL, NULL);
            const double non_exp = tot - exp_unit * (double)share[r];
            double exact_cap = lim > non_exp ? floor((lim - non_exp) / exp_unit) : 0.0;
            if (exact_cap < (double)share[r]) exact_cap = (double)share[r];
            if (exact_cap > (double)n) exact_cap = (double)n;
            capx[r] = sp->cap[r] = exact_cap;
        }
        if (leader_kv_bytes > 0.0 && exp_unit > 0.0) {
            const double lim0 = tp_ergo_ceiling(budget[0], usable[0]);
            if (lim0 > 0.0) {
                const double tot0 = tp_ergo_rank_bytes(&em, world, share, dense_ptr, n, 0, NULL, NULL);
                const double non_exp0 = tot0 - exp_unit * (double)share[0];
                double kv_cap0 = lim0 - leader_kv_bytes > non_exp0
                    ? floor((lim0 - leader_kv_bytes - non_exp0) / exp_unit) : 1.0;
                if (kv_cap0 < (double)share[0]) kv_cap0 = (double)share[0];
                double other_cap = 0.0;
                for (int r = 1; r < world; r++)
                    other_cap += capx[r] < (double)n ? capx[r] : (double)n;
                const double min_r0 = (double)n > other_cap ? (double)n - other_cap : 1.0;
                if (kv_cap0 < min_r0) kv_cap0 = min_r0;
                water_cap[0] = kv_cap0 < capx[0] ? kv_cap0 : capx[0];
                for (int r = 1; r < world; r++) water_cap[r] = capx[r];
            }
        } else {
            for (int r = 0; r < world; r++) water_cap[r] = capx[r];
        }
    } else {
        for (int r = 0; r < world; r++) water_cap[r] = capx[r];
    }
    unsigned pf_share[8];
    if (pf_table) {
        unsigned pf_sum = 0;
        for (int r = 0; r < world; r++) {
            double v = c_pf[r] < 1.0 ? 1.0 : c_pf[r];
            if (v > water_cap[r]) v = water_cap[r];
            pf_share[r] = (unsigned)v;
            pf_sum += pf_share[r];
        }
        while (pf_sum != n) {
            int best = -1;
            for (int r = 0; r < world; r++) {
                if (pf_sum < n && (double)pf_share[r] + 1.0 > water_cap[r]) continue;
                if (pf_sum > n && pf_share[r] <= 1u) continue;
                if (best < 0 || (pf_sum < n ? kp[r] < kp[best] : kp[r] > kp[best])) best = r;
            }
            if (best < 0) { pf_table = false; break; }
            if (pf_sum < n) { pf_share[best]++; pf_sum++; } else { pf_share[best]--; pf_sum--; }
        }
    }
    char said_rows[512] = "", said_rows_pf[512] = "";
    bool rows_pf = false;
    bool rows_rule = !(g && strcmp(g->arch, "qwen4exp") == 0) && self_rank >= 0 && e[self_rank].rows_switch[0];
    if (rows_rule) {
        const int on = tp_entry_env_switch(model, e[self_rank].rows_switch);
        rows_rule = on < 0 ? e[self_rank].rows_default != 0 : on != 0;
    }
    for (int r = 0; r < world && rows_rule; r++)
        if (e[r].rows_world != (unsigned)world || !(e[r].rows_frac > 0.0) || !(e[r].rows_stage_ms > 0.0))
            rows_rule = false;
    if (rows_rule) {
        double per[8], fixed[8], cap64[8], c64[8];
        for (int r = 0; r < world; r++) {
            const double at = e[r].rows_handoff_ms + e[r].rows_stage_ms;
            const double moved = e[r].rows_frac - e[r].prev_rows_frac;
            const double one = e[r].rows_stage_ms / e[r].rows_frac;
            const bool two = tp_rows_same_class(e[r].rows_layers, e[r].prev_rows_layers) &&
                e[r].prev_rows_frac > 0.0 && lround(fabs(moved) * 64.0) >= TP_ROWS_FIT_MOVE_64THS;
            const double fit = two ? (at - e[r].prev_rows_handoff_ms - e[r].prev_rows_stage_ms) / moved : 0.0;
            const double slope = fit > TP_FIT_SLOPE_LOW * one && fit < TP_FIT_SLOPE_HIGH * one ? fit : one;
            per[r] = slope / 64.0;
            fixed[r] = at - slope * e[r].rows_frac;
            if (fixed[r] < 0.0) fixed[r] = 0.0;
            if (shared[r] > 1) {
                per[r] *= shared[r];
                fixed[r] *= shared[r];
            }
            cap64[r] = 64.0;
        }
        tp_water_fill(world, 64.0, per, fixed, cap64, c64);
        long w[8], floor_w[8], given = 0;
        int most = 0;
        unsigned tail_min = 0, rank_min = 0;
        for (int r = 0; r < world; r++) {
            w[r] = lround(0.5 * (c64[r] + 64.0 * at_rows[r]));
            if (w[r] < TP_ROWS_MIN_WEIGHT) w[r] = TP_ROWS_MIN_WEIGHT;
            given += w[r];
            if (w[r] > w[most]) most = r;
            if (e[r].rows_tail_min > tail_min) tail_min = e[r].rows_tail_min;
            if (e[r].rows_rank_min > rank_min) rank_min = e[r].rows_rank_min;
        }
        w[most] += 64 - given;
        const double rows_total = e[most].rows_total;
        const long rank_need = rows_total > 0.0 ? (long)ceil(64.0 * (double)rank_min / rows_total) : 0;
        const long tail_need = rows_total > 0.0 ? (long)ceil(64.0 * (double)tail_min / rows_total) : 0;
        for (int r = 0; r < world; r++) floor_w[r] = rank_need > TP_ROWS_MIN_WEIGHT ? rank_need : TP_ROWS_MIN_WEIGHT;
        if (tail_need > floor_w[most]) floor_w[most] = tail_need;
        for (;;) {
            int low = -1, from = -1;
            for (int r = 0; r < world; r++)
                if (w[r] < floor_w[r] && (low < 0 || floor_w[r] - w[r] > floor_w[low] - w[low])) low = r;
            if (low < 0) break;
            for (int r = 0; r < world; r++)
                if (r != low && w[r] > floor_w[r] && (from < 0 || w[r] - floor_w[r] > w[from] - floor_w[from])) from = r;
            if (from < 0) break;
            w[from]--;
            w[low]++;
        }
        bool rows_ok = true;
        for (int r = 0; r < world; r++)
            if (w[r] < floor_w[r]) rows_ok = false;
        if (rows_ok) {
            size_t ru = 0, su = 0;
            for (int r = 0; r < world; r++) {
                ru += (size_t)snprintf(sp->pf_rows + ru, ru < sizeof(sp->pf_rows) ? sizeof(sp->pf_rows) - ru : 0,
                                       "%s%ld", r ? "," : "", w[r]);
                su += (size_t)snprintf(said_rows + su, su < sizeof(said_rows) ? sizeof(said_rows) - su : 0,
                                       "%s%s %.1f ms before the hand-offs and %.1f ms of stages a layer at %.0f of "
                                       "64, waiting %.1f ms at the mix gate", r ? "; " : "", name[r],
                                       e[r].rows_handoff_ms, e[r].rows_stage_ms, 64.0 * e[r].rows_frac,
                                       e[r].rows_mix_wait_ms);
            }
        }
        bool experts = true;
        for (int r = 0; r < world; r++)
            if (!e[r].rows_experts || !(e[r].rows_expert_ms > 0.0) || !(e[r].rows_frac < 1.0)) experts = false;
        if (experts) {
            double kf[8], ff[8], cr[8];
            for (int r = 0; r < world; r++) {
                const double x = (double)e[r].rows_experts * (1.0 - e[r].rows_frac) * e[r].rows_total;
                const double px = (double)e[r].prev_rows_experts * (1.0 - e[r].prev_rows_frac) * e[r].prev_rows_total;
                const double one = e[r].rows_expert_ms / x;
                const unsigned apart = e[r].rows_experts > e[r].prev_rows_experts
                    ? e[r].rows_experts - e[r].prev_rows_experts : e[r].prev_rows_experts - e[r].rows_experts;
                const bool two = tp_rows_same_class(e[r].rows_layers, e[r].prev_rows_layers) && px > 0.0 &&
                    e[r].prev_rows_expert_ms > 0.0 && apart * TP_PF_FIT_APART_DIV >= n && fabs(x - px) > 0.0;
                const double fit = two ? (e[r].rows_expert_ms - e[r].prev_rows_expert_ms) / (x - px) : 0.0;
                const double slope = fit > TP_FIT_SLOPE_LOW * one && fit < TP_FIT_SLOPE_HIGH * one ? fit : one;
                const double frac_next = rows_ok ? (double)w[r] / 64.0 : e[r].rows_frac;
                kf[r] = slope * (1.0 - frac_next) * e[r].rows_total;
                ff[r] = e[r].rows_expert_ms - slope * x;
                if (ff[r] < 0.0) ff[r] = 0.0;
                if (shared[r] > 1) {
                    kf[r] *= shared[r];
                    ff[r] *= shared[r];
                }
            }
            tp_water_fill(world, (double)n, kf, ff, capx, cr);
            unsigned rs[8], rsum = 0;
            bool rows_held = false;
            for (int r = 0; r < world; r++) {
                double v = tp_share_bounded(0.5 * (cr[r] + (double)at_pf[r]), at_pf[r],
                                            tp_share_step(n, TP_PF_STEP_DIV), &rows_held);
                if (v < 1.0) v = 1.0;
                if (v > capx[r]) v = capx[r];
                rs[r] = (unsigned)v;
                rsum += rs[r];
            }
            while (rsum != n) {
                int best = -1;
                for (int r = 0; r < world; r++) {
                    if (rsum < n && (double)rs[r] + 1.0 > capx[r]) continue;
                    if (rsum > n && rs[r] <= 1u) continue;
                    if (best < 0 || (rsum < n ? kf[r] < kf[best] : kf[r] > kf[best])) best = r;
                }
                if (best < 0) break;
                if (rsum < n) { rs[best]++; rsum++; } else { rs[best]--; rsum--; }
            }
            if (rsum == n) {
                size_t su = 0;
                for (int r = 0; r < world; r++) {
                    pf_share[r] = rs[r];
                    su += (size_t)snprintf(said_rows_pf + su, su < sizeof(said_rows_pf) ? sizeof(said_rows_pf) - su : 0,
                                           "%s%s %.1f ms a layer at %u experts, waiting %.1f ms at the partial gate",
                                           r ? "; " : "", name[r], e[r].rows_expert_ms, e[r].rows_experts,
                                           e[r].rows_part_wait_ms);
                }
                pf_table = true;
                rows_pf = true;
                pf_held = rows_held;
            }
        }
    }
    bool pf_rank0_owns = false;
    if (!pf_table && !sp->rows_home && g && strcmp(g->arch, "qwen4exp") == 0 && 4u * share[0] >= 3u * n &&
        capx[0] >= (double)n) {
        for (int r = 0; r < world; r++) pf_share[r] = r == 0 ? n : 0u;
        pf_table = true;
        pf_rank0_owns = true;
        if (world == 2)
            snprintf(sp->dense, sizeof(sp->dense), "%u,%u", qwen_pf_owner_rows_of_64, 64u - qwen_pf_owner_rows_of_64);
    }
    if (pf_table) {
        bool differs = false;
        int over = -1;
        unsigned d0 = 0, p0 = 0;
        for (int r = 0; r < world; r++) {
            if (pf_share[r] != share[r]) differs = true;
            const unsigned lo = d0 < p0 ? d0 : p0;
            const unsigned hi = d0 + share[r] > p0 + pf_share[r] ? d0 + share[r] : p0 + pf_share[r];
            if ((double)(hi - lo) > capx[r] && over < 0) over = r;
            d0 += share[r];
            p0 += pf_share[r];
        }
        if (!differs) {
            pf_table = false;
        } else if (over >= 0) {
            pf_table = false;
            if (log)
                log_line("tensor: prefill keeps decode split (%s cannot map both ranges)",
                         name[over]);
        }
    }
    if (sp->rows_home) tp_windows_whole(sp, world, n);
    else if (windows_wanted) tp_windows_plan(sp, world, n, share, pf_table ? pf_share : NULL, capx, follow_wanted, rank0_max_cap);
    if (g && strcmp(g->arch, "deepseek41") == 0 && g->disk_only_bytes > 0) {
        bool ngram_ram = false;
        registry reg;
        if (registry_load(&reg, g_cfg.registry)) {
            const reg_entry *re = registry_get(&reg, model);
            ngram_ram = re && strcmp(registry_value(re, "ngram_tables"), "ram") == 0;
            registry_free(&reg);
        }
        if (ngram_ram) {
            const double t0 = 0.5 * (double)g->disk_only_bytes, t1 = t0;
            double eroom[8];
            for (int r = 0; r < world; r++) {
                const unsigned held_exp = sp->windowed ? sp->window_count[r] : share[r];
                const double base_w = rest_bytes + per_expert * (double)held_exp + reserve;
                const double rb = ram_budget[r] > 0.0 ? ram_budget[r] : (budget[r] > 0.0 ? budget[r] : usable[r]);
                eroom[r] = rb > base_w ? rb - base_w : 0.0;
            }
            int best_a = -1, best_b = -1;
            double best_min = -1.0, best_sum = -1.0;
            for (int a = 0; a < world; a++) {
                if (eroom[a] < t0) continue;
                for (int b = 0; b < world; b++) {
                    if (b == a || eroom[b] < t1) continue;
                    const double sa = eroom[a] - t0, sb = eroom[b] - t1;
                    const double mn = sa < sb ? sa : sb, sm = sa + sb;
                    if (best_a < 0 || mn > best_min + 1.0 || (fabs(mn - best_min) <= 1.0 && sm > best_sum + 1.0)) {
                        best_a = a; best_b = b; best_min = mn; best_sum = sm;
                    }
                }
            }
            if (best_a >= 0) {
                sp->engram_mask_set = true;
                sp->engram_mask[best_a] |= 1u;
                sp->engram_mask[best_b] |= 2u;
            } else {
                for (int a = 0; a < world; a++) {
                    if (eroom[a] >= t0 + t1 && (best_a < 0 || eroom[a] > eroom[best_a])) best_a = a;
                }
                if (best_a >= 0) {
                    sp->engram_mask_set = true;
                    sp->engram_mask[best_a] = 3u;
                }
            }
        }
    }
    size_t used = 0;
    char said[512] = "";
    size_t said_used = 0;
    for (int r = 0; r < world; r++) {
        used += (size_t)snprintf(sp->shares + used, used < sizeof(sp->shares) ? sizeof(sp->shares) - used : 0,
                                 "%s%u", r ? "," : "", share[r]);
        if (measured)
            said_used += (size_t)snprintf(said + said_used,
                                          said_used < sizeof(said) ? sizeof(said) - said_used : 0,
                                          "%s%s %.0f us a token at %u experts", r ? "; " : "",
                                          name[r], e[r].compute_us, e[r].share);
        else
            said_used += (size_t)snprintf(said + said_used,
                                          said_used < sizeof(said) ? sizeof(said) - said_used : 0,
                                          "%s%s holds %.0f", r ? "; " : "", name[r],
                                          capx[r] < (double)n ? capx[r] : (double)n);
    }
    if (pf_table && attn_halves && g &&
        (strcmp(g->arch, "glm5-next") == 0 || strcmp(g->arch, "glm-dsa") == 0)) {
        size_t du = 0;
        long given = 0, w[8];
        for (int r = 0; r < world; r++) {
            w[r] = lround(64.0 * (double)pf_share[r] / (double)n);
            if (w[r] < 1) w[r] = 1;
            given += w[r];
        }
        int most = 0;
        for (int r = 1; r < world; r++) if (w[r] > w[most]) most = r;
        w[most] += 64 - given;
        if (w[most] < 1) w[most] = 1;
        for (int r = 0; r < world; r++)
            du += (size_t)snprintf(sp->pf_dense + du, du < sizeof(sp->pf_dense) ? sizeof(sp->pf_dense) - du : 0,
                                   "%s%ld", r ? "," : "", w[r]);
    }
    char said_v41[256] = "";
    if (g && strcmp(g->arch, "deepseek41") == 0 && measured) {
        bool have = true;
        for (int r = 0; r < world && have; r++)
            if (!(e[r].pf_attn_us > 0.0) || !(e[r].pf_dense_frac > 0.0) || e[r].pf_world != (unsigned)world)
                have = false;
        const double block = e[0].attn_block > 0.0 ? e[0].attn_block : 0.125;
        const int blocks = (int)lround(1.0 / block);
        if (have && blocks >= world && blocks <= 64) {
            double want[8], total = 0.0;
            for (int r = 0; r < world; r++) {
                double cost = e[r].pf_attn_us / (e[r].pf_dense_frac * 64.0);
                if (shared[r] > 1) cost *= shared[r];
                want[r] = 1.0 / cost;
                total += want[r];
            }
            long gr[8], given = 0;
            for (int r = 0; r < world; r++) {
                gr[r] = lround((double)blocks * want[r] / total);
                if (gr[r] < 1) gr[r] = 1;
                given += gr[r];
            }
            int most = 0;
            for (int r = 1; r < world; r++) if (gr[r] > gr[most]) most = r;
            gr[most] += blocks - given;
            if (gr[most] >= 1) {
                size_t du = 0, su = 0;
                for (int r = 0; r < world; r++) {
                    du += (size_t)snprintf(sp->pf_dense + du, du < sizeof(sp->pf_dense) ? sizeof(sp->pf_dense) - du : 0,
                                           "%s%ld", r ? "," : "", gr[r] * (64 / blocks));
                    su += (size_t)snprintf(said_v41 + su, su < sizeof(said_v41) ? sizeof(said_v41) - su : 0,
                                           "%s%s %.3f us a head a row a layer at %.0f heads", r ? "; " : "", name[r],
                                           e[r].pf_attn_us / (e[r].pf_dense_frac * 64.0), e[r].pf_dense_frac * 64.0);
                }
            }
        }
    }
    char said_pf[512] = "";
    if (pf_table) {
        size_t pu = 0, su = 0;
        for (int r = 0; r < world; r++) {
            pu += (size_t)snprintf(sp->pf_shares + pu,
                                   pu < sizeof(sp->pf_shares) ? sizeof(sp->pf_shares) - pu : 0,
                                   "%s%u", r ? "," : "", pf_share[r]);
            su += (size_t)snprintf(said_pf + su, su < sizeof(said_pf) ? sizeof(said_pf) - su : 0,
                                   "%s%s %.1f us a row a layer at %u experts", r ? "; " : "",
                                   name[r], e[r].pf_compute_us, e[r].pf_share);
        }
    }
    if (log) {
        if (measured && sp->dense[0] && attn_halves)
            log_line("tensor: expert split %s of %u, dense split %s (by measured balance: %s)",
                     sp->shares, n, sp->dense, said);
        else if (measured)
            log_line("tensor: expert split %s of %u (by measured balance: %s)", sp->shares, n, said);
        else if (hetero_hw)
            log_line("tensor: expert split %s of %u, dense split %s (by hardware bandwidth and GPU cores; no measurements for %s on %s yet)",
                     sp->shares, n, sp->dense[0] ? sp->dense : "-", model, sp->unmeasured);
        else
            log_line("tensor: expert split %s of %u by free memory (no measurements for %s on %s yet: %s)",
                     sp->shares, n, sp->unmeasured, model, said);
        if (measured && ended) {
            char said_end[512] = "";
            size_t eu = 0;
            for (int r = 0; r < world; r++)
                eu += (size_t)snprintf(said_end + eu, eu < sizeof(said_end) ? sizeof(said_end) - eu : 0,
                                       "%s%s at %u experts and %.0f of 64 heads", r ? "; " : "", name[r],
                                       at_share[r], 64.0 * at_dense[r]);
            log_line("tensor: starting split from where the last run ended (%s)", said_end);
        }
        if (sp->windowed && follow_wanted)
            log_line("tensor: mapping expert windows %s so the split can rebalance live", sp->windows);
        if (band)
            log_line("tensor: keeping previous expert split (FFN times within %.0f%% of mean)",
                     TP_DECODE_DEAD_BAND * 100.0);
        if (held)
            log_line("tensor: shifted experts by at most %u per machine from last run",
                     decode_step);
        if (pf_held && pf_table && !pf_rank0_owns)
            log_line("tensor: shifted prefill experts by at most %u per machine from last run",
                     tp_share_step(n, TP_PF_STEP_DIV));
        if (pf_rank0_owns)
            log_line("tensor: prefill runs all experts on %s (decode holds %u/%u); other machines send their rows (%s), dense split %s",
                     name[0], share[0], n, sp->pf_shares, sp->dense);
        else if (pf_table && rows_pf)
            log_line("tensor: prefill expert split %s (by expert time vs rows: %s)",
                     sp->pf_shares, said_rows_pf);
        else if (pf_table && !said_v41[0])
            log_line("tensor: prefill expert split %s%s%s (by prefill cost: %s)",
                     sp->pf_shares, sp->pf_dense[0] ? ", dense split " : "",
                     sp->pf_dense[0] ? sp->pf_dense : "", said_pf);
        else if (pf_table)
            log_line("tensor: prefill expert split %s (by prefill cost: %s)",
                     sp->pf_shares, said_pf);
        if (said_v41[0])
            log_line("tensor: prefill splits V4.1 query heads %s (by per-head attention cost: %s)",
                     sp->pf_dense, said_v41);
        if (sp->pf_rows[0])
            log_line("tensor: prefill splits rows %s (by per-row cost: %s)",
                     sp->pf_rows, said_rows);
    }
    if (sp->pf_dense[0] && world >= 2 && g &&
        (strcmp(g->arch, "glm5-next") == 0 || strcmp(g->arch, "glm-dsa") == 0)) {
        bool kda_off = false;
        registry reg;
        if (registry_load(&reg, g_cfg.registry)) {
            const reg_entry *re = registry_get(&reg, model);
            kda_off = re && strcmp(registry_value(re, "tp_kda_split"), "0") == 0;
            registry_free(&reg);
        }
        if (!kda_off) {
            snprintf(sp->dense, sizeof(sp->dense), "%s", sp->pf_dense);
            if (log)
                log_line("tensor: using prefill dense split %s for decode (GLM-5.3 keeps KDA head split fixed during prefill)",
                         sp->pf_dense);
        }
    }
    return true;
}

bool tp_balance_plan(const char *model, const char *model_path, const placement *pl,
                            uint64_t file_bytes, unsigned ctx, tp_split *sp, bool log) {
    char hosts[8][160];
    int ports[8];
    const int world = 1 + pl->worker_count;
    memset(sp, 0, sizeof(*sp));
    if (world < 2 || world > 8) return false;
    hosts[0][0] = '\0';
    ports[0] = 0;
    for (int r = 1; r < world; r++) {
        snprintf(hosts[r], sizeof(hosts[r]), "%s", pl->workers[r - 1].host);
        ports[r] = pl->workers[r - 1].port;
    }
    gguf_header g;
    gguf_read_cached(model_path, &g);
    uint64_t bytes = file_bytes;
    if (!g.readable) (void)here_header(model, &g, &bytes);
    return tp_balance_solve(model, g.readable ? &g : NULL, bytes, ctx, hosts, ports, world,
                            tp_launch_sessions(model, pl), tp_asked_sessions(model, pl),
                            pl->tp_shares, pl->tp_dense, sp, log);
}

void payload_tensor_shares(buf *b, const char *query) {
    char model_raw[256] = "", model[160] = "", ranks[1024] = "";
    query_value(query, "model", model_raw, sizeof(model_raw));
    query_value(query, "ranks", ranks, sizeof(ranks));
    size_t j = 0;
    for (size_t i = 0; model_raw[i] && j + 1 < sizeof(model); i++) {
        if (model_raw[i] == '%' && isxdigit((unsigned char)model_raw[i + 1]) &&
            isxdigit((unsigned char)model_raw[i + 2])) {
            char hex[3] = { model_raw[i + 1], model_raw[i + 2], 0 };
            model[j++] = (char)strtol(hex, NULL, 16);
            i += 2;
        } else {
            model[j++] = model_raw[i] == '+' ? ' ' : model_raw[i];
        }
    }
    model[j] = '\0';
    char hosts[8][160];
    int ports[8], world = 0;
    for (char *save = NULL, *tok = strtok_r(ranks, ",", &save); tok && world < 8;
         tok = strtok_r(NULL, ",", &save)) {
        if (!strcmp(tok, "self")) { hosts[world][0] = '\0'; ports[world++] = 0; continue; }
        char *colon = strrchr(tok, ':');
        ports[world] = colon ? atoi(colon + 1) : 0;
        if (colon) *colon = '\0';
        snprintf(hosts[world], sizeof(hosts[world]), "%s", tok);
        world++;
    }
    uint64_t file_bytes = 0;
    unsigned ctx = 0;
    char ctx_raw[32] = "", sessions_raw[32] = "";
    query_value(query, "ctx", ctx_raw, sizeof(ctx_raw));
    query_value(query, "sessions", sessions_raw, sizeof(sessions_raw));
    if (ctx_raw[0]) ctx = (unsigned)strtoul(ctx_raw, NULL, 10);
    int sessions = sessions_raw[0] ? atoi(sessions_raw) : tp_launch_sessions(model, NULL);
    if (sessions < 1) sessions = 1;
    char path[MAX_PATH_LEN] = "";
    {
        registry reg;
        if (registry_load(&reg, g_cfg.registry)) {
            const reg_entry *e = model[0] ? registry_get(&reg, model) : NULL;
            struct stat st;
            if (e && !ctx) ctx = (unsigned)atoi(kv(e, "ctx"));
            if (e && kv(e, "model")[0]) entry_file_path(kv(e, "model"), path, sizeof(path));
            if (path[0] && stat(path, &st) == 0) file_bytes = (uint64_t)st.st_size;
            else path[0] = '\0';
            registry_free(&reg);
        }
    }
    gguf_header g;
    memset(&g, 0, sizeof(g));
    if (path[0]) gguf_read_cached(path, &g);
    if (!g.readable) (void)here_header(model, &g, &file_bytes);
    tp_split sp;
    memset(&sp, 0, sizeof(sp));
    const bool ok = world >= 2 &&
        tp_balance_solve(model, g.readable ? &g : NULL, file_bytes, ctx, hosts, ports, world,
                         sessions, sessions, NULL, NULL, &sp, false);
    buf_puts(b, "{\"measured\":");
    buf_puts(b, sp.measured ? "true" : "false");
    if (ok) {
        buf_puts(b, ",\"shares\":[");
        buf_puts(b, sp.shares);
        buf_puts(b, "]");
        if (sp.dense[0]) {
            buf_puts(b, ",\"denseShares\":[");
            buf_puts(b, sp.dense);
            buf_puts(b, "]");
        }
        if (sp.pf_shares[0]) {
            buf_puts(b, ",\"prefillShares\":[");
            buf_puts(b, sp.pf_shares);
            buf_puts(b, "]");
        }
        if (sp.pf_dense[0]) {
            buf_puts(b, ",\"prefillDenseShares\":[");
            buf_puts(b, sp.pf_dense);
            buf_puts(b, "]");
        }
        if (sp.pf_rows[0]) {
            buf_puts(b, ",\"prefillRowsShares\":[");
            buf_puts(b, sp.pf_rows);
            buf_puts(b, "]");
        }
    }
    if (sp.windowed && !sp.short_seen) {
        buf_printf(b, ",\"experts\":%u,\"windows\":[", sp.experts);
        for (int r = 0; r < sp.world; r++) buf_printf(b, "%s%u", r ? "," : "", sp.window_count[r]);
        buf_puts(b, "],\"windowStarts\":[");
        for (int r = 0; r < sp.world; r++) buf_printf(b, "%s%u", r ? "," : "", sp.window_first[r]);
        buf_puts(b, "]");
    }
    if (sp.rows_home_arch && sp.sized && !sp.short_seen)
        buf_printf(b, ",\"rowsHome\":%s", sp.rows_home ? "true" : "false");
    if (!sp.measured && sp.unmeasured[0]) {
        buf_puts(b, ",\"unmeasured\":");
        json_escape(b, sp.unmeasured);
    }
    if (sp.short_seen) {
        buf_printf(b, ",\"short\":{\"rank\":%d,\"every\":%s,\"needBytes\":%.0f,\"roomBytes\":%.0f",
                   sp.short_rank, sp.short_every ? "true" : "false", sp.short_need,
                   sp.short_room > 0.0 ? sp.short_room : 0.0);
        if (sp.short_shares[0]) {
            buf_puts(b, ",\"split\":[");
            buf_puts(b, sp.short_shares);
            buf_puts(b, "]");
        }
        if (sp.short_dense[0]) {
            buf_puts(b, ",\"dense\":[");
            buf_puts(b, sp.short_dense);
            buf_puts(b, "]");
        }
        buf_puts(b, "}");
    }
    buf_puts(b, "}");
}

bool plan_tensor_shares(void *ctx, const char *model, const char *ranks, double runCtx, int sessions, jb *out) {
    (void)ctx;
    buf q = {0};
    buf_puts(&q, "model=");
    for (const unsigned char *c = (const unsigned char *)model; *c; c++) {
        if (isalnum(*c) || *c == '-' || *c == '_' || *c == '.' || *c == '~') buf_putc_write(&q, (char)*c);
        else buf_printf(&q, "%%%02X", *c);
    }
    buf_puts(&q, "&ranks=");
    buf_puts(&q, ranks);
    if (runCtx > 0) buf_printf(&q, "&ctx=%.0f", runCtx);
    if (sessions > 1) buf_printf(&q, "&sessions=%d", sessions);
    buf b = {0};
    payload_tensor_shares(&b, q.ptr);
    buf_free(&q);
    const bool ok = b.ptr && b.ptr[0];
    if (ok) jb_puts(out, b.ptr);
    buf_free(&b);
    return ok;
}
