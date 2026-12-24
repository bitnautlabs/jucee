#ifndef DS4_SUPERVISOR_ENGINE_H
#define DS4_SUPERVISOR_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common.h"

typedef struct {
    bool helper_seen;
    double helper_ms, leader_ms;
    unsigned helper_layers, leader_layers;

    bool decode_batch_seen;
    bool decode_batch_ok;
    bool decode_batch_all_native;
    int decode_batch_count;
    unsigned decode_batch_tokens;
    double decode_batch_ms;
    bool session_batch_seen;
    unsigned session_batch_rows;
    unsigned session_batch_prefill_rows;
    bool session_turns_seen;
    char session_turns_why[160];

    bool resident_seen;
    double resident_gib;
    bool ctx_seen;
    int ctx_size;


    bool tp_transport_seen;
    char tp_transport[8];
    bool tp_device_seen;
    char tp_device[32];
    bool tp_link_seen;
    char tp_layer[24];
    double tp_gbps;
    bool tp_fallback_seen;
    char tp_fallback[256];
    bool tp_cable_seen;
    int tp_cable_rank, tp_cable_peer_rank;
    unsigned tp_cable_index;
    char tp_cable_device[32];
    char tp_cable_mine[64];
    char tp_cable_peer[64];
    bool tp_unused_seen;
    int tp_unused_rank, tp_unused_peer_rank;
    int tp_unused_index;
    unsigned tp_unused_found;
    char tp_unused_mine[64];
    char tp_unused_why[128];
    bool tp_cable_lost_seen;
    int tp_cable_lost_rank, tp_cable_lost_peer_rank;
    int tp_cable_lost_index;
    char tp_cable_lost_device[32];
    char tp_cable_lost_mine[64];
    char tp_cable_lost_why[128];
    bool tp_gates_seen;
    unsigned tp_gates_tokens, tp_gates_rank, tp_gates_world, tp_gates_count;
    double tp_gates_longest_ms, tp_gates_sum_ms, tp_gates_span_ms;
    unsigned tp_gates_layer, tp_gates_gate, tp_gates_bound_ms;

    bool tp_bal_bind_seen;
    unsigned tp_bal_rank, tp_bal_world, tp_bal_first, tp_bal_count, tp_bal_n;
    unsigned tp_bal_topk, tp_bal_layers;
    double tp_bal_bytes, tp_bal_gbps;
    unsigned tp_bal_pf_first, tp_bal_pf_count;
    unsigned tp_bal_attn_head0, tp_bal_attn_heads, tp_bal_attn_total, tp_bal_attn_block;
    unsigned tp_bal_pf_attn_head0, tp_bal_pf_attn_heads;
    bool tp_bal_compute_seen;
    int pipe_rate_count;
    unsigned pipe_rate_start[16];
    double pipe_rate_ms[16];
    double tp_bal_compute_us, tp_bal_tokens;
    double tp_bal_attn_us, tp_bal_ffn_us, tp_bal_rows_pass;
    bool tp_bal_pf_seen;
    double tp_bal_pf_compute_us, tp_bal_pf_attn_us, tp_bal_pf_ffn_us, tp_bal_pf_rows;
    bool tp_bal_rows_seen, tp_bal_rows_switch_seen, tp_bal_rows_default;
    char tp_bal_rows_switch[48];
    unsigned tp_bal_rows_own, tp_bal_rows_total, tp_bal_rows_tail_min, tp_bal_rows_rank_min, tp_bal_rows_layers;
    double tp_bal_rows_handoff_ms, tp_bal_rows_stage_ms, tp_bal_rows_expert_ms;
    double tp_bal_rows_mix_wait_ms, tp_bal_rows_part_wait_ms;
    unsigned tp_bal_map_first, tp_bal_map_count;
    bool tp_bal_rows_plan_seen;
    unsigned tp_bal_rows_plan_epoch;
    char tp_bal_rows_plan_weights[48], tp_bal_rows_plan_experts[128];
    bool tp_plan_seen;
    unsigned tp_plan_rank, tp_plan_world, tp_plan_epoch;
    char tp_plan_weights[48], tp_plan_experts[128];
    bool tp_move_seen;
    unsigned tp_move_rank, tp_move_world, tp_move_epoch;
    double tp_move_pass;
    char tp_move_experts[128], tp_move_heads[128];
    bool tp_win_seen;
    unsigned tp_win_rank, tp_win_world, tp_win_epoch, tp_win_passes;
    double tp_win_compute_us, tp_win_attn_us, tp_win_ffn_us, tp_win_rows_pass;
    char tp_win_experts[128], tp_win_heads[128];
    bool plan_seen;
    double plan_kv_gib, plan_buffers_gib;
    bool table_seen;
    char table_what[48];
    char table_read[16];
    double table_gib;
} engine_line;

extern const char engine_name[];

extern const char engine_server_program[];
extern const char engine_worker_program[];

int engine_child_environment(const char **names, const char **values, int cap);

typedef const char *(*engine_value_fn)(void *ctx, const char *key);

typedef struct {
    const char *model_path;
    const char *ctx;
    const char *port;
    const char *role;
    const char *layers;
    const char *listen;
    const char *coordinator;
    const char *transport;
    const char *helper;
    const char *tp_workers;
    const char *tp_rank;
    const char *tp_shares;
    const char *tp_dense;
    const char *tp_pf;
    const char *tp_pf_dense;
    const char *tp_pf_rows;
    const char *tp_windows;
    const char *tp_engram_mask;
    bool tp_follow;
    bool tp_decode_leader;
    bool tp_rows_home;
    bool tp_tcp_fallback;
    bool tensor;
    bool stream;
    bool stream_set;
    const char *arch;
    engine_value_fn model_value;
    void *model_ctx;
    engine_value_fn machine_value;
    void *machine_ctx;
    int sessions_cap;
    int sessions_asked;
    const char *ngram_tables;
    const char *kv_mem_cache_fallback;
    uint64_t memory_ceiling_bytes;
    uint64_t kv_memory_ceiling_bytes;
    const char *restore_cache;
    const char *restore_draft;
    bool restore_check;
    bool beside;
    bool batch_log;
    bool quiet;
    bool vision;
    char vision_why[192];
} engine_launch;

bool engine_uses_worker_program(const engine_launch *l);
enum {
    ENGINE_COMPANION_VISION_SLOT,
    ENGINE_COMPANION_DRAFTER_SLOT,
    ENGINE_COMPANION_PREFILL_SLOT,
    ENGINE_COMPANION_COUNT,
    ENGINE_COMPANION_VISION = 1u << ENGINE_COMPANION_VISION_SLOT,
    ENGINE_COMPANION_DRAFTER = 1u << ENGINE_COMPANION_DRAFTER_SLOT,
    ENGINE_COMPANION_PREFILL = 1u << ENGINE_COMPANION_PREFILL_SLOT,
    ENGINE_COMPANION_ALL = (1u << ENGINE_COMPANION_COUNT) - 1u,
};
unsigned engine_companion_files(const engine_launch *l, const char *drafter);
bool engine_opens_companion(unsigned files, const char *key);
bool engine_streams_from_ssd(const engine_launch *l);
bool engine_streams(const engine_launch *l);
bool engine_streamed_drafters(const engine_launch *l);
bool engine_uses_companion(const engine_launch *l, const char *key, const char *path);

bool engine_takes_setting(const char *key);
extern const char engine_follow_setting[];
extern const char engine_decode_leader_setting[];
extern const char engine_rows_home_setting[];
bool engine_setting_on(const char *v);
bool engine_names_dspark_file(const char *path);
bool engine_names_dflash_file(const char *path);
const char *engine_dflash_tag(const char *arch);
bool engine_dflash_file_fits(const char *path, const char *arch);
enum { ENGINE_LAUNCH_ENV_CAP = 32, ENGINE_LAUNCH_ENV_BYTES = 2048 };
bool engine_hy4_per_row_experts(const char *extra);
int engine_launch_environment(const engine_launch *l, char *buf, size_t buf_cap,
                              const char **names, const char **values, int cap);
bool engine_batch_log_quiet(const engine_launch *l);

void engine_command_line(argv_list *cmd, engine_launch *l);
void engine_settings_given(const argv_list *cmd, char *out, size_t cap);
const char *engine_recommended_sampling(const char *arch, const char *key);

#endif
