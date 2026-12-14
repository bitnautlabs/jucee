#ifndef SUP_TENSOR_H

#define SUP_TENSOR_H

#include "shared.h"

extern pthread_mutex_t g_tp_balance_mu;
extern double g_tp_run_dense_frac;
extern bool g_tp_run_shared_world;
extern bool g_tp_run_follow;
extern bool g_tp_run_named;
extern char g_stage_run_model[128];
extern unsigned g_stage_run_start[EXPECTED_WORKERS_MAX];
extern char g_stage_run_node[EXPECTED_WORKERS_MAX][64];
extern int g_stage_run_workers;

void tp_link_note(const engine_line *ev);
void tp_split_json(buf *b, const char *model);
void stage_rate_note(const engine_line *ev);
void stage_rate_json(buf *b, const char *model);
void payload_stage_rates(buf *b);
void tp_balance_note(const engine_line *ev);
bool tp_balance_run_share(const char *model, unsigned *count, unsigned *of);
void payload_tp_balance(buf *b);
int tp_launch_sessions(const char *model, const placement *pl);
bool tp_decode_leader_wanted(const char *model, const char hosts[][160], int world, bool log);
bool tp_decode_leader_wanted_sessions(const char *model, const char hosts[][160], int world, int sessions, bool log);
void tp_rows_home_say(const tp_split *sp, const char *model);
void tp_split_refusal(const tp_split *sp, char *out, size_t cap);
bool tp_pinned_short(tp_split *sp, const char *shares);
bool tp_balance_plan(const char *model, const char *model_path, const placement *pl,
                            uint64_t file_bytes, unsigned ctx, tp_split *sp, bool log);
void payload_tensor_shares(buf *b, const char *query);
bool plan_tensor_shares(void *ctx, const char *model, const char *ranks, double runCtx, int sessions, jb *out);

#endif
