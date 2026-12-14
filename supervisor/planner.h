#ifndef DS4_SUPERVISOR_PLANNER_H
#define DS4_SUPERVISOR_PLANNER_H

#include <stdbool.h>
#include "json.h"

enum { HY4_MAX_CONTEXT = 1048576 };
#define HY4_CONTEXT_REFUSAL "HY4-Flash supports a context of at most 1,048,576 tokens."
#define HY4_PER_ROW_TENSOR_REFUSAL "HY4-Flash's per-row experts option doesn't work in Tensor mode. Use Single or Pipeline, or turn it off in Model settings."

typedef struct {
    bool (*tensor_shares)(void *ctx, const char *model, const char *ranks, double runCtx, int sessions, jb *out);
    void *ctx;
    int self_port;
    const char *launch_cwd;
} planner_hooks;

char *planner_answer(const jv *request, const jv *world, const planner_hooks *hooks);

char *planner_stage_bytes(const jv *request);
enum { MUSE_RESTORE_LAYERS = 62 };
typedef struct { int first, last; } muse_restore_span;
bool planner_muse_restore_bytes(const jv *model, const jv *drafter, int ctx, bool coordinator,
                                const muse_restore_span *spans, int local_ranks, double bytes[2]);

typedef struct {
    bool known;
    double cost;
    double exact;
} planner_launch_budget;

typedef struct {
    bool refused;
    double requested_ctx;
    double best_fit_ctx;
    double need_bytes;
    double ceiling_bytes;
    double wired_bytes;
    double cost_bytes;
    double exact_bytes;
    double live_free_bytes;
    bool by_live_free;
    char message[512];
} planner_launch_guard;

void planner_format_ctx_k(double ctx, char *out, size_t cap);

bool planner_launch_stage_budget(const jv *world, const char *model_id, const char *layers, const char *role,
                                 double ctx, bool streamed, planner_launch_budget *out);

bool planner_launch_memory_guard(const jv *world, const char *model_id, const char *layers, const char *role,
                                 double ctx, double ceiling_bytes, double live_free_bytes,
                                 bool aggressive, double wired_bytes, planner_launch_guard *out);

void planner_engine_refused_sentence(const jv *world, const char *model_id, const char *layers, const char *role,
                                     double ctx, bool tensor, bool streamed,
                                     double need_gib, double allows_gib, char *out, size_t cap);

bool planner_streams_offered(const char *arch);
bool planner_pipeline_streams_offered(const char *arch);
const char *planner_catalog_arch_for_id(const char *id);

char *planner_kinds(const jv *world);

char *planner_setup_pick(const jv *world);

bool planner_decode_faster(const jv *record, const jv *than);
bool planner_bench_one_at_a_time(const jv *record);

#endif
