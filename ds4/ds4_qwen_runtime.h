#ifndef DS4_QWEN_RUNTIME_H
#define DS4_QWEN_RUNTIME_H

#include <stdint.h>

typedef struct ds4_qwen_runtime ds4_qwen_runtime;

typedef int (*ds4_qwen_cancel_fn)(void *opaque);

typedef struct {
    uint32_t prefill_chunk;
    uint32_t context_capacity;
    uint32_t context_limit;
    uint32_t stable_tokens;
    ds4_qwen_cancel_fn cancelled;
    void *cancel_opaque;
} ds4_qwen_runtime_options;

typedef struct {
    float *importance;
    uint32_t prompt_tokens;
    int *lookahead_ids;
    uint32_t n_lookahead;
    double prefill_seconds;
    double lookahead_seconds;
    uint32_t reused_tokens;
    uint64_t mapped_weight_bytes;
    uint64_t kv_bytes;
    uint64_t recurrent_bytes;
    uint64_t workspace_bytes;
} ds4_qwen_score_result;

enum {
    DS4_QWEN_RUN_OK = 0,
    DS4_QWEN_RUN_ERROR = 1,
    DS4_QWEN_RUN_CANCELLED = 2,
    DS4_QWEN_RUN_CONTEXT = 3,
};

ds4_qwen_runtime *ds4_qwen_runtime_open(
    const char *model_path, const ds4_qwen_runtime_options *options);
void ds4_qwen_runtime_close(ds4_qwen_runtime *runtime);

int ds4_qwen_runtime_score(ds4_qwen_runtime *runtime,
                           const int *prompt_ids,
                           uint32_t prompt_tokens,
                           uint32_t lookahead,
                           ds4_qwen_score_result *result);

int ds4_qwen_runtime_score_stable(ds4_qwen_runtime *runtime,
                                  const int *prompt_ids,
                                  uint32_t prompt_tokens,
                                  uint32_t lookahead,
                                  uint32_t stable_tokens,
                                  ds4_qwen_score_result *result);

void ds4_qwen_runtime_set_cancel(ds4_qwen_runtime *runtime,
                                 ds4_qwen_cancel_fn cancelled,
                                 void *cancel_opaque);

void ds4_qwen_runtime_invalidate_prefix(ds4_qwen_runtime *runtime);

int ds4_qwen_runtime_grow(ds4_qwen_runtime *runtime, uint32_t new_capacity);

void ds4_qwen_score_result_free(ds4_qwen_score_result *result);

#endif
