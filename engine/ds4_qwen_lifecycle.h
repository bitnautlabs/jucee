#ifndef DS4_QWEN_LIFECYCLE_H
#define DS4_QWEN_LIFECYCLE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ds4_qwen_runtime.h"
#include "ds4_qwen_scorer.h"

typedef enum {
    DS4_QWEN_LIFECYCLE_OK = 0,
    DS4_QWEN_LIFECYCLE_ERROR = 1,
    DS4_QWEN_LIFECYCLE_CANCELLED = 2,
} ds4_qwen_lifecycle_result;

typedef struct {
    const char *model_path;
    uint32_t prefill_chunk;
    uint32_t lookahead;
    uint32_t context_limit;
    bool align_to_chunk;
    int pool;
    int chunk_size;
    float keep;
    const char *delimiter;
    bool last_message_only;
    bool exclude_system_from_draft;
    bool reuse;
    ds4_qwen_cancel_fn cancelled;
    void *cancel_opaque;
} ds4_qwen_lifecycle_options;

typedef struct ds4_qwen_lifecycle ds4_qwen_lifecycle;

typedef struct {
    ds4_qwen_score_result score;
    ds4_qwen_parsed parsed;
    ds4_qwen_selection selection;
    int *draft_ids;
    int n_draft_ids;
    uint64_t *draft_token_starts;
    uint64_t *draft_token_ends;
    char *rendered_draft;
    char *lookahead_text;
    size_t stable_tokens;
    bool reuse_hit;
    double prefill_seconds;
    double lookahead_seconds;
} ds4_qwen_request;

ds4_qwen_lifecycle *ds4_qwen_lifecycle_open(const ds4_qwen_lifecycle_options *opt);
void ds4_qwen_lifecycle_close(ds4_qwen_lifecycle *lc);

ds4_qwen_lifecycle_result ds4_qwen_lifecycle_request(
    ds4_qwen_lifecycle *lc,
    const char *prompt,
    const char *system,
    ds4_qwen_syntax syntax,
    size_t protect_prefix_bytes,
    const size_t *protected_starts,
    const size_t *protected_ends,
    size_t protected_count,
    ds4_qwen_cancel_fn cancelled,
    void *cancel_opaque,
    ds4_qwen_request *req);

void ds4_qwen_request_free(ds4_qwen_request *req);

void ds4_qwen_lifecycle_invalidate(ds4_qwen_lifecycle *lc);

#endif
