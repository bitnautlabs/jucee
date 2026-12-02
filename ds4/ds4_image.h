#ifndef DS4_IMAGE_H
#define DS4_IMAGE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "ds4.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DS4_IMAGE_MAX_ENCODED_BYTES (64u * 1024u * 1024u)
#define DS4_IMAGE_MAX_DIMENSION 16384u
#define DS4_IMAGE_MAX_PIXELS (64u * 1024u * 1024u)

typedef struct {
    uint32_t width;
    uint32_t height;
    uint8_t *rgb;
    uint8_t fingerprint[32];
} ds4_image;

typedef struct {
    uint32_t content_width;
    uint32_t content_height;
    uint32_t padded_width;
    uint32_t padded_height;
    uint32_t grid_width;
    uint32_t grid_height;
    uint32_t patch_count;
    uint32_t image_token_count;
    float *patches;
} ds4_image_patches;

typedef struct {
    uint32_t content_width;
    uint32_t content_height;
    uint32_t padded_width;
    uint32_t padded_height;
    uint32_t grid_width;
    uint32_t grid_height;
    uint32_t llm_grid_width;
    uint32_t llm_grid_height;
    uint32_t patch_count;
    float *patches;
} ds4_deepseek4_image_patches;

typedef enum {
    DS4_DEEPSEEK4_IMAGE_START = 0,
    DS4_DEEPSEEK4_IMAGE_PAD = 1,
    DS4_DEEPSEEK4_IMAGE = 2,
    DS4_DEEPSEEK4_IMAGE_NEWLINE = 3,
    DS4_DEEPSEEK4_IMAGE_END = 4,
} ds4_deepseek4_image_token_type;

typedef struct {
    uint32_t token_count;
    uint32_t image_count;
    uint8_t *types;
    uint32_t *perm;
} ds4_deepseek4_image_layout;

typedef struct {
    ds4_vision_span *spans;
    size_t count;
    size_t cap;
    int row_width;
} ds4_image_history;

static inline bool ds4_image_history_replay(void *ud, const ds4_vision_identity *id,
                                           ds4_vision_embedding *out, char *err, size_t errlen) {
    const ds4_image_history *history = ud;
    size_t lo = 0, hi = history->count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (history->spans[mid].token_start < id->token_start) lo = mid + 1;
        else hi = mid;
    }
    if (lo < history->count) {
        const ds4_vision_span *span = &history->spans[lo];
        const ds4_vision_embedding *image = &span->embedding;
        if (span->token_start == id->token_start && image->data &&
            image->token_count == id->token_count &&
            memcmp(image->fingerprint, id->fingerprint, sizeof(id->fingerprint)) == 0) {
            if (history->row_width > 0 &&
                ds4_vision_embedding_copy(out, image, (uint32_t)history->row_width)) return true;
            snprintf(err, errlen, "unable to copy the retained image rows");
            return false;
        }
    }
    snprintf(err, errlen, "the image is not retained at this position in the conversation");
    return false;
}

static inline void ds4_image_history_attach(ds4_image_history *history, ds4_session *session,
                                           ds4_engine *engine) {
    history->row_width = ds4_engine_embd_dim(engine);
    ds4_session_set_vision_replay(session, ds4_image_history_replay, history);
}

int ds4_image_decode_memory(
        ds4_image     *out,
        const uint8_t *encoded,
        size_t         encoded_len,
        char          *error,
        size_t         error_cap);

int ds4_image_decode_file(
        ds4_image *out,
        const char *path,
        char *error,
        size_t error_cap);

void ds4_image_free(ds4_image *image);

int ds4_image_preprocess_glm53(
        ds4_image_patches *out,
        const ds4_image   *image,
        uint32_t           min_image_tokens,
        uint32_t           max_image_tokens,
        char              *error,
        size_t             error_cap);

int ds4_image_preprocess_qwen4(
        ds4_image_patches *out,
        const ds4_image   *image,
        uint32_t           min_image_tokens,
        uint32_t           max_image_tokens,
        char              *error,
        size_t             error_cap);

int ds4_image_preprocess_muse(
        ds4_image_patches *out,
        const ds4_image   *image,
        uint32_t           patch_size,
        uint32_t           merge,
        uint32_t           max_patches,
        char              *error,
        size_t             error_cap);

int ds4_image_preprocess_hy4(
        ds4_image_patches *out,
        const ds4_image   *image,
        uint32_t           patch_size,
        uint32_t           merge,
        uint64_t           min_pixels,
        uint64_t           max_pixels,
        char              *error,
        size_t             error_cap);

void ds4_image_patches_free(ds4_image_patches *patches);

int ds4_image_preprocess_deepseek4(
        ds4_deepseek4_image_patches *out,
        const ds4_image             *image,
        char                        *error,
        size_t                       error_cap);

int ds4_image_preprocess_deepseek41(
        ds4_deepseek4_image_patches *out, const ds4_image *image,
        char *error, size_t error_cap);

int ds4_deepseek41_image_layout_build(
        ds4_deepseek4_image_layout *out, uint32_t height, uint32_t width,
        char *error, size_t error_cap);

int ds4_deepseek4_image_layout_build(
        ds4_deepseek4_image_layout *out,
        uint32_t                    grid_height,
        uint32_t                    grid_width,
        uint32_t                    start_pos,
        char                       *error,
        size_t                      error_cap);

void ds4_deepseek4_image_patches_free(ds4_deepseek4_image_patches *patches);
void ds4_deepseek4_image_layout_free(ds4_deepseek4_image_layout *layout);

int ds4_deepseek4_next_image_span(
        const int *tokens,
        uint32_t   token_count,
        uint32_t   vocab_size,
        uint32_t  *cursor,
        uint32_t  *block_start,
        uint32_t  *image_start,
        uint32_t  *image_end);

int ds4_deepseek4_prefill_chunk(
        const int *tokens,
        uint32_t   token_count,
        uint32_t   vocab_size,
        uint32_t   pos0,
        uint32_t   cap,
        uint32_t  *chunk);

int ds4_deepseek4_attention_bounds(
        const int *tokens,
        uint32_t   token_count,
        uint32_t   vocab_size,
        uint32_t   pos0,
        uint32_t   n_raw,
        uint32_t   window,
        uint32_t  *bounds);

#ifdef __cplusplus
}
#endif

#endif
