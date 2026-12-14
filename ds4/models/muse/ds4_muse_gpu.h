#ifndef DS4_MUSE_GPU_H
#define DS4_MUSE_GPU_H

#include <stdint.h>

#ifndef DS4_GPU_TENSOR_DEFINED
#define DS4_GPU_TENSOR_DEFINED
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    ds4_gpu_tensor *k_cache;
    ds4_gpu_tensor *v_cache;
    uint32_t pos;
    uint32_t cap;
    uint32_t row_idx;
} ds4_muse_attn_row;

int ds4_gpu_muse_logit_softcap_tensor(ds4_gpu_tensor *x, uint64_t n, float scale, float cap);
int ds4_gpu_muse_attn_prep_rows_tensor(
        ds4_gpu_tensor *qn,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const void *model_map,
        uint64_t model_size,
        uint64_t q_norm_offset,
        uint64_t k_norm_offset,
        const ds4_muse_attn_row *rows,
        uint32_t n_rows,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        int sliding,
        float eps,
        float freq_base);
uint64_t ds4_gpu_muse_attn_part_bytes(uint32_t n_rows, uint32_t n_head, uint32_t max_splits);
uint32_t ds4_gpu_muse_attn_row_splits(uint32_t pos, uint32_t cap, uint32_t swa, int sliding);
int ds4_gpu_muse_attn_decode_rows_tensor(
        ds4_gpu_tensor *heads,
        const ds4_gpu_tensor *qn,
        const ds4_gpu_tensor *gate,
        ds4_gpu_tensor *part,
        const ds4_muse_attn_row *rows,
        uint32_t n_rows,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        uint32_t swa,
        int sliding,
        float eps);

#ifdef __cplusplus
}
#endif
#endif
