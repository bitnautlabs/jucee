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

int ds4_gpu_muse_qk_norm_rope_kv_tensor(
        ds4_gpu_tensor *qn,
        ds4_gpu_tensor *kn_opt,
        ds4_gpu_tensor *k_cache,
        ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const void *model_map,
        uint64_t model_size,
        uint64_t q_norm_offset,
        uint64_t k_norm_offset,
        uint32_t n_tokens,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        uint32_t cap,
        uint32_t pos0,
        int sliding,
        float eps,
        float freq_base);

int ds4_gpu_muse_attn_decode_nax_ok(
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_keys,
        uint32_t cap,
        uint32_t swa,
        int sliding,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim);

uint32_t ds4_gpu_muse_attn_decode_nax_splits(
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_keys,
        uint32_t swa,
        int sliding);

int ds4_gpu_muse_attn_decode_nax_gate_tensor(
        ds4_gpu_tensor *heads,
        const ds4_gpu_tensor *qn,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *k_cache,
        const ds4_gpu_tensor *v_cache,
        ds4_gpu_tensor *part,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_keys,
        uint32_t cap,
        uint32_t swa,
        int sliding,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        float eps);

int ds4_gpu_muse_read_synced_tensor_unwaited(
        const ds4_gpu_tensor *tensor,
        uint64_t offset,
        void *data,
        uint64_t bytes);

int ds4_gpu_muse_router_pre_norm_tensor(
        ds4_gpu_tensor *selected,
        ds4_gpu_tensor *weights,
        ds4_gpu_tensor *l_out,
        const ds4_gpu_tensor *router_logits,
        const ds4_gpu_tensor *ld,
        const void *model_map,
        uint64_t model_size,
        uint64_t bias_offset,
        uint64_t pre_norm_offset,
        uint32_t n_tokens,
        uint32_t n_expert,
        uint32_t n_used,
        uint32_t lat_dim,
        float router_floor,
        float norm_eps);

int ds4_gpu_muse_moe_reduce_norm_tensor(
        ds4_gpu_tensor *out,
        ds4_gpu_tensor *scale_scratch,
        const ds4_gpu_tensor *part,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *selected,
        int partial_i64,
        const void *model_map,
        uint64_t model_size,
        uint64_t norm_offset,
        uint32_t n_tokens,
        uint32_t n_slots,
        uint32_t part_stride,
        uint32_t dim,
        float eps);

int ds4_gpu_muse_rms_norm_residual_norm_tensor(
        ds4_gpu_tensor *out,
        ds4_gpu_tensor *norm_out,
        const ds4_gpu_tensor *stream,
        const ds4_gpu_tensor *branch,
        const void *model_map,
        uint64_t model_size,
        uint64_t scale_offset,
        uint64_t alpha_offset,
        uint64_t beta_offset,
        uint64_t norm_offset,
        uint32_t n,
        uint32_t rows,
        float eps,
        float norm_eps);

#ifdef __cplusplus
}
#endif
#endif
