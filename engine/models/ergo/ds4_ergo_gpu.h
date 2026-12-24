#ifndef DS4_ERGO_GPU_H
#define DS4_ERGO_GPU_H

#include <stdbool.h>
#include <stdint.h>

#ifndef DS4_GPU_TENSOR_DEFINED
#define DS4_GPU_TENSOR_DEFINED
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum ds4_ergo_op {
    DS4_ERGO_NORM = 0,
    DS4_ERGO_MIX = 1,
    DS4_ERGO_RELU2 = 2,
    DS4_ERGO_GATHER = 3,
    DS4_ERGO_ROUTE = 4,
    DS4_ERGO_SUM = 5,
    DS4_ERGO_PREP = 6,
    DS4_ERGO_ATTN = 7,
};

typedef struct {
    uint32_t op, dim, rows, heads, kv_heads, head_dim, pos, cap, window, used, expert;
    uint32_t kv0, kv_stride;
    float eps, theta;
} ds4_ergo_args;

int ds4_gpu_ergo_rows_tensor(
        const ds4_ergo_args  *args,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *aux,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *w,
        const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *map);

int ds4_gpu_ergo_rows_map(
        const ds4_ergo_args  *args,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *aux,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              w_offset,
        uint64_t              w_bytes,
        uint64_t              v_offset,
        uint64_t              v_bytes,
        const ds4_gpu_tensor *v_tensor,
        const ds4_gpu_tensor *map);

int ds4_gpu_ergo_project_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *weight,
        const ds4_gpu_tensor *x,
        uint32_t              qt,
        uint32_t              width,
        uint32_t              rows,
        uint32_t              batch);

int ds4_gpu_ergo_project_map(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              weight_bytes,
        const ds4_gpu_tensor *x,
        uint32_t              qt,
        uint32_t              width,
        uint32_t              rows,
        uint32_t              batch);

int ds4_gpu_ergo_moe_id_map(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              weight_bytes,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids,
        uint32_t              qt,
        uint32_t              in_dim,
        uint32_t              out_dim,
        uint32_t              n_total_expert,
        uint32_t              src1_expert_rows,
        uint32_t              n_used,
        uint32_t              n_tokens,
        uint32_t              tp_rank,
        uint32_t              tp_world,
        uint32_t              tp_own_first,
        uint32_t              tp_own_count);

int ds4_gpu_ergo_project_slice_map(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              weight_bytes,
        const ds4_gpu_tensor *x,
        uint32_t              qt,
        uint32_t              full_in_dim,
        uint32_t              k_off,
        uint32_t              width,
        uint32_t              rows,
        uint32_t              out_stride,
        uint32_t              out_col0,
        uint32_t              batch);

int ds4_gpu_ergo_project_qkv_map(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_offset,
        uint64_t              k_offset,
        uint64_t              v_offset,
        const ds4_gpu_tensor *x,
        uint32_t              in_dim,
        uint32_t              q_rows,
        uint32_t              kv_rows,
        uint32_t              batch);

int ds4_gpu_ergo_moe_tiled_map(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              up_offset,
        uint64_t              up_bytes,
        uint64_t              down_offset,
        uint64_t              down_bytes,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids,
        uint32_t              up_qt,
        uint32_t              down_qt,
        uint32_t              in_dim,
        uint32_t              ff_dim,
        uint32_t              out_dim,
        uint32_t              n_total_expert,
        uint32_t              n_used,
        uint32_t              n_tokens,
        uint32_t              tp_own_first,
        uint32_t              tp_own_count);

typedef struct {
    ds4_gpu_tensor *kv;
    uint32_t pos;
    uint32_t cap;
    uint32_t kv0;
    uint32_t kv_stride;
} ds4_gpu_ergo_attn_row;

int ds4_gpu_ergo_attn_batch_map(
        const ds4_gpu_ergo_attn_row *rows,
        uint32_t                     n_rows,
        uint32_t                     heads,
        uint32_t                     kv_heads,
        uint32_t                     head_dim,
        uint32_t                     window,
        bool                         split_qkv,
        float                        eps,
        ds4_gpu_tensor              *q_buf,
        ds4_gpu_tensor              *attn_out,
        const ds4_gpu_tensor        *qkv_in,
        const ds4_gpu_tensor        *rope_in,
        const void                  *model_map,
        uint64_t                     model_size,
        uint64_t                     q_norm_offset,
        uint64_t                     q_norm_bytes,
        uint64_t                     k_norm_offset,
        uint64_t                     k_norm_bytes);

int ds4_gpu_ergo_embed_map(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              table_offset,
        uint64_t              table_bytes,
        uint32_t              n_vocab,
        uint32_t              n_tokens,
        uint32_t              n_embd);

#ifdef __cplusplus
}
#endif
#endif
