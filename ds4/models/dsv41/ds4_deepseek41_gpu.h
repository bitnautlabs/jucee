#ifndef DS4_DEEPSEEK41_GPU_H
#define DS4_DEEPSEEK41_GPU_H

#include <stdbool.h>
#include <stdint.h>

#ifndef DS4_GPU_TENSOR_DEFINED
#define DS4_GPU_TENSOR_DEFINED
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD) && !defined(DS4_NO_GPU)
int ds4_gpu_dsv41_shared_start(
        ds4_gpu_tensor *out, ds4_gpu_tensor *gate, ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
        uint32_t width, uint32_t hidden, float clamp);
int ds4_gpu_dsv41_shared_join(void);
#endif
int ds4_gpu_dsv41_attention_output_batch(
        ds4_gpu_tensor *out, ds4_gpu_tensor *low,
        const void *model_map, uint64_t model_size,
        uint64_t out_a_offset, uint64_t out_b_offset,
        const ds4_gpu_tensor *heads, uint32_t n_tokens);
int ds4_gpu_dsv41_attention_output_tp_batch(
        ds4_gpu_tensor *out, ds4_gpu_tensor *low,
        const void *model_map, uint64_t model_size,
        uint64_t out_a_offset, uint64_t out_b_offset,
        const ds4_gpu_tensor *heads, uint32_t n_tokens, uint32_t group0, uint32_t groups);
int ds4_gpu_dsv41_rope(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                      uint32_t rows, uint32_t start, bool compressed, bool inverse);
int ds4_gpu_dsv41_rope_stride(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                             uint32_t rows, uint32_t start, uint32_t stride,
                             bool compressed, bool inverse);
int ds4_gpu_dsv41_rope_rows_at(ds4_gpu_tensor *x, uint32_t width, uint32_t heads, uint32_t rows,
                               const uint32_t *pos, bool compressed, bool inverse);
int ds4_gpu_dsv41_rope_qkv_fp8_store_sessions(ds4_gpu_tensor *q, uint32_t heads, ds4_gpu_tensor *kv,
                                              ds4_gpu_tensor *const *windows, const uint32_t *pos,
                                              uint32_t width, uint32_t rows, bool compressed);
int ds4_gpu_dsv41_rope_qkv_fp8_store(ds4_gpu_tensor *q, uint32_t heads, ds4_gpu_tensor *kv,
                                     ds4_gpu_tensor *window, uint64_t window_offset,
                                     uint32_t width, uint32_t pos, bool compressed);
int ds4_gpu_dsv41_heads_round_unrope(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                                     uint32_t pos, bool compressed);
int ds4_gpu_dsv41_reduce_heads_back(uint32_t width, uint32_t heads, uint32_t pos, bool compressed);
int ds4_gpu_dsv41_pool2_sessions(ds4_gpu_tensor *out, const ds4_gpu_tensor *kv, const ds4_gpu_tensor *scores,
                                 ds4_gpu_tensor *const *previous_kv, ds4_gpu_tensor *const *previous_scores,
                                 uint32_t width, const uint32_t *pos, uint32_t rows);
int ds4_gpu_dsv41_reduce_heads_back_sessions(uint32_t width, uint32_t heads, const uint32_t *pos, uint32_t rows,
                                             bool compressed);
int ds4_gpu_dsv41_reduce_heads_back_rows(uint32_t width, uint32_t heads, uint32_t pos, uint32_t rows,
                                         bool compressed);
int ds4_gpu_dsv41_rope_qkv_fp8_rows(ds4_gpu_tensor *q, uint32_t heads, ds4_gpu_tensor *kv,
                                    ds4_gpu_tensor *store, uint32_t width, uint32_t pos, uint32_t rows,
                                    bool compressed);
int ds4_gpu_dsv41_heads_round_unrope_rows(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                                          uint32_t pos, uint32_t rows, bool compressed);
int ds4_gpu_dsv41_engram_add(ds4_gpu_tensor *residual,
                           const ds4_gpu_tensor *kv,
                           const ds4_gpu_tensor *q_weight,
                           const ds4_gpu_tensor *k_weight,
                           const ds4_gpu_tensor *mask,
                           const ds4_gpu_tensor *kv_rows, uint32_t kv_base, uint32_t kv_count,
                           uint32_t width, uint32_t rows, float eps);
int ds4_gpu_dsv41_pool2(ds4_gpu_tensor *out,
                      const ds4_gpu_tensor *kv, const ds4_gpu_tensor *scores,
                      ds4_gpu_tensor *previous_kv, ds4_gpu_tensor *previous_scores,
                       uint32_t width, uint32_t rows, uint32_t start);
int ds4_gpu_dsv41_candidate_blocks(ds4_gpu_tensor *blocks,
                                  const ds4_gpu_tensor *scores,
                                  uint32_t width, uint32_t rows,
                                  uint32_t start, uint32_t ratio);
int ds4_gpu_dsv41_candidate_filter(ds4_gpu_tensor *scores,
                                  const ds4_gpu_tensor *block_mask,
                                  uint32_t width, uint32_t rows,
                                  uint32_t start, uint32_t ratio);
int ds4_gpu_dsv41_candidate_filter_rows(ds4_gpu_tensor *scores,
                                       const ds4_gpu_tensor *block_mask,
                                       uint32_t width, uint32_t rows,
                                       uint32_t start, uint32_t ratio,
                                       uint32_t mask_stride);
int ds4_gpu_dsv41_indexer_scores_batch(ds4_gpu_tensor *scores,
                                     const ds4_gpu_tensor *q,
                                     const ds4_gpu_tensor *weights,
                                     const ds4_gpu_tensor *keys, uint32_t key_format,
                                     uint32_t source_rows, uint32_t rows,
                                     uint32_t start, uint32_t ratio);
int ds4_gpu_dsv41_tensor_ops_available(void);
uint64_t ds4_gpu_dsv41_indexer_packed_bytes(uint32_t source_rows, uint32_t rows);
int ds4_gpu_dsv41_indexer_pack(ds4_gpu_tensor *packed,
                              const ds4_gpu_tensor *q, const ds4_gpu_tensor *keys,
                              uint32_t key_format, uint32_t source_rows, uint32_t rows);
int ds4_gpu_dsv41_indexer_scores_packed(ds4_gpu_tensor *scores,
                                      const ds4_gpu_tensor *q,
                                      const ds4_gpu_tensor *weights,
                                      const ds4_gpu_tensor *keys, uint32_t key_format,
                                      const ds4_gpu_tensor *packed,
                                      uint32_t source_rows, uint32_t rows,
                                      uint32_t start, uint32_t ratio,
                                      uint32_t packed_rows, uint32_t offset);
int ds4_gpu_dsv41_indexer_topk_batch(ds4_gpu_tensor *selected,
                                    const ds4_gpu_tensor *scores,
                                    uint32_t width, uint32_t rows,
                                    uint32_t start, uint32_t ratio);
enum { DS4_V41_CARRY_BF16, DS4_V41_CARRY_MASK, DS4_V41_CARRY_F32 };
int ds4_gpu_dsv41_carry_copy(ds4_gpu_tensor *packed, uint32_t row_offset,
                            ds4_gpu_tensor *plain, uint32_t width, uint32_t cols, uint32_t rows,
                            uint32_t format, bool pack);
int ds4_gpu_dsv41_projection_rows(ds4_gpu_tensor *out,
                                 const void *model_map, uint64_t model_size,
                                 uint64_t weight_offset, uint32_t width,
                                 uint32_t outputs, uint32_t rows,
                                 const ds4_gpu_tensor *in);
int ds4_gpu_dsv41_gather_kv(ds4_gpu_tensor *out, const ds4_gpu_tensor *source,
                           uint32_t source_format, const ds4_gpu_tensor *ids,
                           uint32_t source_rows, uint32_t selected_rows);
int ds4_gpu_dsv41_dfly_block_attn_add(ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
                                      const ds4_gpu_tensor *block_kv, const ds4_gpu_tensor *block_gate,
                                      const void *model_map, uint64_t model_size,
                                      uint64_t rel_bias_offset, uint64_t sink_offset,
                                      uint64_t gate_bias_offset, uint32_t width, uint32_t n_head,
                                      uint32_t slot, uint32_t max_slots, uint32_t pos, bool has_ctx);
int ds4_gpu_dsv41_dfly_block_attn_add_gated(ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
                                            const ds4_gpu_tensor *block_kv, const ds4_gpu_tensor *block_gate,
                                            const void *model_map, uint64_t model_size,
                                            uint64_t rel_bias_offset, uint64_t sink_offset,
                                            uint64_t gate_bias_offset, uint32_t width, uint32_t n_head,
                                            uint32_t slot, uint32_t max_slots, uint32_t pos, bool has_ctx,
                                            const ds4_gpu_tensor *stop_flag);

#ifdef __cplusplus
}
#endif
#endif
