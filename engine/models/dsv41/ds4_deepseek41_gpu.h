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
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
int ds4_gpu_dsv41_engram_gather(
        ds4_gpu_tensor *out, ds4_gpu_tensor *bad, const ds4_gpu_tensor *ids,
        const void *table_map, uint64_t table_map_bytes, uint64_t table_offset,
        uint64_t table_rows, uint32_t n_cols, uint32_t n_rows);
int ds4_gpu_dsv41_moe_tiled(
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, ds4_gpu_tensor *part,
        const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
        uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        uint32_t n_total_expert, uint32_t n_slots, float swiglu_clamp, uint32_t layer_index,
        const ds4_gpu_tensor *x, uint32_t n_tokens,
        uint64_t shared_down_offset, const ds4_gpu_tensor *shared_mid,
        ds4_gpu_tensor *shared, const ds4_gpu_tensor *after_attn,
        const ds4_gpu_tensor *split, ds4_gpu_tensor *residual);
int ds4_gpu_dsv41_attention_nax_sessions(
        ds4_gpu_tensor *heads, const void *model_map, uint64_t model_size, uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        ds4_gpu_tensor *const *raw_kv, const uint32_t *n_raw, uint32_t raw_cap, const uint32_t *raw_start,
        ds4_gpu_tensor *const *comp_kv, uint32_t comp_format, const uint32_t *comp_rows,
        ds4_gpu_tensor *const *comp_ids, const uint32_t *n_comp,
        const ds4_gpu_tensor *new_kv, const uint32_t *new_kv_count,
        const uint32_t *batch_row, const uint32_t *pos,
        uint32_t n_head, uint32_t rows, bool compressed, bool do_back);
int ds4_gpu_dsv41_hc_prev_pre_collapse_rbf16(
        ds4_gpu_tensor *out, ds4_gpu_tensor *norm_out,
        const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *pre_prev,
        const void *model_map, uint64_t model_size, uint64_t norm_weight_offset,
        uint32_t n_embd, uint32_t n_hc, float norm_eps);
int ds4_gpu_dsv41_router_select_rows(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        const void *model_map, uint64_t model_size, uint64_t bias_offset,
        bool has_bias, uint32_t n_expert, uint32_t n_used, float scale,
        const ds4_gpu_tensor *logits, uint32_t n_rows);
#endif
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
int ds4_gpu_dsv41_projection_prefill_rows(ds4_gpu_tensor *out,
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
