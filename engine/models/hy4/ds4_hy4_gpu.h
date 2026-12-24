#ifndef DS4_HY4_GPU_H
#define DS4_HY4_GPU_H

#include <stdbool.h>
#include <stdint.h>
#include "../../core/ds4_core_indexer_scratch.h"

#ifndef DS4_GPU_TENSOR_DEFINED
#define DS4_GPU_TENSOR_DEFINED
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
#endif

enum {
    HY4_TOPK_SORT_ROWS = 32,
    HY4_TOPK_RADIX_POOLS = 65536,
};

static inline uint32_t ds4_hy4_topk_sort_rows(uint32_t rows) {
    return rows < HY4_TOPK_SORT_ROWS ? rows : HY4_TOPK_SORT_ROWS;
}

static inline uint64_t ds4_hy4_topk_process_bytes(uint32_t pools, uint32_t top, uint32_t rows,
                                                 uint32_t sparse_layers, bool rank_check) {
    if (!pools || !top || !rows || !sparse_layers) return 0;
    uint64_t sort = ds4_indexer_scratch_growth_peak(2ull * pools * ds4_hy4_topk_sort_rows(rows) * sizeof(uint32_t));
    if (rank_check && pools > top) sort += 2ull * rows * sparse_layers * top * sizeof(uint32_t);
    return sort;
}

int ds4_gpu_hy4_hc_pre_tensor(ds4_gpu_tensor *split,
                              const ds4_gpu_tensor *mix,
                              const void *model_map, uint64_t model_size,
                              uint64_t scale_offset, uint64_t base_offset,
                              uint32_t n_embd, uint32_t n_hc, uint32_t rows);

int ds4_gpu_hy4_hc_out_tensor(ds4_gpu_tensor *gate,
                              const ds4_gpu_tensor *mix,
                              const void *model_map, uint64_t model_size,
                              uint64_t scale_offset, uint64_t base_offset,
                              uint32_t n_embd, uint32_t n_hc, uint32_t rows);

int ds4_gpu_hy4_hc_post_tensor(ds4_gpu_tensor *hc,
                               const ds4_gpu_tensor *value,
                               const ds4_gpu_tensor *split,
                               const ds4_gpu_tensor *fn,
                               const ds4_gpu_tensor *scale,
                               const ds4_gpu_tensor *base,
                               uint32_t n_embd, uint32_t n_hc, uint32_t rows);

int ds4_gpu_hy4_hc_read_norm_tensor(ds4_gpu_tensor *pre, ds4_gpu_tensor *normed, const ds4_gpu_tensor *hc,
                                    const ds4_gpu_tensor *split, const void *model_map, uint64_t model_size,
                                    uint64_t weight_offset, uint32_t n_embd, uint32_t n_hc, uint32_t rows,
                                    float eps);

int ds4_gpu_hy4_hc_pre_read_tensor(ds4_gpu_tensor *split, ds4_gpu_tensor *pre, ds4_gpu_tensor *normed,
                                   ds4_gpu_tensor *part, const ds4_gpu_tensor *hc, const void *model_map,
                                   uint64_t model_size, uint64_t fn_offset, uint64_t scale_offset,
                                   uint64_t base_offset, uint64_t norm_offset, uint32_t n_embd, uint32_t n_hc,
                                   uint32_t rows, float rms_eps);

int ds4_gpu_hy4_hc_read_mixed_tensor(ds4_gpu_tensor *split, ds4_gpu_tensor *pre, ds4_gpu_tensor *normed,
                                     const ds4_gpu_tensor *part, const ds4_gpu_tensor *hc, const void *model_map,
                                     uint64_t model_size, uint64_t fn_offset, uint64_t scale_offset,
                                     uint64_t base_offset, uint64_t norm_offset, uint32_t n_embd, uint32_t n_hc,
                                     uint32_t rows, float rms_eps);

int ds4_gpu_hy4_norm_hc_post_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *normed, const ds4_gpu_tensor *value,
                                    const ds4_gpu_tensor *value2, const ds4_gpu_tensor *split,
                                    const void *model_map, uint64_t model_size, uint64_t weight_offset,
                                    uint32_t n_embd, uint32_t n_hc, uint32_t rows, float eps);

int ds4_gpu_hy4_norm_hc_post_mix_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *normed, ds4_gpu_tensor *part,
                                        const ds4_gpu_tensor *value, const ds4_gpu_tensor *value2,
                                        const ds4_gpu_tensor *split, const void *model_map, uint64_t model_size,
                                        uint64_t weight_offset, uint64_t fn_offset, uint32_t n_embd, uint32_t n_hc,
                                        uint32_t rows, float eps);

int ds4_gpu_hy4_norm_hc_post_mix_available(uint32_t n_embd);

int ds4_gpu_hy4_norm_hc_post_mix_read_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *normed, ds4_gpu_tensor *part,
                                             const ds4_gpu_tensor *value, const ds4_gpu_tensor *value2,
                                             ds4_gpu_tensor *split, ds4_gpu_tensor *pre, const void *model_map,
                                             uint64_t model_size, uint64_t weight_offset, uint64_t fn_offset,
                                             uint64_t scale_offset, uint64_t base_offset, uint64_t norm_offset,
                                             uint32_t n_embd, uint32_t n_hc, uint32_t rows, float eps,
                                             float read_eps, bool *rode);

int ds4_gpu_hy4_kv_norm_tensor(ds4_gpu_tensor *latent, ds4_gpu_tensor *rot, const ds4_gpu_tensor *kv,
                               const void *model_map, uint64_t model_size, uint64_t weight_offset,
                               uint32_t latent_w, uint32_t rot_w, uint32_t rows, float eps);

int ds4_gpu_hy4_kv_store_tensor(ds4_gpu_tensor *ring_latent, ds4_gpu_tensor *ring_rot,
                                const ds4_gpu_tensor *latent, const ds4_gpu_tensor *rot,
                                uint32_t latent_w, uint32_t rot_w, uint32_t ring,
                                uint32_t pos0, uint32_t rows, bool ring_half);

int ds4_gpu_hy4_kv_fold_tensor(ds4_gpu_tensor *ring_latent, ds4_gpu_tensor *ring_rot, ds4_gpu_tensor *latent,
                               ds4_gpu_tensor *rot, const ds4_gpu_tensor *kv, const void *model_map,
                               uint64_t model_size, uint64_t weight_offset, uint32_t latent_w, uint32_t rot_w,
                               uint32_t ring, uint32_t pos0, uint32_t rope_pos0, uint32_t n_ctx_orig,
                               float rope_base, uint32_t rows, float eps, bool ring_half);

typedef struct {
    ds4_gpu_tensor *ring_latent;
    ds4_gpu_tensor *ring_rot;
    uint32_t ring;
    uint32_t pos0;
    uint32_t rope_pos0;
} ds4_gpu_hy4_kv_fold_row;

int ds4_gpu_hy4_kv_fold_batch_tensor(const ds4_gpu_hy4_kv_fold_row *desc, ds4_gpu_tensor *latent,
                                     ds4_gpu_tensor *rot, const ds4_gpu_tensor *kv, const void *model_map,
                                     uint64_t model_size, uint64_t weight_offset, uint32_t latent_w, uint32_t rot_w,
                                     uint32_t n_ctx_orig, float rope_base, uint32_t rows, float eps, bool ring_half);

int ds4_gpu_hy4_qb_kv_fold_available(uint32_t in_dim, uint32_t out_dim, uint32_t latent_w);

int ds4_gpu_hy4_qb_kv_fold_tensor(ds4_gpu_tensor *q, uint64_t q_offset, uint32_t q_out, ds4_gpu_tensor *iq,
                                  uint64_t iq_offset, uint32_t iq_out, const ds4_gpu_tensor *x, uint32_t in_dim,
                                  ds4_gpu_tensor *ring_latent, ds4_gpu_tensor *ring_rot, ds4_gpu_tensor *latent,
                                  ds4_gpu_tensor *rot, const ds4_gpu_tensor *kv, const void *model_map,
                                  uint64_t model_size, uint64_t norm_offset, uint32_t latent_w, uint32_t rot_w,
                                  uint32_t ring, uint32_t pos0, uint32_t rope_pos0, uint32_t n_ctx_orig,
                                  float rope_base, float eps, bool ring_half);

int ds4_gpu_hy4_rowdot_gate_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *gate,
                                   const void *model_map, uint64_t model_size, uint64_t weight_offset,
                                   uint32_t n_head, uint32_t n_in, uint32_t x_stride, uint32_t n_out, uint32_t rows);

int ds4_gpu_hy4_head_mm_gate_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *gate,
                                         const void *model_map, uint64_t model_size, uint64_t weight_offset,
                                         uint32_t n_head, uint32_t n_head_total, uint32_t head0,
                                         uint32_t n_in, uint32_t x_stride, uint32_t n_out, uint32_t rows);

int ds4_gpu_hy4_rowdot_q_rope_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *q, const void *model_map,
                                     uint64_t model_size, uint64_t weight_offset, uint32_t n_head, uint32_t n_in,
                                     uint32_t q_stride, uint32_t n_out, uint32_t rot_w, uint32_t rope_pos0,
                                     uint32_t n_ctx_orig, float rope_base);

int ds4_gpu_hy4_gate_mul_tensor(ds4_gpu_tensor *heads, const ds4_gpu_tensor *gate,
                                uint32_t n_head, uint32_t width, uint32_t rows);

int ds4_gpu_hy4_attn_out_kslice_tensor(ds4_gpu_tensor *out,
                                       const void *model_map, uint64_t model_size,
                                       uint64_t weight_offset,
                                       uint32_t n_head, uint32_t head_w,
                                       uint32_t head0, uint32_t n_head_run,
                                       uint32_t out_dim, const ds4_gpu_tensor *heads,
                                       uint32_t rows);

int ds4_gpu_hy4_pool_write_tensor(ds4_gpu_tensor *pool,
                                  const ds4_gpu_tensor *value,
                                  const ds4_gpu_tensor *gate,
                                  const ds4_gpu_tensor *carry,
                                  const void *model_map, uint64_t model_size,
                                  uint64_t ape_offset,
                                  uint32_t width, uint32_t pos0, uint32_t rows,
                                  uint32_t ratio, uint32_t first_pool, uint32_t n_new);

int ds4_gpu_hy4_pool_carry_tensor(ds4_gpu_tensor *carry,
                                  const ds4_gpu_tensor *value,
                                  const ds4_gpu_tensor *gate,
                                  uint32_t width, uint32_t pos0, uint32_t rows, uint32_t ratio);

int ds4_gpu_hy4_pool_norm_rope_tensor(ds4_gpu_tensor *pool,
                                      const void *model_map, uint64_t model_size,
                                      uint64_t norm_offset, float eps, float freq_base,
                                      uint32_t width, uint32_t n_rot,
                                      uint32_t first_pool, uint32_t n_new, uint32_t ratio,
                                      const ds4_gpu_tensor *pos3, uint32_t n_h, uint32_t n_w);

typedef struct {
    ds4_gpu_tensor *pool;
    ds4_gpu_tensor *carry;
    uint32_t pos0;
    uint32_t first_pool;
    uint32_t n_new;
    bool positioned;
} ds4_gpu_hy4_pool_step_row;

int ds4_gpu_hy4_pool_step_batch_tensor(const ds4_gpu_hy4_pool_step_row *desc,
                                       const ds4_gpu_tensor *value,
                                       const ds4_gpu_tensor *gate,
                                       const void *model_map, uint64_t model_size,
                                       uint64_t ape_offset, uint64_t norm_offset,
                                       float eps, float freq_base,
                                       uint32_t width, uint32_t n_rot, uint32_t ratio,
                                       const ds4_gpu_tensor *pos3, uint32_t n_h, uint32_t n_w,
                                       uint32_t rows);

int ds4_gpu_hy4_mrope_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *pos3, uint32_t rows, uint32_t heads,
                             uint32_t head_dim, uint32_t n_rot, uint32_t n_h, uint32_t n_w, float freq_base);

int ds4_gpu_hy4_rope_tail_batch_tensor(ds4_gpu_tensor *x, const uint32_t *row_pos, uint32_t rows, uint32_t heads,
                                       uint32_t head_dim, uint32_t n_rot, uint32_t n_ctx_orig, float freq_base);

bool ds4_gpu_hy4_select_score_nax_available(void);

int ds4_gpu_hy4_select_score_tensor(ds4_gpu_tensor *scores,
                                    const ds4_gpu_tensor *query,
                                    const ds4_gpu_tensor *pool,
                                    const ds4_gpu_tensor *weights,
                                    uint32_t n_head, uint32_t head_dim,
                                    uint32_t n_pool, uint32_t pos0, uint32_t rows,
                                    uint32_t ratio, bool tensor_units);

int ds4_gpu_hy4_select_score_prefill_tensor(ds4_gpu_tensor *scores,
                                            const ds4_gpu_tensor *query,
                                            const ds4_gpu_tensor *pool,
                                            const ds4_gpu_tensor *weights,
                                            uint32_t n_head, uint32_t head_dim,
                                            uint32_t n_pool, uint32_t pos0, uint32_t rows,
                                            uint32_t ratio, bool tensor_units);

typedef struct {
    const ds4_gpu_tensor *pool;
    uint32_t n_pool;
    uint32_t pos0;
} ds4_gpu_hy4_select_row;

int ds4_gpu_hy4_select_score_batch_tensor(ds4_gpu_tensor *scores,
                                          uint32_t scores_stride,
                                          const ds4_gpu_tensor *query,
                                          const ds4_gpu_hy4_select_row *desc,
                                          const ds4_gpu_tensor *weights,
                                          uint32_t n_head, uint32_t head_dim,
                                          uint32_t ratio, uint32_t rows);

int ds4_gpu_hy4_pool_expand_tensor(ds4_gpu_tensor *selected,
                                   const ds4_gpu_tensor *picked,
                                   uint32_t n_picked, uint32_t n_pool,
                                   uint32_t pos0, uint32_t rows, uint32_t ratio);

bool ds4_gpu_hy4_topk_expand_takes(uint32_t n_top, uint32_t n_comp);

int ds4_gpu_hy4_topk_expand_tensor(ds4_gpu_tensor *selected,
                                   const ds4_gpu_tensor *scores,
                                   uint32_t n_top, uint32_t n_comp,
                                   uint32_t pos0, uint32_t rows, uint32_t ratio);

typedef struct {
    uint32_t n_comp;
    uint32_t n_top;
    uint32_t pos0;
} ds4_gpu_hy4_topk_row;

int ds4_gpu_hy4_topk_expand_batch_tensor(ds4_gpu_tensor *selected,
                                         uint32_t sel_stride,
                                         const ds4_gpu_tensor *scores,
                                         uint32_t scores_stride,
                                         const ds4_gpu_hy4_topk_row *desc,
                                         uint32_t ratio, uint32_t rows);

int ds4_gpu_hy4_attention_tensor(ds4_gpu_tensor *heads,
                                 const ds4_gpu_tensor *q_abs,
                                 const ds4_gpu_tensor *q,
                                 const ds4_gpu_tensor *ring_latent,
                                 const ds4_gpu_tensor *ring_rot,
                                 const void *model_map, uint64_t model_size, uint64_t sinks_offset,
                                 const ds4_gpu_tensor *selected,
                                 uint32_t n_head, uint32_t n_head_run, uint32_t head0,
                                 uint32_t n_latent, uint32_t n_rot, uint32_t n_key,
                                 uint32_t ring, uint32_t pos0, uint32_t rows,
                                 uint32_t window, uint32_t top_k, bool sparse, bool ring_half);

enum { DS4_HY4_ATTN_NAX_FEW_ROWS = 8 };

bool ds4_gpu_hy4_attention_nax_available(void);

int ds4_gpu_hy4_attention_nax_tensor(ds4_gpu_tensor *heads,
                                     const ds4_gpu_tensor *q_abs,
                                     const ds4_gpu_tensor *q,
                                     const ds4_gpu_tensor *ring_latent,
                                     const ds4_gpu_tensor *ring_rot,
                                     const void *model_map, uint64_t model_size, uint64_t sinks_offset,
                                     const ds4_gpu_tensor *selected,
                                     uint32_t n_head, uint32_t n_head_run, uint32_t head0,
                                     uint32_t n_latent, uint32_t n_rot, uint32_t n_key,
                                     uint32_t ring, uint32_t pos0, uint32_t rows,
                                     uint32_t window, uint32_t top_k, bool sparse);

int ds4_gpu_hy4_attention_nax_prefill_tensor(ds4_gpu_tensor *heads,
                                             const ds4_gpu_tensor *q_abs,
                                             const ds4_gpu_tensor *q,
                                             const ds4_gpu_tensor *ring_latent,
                                             const ds4_gpu_tensor *ring_rot,
                                             const void *model_map, uint64_t model_size, uint64_t sinks_offset,
                                             const ds4_gpu_tensor *selected,
                                             uint32_t n_head, uint32_t n_head_run, uint32_t head0,
                                             uint32_t n_latent, uint32_t n_rot, uint32_t n_key,
                                             uint32_t ring, uint32_t pos0, uint32_t rows,
                                             uint32_t window, uint32_t top_k, bool sparse);

typedef struct {
    const ds4_gpu_tensor *ring_latent;
    const ds4_gpu_tensor *ring_rot;
    uint32_t ring;
    uint32_t pos0;
    uint32_t top_k;
} ds4_gpu_hy4_attn_row;

bool ds4_gpu_hy4_attention_nax_batch_available(void);

int ds4_gpu_hy4_attention_nax_batch_tensor(ds4_gpu_tensor *heads,
                                           const ds4_gpu_tensor *q_abs,
                                           const ds4_gpu_tensor *q,
                                           const ds4_gpu_hy4_attn_row *desc,
                                           const void *model_map, uint64_t model_size, uint64_t sinks_offset,
                                           const ds4_gpu_tensor *selected, uint32_t sel_stride,
                                           uint32_t n_head, uint32_t n_head_run, uint32_t head0,
                                           uint32_t n_latent, uint32_t n_rot, uint32_t n_key,
                                           uint32_t rows, uint32_t window, bool sparse);

void ds4_gpu_hy4_attention_counters_reset(void);

int ds4_gpu_hy4_engram_gather_tensor(ds4_gpu_tensor *out,
                                     ds4_gpu_tensor *bad,
                                     const ds4_gpu_tensor *ids,
                                     const void *table_map, uint64_t table_map_bytes,
                                     uint64_t table_offset, uint64_t table_rows,
                                     uint32_t cols, uint32_t head_dim, uint32_t rows,
                                     bool clear_bad);
int ds4_gpu_hy4_engram_lookup_tensor(ds4_gpu_tensor *out,
                                     const ds4_gpu_tensor *rows_in,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t lookup_norm_offset,
                                     const ds4_gpu_tensor *valid,
                                     uint32_t cols, uint32_t head_dim, uint32_t rows);
int ds4_gpu_hy4_engram_gate_tensor(ds4_gpu_tensor *gate,
                                   const ds4_gpu_tensor *x,
                                   const ds4_gpu_tensor *kv,
                                   const void *model_map, uint64_t model_size,
                                   uint64_t gate_w_offset,
                                   uint32_t n_embd, uint32_t n_hc, uint32_t rows);
int ds4_gpu_hy4_engram_delta_tensor(ds4_gpu_tensor *hc,
                                    const ds4_gpu_tensor *kv,
                                    const ds4_gpu_tensor *gate,
                                    const ds4_gpu_tensor *any_valid,
                                    const void *model_map, uint64_t model_size,
                                    uint64_t pre_gamma_offset, uint64_t hc_scale_offset,
                                    uint32_t n_embd, uint32_t n_hc, uint32_t rows);

int ds4_gpu_hy4_moe_fast_exact_tensor(ds4_gpu_tensor *out_exact,
                                      ds4_gpu_tensor *out_f32,
                                      ds4_gpu_tensor *mid,
                                      const void *model_map, uint64_t model_size,
                                      uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
                                      uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                                      uint64_t gate_expert_bytes, uint64_t gate_row_bytes,
                                      uint64_t up_expert_bytes, uint64_t up_row_bytes,
                                      uint64_t down_expert_bytes, uint64_t down_row_bytes,
                                      uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
                                      const ds4_gpu_tensor *selected,
                                      const ds4_gpu_tensor *weights,
                                      uint32_t n_total_expert, uint32_t n_expert,
                                      float swiglu_clamp, uint32_t layer_index,
                                      const ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t mid_token_stride,
                                      bool compact);

#endif
