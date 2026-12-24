#ifndef DS4_GPU_H
#define DS4_GPU_H

#include <stdbool.h>
#include <stdint.h>
#include "models/qwen4/ds4_qwen4_vision.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef DS4_GPU_TENSOR_DEFINED
#define DS4_GPU_TENSOR_DEFINED
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
#endif

#ifndef DS4_GPU_ATTENTION_DECODE_ROW_DEFINED
#define DS4_GPU_ATTENTION_DECODE_ROW_DEFINED
#define DS4_GPU_ATTENTION_DECODE_BATCH_MAX 32u
typedef struct {
    uint64_t raw_kv;
    uint64_t comp_kv;
    uint64_t topk;
    uint32_t pos;
    uint32_t n_raw;
    uint32_t raw_cap;
    uint32_t raw_start;
    uint32_t n_comp;
    uint32_t top_k;
    uint32_t window;
    uint32_t ratio;
    uint32_t indexed;
} ds4_gpu_attention_decode_row;
#endif

#if defined(__APPLE__)
enum {
    DS4_SHADER_FEAT_VISION       = 1u << 0,
    DS4_SHADER_FEAT_DSPARK       = 1u << 1,
    DS4_SHADER_FEAT_DFLASH       = 1u << 2,
    DS4_SHADER_FEAT_SPEC_PREFILL = 1u << 3,
    DS4_SHADER_FEAT_ALL          = 0xFFFFFFFFu,
};
void ds4_gpu_set_shader_profile(const char *arch, uint32_t feature_flags);
#endif

int ds4_gpu_init(void);
void ds4_gpu_cleanup(void);
void ds4_gpu_set_cleanup_test_hook(void (*fn)(void));
enum {
    DS4_GPU_CLASS_TENSOR_UNITS = 1u,
    DS4_GPU_CLASS_HC_FOLD = 2u,
};
uint32_t ds4_gpu_kernel_class(void);

ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes);
ds4_gpu_tensor *ds4_gpu_tensor_alloc_managed(uint64_t bytes);
ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes);
void ds4_gpu_tensor_free(ds4_gpu_tensor *tensor);
uint64_t ds4_gpu_tensor_bytes(const ds4_gpu_tensor *tensor);
void ds4_gpu_tensor_set_stream_bf16(ds4_gpu_tensor *tensor, int on);
int ds4_gpu_tensor_is_stream_bf16(const ds4_gpu_tensor *tensor);
int ds4_gpu_stream_to_f32_tensor(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t n);
int ds4_gpu_tensor_read_stream_f32(const ds4_gpu_tensor *tensor, uint64_t offset, float *data, uint64_t n);
int ds4_gpu_tensor_write_stream_f32(ds4_gpu_tensor *tensor, uint64_t offset, const float *data, uint64_t n);
void *ds4_gpu_tensor_contents(ds4_gpu_tensor *tensor);
int ds4_gpu_tensor_fill_f32(ds4_gpu_tensor *tensor, float value, uint64_t count);
int ds4_gpu_tensor_write(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes);
int ds4_gpu_tensor_write_queued(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes);
#if defined(__APPLE__)
int ds4_gpu_tensor_write_unwaited(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes);
#endif
int ds4_gpu_tensor_read(const ds4_gpu_tensor *tensor, uint64_t offset, void *data, uint64_t bytes);
int ds4_gpu_tensor_copy(ds4_gpu_tensor *dst, uint64_t dst_offset,
                          const ds4_gpu_tensor *src, uint64_t src_offset,
                          uint64_t bytes);
int ds4_gpu_history_after_rows_tensor(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src,
                                      const ds4_gpu_tensor *rows, uint64_t hist_rows,
                                      uint64_t width, uint32_t n);
int ds4_gpu_comp_rows_to_f16_tensor(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src,
                                    uint32_t src_format, uint32_t rows);
int ds4_gpu_tensor_copy_f32_high_half(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                      const ds4_gpu_tensor *src, uint64_t src_offset,
                                      uint64_t count);
int ds4_gpu_tensor_copy_high_half_f32(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                      const ds4_gpu_tensor *src, uint64_t src_offset,
                                      uint64_t count);
int ds4_gpu_tensor_copy_f32_bf16_rne(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                     const ds4_gpu_tensor *src, uint64_t src_offset,
                                     uint64_t count);
int ds4_gpu_add_bf16_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a,
                            const ds4_gpu_tensor *b, uint32_t n);
int ds4_gpu_tensor_copy_f32_to_f16(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                   const ds4_gpu_tensor *src, uint64_t src_offset,
                                   uint64_t count);
int ds4_gpu_moe_handoff_pack_tensor(
        ds4_gpu_tensor       *packed,
        const ds4_gpu_tensor *ffn_norm,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_embd,
        uint32_t              n_expert);
int ds4_gpu_pack_slot_rows_f32_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *slots,
        uint32_t                n_rows,
        uint32_t                width,
        uint32_t                n_slots,
        uint32_t                slot_cap);

int ds4_gpu_begin_commands(void);
int ds4_gpu_flush_encoder(void);
int ds4_gpu_flush_commands(void);
int ds4_gpu_end_commands_overlapped(void);
int ds4_gpu_commands_active(void);
int ds4_gpu_commit_point(void);
typedef enum {
    DS4_GPU_ACT_BF16 = 0,
    DS4_GPU_ACT_FP8_E8M0 = 1,
    DS4_GPU_ACT_FP4_E8M0 = 2,
    DS4_GPU_ACT_FP4_E4M3 = 3,
} ds4_gpu_activation_format;
int ds4_gpu_core_quantize(ds4_gpu_tensor *x, uint32_t width, uint32_t rows,
                          ds4_gpu_activation_format format);
#define DS4_GPU_FP4_E8M0_ROW128_BYTES 68u
#define DS4_GPU_FP4_E4M3_ROW512_BYTES 288u
#define DS4_GPU_BIND_ROWS_MAX 16u
int ds4_gpu_core_quantize_pack_sessions(const ds4_gpu_tensor *x, const uint32_t *src_row, const uint32_t *width,
                                        ds4_gpu_tensor *const *dst, const uint32_t *dst_row,
                                        ds4_gpu_tensor *const *copy, uint32_t entries);
int ds4_gpu_core_quantize_pack(const ds4_gpu_tensor *x, uint32_t width, uint32_t rows,
                               ds4_gpu_activation_format format,
                               ds4_gpu_tensor *dst, uint32_t dst_row);
enum {
    DS4_GPU_COMP_KV_F32 = 0,
    DS4_GPU_COMP_KV_F16 = 1,
    DS4_GPU_COMP_KV_FP4_E4M3 = 2,
    DS4_GPU_COMP_KV_FP4_E4M3_SPLIT = 3,
};
enum {
    DS4_GPU_INDEX_KEYS_F32 = 0,
    DS4_GPU_INDEX_KEYS_F16 = 1,
    DS4_GPU_INDEX_KEYS_FP4_E8M0 = 2,
};
void ds4_gpu_core_store_bf16_begin(void);
int ds4_gpu_core_store_bf16_end(void);
int ds4_gpu_core_bf16_store_fold(void);
#include "models/dsv41/ds4_deepseek41_gpu.h"
#include "models/muse/ds4_muse_gpu.h"
#include "models/hy4/ds4_hy4_gpu.h"
#include "models/ergo/ds4_ergo_gpu.h"
#ifdef __APPLE__
int ds4_gpu_parallel_ffn_finish(void);
void ds4_gpu_parallel_ffn_abort(void);
int ds4_gpu_parallel_ffn_start(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              model_dim,
        uint32_t              shared_dim,
        const ds4_gpu_tensor *x,
        float                 clamp);
int ds4_gpu_parallel_ffn_start_sliced(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              model_dim,
        uint32_t              shared_dim,
        uint32_t              shared_lane_offset,
        uint32_t              shared_lane_count,
        const ds4_gpu_tensor *x,
        float                 clamp);

int ds4_gpu_parallel_ffn_start_split(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              model_dim,
        uint32_t              shared_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        const ds4_gpu_tensor *selected,
        uint32_t              tp_rank,
        uint32_t              tp_world,
        uint32_t              n_expert,
        uint32_t              n_expert_used,
        uint32_t              rank1_first,
        uint32_t              shift_q16);

int ds4_gpu_add_tensor_tp_flag(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        uint32_t              n,
        uint32_t              layer,
        uint32_t              gate);

int ds4_gpu_tp_profile_on(void);
void ds4_gpu_tp_profile_host_note(int kind, double ms);
void ds4_gpu_tp_batch_gate_stats(uint64_t *gates, double *gpu_wait_ms, double *exchange_ms);
void ds4_gpu_tp_profile_gpu_tail(void);
void ds4_gpu_tp_flag_fold_request(uint32_t layer, uint32_t gate);

void ds4_gpu_core_qkv_norm_defer_kv_next(void);
int ds4_gpu_kv_norm_task_pending(void);
int ds4_gpu_kv_norm_task_flush(void);
int ds4_gpu_kv_norm_task_begin_concurrent(void);
void ds4_gpu_kv_norm_task_end_concurrent(void);
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
int ds4_gpu_concurrent_group_begin(void);
void ds4_gpu_concurrent_group_end(int token);
#else
static inline int ds4_gpu_concurrent_group_begin(void) { return 0; }
static inline void ds4_gpu_concurrent_group_end(int token) { (void)token; }
#endif
#endif
int ds4_gpu_signal_selected_readback_ready(uint64_t *event_value);
int ds4_gpu_commit_and_wait_selected_readback(uint64_t event_value, const char *label);
int ds4_gpu_wait_selected_readback_ready(uint64_t event_value, const char *label);
#ifdef DS4_ROCM_BUILD
int ds4_gpu_tensor_read_after_selected_event(const ds4_gpu_tensor *tensor,
                                             uint64_t offset,
                                             void *data,
                                             uint64_t bytes,
                                             uint64_t event_value,
                                             const char *label);
#endif
int ds4_gpu_end_commands(void);
int ds4_gpu_segments_begin(uint32_t n);
int ds4_gpu_segment_use(uint32_t k);
int ds4_gpu_segment_signal(uint32_t k, uint32_t step);
int ds4_gpu_segment_wait(uint32_t k, uint32_t step);
int ds4_gpu_segments_flush(void);
int ds4_gpu_segments_end(void);
void ds4_gpu_segments_abort(void);
int ds4_gpu_synchronize(void);
int ds4_gpu_wait_committed(void);

int ds4_gpu_set_model_map(const void *model_map, uint64_t model_size);
int ds4_gpu_set_model_fd(int fd);
int ds4_gpu_set_model_fd_for_map(int fd, const void *model_map);
int ds4_gpu_build_derived_artifacts(const void *model_map, uint64_t model_size,
                                  const char *model_path);
int ds4_gpu_build_derived_artifacts_shard(const void *model_map, uint64_t model_size,
                                        uint64_t file_size,
                                        const char *model_path, uint32_t rank);
int ds4_gpu_model_range_replaced(const void *model_map, uint64_t offset,
                                 uint64_t bytes);
int ds4_gpu_set_model_map_range(const void *model_map, uint64_t model_size, uint64_t map_offset, uint64_t map_size, uint64_t max_tensor_bytes);
int ds4_gpu_model_residency_can_append(int incremental_enabled, int has_residency_set, uint32_t existing_view_count, const void *primary_map, const void *incoming_map, int incoming_map_already_viewed);
uint64_t ds4_gpu_residency_renew_ms_from_str(const char *env_val);
int ds4_gpu_residency_should_renew(int off_queue, uint64_t period_ms, uint64_t renew_ms,
                                   uint64_t now_ns, uint64_t last_renew_ns,
                                   int engine_active, uint64_t idle_ns, uint64_t keep_warm_ns);
int ds4_gpu_residency_views_approach_working_set(uint64_t unique_views, uint64_t working_set);
int ds4_gpu_residency_views_approach_working_set_mode(uint64_t unique_views, uint64_t working_set, int distributed);
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
void ds4_gpu_set_distributed_residency(int distributed);
#else
static inline void ds4_gpu_set_distributed_residency(int distributed) { (void)distributed; }
#endif
int ds4_gpu_add_weight_map(const void *map, uint64_t size);
enum { DS4_GPU_KEEP_RESIDENT = 1, DS4_GPU_KEEP_TOO_BIG = 0, DS4_GPU_KEEP_NO_SET = -1, DS4_GPU_KEEP_NO_VIEW = -2 };
int ds4_gpu_keep_weight_map_resident(const void *map, uint64_t size, uint64_t reserve_bytes,
                                     uint64_t *resident_bytes, uint64_t *limit_bytes);
int ds4_gpu_set_aux_model_map_range(const void *model_map,
                                    uint64_t model_size,
                                    uint64_t map_offset,
                                    uint64_t map_size);
int ds4_gpu_set_model_map_spans(const void *model_map, uint64_t model_size, const uint64_t *offsets, const uint64_t *sizes, uint32_t count, uint64_t max_tensor_bytes);
int ds4_gpu_cache_model_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, const char *label);
int ds4_gpu_cache_q8_f16_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, uint64_t in_dim, uint64_t out_dim, const char *label);
int ds4_gpu_q8_cache_suppressed(void);
void ds4_gpu_set_q8_cache_suppressed(int suppressed);
#ifdef DS4_ROCM_BUILD
void ds4_gpu_release_q8_f16_cache(void);
#endif

#ifndef DS4_MAX_GPUS
#define DS4_MAX_GPUS 16
#endif
typedef struct {
    uint64_t source_offset;
    uint64_t bytes;
    int target_device;
} ds4_tensor_range;

int ds4_gpu_device_cache_tensors(int device_id,
                                 const ds4_tensor_range *ranges,
                                 int n_ranges);
int ds4_gpu_register_support_map(const void *map, uint64_t size, uint64_t bias);
int ds4_gpu_device_cache_support_tensors(int device_id,
                                         int entry_device_id,
                                         const ds4_tensor_range *ranges,
                                         int n_ranges,
                                         int from_main_map);
uint64_t ds4_gpu_tier_free_vram(int logical_tier);
int ds4_gpu_lookup_cache(uint64_t source_offset, uint64_t bytes,
                         int *out_device_id, void **out_device_ptr);
int ds4_gpu_lookup_cache_device(uint64_t source_offset, uint64_t bytes);

int ds4_gpu_pro_q4_expert_table_auto_available(void);
int ds4_gpu_preload_q4_expert_tables(const void *model_map, uint64_t model_size,
                                     uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
                                     uint64_t gate_expert_bytes, uint64_t down_expert_bytes,
                                     uint32_t n_total_expert);
int ds4_gpu_should_use_managed_kv_cache(uint64_t kv_cache_bytes, uint64_t context_bytes);
void ds4_gpu_set_quality(bool quality);
int  ds4_gpu_quality_mode(void);
void ds4_gpu_set_q4_selected_paths_off(bool enabled);
void ds4_gpu_set_ssd_streaming(bool enabled);
void ds4_gpu_set_glm_streaming_prefill_full_layer(bool enabled);
#ifdef __APPLE__
int ds4_gpu_device_is_pre_m5_apple_silicon(void);
int ds4_gpu_device_is_m5_apple_silicon(void);
int ds4_gpu_set_decode_pipeline_fast_lookup(int enabled);
int ds4_gpu_test_decode_pipeline_fast_lookup(void);
int ds4_gpu_test_decode_pipeline_fast_lookup_ext(void);
int ds4_gpu_test_mxfp4_down_half_lut(uint16_t *legacy_bits,
                                     uint16_t *lut_bits);
enum {
    DS4_GPU_TEST_MXFP4_PAIR_TAIL_CULL = 1u << 0,
    DS4_GPU_TEST_MXFP4_PAIR_COMPACT_TILE = 1u << 1,
    DS4_GPU_TEST_MXFP4_MAP_SCATTER = 1u << 2,
    DS4_GPU_TEST_MXFP4_DOWN_TAIL_CULL = 1u << 3,
    DS4_GPU_TEST_MXFP4_DOWN_HALF_LUT = 1u << 4,
    DS4_GPU_TEST_OUTPUT_HC_WEIGHTS4 = 1u << 5,
    DS4_GPU_TEST_HC_RMS_SCALE_PROJ = 1u << 6,
    DS4_GPU_TEST_REQUIRE_ROUTER_WIDE = 1u << 7,
    DS4_GPU_TEST_Q8_ROWS_EVERY_SHAPE = 1u << 8,
    DS4_GPU_TEST_REQUIRE_RESIDUAL_NORM_FUSED = 1u << 9,
    DS4_GPU_TEST_ROUTED_ROWS_OFF = 1u << 10,
    DS4_GPU_TEST_MOE_WALK = 1u << 11,
};
void ds4_gpu_test_set_flags(uint32_t flags);
void ds4_gpu_release_zero_prefix_prefill_mask_cache(void);
#else
static inline int ds4_gpu_device_is_pre_m5_apple_silicon(void) { return 0; }
static inline int ds4_gpu_device_is_m5_apple_silicon(void) { return 0; }
#endif
void ds4_gpu_set_streaming_expert_cache_budget(uint32_t experts);
void ds4_gpu_set_streaming_expert_cache_expert_bytes(uint64_t bytes);
void ds4_gpu_set_streaming_expert_cache_largest_slot(bool enabled);
int ds4_gpu_qwen4_conv_stream_rows_tensor(
        ds4_gpu_tensor *x, ds4_gpu_tensor *hist_pool,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        const uint32_t *slots, uint32_t n_rows, uint32_t n_channels,
        uint32_t conv_kernel, uint32_t state_stride, uint32_t x_stride, int apply_silu);
int ds4_gpu_qwen4_gdn_scan_rows_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *state_pool,
        const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *ga, const ds4_gpu_tensor *gb,
        const uint32_t *slots, uint32_t n_rows,
        uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t state_stride, uint32_t qkv_stride, uint32_t out_stride);
typedef struct {
    ds4_gpu_tensor *k_cache, *v_cache, *ik_cache, *block_key;
    const ds4_gpu_tensor *pos3;
    uint32_t pos;
    int use_sel;
} ds4_gpu_qwen4_attn_row;
#define DS4_GPU_QWEN4_ATTN_ROW_BYTES 64u
typedef struct {
    ds4_gpu_tensor *state, *hist, *snap_state, *snap_hist;
    uint32_t row0, n_tok;
} ds4_gpu_qwen4_gdn_row;
#define DS4_GPU_QWEN4_GDN_ROW_BYTES 48u
int ds4_gpu_qwen4_gdn_rows_stage(ds4_gpu_tensor *table, uint64_t entry0,
                                 const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows);
int ds4_gpu_qwen4_ple_rows_stage(ds4_gpu_tensor *table, uint64_t entry0,
                                 const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows);
int ds4_gpu_qwen4_ple_conv_rows_tensor(
        ds4_gpu_tensor *R, const ds4_gpu_tensor *gated, const ds4_gpu_tensor *normed,
        const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t weight_type,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows,
        uint32_t n_batch_rows, uint32_t n_channels, uint32_t conv_kernel, uint32_t dilation);
int ds4_gpu_qwen4_gdn_scan_rows2_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *ga, const ds4_gpu_tensor *gb,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows,
        uint32_t n_batch_rows, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t qkv_stride, uint32_t out_stride);
int ds4_gpu_qwen4_conv_stream_rows2_tensor(
        ds4_gpu_tensor *x, const void *model_map, uint64_t model_size, uint64_t weight_offset,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows,
        uint32_t n_batch_rows, uint32_t n_channels, uint32_t conv_kernel, uint32_t x_stride, int apply_silu);
int ds4_gpu_qwen4_attn_rows_stage(ds4_gpu_tensor *table, uint64_t entry0,
                                  const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows, uint32_t ratio);
int ds4_gpu_qwen4_attn_prep_rows_tensor(
        ds4_gpu_tensor *q_out, ds4_gpu_tensor *gate_out, ds4_gpu_tensor *iq_out,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kproj, const ds4_gpu_tensor *vproj,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *ik,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        const void *model_map, uint64_t model_size,
        uint64_t g_q_offset, uint64_t g_k_offset, uint64_t g_iq_offset,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rot,
        uint32_t n_idx_head, uint32_t idx_dim, float rope_base, float eps);
int ds4_gpu_qwen4_idx_block_key_rows_tensor(
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        const void *model_map, uint64_t model_size, uint64_t g_ik_offset,
        uint32_t ratio, uint32_t idx_dim, uint32_t n_rot, float rope_base, float eps);
int ds4_gpu_qwen4_idx_score_rows_tensor(
        ds4_gpu_tensor *score, ds4_gpu_tensor *tile_max, const ds4_gpu_tensor *iq,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        uint32_t n_block_stride, uint32_t n_idx_head, uint32_t idx_dim, uint32_t ratio);
int ds4_gpu_qwen4_idx_select_rows_tensor(
        ds4_gpu_tensor *sel, const ds4_gpu_tensor *score, const ds4_gpu_tensor *tile_max,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        uint32_t n_block_stride, uint32_t top_k);
int ds4_gpu_qwen4_idx_expand_rows_tensor(
        ds4_gpu_tensor *sel_tokens, ds4_gpu_tensor *n_sel, const ds4_gpu_tensor *sel_blocks,
        const ds4_gpu_tensor *table, uint64_t entry0, uint32_t n_rows,
        uint32_t n_sel_blocks, uint32_t ratio, uint32_t sel_stride);
int ds4_gpu_qwen4_attn_decode_rows_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *sel_tokens, const ds4_gpu_tensor *n_sel, ds4_gpu_tensor *part,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t sel_stride, float scale);
int ds4_gpu_qwen4_batch_mm_q8_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t n_tokens, uint32_t in_dim, uint32_t out_rows);
uint64_t ds4_gpu_recommended_working_set_size(void);
uint64_t ds4_gpu_current_allocated_size(void);
void ds4_gpu_set_memory_ceiling(uint64_t bytes);
uint64_t ds4_gpu_memory_ceiling(void);
uint64_t ds4_gpu_memory_limit(void);
uint64_t ds4_gpu_streaming_budget_compute(
        uint64_t working_set,
        uint64_t memory_ceiling,
        uint64_t physical,
        uint64_t usable,
        bool     has_mte,
        uint64_t user_wire_limit,
        uint64_t global_user_wire_limit,
        uint64_t global_no_user_wire,
        uint64_t system_wired);
uint64_t ds4_gpu_streaming_memory_limit(void);
uint32_t ds4_gpu_stream_expert_cache_configured_count(void);
uint32_t ds4_gpu_stream_expert_cache_current_count(void);
typedef struct ds4_gpu_stream_expert_table {
    const void *model_map;
    uint64_t    model_size;
    uint32_t    layer;
    uint32_t    n_total_expert;
    uint64_t    gate_offset;
    uint64_t    up_offset;
    uint64_t    down_offset;
    uint64_t    gate_expert_bytes;
    uint64_t    down_expert_bytes;
} ds4_gpu_stream_expert_table;
int ds4_gpu_stream_expert_cache_expert_cached(
        const ds4_gpu_stream_expert_table *table,
        uint32_t expert);
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD) && !defined(DS4_NO_GPU)
int ds4_gpu_stream_expert_cache_prefetch(
        const ds4_gpu_stream_expert_table *current,
        const ds4_gpu_stream_expert_table *next);
void ds4_gpu_stream_expert_cache_prefetch_finish(bool cancel);
#endif
void ds4_gpu_stream_expert_cache_reset_route_hotness(void);
void ds4_gpu_stream_expert_cache_release_resident(void);
int ds4_gpu_ssd_profile_enabled(void);
void ds4_gpu_ssd_profile_step_begin(void);
void ds4_gpu_ssd_profile_note_verify(uint32_t positions, uint32_t accepted);
void ds4_gpu_ssd_profile_step_end(uint32_t accepted_tokens);
void ds4_gpu_ssd_profile_prefill_begin(void);
void ds4_gpu_ssd_profile_prefill_end(uint32_t tokens, uint32_t chunk_size);
void ds4_gpu_ssd_profile_prefill_add_stall_ms(double ms);
void ds4_gpu_ssd_profile_prefill_add_bytes(uint64_t bytes);
void ds4_gpu_ssd_profile_add_native(uint64_t hits, uint64_t misses,
                                    uint64_t bytes, double stall_ms);
void ds4_gpu_ssd_profile_request_end(void);
uint32_t ds4_gpu_stream_expert_cache_budget_for_expert_size(
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes);
int ds4_gpu_stream_expert_cache_seed_selected(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                           n_selected);
int ds4_gpu_stream_expert_cache_begin_selected_load(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                           n_selected);
int ds4_gpu_stream_expert_cache_begin_selected_load_tensor(
        const ds4_gpu_stream_expert_table *table,
        const ds4_gpu_tensor              *selected,
        uint32_t                           n_selected);
#ifdef __APPLE__
void ds4_gpu_stream_expert_cache_note_service_thread(void);
#endif
#if defined(DS4_ROCM_BUILD) || (!defined(DS4_NO_GPU) && !defined(__APPLE__))
int ds4_gpu_stream_expert_cache_prepare_selected_batch(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                           n_tokens,
        uint32_t                           n_selected);
#endif
#ifdef DS4_ROCM_BUILD
int ds4_gpu_stream_expert_cache_load_layer(
        const ds4_gpu_stream_expert_table *table);
int ds4_gpu_stream_expert_cache_seed_from_layer_selected(
        const ds4_gpu_stream_expert_table *table,
        const ds4_gpu_tensor             *selected,
        uint32_t                          n_tokens,
        uint32_t                          n_seed_tokens,
        uint32_t                          n_selected);
int ds4_gpu_stream_expert_cache_finish_pending_batch(void);
int ds4_gpu_stream_expert_cache_release_layer_cache(void);
#endif
int ds4_gpu_stream_expert_cache_seed_experts(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *expert_ids,
        const uint32_t                    *expert_priorities,
        uint32_t                           n_experts);
#ifdef __APPLE__
int ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *expert_ids,
        const uint32_t                    *expert_priorities,
        uint32_t                           n_experts);
#endif
typedef struct {
    uint64_t demand_jobs;
    uint64_t prefetch_jobs;
    uint64_t promoted_jobs;
    uint64_t cancelled_jobs;
    uint64_t demand_bytes;
    uint64_t prefetch_bytes;
    uint32_t staged;
    uint64_t prefetch_promoted;
    uint64_t prefetch_dropped;
} ds4_gpu_stream_expert_prefetch_stats;
int ds4_gpu_stream_expert_cache_prefetch_experts(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *expert_ids,
        uint32_t                           n_experts);
int ds4_gpu_stream_expert_cache_route_known(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                           n_selected);
void ds4_gpu_stream_expert_cache_prefetch_stats(
        ds4_gpu_stream_expert_prefetch_stats *out);
void ds4_gpu_stream_expert_cache_prefetch_clear(void);
int ds4_gpu_ssd_prefill_prefetch_enabled(void);
typedef struct ds4_gpu_ssd_prefill_stage {
    const void *model_map;
    uint64_t model_size;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
} ds4_gpu_ssd_prefill_stage;
int ds4_gpu_ssd_prefill_stage_prepare(
        const ds4_gpu_stream_expert_table *table,
        uint64_t headroom_bytes);
int ds4_gpu_ssd_prefill_stage_submit(
        const ds4_gpu_stream_expert_table *table,
        uint64_t headroom_bytes);
int ds4_gpu_ssd_prefill_stage_wait(uint32_t layer);
int ds4_gpu_ssd_prefill_stage_get(uint32_t layer,
                                  ds4_gpu_ssd_prefill_stage *out);
int ds4_gpu_ssd_prefill_page_in_ranges(const uint64_t *offsets,
                                       const uint64_t *sizes,
                                       uint32_t n_spans);
void ds4_gpu_ssd_prefill_stage_release(void);
int ds4_gpu_model_view_add_alias(const void *model_map, uint64_t model_size,
                                 uint64_t offset, uint64_t bytes,
                                 const ds4_gpu_tensor *buffer);
void ds4_gpu_model_view_remove_alias(const void *model_map, uint64_t model_size,
                                     uint64_t offset, uint64_t bytes);
void ds4_gpu_print_memory_report(const char *label);

#include "ds4_gpu_tp.h"
void ds4_gpu_model_residency_skip(int skip);
int ds4_gpu_model_residency_planned(void);
uint64_t ds4_gpu_resident_limit(void);
void ds4_gpu_residency_sets_leave_queues(void);
int ds4_gpu_warm_command_queue(void);

int ds4_gpu_matmul_quant_kslice_rows_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);
int ds4_gpu_matmul_q8_0_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                x_elem_off);
int ds4_gpu_matmul_q8_0_kslice_tok_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              full_in_dim,
        uint64_t              k_off,
        uint64_t              k_cnt,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              x_elem_off,
        uint64_t              x_row_stride,
        uint64_t              n_rows);
int ds4_gpu_matmul_q8_0_kslice_tok_strided_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              full_in_dim,
        uint64_t              k_off,
        uint64_t              k_cnt,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              x_elem_off,
        uint64_t              x_row_stride,
        uint64_t              out_row_stride,
        uint64_t              n_rows);
int ds4_gpu_matmul_q8_0_kslice_rows_compact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              full_in_dim,
        uint64_t              out_dim,
        uint64_t              k_off,
        uint64_t              k_cnt,
        const ds4_gpu_tensor *x,
        uint64_t              n_rows);
int ds4_gpu_matmul_q8_0_kslice_rows_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              full_in_dim,
        uint64_t              out_dim,
        uint64_t              k_off,
        uint64_t              k_cnt,
        const ds4_gpu_tensor *x,
        uint64_t              n_rows);
int ds4_gpu_matmul_quant_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                x_elem_off);
int ds4_gpu_matmul_q4_K_kslice_rows_supported(uint64_t k_cnt);
int ds4_gpu_matmul_q4_K_kslice_rows_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                x_elem_off,
        uint64_t                x_stride_elems,
        uint32_t                n_rows);
int ds4_gpu_attention_output_q8_tp_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups_total,
        uint32_t                group0,
        uint32_t                group_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads);
int ds4_gpu_attention_output_q8_tp_heads_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              out_a_offset,
        uint64_t              out_b_offset,
        uint64_t              group_dim,
        uint64_t              rank,
        uint32_t              n_groups_total,
        uint32_t              group_heads,
        uint32_t              head0,
        uint32_t              n_heads,
        uint64_t              out_dim,
        const ds4_gpu_tensor *heads);

int ds4_gpu_embed_token_hc_tensor(
        ds4_gpu_tensor *out_hc,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd,
        uint32_t          n_hc);

int ds4_gpu_embed_tokens_hc_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_embed_tokens_hc_rows_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *rows,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_embed_tokens_hc_bf16_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_embed_token_q8_0_tensor(
        ds4_gpu_tensor *out,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd);

int ds4_gpu_embed_tokens_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd);

int ds4_gpu_embed_token_quant_tensor(
        ds4_gpu_tensor *out,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          weight_type,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd);

int ds4_gpu_embed_tokens_quant_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd);

int ds4_gpu_indexer_score_one_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_head,
        uint32_t                head_dim,
        float                   scale);

int ds4_gpu_indexer_scores_prefill_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                ratio,
        float                   scale);

int ds4_gpu_indexer_scores_decode_batch_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                ratio,
        float                   scale);

double ds4_gpu_take_busy_ms(void);
double ds4_gpu_last_commit_ms(void);
double ds4_gpu_take_idle_ms(uint64_t *gaps);
double ds4_gpu_take_wake_ms(uint64_t *n);
void ds4_gpu_set_verify_concurrent(int on);
int ds4_gpu_rows_argmax_tensor(ds4_gpu_tensor *out_idx, const ds4_gpu_tensor *x,
                               uint32_t n_cols, uint32_t n_rows);
int ds4_gpu_shared_down_hc_expand_rows_tensor(ds4_gpu_tensor *out_hc, ds4_gpu_tensor *shared_out,
                                              const void *model_map, uint64_t model_size,
                                              uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                              const ds4_gpu_tensor *shared_mid,
                                              const ds4_gpu_tensor *routed_out,
                                              const ds4_gpu_tensor *residual_hc,
                                              const ds4_gpu_tensor *split,
                                              uint32_t n_embd, uint32_t n_hc, uint32_t n_rows);
void ds4_gpu_set_draft_kernels(int on);
int ds4_gpu_compressor_store_row_tensor(const ds4_gpu_tensor *kv, const ds4_gpu_tensor *sc,
                                        ds4_gpu_tensor *state_kv, ds4_gpu_tensor *state_score,
                                        const void *model_map, uint64_t model_size,
                                        uint64_t ape_offset, uint32_t ape_type,
                                        uint32_t width, uint32_t ratio, uint32_t pos);
int ds4_gpu_tensor_copy4(ds4_gpu_tensor *const dst[4], const uint64_t dst_off[4],
                         const ds4_gpu_tensor *const src[4], const uint64_t src_off[4],
                         const uint64_t bytes[4], uint32_t n);
void ds4_gpu_verify_counts(uint64_t *dispatches, uint64_t *encoders, uint64_t *blits);
uint64_t ds4_gpu_verify_barriers(void);
void ds4_gpu_verify_join(int on);
void ds4_gpu_verify_join_kv_stage(int on);
int ds4_gpu_batch_hold_begin(void);
int ds4_gpu_batch_hold_end(int wait);
typedef struct ds4_gpu_held ds4_gpu_held;
uint64_t ds4_gpu_engine_commits(void);
int ds4_gpu_held_begin(void);
ds4_gpu_held *ds4_gpu_held_end(int keep);
uint64_t ds4_gpu_held_commits(const ds4_gpu_held *held);
int ds4_gpu_held_commit(ds4_gpu_held *held);
void ds4_gpu_held_drop(ds4_gpu_held *held);
void ds4_gpu_dspark_draft_set_rule(float cal_a, float cal_b, float cal_tau);
void ds4_gpu_dspark_draft_set_bias(float bias);
int ds4_gpu_dspark_draft_markov_tensor(ds4_gpu_tensor *state,
                                       ds4_gpu_tensor *partials,
                                       const ds4_gpu_tensor *hidden,
                                       const ds4_gpu_tensor *logits,
                                       const void *model_map,
                                       uint64_t model_size,
                                       uint64_t w1_offset,
                                       uint64_t w2_offset,
                                       uint64_t conf_offset,
                                       uint32_t n_embd,
                                       uint32_t rank,
                                       uint32_t vocab,
                                       uint32_t block,
                                       int32_t first_prev,
                                       float conf_min,
                                       uint32_t min_len,
                                       float conf_min0);
uint32_t ds4_gpu_dspark_draft_bf16_partials(uint32_t vocab);
int ds4_gpu_dspark_draft_markov_bf16_tensor(ds4_gpu_tensor *state,
                                            ds4_gpu_tensor *partials,
                                            const ds4_gpu_tensor *hidden,
                                            const ds4_gpu_tensor *logits,
                                            const void *model_map,
                                            uint64_t model_size,
                                            uint64_t w1_offset,
                                            uint64_t w2_offset,
                                            uint64_t conf_offset,
                                            uint32_t n_embd,
                                            uint32_t rank,
                                            uint32_t vocab,
                                            uint32_t block,
                                            int32_t first_prev,
                                            float conf_min,
                                            uint32_t min_len,
                                            float conf_min0);
int ds4_gpu_dspark_markov_argmax_tensor(ds4_gpu_tensor *out_idx,
                                        const ds4_gpu_tensor *logits_row,
                                        const void *model_map,
                                        uint64_t model_size,
                                        uint64_t w1_offset,
                                        uint64_t w2_offset,
                                        uint32_t prev_token,
                                        uint32_t vocab,
                                        uint32_t rank);
int ds4_gpu_indexer_topk_tensor(
        ds4_gpu_tensor       *selected,
        const ds4_gpu_tensor *scores,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k);

int ds4_gpu_core_indexer_topk_select_tensor(
        ds4_gpu_tensor       *selected,
        const ds4_gpu_tensor *scores,
        uint32_t              n_comp,
        uint32_t              n_tokens,
        uint32_t              top_k);

int ds4_gpu_indexer_topk_chunked_tensor(ds4_gpu_tensor *selected, const ds4_gpu_tensor *scores,
                                       uint32_t n_comp, uint32_t rows, uint32_t top_k, uint32_t chunk_rows);

int ds4_gpu_indexer_topk_rows_tensor(
        ds4_gpu_tensor       *selected,
        const ds4_gpu_tensor *scores,
        uint32_t              n_comp,
        uint32_t              n_tokens,
        uint32_t              top_k,
        uint32_t              causal_start,
        uint32_t              causal_ratio);

int ds4_gpu_topk_values_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *values,
        const ds4_gpu_tensor *scores,
        uint32_t              n_comp,
        uint32_t              top_k);

int ds4_gpu_indexer_top1_value_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *values,
        const ds4_gpu_tensor *scores,
        uint32_t              n_comp,
        uint32_t              n_tokens,
        uint32_t              index_offset);

int ds4_gpu_matmul_q8_0_top1_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *values,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              index_offset);

int ds4_gpu_set_decode_fast_attention(int enabled);
int ds4_gpu_set_decode_score_vec4(int enabled);

int ds4_gpu_argmax_tensor(
        ds4_gpu_tensor       *out_idx,
        const ds4_gpu_tensor *logits,
        uint32_t                n_vocab);

int ds4_gpu_core_topk_mask_tensor(
        ds4_gpu_tensor       *mask,
        const ds4_gpu_tensor *topk,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k);
int ds4_gpu_core_topk_mask_rows_tensor(
        ds4_gpu_tensor       *mask,
        const ds4_gpu_tensor *topk,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k,
        uint32_t                mask_stride);

void ds4_gpu_q8_mv_force_nsg(int nsg);

void ds4_gpu_core_mm_same_input(int on);
int ds4_gpu_core_mm_rows_have_half(const ds4_gpu_tensor *x, const ds4_gpu_tensor *xh, uint64_t n);

typedef struct {
    uint32_t weight_type;
    uint64_t in_dim;
    uint64_t out_dim;
} ds4_gpu_core_tune_shape;

void ds4_gpu_core_tune_measure(const ds4_gpu_core_tune_shape *shapes, uint32_t count);

uint64_t ds4_gpu_matmul_f32_rows_core_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);
int ds4_gpu_matmul_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);
int ds4_gpu_matmul_q8_0_exact_nax_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);
#if !defined(DS4_ROCM_BUILD)
int ds4_gpu_qwen4_matmul_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);
#else
#define ds4_gpu_qwen4_matmul_q8_0_tensor ds4_gpu_matmul_q8_0_tensor
#endif

int ds4_gpu_matmul_q8_0_decode_mpp_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_q8_0_rows_scalar_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_quant_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_affine_q4_lane_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *scratch,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              scale_bias_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

int ds4_gpu_matmul_affine_q4_lane_prepared_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *scratch,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              scale_bias_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        uint64_t              n_tok);

int ds4_gpu_matmul_quant_rows_scalar_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_q8_0_pair_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight0_offset,
        uint64_t                weight1_offset,
        uint64_t                in_dim,
        uint64_t                out0_dim,
        uint64_t                out1_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);
int ds4_gpu_matmul_q8_0_pair_rbf16_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_offset,
        uint64_t              weight1_offset,
        uint64_t              in_dim,
        uint64_t              out0_dim,
        uint64_t              out1_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);
int ds4_gpu_matmul_q8_0_pair_rows_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_offset,
        uint64_t              weight1_offset,
        uint64_t              in_dim,
        uint64_t              out0_dim,
        uint64_t              out1_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);

int ds4_gpu_matmul_q4_K_pair_decode_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_offset,
        uint64_t              weight1_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x);

typedef struct {
    ds4_gpu_tensor       *out;
    uint64_t              weight_offset;
    uint64_t              in_dim;
    uint64_t              out_dim;
    const ds4_gpu_tensor *x;
} ds4_gpu_q8_0_matvec_item;
typedef ds4_gpu_q8_0_matvec_item ds4_gpu_matvec_item;

int ds4_gpu_core_matmul_bf16_multi_decode_tensor(
        const ds4_gpu_matvec_item *items,
        int                        count,
        const void                *model_map,
        uint64_t                   model_size);

int ds4_gpu_core_matmul_bf16_multi_rows_tensor(
        const ds4_gpu_matvec_item *items,
        int                        count,
        uint32_t                   n_rows,
        const void                *model_map,
        uint64_t                   model_size);

int ds4_gpu_core_matmul_bf16_decode_rows_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);

int ds4_gpu_matmul_q8_0_multi_decode_tensor(
        const ds4_gpu_q8_0_matvec_item *items,
        int                             count,
        const void                     *model_map,
        uint64_t                        model_size);

typedef struct {
    ds4_gpu_tensor *out;
    uint64_t        weight_offset;
    uint32_t        weight_type;
    uint64_t        out_dim;
    const ds4_gpu_tensor *x;
} ds4_gpu_matvec_join_item;

bool ds4_gpu_matmul_join_decode_takes(
        const ds4_gpu_matvec_join_item *items,
        int                             count,
        uint64_t                        in_dim);

int ds4_gpu_matmul_join_decode_tensor(
        const ds4_gpu_matvec_join_item *items,
        int                             count,
        const void                     *model_map,
        uint64_t                        model_size,
        uint64_t                        in_dim,
        const ds4_gpu_tensor           *x);

bool ds4_gpu_matmul_join_rows_takes(
        const ds4_gpu_matvec_join_item *items,
        int                             count,
        uint64_t                        in_dim,
        uint32_t                        n_rows);

int ds4_gpu_matmul_join_rows_tensor(
        const ds4_gpu_matvec_join_item *items,
        int                             count,
        const void                     *model_map,
        uint64_t                        model_size,
        uint64_t                        in_dim,
        const ds4_gpu_tensor           *x,
        uint32_t                        n_rows);

int ds4_gpu_matmul_q8_0_multi_rows_tensor(
        const ds4_gpu_q8_0_matvec_item *items,
        int                             count,
        uint32_t                        n_rows,
        const void                     *model_map,
        uint64_t                        model_size);

int ds4_gpu_matmul_q8_0_rows_read_weights_once(uint32_t n_rows);

int ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);
int ds4_gpu_matmul_q8_0_decode_rows_split_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);
int ds4_gpu_matmul_q8_0_decode_rows_exact_untabled_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);
int ds4_gpu_matmul_q8_0_batch_rows_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);
int ds4_gpu_matmul_q6_K_batch_rows_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows,
        bool                  joined);
int ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows,
        bool                  joined);
int ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);
bool ds4_gpu_matmul_rows_exact_takes(uint32_t weight_type, uint64_t in_dim);
int ds4_gpu_matmul_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows,
        bool                  joined);
int ds4_gpu_matmul_q8_0_pair_decode_rows_exact_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_offset,
        uint64_t              weight1_offset,
        uint64_t              in_dim,
        uint64_t              out0_dim,
        uint64_t              out1_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);

int ds4_gpu_matmul_q8_0_f16_out_tensor(
        ds4_gpu_tensor       *out_h,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp);
int ds4_gpu_shared_gate_up_swiglu_q8_0_decode_rows_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint32_t                n_rows,
        float                   clamp);
int ds4_gpu_shared_mid_swiglu_q8_0_rbf16_tensor(
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        float                 clamp);
int ds4_gpu_shared_mid_swiglu_q8_0_rbf16_rows_tensor(
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        uint32_t              rows);

typedef struct {
    ds4_gpu_tensor       *mix;
    ds4_gpu_tensor       *split;
    const ds4_gpu_tensor *residual_hc;
    uint64_t              mix_weight_offset;
    uint64_t              scale_offset;
    uint64_t              base_offset;
    uint32_t              n_embd;
    uint32_t              n_hc;
    uint32_t              sinkhorn_iters;
    float                 eps;
    float                 hc_eps;
} ds4_gpu_seam_mix;

int ds4_gpu_router_f32_shared_mid_select_rbf16_seam_mix_tensor(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        ds4_gpu_tensor *router_logits, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t router_weight_offset, uint64_t bias_offset, bool has_bias, uint64_t gate_offset,
        uint64_t up_offset, uint64_t in_dim, uint32_t n_expert, uint64_t shared_dim,
        const ds4_gpu_tensor *x, float clamp, float expert_weight_scale, const ds4_gpu_seam_mix *seam);
int ds4_gpu_router_bf16w_shared_mid_select_rbf16_seam_mix_tensor(
        const ds4_gpu_tensor *router_bf16,
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        ds4_gpu_tensor *router_logits, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t bias_offset, bool has_bias, uint64_t gate_offset,
        uint64_t up_offset, uint64_t in_dim, uint32_t n_expert, uint64_t shared_dim,
        const ds4_gpu_tensor *x, float clamp, float expert_weight_scale, const ds4_gpu_seam_mix *seam);
int ds4_gpu_router_bf16w_shared_mid_sigmoid_select_tensor(
        const ds4_gpu_tensor *router_bf16,
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        ds4_gpu_tensor *router_logits, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t bias_offset, uint64_t gate_offset, uint64_t up_offset, uint64_t in_dim, uint32_t n_expert,
        uint32_t n_used, uint64_t shared_dim, const ds4_gpu_tensor *x, float clamp, float expert_weight_scale);
int ds4_gpu_router_bf16w_shared_mid_sigmoid_select_rows_tensor(
        const ds4_gpu_tensor *router_bf16,
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        ds4_gpu_tensor *router_logits, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t bias_offset, uint64_t gate_offset, uint64_t up_offset, uint64_t in_dim, uint32_t n_expert,
        uint32_t n_used, uint64_t shared_dim, const ds4_gpu_tensor *x, float clamp, float expert_weight_scale,
        uint32_t n_rows);
int ds4_gpu_router_bf16w_shared_mid_select_rbf16_tensor(
        const ds4_gpu_tensor *router_bf16,
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        ds4_gpu_tensor *router_logits, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t bias_offset, bool has_bias, uint64_t gate_offset,
        uint64_t up_offset, uint64_t in_dim, uint32_t n_expert, uint64_t shared_dim,
        const ds4_gpu_tensor *x, float clamp, float expert_weight_scale);
int ds4_gpu_router_f32_shared_mid_select_rbf16_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        ds4_gpu_tensor       *router_logits,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              router_weight_offset,
        uint64_t              bias_offset,
        bool                  has_bias,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              in_dim,
        uint32_t              n_expert,
        uint64_t              shared_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        float                 expert_weight_scale);

int ds4_gpu_router_shared_gate_up_q8_0_tensor(
        ds4_gpu_tensor       *router_logits,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              router_weight_offset,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              in_dim,
        uint64_t              router_out_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        bool                  router_only);
#ifdef __APPLE__
int ds4_gpu_router_project_select_fused_tensor(
        ds4_gpu_tensor       *router_logits,
        ds4_gpu_tensor       *probs,
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              router_weight_offset,
        uint64_t              bias_offset,
        bool                  has_bias,
        const ds4_gpu_tensor *x);
#endif
int ds4_gpu_shared_mid_swiglu_q8_0_decode_exact_tensor(
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *prequant,
        uint32_t                expert_split,
        bool                    home_rank);

int ds4_gpu_shared_mid_swiglu_q8_0_tensor(
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp);

int ds4_gpu_shared_gate_up_swiglu_q8_0_rows_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        float                   clamp);

int ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        float                   clamp);

int ds4_gpu_narrow_enabled(void);
uint64_t ds4_gpu_narrow_bytes(int f32_weight, uint64_t cols, uint64_t rows);
int ds4_gpu_narrow_build(const void *model_map, uint64_t model_size, uint64_t offset,
                         int f32_weight, uint64_t cols, uint64_t rows, uint64_t *file_bytes);
int ds4_gpu_narrow_has(const void *model_map, uint64_t offset);
const ds4_gpu_tensor *ds4_gpu_narrow_w16(const void *model_map, uint64_t offset);
int ds4_gpu_matmul_narrow_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t offset,
                                 uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x);
int ds4_gpu_matmul_narrow_rows_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t offset,
                                      uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
                                      uint32_t rows);
int ds4_gpu_matmul_narrow_rows_exact_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t offset,
                                            uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
                                            uint32_t rows);
int ds4_gpu_matmul_e4m3b_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *codes,
                                     const ds4_gpu_tensor *scales, uint64_t in_dim,
                                     uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t rows);
int ds4_gpu_matmul_e4m3b_form_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *codes,
                                     const ds4_gpu_tensor *scales, uint64_t in_dim,
                                     uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t rows,
                                     const char *form);
void ds4_gpu_narrow_forget(const void *model_map);

int ds4_gpu_bf16w_pack_f32(uint16_t *dst, const float *w, uint64_t n);
int ds4_gpu_matmul_bf16w_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w16,
                                uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x);
int ds4_gpu_e4m3b_pack_f16(uint8_t *codes, float *scales, const uint16_t *w,
                           uint64_t cols, uint64_t rows);
int ds4_gpu_matmul_e4m3b_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *codes,
                                const ds4_gpu_tensor *scales, uint64_t in_dim,
                                uint64_t out_dim, const ds4_gpu_tensor *x);
int ds4_gpu_matmul_f16_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);
int ds4_gpu_matmul_f16_direct_nax_tensor(
        ds4_gpu_tensor       *c,
        const ds4_gpu_tensor *a_f16,
        const ds4_gpu_tensor *b_f16,
        uint32_t              M,
        uint32_t              K,
        uint32_t              N,
        uint32_t              bm,
        uint32_t              bn,
        uint32_t              nsg,
        bool                  out_f16);
int ds4_gpu_matmul_f16_class_holds(uint64_t n_tok, uint64_t class_rows);
int ds4_gpu_matmul_f16_tensor_class(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        uint64_t                class_rows);

int ds4_gpu_matmul_f16_rms_fold_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        float                   norm_eps);

int ds4_gpu_matmul_f16_router_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        const ds4_gpu_tensor *x,
        uint32_t                n_rows);

int ds4_gpu_matmul_f16_pair_tensor(
        ds4_gpu_tensor       *out_a,
        ds4_gpu_tensor       *out_b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_a_offset,
        uint64_t                weight_b_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_f16_pair_compressor_store_tensor(
        ds4_gpu_tensor       *out_kv,
        ds4_gpu_tensor       *out_score,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_kv_offset,
        uint64_t                weight_score_offset,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                in_dim,
        uint32_t                width,
        const ds4_gpu_tensor *x,
        uint32_t                ratio,
        uint32_t                pos);

int ds4_gpu_matmul_f16_quad_compressor_store_tensor(
        ds4_gpu_tensor       *out0_kv,
        ds4_gpu_tensor       *out0_score,
        ds4_gpu_tensor       *out1_kv,
        ds4_gpu_tensor       *out1_score,
        ds4_gpu_tensor       *state0_kv,
        ds4_gpu_tensor       *state0_score,
        ds4_gpu_tensor       *state1_kv,
        ds4_gpu_tensor       *state1_score,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_kv_offset,
        uint64_t              weight0_score_offset,
        uint64_t              weight1_kv_offset,
        uint64_t              weight1_score_offset,
        uint64_t              ape0_offset,
        uint32_t              ape0_type,
        uint64_t              ape1_offset,
        uint32_t              ape1_type,
        uint64_t              in_dim,
        uint32_t              width0,
        uint32_t              width1,
        const ds4_gpu_tensor *x,
        uint32_t              ratio,
        uint32_t              pos);

int ds4_gpu_dsv4_comp_row_finalize_tensor(
        ds4_gpu_tensor       *attn_stage,
        ds4_gpu_tensor       *attn_cache,
        uint32_t              attn_comp_row,
        uint64_t              attn_norm_offset,
        ds4_gpu_tensor       *index_cache,
        uint32_t              index_comp_row,
        uint64_t              index_norm_offset,
        ds4_gpu_tensor       *attn_state_kv,
        ds4_gpu_tensor       *attn_state_score,
        ds4_gpu_tensor       *index_state_kv,
        ds4_gpu_tensor       *index_state_score,
        const void           *model_map,
        uint64_t              model_size,
        uint32_t              pos,
        uint32_t              n_rot,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        float                 rms_eps);

int ds4_gpu_qkv_pair_quad_compressor_store_tensor(
        ds4_gpu_tensor       *qr,
        ds4_gpu_tensor       *kv_raw,
        ds4_gpu_tensor       *out0_kv,
        ds4_gpu_tensor       *out0_score,
        ds4_gpu_tensor       *out1_kv,
        ds4_gpu_tensor       *out1_score,
        ds4_gpu_tensor       *state0_kv,
        ds4_gpu_tensor       *state0_score,
        ds4_gpu_tensor       *state1_kv,
        ds4_gpu_tensor       *state1_score,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_a_offset,
        uint64_t              kv_offset,
        uint64_t              weight0_kv_offset,
        uint64_t              weight0_score_offset,
        uint64_t              weight1_kv_offset,
        uint64_t              weight1_score_offset,
        uint64_t              ape0_offset,
        uint32_t              ape0_type,
        uint64_t              ape1_offset,
        uint32_t              ape1_type,
        uint32_t              in_dim,
        uint32_t              q_rank,
        uint32_t              kv_dim,
        uint32_t              width0,
        uint32_t              width1,
        const ds4_gpu_tensor *x,
        uint32_t              ratio,
        uint32_t              pos);

int ds4_gpu_matmul_f32_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);
int ds4_gpu_matmul_f32_plan_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        uint64_t                plan_tok);

#ifdef __APPLE__
int ds4_gpu_matmul_f32_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);
#endif

int ds4_gpu_repeat_hc_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *row,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_repeat_hc_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *rows,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_rms_norm_plain_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t                n,
        float                   eps);

int ds4_gpu_rms_norm_plain_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

int ds4_gpu_rms_norm_weight_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        float                   eps);

int ds4_gpu_rms_norm_weight_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

int ds4_gpu_rms_norm_weight_rows_half_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *out_h,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

int ds4_gpu_add_rms_norm_weight_tensor(
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *sum_out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        float                   eps);

int ds4_gpu_core_qkv_rms_norm_rows_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                q_weight_offset,
        uint32_t                q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t                kv_weight_offset,
        uint32_t                kv_n,
        uint32_t                rows,
        float                   eps);
int ds4_gpu_core_qkv_rms_norm_rbf16_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_weight_offset,
        uint32_t              q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t              kv_weight_offset,
        uint32_t              kv_n,
        float                 eps);

int ds4_gpu_core_qkv_rms_norm_kv_rope_fp8_store_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_weight_offset,
        uint32_t              q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t              kv_weight_offset,
        uint32_t              kv_n,
        ds4_gpu_tensor       *raw_cache,
        uint64_t              raw_cap,
        uint32_t              raw_row,
        uint32_t              n_rot,
        uint32_t              pos0,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        float                 eps);

int ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                q_weight_offset,
        uint32_t                q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t                kv_weight_offset,
        uint32_t                kv_n,
        uint32_t                rows,
        uint32_t                kv_n_head,
        uint32_t                kv_head_dim,
        uint32_t                n_rot,
        uint32_t                pos0,
        uint32_t                n_ctx_orig,
        bool                    inverse,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   eps);

int ds4_gpu_head_rms_norm_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        float             eps);

int ds4_gpu_head_rms_norm_rope_tail_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        uint32_t          n_rot,
        uint32_t          pos0,
        uint32_t          n_ctx_orig,
        bool              inverse,
        float             freq_base,
        float             freq_scale,
        float             ext_factor,
        float             attn_factor,
        float             beta_fast,
        float             beta_slow,
        float             eps);

int ds4_gpu_attn_q_b_f16_head_rms_rope_tail_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *q_half,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_tok,
        uint32_t              n_head,
        uint32_t              head_dim,
        uint32_t              n_rot,
        uint32_t              pos0,
        uint32_t              n_ctx_orig,
        bool                  inverse,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        float                 eps);

int ds4_gpu_dsv4_fp8_kv_quantize_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          head_dim,
        uint32_t          n_rot);

int ds4_gpu_core_indexer_qat_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_rows,
        uint32_t          head_dim);



int ds4_gpu_rope_tail_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        uint32_t          n_rot,
        uint32_t          pos0,
        uint32_t          n_ctx_orig,
        bool              inverse,
        float             freq_base,
        float             freq_scale,
        float             ext_factor,
        float             attn_factor,
        float             beta_fast,
        float             beta_slow);


int ds4_gpu_glm_kv_lora_rms_norm_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *kv_raw,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              kv_raw_dim,
        uint32_t              kv_lora_dim,
        float                 eps);

int ds4_gpu_glm_k_b_project_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *kv_norm,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              n_head);

int ds4_gpu_glm_k_b_project_typed_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *kv_norm,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint32_t              n_tokens,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              n_head);

int ds4_gpu_glm_store_compact_kv_tensor(
        ds4_gpu_tensor       *kv_lora_cache,
        ds4_gpu_tensor       *k_rope_cache,
        const ds4_gpu_tensor *kv_norm,
        const ds4_gpu_tensor *kv_raw,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              kv_raw_dim,
        uint32_t              kv_lora_dim,
        uint32_t              qk_rope,
        bool                  cache_f16);

int ds4_gpu_glm_qkv_norm_store_compact_kv_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_weight_offset,
        uint32_t              q_n,
        ds4_gpu_tensor       *kv_lora_cache,
        ds4_gpu_tensor       *k_rope_cache,
        const ds4_gpu_tensor *kv_raw,
        uint64_t              kv_weight_offset,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              kv_raw_dim,
        uint32_t              kv_lora_dim,
        uint32_t              qk_rope,
        bool                  cache_f16,
        float                 eps);

int ds4_gpu_glm_qkv_norm_store_compact_kv_sessions(
        ds4_gpu_tensor        *q_out,
        const ds4_gpu_tensor  *q,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               q_weight_offset,
        uint32_t               q_n,
        ds4_gpu_tensor *const *kv_lora_cache,
        ds4_gpu_tensor *const *k_rope_cache,
        const ds4_gpu_tensor  *kv_raw,
        uint64_t               kv_weight_offset,
        const uint32_t        *pos,
        const uint32_t        *cache_cap,
        uint32_t               n_rows,
        uint32_t               kv_raw_stride,
        uint32_t               kv_raw_dim,
        uint32_t               kv_lora_dim,
        uint32_t               qk_rope,
        bool                   cache_f16,
        float                  eps);

int ds4_gpu_core_indexer_key_store_tensor(
        ds4_gpu_tensor       *indexer_key_cache,
        const ds4_gpu_tensor *raw_k,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              bias_offset,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              head_dim,
        uint32_t              rot_dim,
        uint32_t              n_ctx_orig,
        float                 eps,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        bool                  cache_f16);

int ds4_gpu_glm53_indexer_pool_update_sessions(
        ds4_gpu_tensor *const *pool_cache,
        ds4_gpu_tensor *const *tail_k,
        ds4_gpu_tensor *const *tail_gate,
        const ds4_gpu_tensor  *raw_k,
        const ds4_gpu_tensor  *gate,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               norm_weight_offset,
        uint64_t               norm_bias_offset,
        uint64_t               ape_offset,
        const uint32_t        *pos,
        const uint32_t        *cache_cap,
        uint32_t               n_rows,
        uint32_t               head_dim,
        uint32_t               pool_size,
        float                  eps,
        bool                   cache_f16);

int ds4_gpu_glm53_indexer_pool_update_tensor(
        ds4_gpu_tensor       *pool_cache,
        ds4_gpu_tensor       *tail_k,
        ds4_gpu_tensor       *tail_gate,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *gate,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              norm_weight_offset,
        uint64_t              norm_bias_offset,
        uint64_t              ape_offset,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              head_dim,
        uint32_t              pool_size,
        float                 eps,
        bool                  cache_f16);

int ds4_gpu_core_expand_pool_selection_tensor(
        ds4_gpu_tensor       *raw_selected,
        const ds4_gpu_tensor *pool_selected,
        uint32_t              n_tokens,
        uint32_t              pos0,
        uint32_t              selected_pools,
        uint32_t              index_topk,
        uint32_t              pool_size,
        uint32_t              output_width);

int ds4_gpu_glm_build_kv_cache_tensor(
        ds4_gpu_tensor       *key_cache,
        ds4_gpu_tensor       *value_cache,
        const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *k_nope,
        const ds4_gpu_tensor *value,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              n_head,
        uint32_t              kv_raw_dim,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        bool                  cache_f16);

int ds4_gpu_glm_build_kv_cache_flash_tensor(
        ds4_gpu_tensor       *key_cache,
        ds4_gpu_tensor       *value_cache,
        const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *k_nope,
        const ds4_gpu_tensor *value,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              n_head,
        uint32_t              kv_raw_dim,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        bool                  cache_f16);

int ds4_gpu_core_attention_full_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_len,
        uint32_t              cache_cap,
        uint32_t              n_head,
        uint32_t              qk_dim,
        uint32_t              value_dim,
        bool                  cache_f16);

int ds4_gpu_glm_fill_selected_range_tensor(
        ds4_gpu_tensor *selected,
        uint32_t        first,
        uint32_t        n_selected);

int ds4_gpu_glm_fill_selected_range_sessions(
        ds4_gpu_tensor *const *selected,
        const uint32_t        *n_selected,
        uint32_t               n_rows);


int ds4_gpu_core_indexer_score_one_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t              n_rows,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 scale,
        uint32_t              key_format);

int ds4_gpu_core_indexer_score_one_masked_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t              n_rows,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 scale,
        uint32_t              key_format,
        const ds4_gpu_tensor *block_mask,
        uint32_t              mask_rows);

int ds4_gpu_core_indexer_score_rows_q_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t              n_rows,
        uint32_t              n_q,
        uint32_t              pos0,
        uint32_t              row_group_size,
        uint32_t              key_format,
        float                 scale,
        const ds4_gpu_tensor *block_mask,
        uint32_t              mask_stride);



int ds4_gpu_glm_qk_lowrank_q8_0_tensor(
        ds4_gpu_tensor       *qk_low,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_dim);

int ds4_gpu_glm_qk_lowrank_q8_0_batch_tensor(
        ds4_gpu_tensor       *qk_low,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_dim);

int ds4_gpu_glm_qk_lowrank_typed_tensor(
        ds4_gpu_tensor       *qk_low,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_dim);
int ds4_gpu_glm_qk_lowrank_rows_typed_tensor(
        ds4_gpu_tensor       *qk_low,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_dim,
        uint32_t              n_rows);
int ds4_gpu_glm_qk_lowrank_session_rows_typed_tensor(
        ds4_gpu_tensor       *qk_low,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_dim,
        uint32_t              n_rows);

int ds4_gpu_glm_qk_lowrank_typed_batch_tensor(
        ds4_gpu_tensor       *qk_low,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_dim);

int ds4_gpu_glm_value_project_q8_0_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *lora,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              value_dim);

int ds4_gpu_glm_value_project_typed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        ds4_gpu_tensor       *heads_half,
        const ds4_gpu_tensor *lora,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              value_dim);

int ds4_gpu_glm_attention_indexed_decode_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_rope_tail_decode_rows_tensor(
        ds4_gpu_tensor                     *x,
        const ds4_gpu_attention_decode_row *rows,
        uint32_t                            n_rows,
        uint32_t                            n_head,
        uint32_t                            head_dim,
        uint32_t                            n_rot,
        uint32_t                            n_ctx_orig,
        bool                                inverse,
        float                               freq_base,
        float                               freq_scale,
        float                               ext_factor,
        float                               attn_factor,
        float                               beta_fast,
        float                               beta_slow);

int ds4_gpu_glm_attention_indexed_decode_typed_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);
int ds4_gpu_glm_attention_indexed_decode_rows_typed_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        uint32_t              row_selected_step,
        uint32_t              n_rows,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_indexed_decode_lora_typed_tensor(
        ds4_gpu_tensor       *lora,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_indexed_decode_split_lora_typed_tensor(
        ds4_gpu_tensor       *lora,
        ds4_gpu_tensor       *partial_lora,
        ds4_gpu_tensor       *partial_ms,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        bool                  selected_rows_valid,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        uint32_t              block_rows,
        uint32_t              n_blocks,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

typedef struct {
    ds4_gpu_tensor *kv_lora_cache;
    ds4_gpu_tensor *k_rope_cache;
    ds4_gpu_tensor *selected;
    ds4_gpu_tensor *partial_lora;
    ds4_gpu_tensor *partial_ms;
    uint32_t        row;
    uint32_t        n_selected;
    uint32_t        block_rows;
    uint32_t        n_blocks;
    bool            split;
    bool            rows_valid;
} ds4_gpu_glm_attention_session_row;

int ds4_gpu_glm_attention_indexed_decode_lora_sessions(
        ds4_gpu_tensor                          *lora,
        ds4_gpu_tensor                          *q,
        ds4_gpu_tensor                          *qk_low,
        const ds4_gpu_glm_attention_session_row *rows,
        uint32_t                                 n_rows,
        const void                              *model_map,
        uint64_t                                 model_size,
        uint64_t                                 value_weight_offset,
        uint32_t                                 value_weight_type,
        uint32_t                                 cache_cap,
        bool                                     cache_f16,
        uint32_t                                 n_head,
        uint32_t                                 kv_lora_dim,
        uint32_t                                 qk_nope,
        uint32_t                                 qk_rope,
        uint32_t                                 value_dim,
        uint32_t                                 n_ctx_orig,
        float                                    freq_base,
        float                                    freq_scale,
        float                                    ext_factor,
        float                                    attn_factor,
        float                                    beta_fast,
        float                                    beta_slow);

int ds4_gpu_glm_attention_value_rows_typed_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *lora,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              value_dim,
        uint32_t              n_rows,
        const bool           *row_split,
        bool                  cache_f16);

int ds4_gpu_glm_attention_indexed_decode_split_rows_typed_tensor(
        ds4_gpu_tensor       *heads,
        ds4_gpu_tensor       *partial_lora,
        ds4_gpu_tensor       *partial_ms,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        uint32_t              row_selected_step,
        uint32_t              n_rows,
        bool                  selected_rows_valid,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        uint32_t              block_rows,
        uint32_t              n_blocks,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_indexed_decode_split_group8_tensor(
        ds4_gpu_tensor       *heads,
        ds4_gpu_tensor       *partial_lora,
        ds4_gpu_tensor       *partial_ms,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        bool                  selected_rows_valid,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        uint32_t              block_rows,
        uint32_t              n_blocks,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(
        ds4_gpu_tensor       *heads,
        ds4_gpu_tensor       *partial_lora,
        ds4_gpu_tensor       *partial_ms,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        bool                  selected_rows_valid,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        uint32_t              block_rows,
        uint32_t              n_blocks,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);
int ds4_gpu_glm_attention_indexed_rows_split_tensor(
        ds4_gpu_tensor       *heads,
        ds4_gpu_tensor       *partial_lora,
        ds4_gpu_tensor       *partial_ms,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        bool                  selected_rows_valid,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        uint32_t              block_rows,
        uint32_t              n_blocks,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        uint32_t              n_tokens,
        uint32_t              sel_stride);

int ds4_gpu_glm_attention_indexed_batch_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        const ds4_gpu_tensor *selected,
        uint32_t              n_tokens,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_indexed_batch_typed_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t              n_tokens,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_sort_i32_rows_asc_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *src,
        uint32_t              row_width,
        uint32_t              n_rows);

int ds4_gpu_glm_attention_indexed_batch_lora_tensor(
        ds4_gpu_tensor       *lora_out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *selected,
        uint32_t              n_tokens,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_causal_on_tensor_units(uint32_t n_head, uint32_t kv_lora_dim,
                                                 uint32_t qk_rope, bool cache_f16);
int ds4_gpu_glm_attention_indexed_batch_lora_causal_tensor(
        ds4_gpu_tensor       *lora_out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        uint32_t              n_tokens,
        uint32_t              pos0,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_dense_compact_lora_causal_tensor(
        ds4_gpu_tensor       *lora_out,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        uint32_t              q_row0,
        uint32_t              n_q,
        uint32_t              n_kv,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_dim);

int ds4_gpu_glm_attention_indexed_batch_lora_valid_tensor(
        ds4_gpu_tensor       *lora_out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *selected,
        uint32_t              n_tokens,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_flash_staged_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_len,
        uint32_t              cache_cap,
        uint32_t              n_head,
        uint32_t              qk_dim,
        uint32_t              value_dim,
        bool                  cache_f16);

int ds4_gpu_glm_attention_flash_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_len,
        uint32_t              cache_cap,
        uint32_t              n_head,
        uint32_t              qk_dim,
        uint32_t              value_dim,
        bool                  cache_f16);

int ds4_gpu_kv_fp8_store_raw_tensor(
        ds4_gpu_tensor *kv,
        ds4_gpu_tensor *raw_cache,
        uint32_t          raw_cap,
        uint32_t          row,
        uint32_t          head_dim,
        uint32_t          n_rot);

int ds4_gpu_kv_fp8_store_raw_decode_rows_tensor(
        ds4_gpu_tensor        *kv,
        ds4_gpu_tensor *const *raw_caches,
        const uint32_t        *raw_caps,
        const uint32_t        *raw_rows,
        uint32_t               n_rows,
        uint32_t               head_dim,
        uint32_t               n_rot);

int ds4_gpu_store_raw_kv_tensor(
        ds4_gpu_tensor       *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t                raw_cap,
        uint32_t                row,
        uint32_t                head_dim);

int ds4_gpu_store_raw_kv_batch_tensor(
        ds4_gpu_tensor       *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t                raw_cap,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                head_dim);

int ds4_gpu_compressor_update_tensor(
        const ds4_gpu_tensor *kv_cur,
        const ds4_gpu_tensor *sc_cur,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        ds4_gpu_tensor       *comp_cache,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos,
        uint32_t                comp_row,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps,
        bool                    state_already_stored,
        bool                    decode_one_token,
        bool                    defer_finalize);

int ds4_gpu_compressor_store_batch_tensor(
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos0,
        uint32_t                n_tokens);

int ds4_gpu_compressor_prefill_tensor(
        ds4_gpu_tensor       *comp_cache,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        bool                    quantize_fp8,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps);

int ds4_gpu_compressor_prefill_ratio4_replay_tensor(
        ds4_gpu_tensor       *comp_cache,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        bool                    quantize_fp8,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps);

int ds4_gpu_compressor_prefill_state_ratio4_tensor(
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv_tail,
        const ds4_gpu_tensor *sc_tail,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                head_dim,
        uint32_t                pos0);

int ds4_gpu_attention_decode_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                n_comp,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_mask,
        uint32_t                n_head,
        uint32_t                head_dim);
int ds4_gpu_attention_decode_heads_gather_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        const ds4_gpu_tensor *comp_cache,
        uint32_t                comp_format,
        uint32_t                comp_rows,
        const ds4_gpu_tensor *comp_ids,
        uint32_t                n_comp,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_core_head_rowdot_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                         const void *model_map, uint64_t model_size,
                                         uint64_t weight_offset, uint32_t weight_type,
                                         uint32_t n_head, uint32_t n_head_total, uint32_t head0,
                                         uint32_t n_in, uint32_t x_stride, uint32_t n_out,
                                         uint32_t rows);

bool ds4_gpu_core_head_mm_rows_available(uint32_t weight_type, uint32_t n_in, uint32_t x_stride, uint32_t n_out);

int ds4_gpu_core_head_mm_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t weight_offset, uint32_t weight_type,
                                     uint32_t n_head, uint32_t n_head_total, uint32_t head0,
                                     uint32_t n_in, uint32_t x_stride, uint32_t n_out,
                                     uint32_t rows);

int ds4_gpu_attention_decode_heads_gather_rows_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                pos0,
        const ds4_gpu_tensor *fresh_kv,
        const ds4_gpu_tensor *comp_cache,
        uint32_t                comp_format,
        uint32_t                comp_rows,
        const ds4_gpu_tensor *comp_ids,
        uint32_t                comp_ids_stride,
        uint32_t                n_comp,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                rows);
int ds4_gpu_attention_decode_heads_gather_sessions_tensor(
        ds4_gpu_tensor        *heads,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               sinks_offset,
        const ds4_gpu_tensor  *q,
        ds4_gpu_tensor *const *raw_kv,
        const uint32_t        *n_raw,
        uint32_t               raw_cap,
        const uint32_t        *raw_start,
        ds4_gpu_tensor *const *comp_cache,
        uint32_t               comp_format,
        const uint32_t        *comp_rows,
        ds4_gpu_tensor *const *comp_ids,
        const uint32_t        *n_comp,
        const uint32_t        *batch_row,
        uint32_t               n_head,
        uint32_t               head_dim,
        uint32_t               rows,
        uint32_t              *groups_out);
int ds4_gpu_attention_decode_heads_span_rows_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        const ds4_gpu_tensor *block_kv,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                rows,
        bool                    shared_keys);
int ds4_gpu_attention_decode_heads_gather_block_rows_tensor(
        ds4_gpu_tensor       *heads,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t              n_raw,
        uint32_t              raw_cap,
        uint32_t              raw_start,
        const ds4_gpu_tensor *comp_cache,
        uint32_t              comp_format,
        uint32_t              comp_rows,
        const ds4_gpu_tensor *comp_ids,
        uint32_t              n_comp,
        const ds4_gpu_tensor *block_kv,
        uint32_t              n_block,
        ds4_gpu_tensor       *ctx_out_f16,
        uint32_t              n_head,
        uint32_t              head_dim,
        uint32_t              rows);
int ds4_gpu_attention_decode_heads_f16_staged_tensor(
        ds4_gpu_tensor       *heads,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv_f16,
        uint32_t              n_keys,
        uint32_t              n_head,
        uint32_t              head_dim);
void ds4_gpu_attention_decode_reduce_epilogue(const char *kernel, const void *args, uint64_t len);
int ds4_gpu_attention_decode_reduce_epilogue_used(void);

int ds4_gpu_attention_decode_heads_rope_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                n_comp,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_mask,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                n_rot,
        uint32_t                pos0,
        uint32_t                n_ctx_orig,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        int                    *fused_inv_rope);

int ds4_gpu_attention_decode_rows_rope_tensor(
        ds4_gpu_tensor                       *heads,
        const void                           *model_map,
        uint64_t                              model_size,
        uint64_t                              sinks_offset,
        const ds4_gpu_tensor                 *q,
        const ds4_gpu_attention_decode_row   *rows,
        uint32_t                              n_rows,
        uint32_t                              n_head,
        uint32_t                              head_dim,
        uint32_t                              n_rot,
        uint32_t                              n_ctx_orig,
        float                                 freq_base,
        float                                 freq_scale,
        float                                 ext_factor,
        float                                 attn_factor,
        float                                 beta_fast,
        float                                 beta_slow);
int ds4_gpu_flash_kv_stage_f16_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_raw,
        const ds4_gpu_tensor *comp,
        uint32_t                comp_is_f16,
        uint32_t                n_comp,
        uint32_t                head_dim);

int ds4_gpu_attention_prefill_raw_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_tokens,
        uint32_t                window,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_attention_prefill_raw_heads_range_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                q_row0,
        uint32_t                n_q,
        uint32_t                n_kv,
        uint32_t                window,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_attention_decode_raw_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                window,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_attention_noncausal_raw_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_tokens,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_attention_decode_mixed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_comp_mask,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *topk,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_comp,
        uint32_t                top_k,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_attention_prefill_static_mixed_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                n_tokens,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_attention_prefill_static_mixed_heads_range_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                q_row0,
        uint32_t                n_q,
        uint32_t                n_tokens,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_attention_prefill_masked_mixed_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                n_tokens,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_attention_visual_mixed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_comp_mask,
        const int32_t          *tokens,
        uint32_t                vocab_size,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_attention_output_q8_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        ds4_gpu_tensor       *group_tmp,
        ds4_gpu_tensor       *low_tmp,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens);
int ds4_gpu_attention_output_q4_K_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        ds4_gpu_tensor       *group_tmp,
        ds4_gpu_tensor       *low_tmp,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint32_t                out_b_type,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens);

int ds4_gpu_attention_output_q8_batch_f16_tensor(
        ds4_gpu_tensor       *out_h,
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens);

int ds4_gpu_attention_output_low_q8_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        const ds4_gpu_tensor *heads);
int ds4_gpu_attention_output_low_q8_decode_rows_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        const ds4_gpu_tensor *heads,
        uint32_t                n_rows);
int ds4_gpu_attention_output_low_q4_K_slice_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                group0,
        uint32_t                group_cnt,
        const ds4_gpu_tensor *heads);

int ds4_gpu_attention_output_low_q8_rows_exact_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups_total,
        uint32_t                group0,
        uint32_t                group_cnt,
        const ds4_gpu_tensor *heads,
        uint32_t                n_rows);

int ds4_gpu_attention_output_q8_tp_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups_total,
        uint32_t                group0,
        uint32_t                group_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads);

int ds4_gpu_swiglu_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up,
        uint32_t                n,
        float                   clamp,
        float                   weight);

int ds4_gpu_add_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        uint32_t                n);

int ds4_gpu_core_add_row_bias_f32_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                        uint64_t bias_offset, uint32_t rows, uint32_t width);

int ds4_gpu_add3_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        const ds4_gpu_tensor *c,
        uint32_t                n);

int ds4_gpu_directional_steering_project_tensor(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *directions,
        uint32_t                layer,
        uint32_t                width,
        uint32_t                rows,
        float                   scale);

int ds4_gpu_router_select_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        uint32_t                token,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_expert_groups,
        uint32_t                n_group_used,
        bool                    has_bias,
        bool                    hash_mode,
        const ds4_gpu_tensor *logits);

int ds4_gpu_router_select_batch_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        uint32_t                n_expert_groups,
        uint32_t                n_group_used,
        bool                    has_bias,
        bool                    hash_mode,
        const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *tokens,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_tokens);

int ds4_gpu_router_select_batch_visual_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        bool                    has_bias,
        bool                    hash_mode,
        const void             *vision_map,
        uint64_t                vision_size,
        uint64_t                visual_bias_offset,
        const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *tokens,
        uint32_t                vocab_size,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_tokens);

int ds4_gpu_router_sigmoid_select_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        const ds4_gpu_tensor *logits,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale);

int ds4_gpu_router_sigmoid_select_batch_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        const ds4_gpu_tensor *logits,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_tokens);

void ds4_gpu_core_moe_pair_take_q2(bool on);
void ds4_gpu_core_moe_pair_take_split(bool on);
bool ds4_gpu_core_moe_pair_takes_types(uint32_t gate_type, uint32_t down_type);
bool ds4_gpu_core_moe_pair_runs_types(uint32_t gate_type, uint32_t up_type, uint32_t down_type);
bool ds4_gpu_parallel_ffn_routed_takes(
        uint32_t gate_type,
        uint32_t down_type,
        uint32_t n_expert,
        uint32_t n_total_expert,
        uint32_t expert_in_dim,
        uint32_t expert_mid_dim,
        uint32_t out_dim,
        uint64_t gate_expert_bytes,
        uint64_t gate_row_bytes,
        uint64_t down_expert_bytes,
        uint64_t down_row_bytes,
        bool     force_resident);

int ds4_gpu_core_moe_pair_one_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   swiglu_clamp,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        bool                    force_resident);

int ds4_gpu_core_moe_pair_stream_compare_rows_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        const uint64_t offsets[3], const uint32_t types[3], const uint64_t row_bytes[3], uint32_t dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights, uint32_t n_total_expert, uint32_t slots,
        float clamp, uint32_t layer, const ds4_gpu_tensor *x, uint32_t rows);

typedef enum {
    DS4_GPU_MOE_SUM_F32,
    DS4_GPU_MOE_SUM_I64,
    DS4_GPU_MOE_SUM_COMPACT,
} ds4_gpu_moe_sum_format;

int ds4_gpu_core_moe_pair_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   swiglu_clamp,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        uint32_t                n_tokens,
        uint32_t                mid_token_stride,
        bool                    force_resident,
        ds4_gpu_moe_sum_format format);

typedef struct {
    ds4_gpu_tensor       *out_f32;
    const ds4_gpu_tensor *shared_gate;
    const ds4_gpu_tensor *shared_up;
    ds4_gpu_tensor       *shared_mid;
    uint32_t              shared_n;
} ds4_gpu_moe_tail;

int ds4_gpu_core_moe_pair_batch_tail_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              gate_type,
        uint32_t              up_type,
        uint32_t              down_type,
        uint64_t              gate_expert_bytes,
        uint64_t              gate_row_bytes,
        uint64_t              up_expert_bytes,
        uint64_t              up_row_bytes,
        uint64_t              down_expert_bytes,
        uint64_t              down_row_bytes,
        uint32_t              expert_in_dim,
        uint32_t              expert_mid_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_total_expert,
        uint32_t              n_expert,
        float                 swiglu_clamp,
        uint32_t              layer_index,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens,
        uint32_t              mid_token_stride,
        ds4_gpu_moe_sum_format format,
        const ds4_gpu_moe_tail *tail);

int ds4_gpu_core_moe_pair_batch_tiles_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              gate_type,
        uint32_t              up_type,
        uint32_t              down_type,
        uint64_t              gate_expert_bytes,
        uint64_t              gate_row_bytes,
        uint64_t              up_expert_bytes,
        uint64_t              up_row_bytes,
        uint64_t              down_expert_bytes,
        uint64_t              down_row_bytes,
        uint32_t              expert_in_dim,
        uint32_t              expert_mid_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_total_expert,
        uint32_t              n_expert,
        float                 swiglu_clamp,
        uint32_t              layer_index,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens,
        uint32_t              mid_token_stride,
        bool                  require_grouped,
        ds4_gpu_moe_sum_format format);

bool ds4_gpu_core_moe_pair_batch_grouped_available(uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                                                   uint32_t n_expert, uint32_t n_tokens);
bool ds4_gpu_core_moe_mm_exact_kernels_available(uint32_t gate_type, uint32_t down_type);

bool ds4_gpu_core_moe_expert_ranges_registered(const void *model_map, uint64_t model_size,
                                                const uint64_t expert_offsets[3], const uint64_t expert_bytes[3],
                                                uint32_t n_total_expert);

bool ds4_gpu_core_moe_mm_exact_available(uint32_t gate_type, uint32_t up_type, uint32_t down_type, uint32_t in_dim,
                                         uint32_t mid_dim, uint32_t out_dim, uint32_t n_total_expert);

int ds4_gpu_core_moe_mm_exact_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                     uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
                                     uint32_t gate_type, uint32_t down_type, uint32_t in_dim, uint32_t mid_dim,
                                     uint32_t out_dim, const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
                                     uint32_t n_total_expert, uint32_t n_slots, float swiglu_clamp,
                                     const ds4_gpu_tensor *x, uint32_t n_tokens, ds4_gpu_moe_sum_format format);

int ds4_gpu_core_moe_raw16_check_tensor(ds4_gpu_tensor *got, ds4_gpu_tensor *staged, ds4_gpu_tensor *want,
                                        const void *model_map, uint64_t model_size, uint64_t offset, uint32_t type,
                                        uint32_t rows, uint32_t dim);

int ds4_gpu_core_moe_pair_batch_decode_rows_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   swiglu_clamp,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        uint32_t                n_tokens,
        uint32_t                mid_token_stride);

int ds4_gpu_core_moe_pair_batch_direct_scalar_q4_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   swiglu_clamp,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        uint32_t                n_tokens,
        uint32_t                mid_token_stride);

int ds4_gpu_routed_moe_set_selected_override(const int32_t *selected, uint32_t n_selected);
void ds4_gpu_set_glm_mtp_verify_mode(bool enabled);
#ifdef DS4_ROCM_BUILD
int ds4_gpu_dspark_gfx1151_fast_path(void);
void ds4_gpu_set_dspark_verify_mode(bool enabled);
#elif !defined(__APPLE__)
int ds4_gpu_device_is_spark(void);
#endif

int ds4_gpu_matmul_q8_0_kslice_hc_expand_add_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        uint64_t              in_start,
        uint64_t              in_count,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t              n_embd,
        uint32_t              n_hc);

int ds4_gpu_routed_moe_one_owned_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              gate_type,
        uint32_t              down_type,
        uint64_t              gate_expert_bytes,
        uint64_t              gate_row_bytes,
        uint64_t              down_expert_bytes,
        uint64_t              down_row_bytes,
        uint32_t              expert_in_dim,
        uint32_t              expert_mid_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_total_expert,
        uint32_t              n_expert,
        uint32_t              resident_expert_base,
        uint32_t              resident_expert_count,
        float                 clamp,
        const ds4_gpu_tensor *x,
        ds4_gpu_tensor       *down_output,
        bool                  pack_fixed3,
        ds4_gpu_tensor       *shared_prequant);

int ds4_gpu_routed_moe_batch_owned_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              gate_type,
        uint32_t              down_type,
        uint64_t              gate_expert_bytes,
        uint64_t              gate_row_bytes,
        uint64_t              down_expert_bytes,
        uint64_t              down_row_bytes,
        uint32_t              expert_in_dim,
        uint32_t              expert_mid_dim,
        uint32_t              out_dim,
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        uint32_t              n_total_expert,
        uint32_t              n_expert,
        uint32_t              resident_expert_base,
        uint32_t              resident_expert_count,
        float                 clamp,
        const ds4_gpu_tensor *x,
        uint32_t              layer_index,
        uint32_t              n_tokens,
        bool                 *mid_is_f16);

int ds4_gpu_routed_moe_owned_slots_combine_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_slots,
        const ds4_gpu_tensor *selected,
        uint32_t              out_dim,
        uint32_t              expert_split);

int ds4_gpu_routed_moe_owned_slots_combine_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_slots,
        const ds4_gpu_tensor *selected,
        uint32_t              out_dim,
        uint32_t              expert_split,
        uint32_t              rows);

int ds4_gpu_routed_moe_owned_packed_combine_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_packed,
        const ds4_gpu_tensor *selected,
        uint32_t              out_dim,
        uint32_t              expert_split);

int ds4_gpu_routed_moe_shared_down_q8_0_next(
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *shared_mid);
int ds4_gpu_routed_moe_shared_down_q8_0_rows_next(
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *shared_mid,
        uint32_t              rows);

int ds4_gpu_routed_moe_one_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *add_in,
        uint32_t                layer_index,
        bool                    force_resident);

int ds4_gpu_router_select_rows_tensor(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
                                      const void *model_map, uint64_t model_size, uint64_t bias_offset,
                                      bool has_bias, uint32_t n_expert, uint32_t n_expert_used,
                                      float expert_weight_scale, const ds4_gpu_tensor *logits, uint32_t rows);
int ds4_gpu_matmul_bf16w_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w16,
                                     uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t rows);
int ds4_gpu_routed_moe_rows_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
        ds4_gpu_tensor *experts, const void *model_map, uint64_t model_size, uint64_t gate_offset,
        uint64_t up_offset, uint64_t down_offset, uint32_t gate_type, uint32_t down_type,
        uint64_t gate_expert_bytes, uint64_t gate_row_bytes, uint64_t down_expert_bytes, uint64_t down_row_bytes,
        uint32_t expert_in_dim, uint32_t expert_mid_dim, uint32_t out_dim, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights, uint32_t n_total_expert, uint32_t n_expert, float clamp,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *add_in, uint32_t layer_index, bool force_resident,
        uint32_t rows);
int ds4_gpu_routed_moe_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x,
        uint32_t                layer_index,
        uint32_t                n_tokens,
        bool                   *mid_is_f16,
        bool                    force_resident);

int ds4_gpu_hc_split_sinkhorn_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *mix,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps);

int ds4_gpu_hc_weighted_sum_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *weights,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_weighted_sum_split_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_weighted_sum_rows_tensor(
        ds4_gpu_tensor       *out,
        uint64_t                out_row_stride,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *weights,
        uint64_t                weight_row_stride,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                rows);

int ds4_gpu_hc_split_weighted_sum_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps);

int ds4_gpu_hc_split_weighted_sum_norm_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint64_t                norm_weight_offset,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps,
        float                   norm_eps);

int ds4_gpu_hc_rms_norm_mix_f16_available(void);
int ds4_gpu_hc_rms_norm_mix_f16_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n,
        uint32_t              out_dim,
        float                 eps);

int ds4_gpu_hc_project_rows_enabled(void);
int ds4_gpu_hc_rms_project_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        int                   weight_bf16,
        uint32_t              in_dim,
        uint32_t              out_dim,
        uint32_t              n_rows,
        float                 eps);

int ds4_gpu_hc_rms_scale_project_f16_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *scale_scratch,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                in_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *x,
        uint32_t                n_rows,
        float                   eps);

#ifdef __APPLE__
int ds4_gpu_hc_rms_norm_mix_split_norm_f16_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n,
        uint32_t              mix_dim,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps);
int ds4_gpu_hc_seam_prev_pre_rbf16_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *pre_prev,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps);
int ds4_gpu_matmul_q8_0_rbf16_seam_mix_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_seam_mix *seam);
int ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *pre_prev,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps,
        int                   part);
int ds4_gpu_core_qkv_rms_norm_rows_rbf16_tensor(ds4_gpu_tensor *q_out, const ds4_gpu_tensor *q,
        const void *model_map, uint64_t model_size, uint64_t q_weight_offset, uint32_t q_n,
        ds4_gpu_tensor *kv_out, const ds4_gpu_tensor *kv, uint64_t kv_weight_offset, uint32_t kv_n,
        uint32_t rows, float eps);
int ds4_gpu_hc_seam_prev_pre_rbf16_rows_tensor(
        ds4_gpu_tensor *mix, ds4_gpu_tensor *out, ds4_gpu_tensor *norm_out, ds4_gpu_tensor *split,
        const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *pre_prev, uint32_t pre_stride,
        const void *model_map, uint64_t model_size, uint64_t mix_weight_offset, uint64_t scale_offset,
        uint64_t base_offset, uint64_t norm_weight_offset, uint32_t n_embd, uint32_t n_hc,
        uint32_t sinkhorn_iters, float eps, float hc_eps, float norm_eps, uint32_t rows);

int ds4_gpu_hc_seam_prev_pre_rbf16_w32_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *pre_prev,
        uint32_t              pre_stride,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps,
        uint32_t              rows);
int ds4_gpu_hc_expand_seam_prev_pre_rbf16_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        ds4_gpu_tensor       *residual_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_prev,
        const ds4_gpu_tensor *split_prev,
        const ds4_gpu_tensor *pre_prev,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps);
int ds4_gpu_hc_expand_add_rms_norm_mix_split_norm_f16_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_prev,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n,
        uint32_t              mix_dim,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps);

#endif
int ds4_gpu_output_hc_weights_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *pre,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_hc,
        float                   eps);

int ds4_gpu_hc_expand_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc);
int ds4_gpu_hc_expand_add_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc);


int ds4_gpu_hc_expand_add_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_expand_split_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_expand_split_half_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out_h,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_expand_add_split_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_expand_add_split_half_add_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add_h,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

void ds4_gpu_set_rows_r8(int on);
int ds4_gpu_tape_begin(void);
int ds4_gpu_tape_begin_row(uint32_t row);
void *ds4_gpu_tape_end(void);
void ds4_gpu_tape_free(void *tape);
int ds4_gpu_tapes_replay(void **tapes, uint32_t n);
int ds4_gpu_tapes_replay_extra(void **tapes, uint32_t n, void *extra, uint32_t extra_step);
uint32_t ds4_gpu_tape_steps(void *tape);
int ds4_gpu_matmul_f16_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        uint32_t              dst_stride,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              width,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);
int ds4_gpu_matmul_f16_rows_exact_nr0_tensor(
        ds4_gpu_tensor       *out,
        uint32_t              dst_stride,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              width,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows,
        uint32_t              nr0);
int ds4_gpu_matmul_f16_pair_rows_tensor(
        ds4_gpu_tensor       *out_a,
        ds4_gpu_tensor       *out_b,
        uint32_t              dst_stride,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_a_offset,
        uint64_t              weight_b_offset,
        uint64_t              in_dim,
        uint64_t              width,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);
int ds4_gpu_matmul_q8_0_hc_expand_rows_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              n_rows);
int ds4_gpu_matmul_q8_0_hc_expand_rows_rbf16_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              n_rows);
int ds4_gpu_attention_output_low_q8_rows_tensor(
        ds4_gpu_tensor       *low,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              out_a_offset,
        uint64_t              group_dim,
        uint64_t              rank,
        uint32_t              n_groups,
        const ds4_gpu_tensor *heads,
        uint32_t              n_rows);
int ds4_gpu_attention_output_low_q8_rows_range_tensor(
        ds4_gpu_tensor       *low,
        uint64_t              low_elem_off,
        uint32_t              low_row_groups,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              out_a_offset,
        uint64_t              group_dim,
        uint64_t              rank,
        uint32_t              n_groups_total,
        uint32_t              group0,
        uint32_t              group_cnt,
        const ds4_gpu_tensor *heads,
        uint64_t              heads_elem_off,
        uint64_t              heads_row_stride,
        uint32_t              n_rows);
int ds4_gpu_shared_down_hc_expand_q8_0_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);
int ds4_gpu_shared_down_hc_expand_decode_rows_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                n_rows);
int ds4_gpu_shared_down_add_q8_0_rbf16_tensor(
        ds4_gpu_tensor       *block_out,
        ds4_gpu_tensor       *shared_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out);

int ds4_gpu_shared_down_hc_expand_add_q8_0_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *routed_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_shared_down_hc_expand_owned_q8_0_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_packed,
        const ds4_gpu_tensor *selected,
        uint32_t                expert_split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_matmul_q8_0_hc_expand_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);
int ds4_gpu_matmul_q8_0_hc_expand_decode_rows_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                n_rows);
int ds4_gpu_matmul_q8_0_hc_expand_rbf16_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_norm_mix_bf16_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        float                 eps);

int ds4_gpu_hc_expand_pre_bf16_tensor(
        ds4_gpu_tensor       *x,
        ds4_gpu_tensor       *collapsed,
        ds4_gpu_tensor       *normed,
        ds4_gpu_tensor       *split,
        ds4_gpu_tensor       *mix,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_prev,
        const ds4_gpu_tensor *split_in,
        uint32_t              rows,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps);

int ds4_gpu_glm53_embedding_bf16(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        const ds4_gpu_tensor *token_ids,
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_vocab);

int ds4_gpu_core_vision_matmul_bf16(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);

int ds4_gpu_core_matmul_bf16(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);

int ds4_gpu_core_matmul_bf16_pair_rows(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_offset,
        uint64_t              weight1_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);

int ds4_gpu_glm53_router_weights_bf16_prepare(
        uint32_t        slot,
        const void     *model_map,
        uint64_t        model_size,
        uint64_t        weight_offset,
        uint32_t        in_dim,
        uint32_t        out_dim);

int ds4_gpu_glm53_router_matmul_bf16_prepared(
        ds4_gpu_tensor       *out,
        uint32_t              slot,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);

int ds4_gpu_glm53_router_matvec_bf16_rows_prepared(ds4_gpu_tensor *out, const void *model_map, uint32_t slot,
        uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x, uint32_t rows);
int ds4_gpu_glm53_router_shared_mid_select_prepared(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs, ds4_gpu_tensor *logits,
        ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size, uint32_t slot, uint64_t bias_offset,
        uint64_t gate_offset, uint64_t up_offset, uint32_t in_dim, uint32_t n_expert, uint32_t n_used,
        uint32_t shared_dim, const ds4_gpu_tensor *x, float clamp, float expert_weight_scale);
int ds4_gpu_glm53_router_shared_mid_select_rows_prepared(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs, ds4_gpu_tensor *logits,
        ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size, uint32_t slot, uint64_t bias_offset,
        uint64_t gate_offset, uint64_t up_offset, uint32_t in_dim, uint32_t n_expert, uint32_t n_used,
        uint32_t shared_dim, const ds4_gpu_tensor *x, float clamp, float expert_weight_scale, uint32_t n_rows);
int ds4_gpu_glm53_router_matvec_bf16_prepared(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint32_t              slot,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x);

int ds4_gpu_core_matmul_bf16_qkv(
        ds4_gpu_tensor       *out_q,
        ds4_gpu_tensor       *out_k,
        ds4_gpu_tensor       *out_v,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_q_offset,
        uint64_t              weight_k_offset,
        uint64_t              weight_v_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x);

int ds4_gpu_core_matmul_bf16_qkv_rows(
        ds4_gpu_tensor       *out_q,
        ds4_gpu_tensor       *out_k,
        ds4_gpu_tensor       *out_v,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_q_offset,
        uint64_t              weight_k_offset,
        uint64_t              weight_v_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);

int ds4_gpu_qwen35_rms_norm_1p(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              width,
        uint32_t              rows,
        float                 eps);

int ds4_gpu_qwen35_gdn(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *conv_state,
        ds4_gpu_tensor       *recurrent_state,
        ds4_gpu_tensor       *prepared_qkv,
        const ds4_gpu_tensor *raw_qkv,
        const ds4_gpu_tensor *z,
        ds4_gpu_tensor       *a,
        ds4_gpu_tensor       *b,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              conv_weight_offset,
        uint64_t              a_log_offset,
        uint64_t              dt_bias_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_tokens,
        uint32_t              n_heads,
        uint32_t              head_dim,
        uint32_t              conv_width,
        float                 norm_eps);

void ds4_gpu_qwen35_set_rope(const float *freq, uint32_t n_pairs, float mscale);

int ds4_gpu_qwen35_prepare_attention(
        ds4_gpu_tensor       *query,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *key,
        const ds4_gpu_tensor *q_gate,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_norm_offset,
        uint64_t              k_norm_offset,
        uint32_t              pos0,
        uint32_t              rows,
        uint32_t              q_heads,
        uint32_t              kv_heads,
        uint32_t              head_dim,
        uint32_t              rope_dim,
        float                 norm_eps,
        float                 rope_theta);

int ds4_gpu_qwen35_sigmoid_gate(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *attention,
        const ds4_gpu_tensor *gate,
        uint64_t              elements);

int ds4_gpu_qwen35_store_kv(
        ds4_gpu_tensor       *key_cache_f16,
        ds4_gpu_tensor       *value_cache_f16,
        const ds4_gpu_tensor *key,
        const ds4_gpu_tensor *value,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              n_heads,
        uint32_t              head_dim);

int ds4_gpu_qwen35_attention(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *key_cache_f16,
        const ds4_gpu_tensor *value_cache_f16,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_len,
        uint32_t              cache_cap,
        uint32_t              q_heads,
        uint32_t              kv_heads,
        uint32_t              head_dim);

int ds4_gpu_qwen35_attention_scores(
        ds4_gpu_tensor       *scores,
        ds4_gpu_tensor       *head_scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *key_cache_f16,
        uint32_t              cache_len,
        uint32_t              score_len,
        uint32_t              cache_cap,
        uint32_t              q_heads,
        uint32_t              kv_heads,
        uint32_t              head_dim);

int ds4_gpu_qwen35_score_max_inplace(
        ds4_gpu_tensor       *accumulator,
        const ds4_gpu_tensor *value,
        uint32_t              count);
int ds4_gpu_qwen35_score_add_inplace(
        ds4_gpu_tensor       *accumulator,
        const ds4_gpu_tensor *value,
        uint32_t              count);
int ds4_gpu_qwen35_score_scale_inplace(
        ds4_gpu_tensor *scores,
        uint32_t        count,
        float           scale);

#ifndef DS4_GLM53_VISION_TYPES_DEFINED
#define DS4_GLM53_VISION_TYPES_DEFINED
#define DS4_GLM53_VISION_LAYERS 24u

typedef struct {
    uint64_t norm1;
    uint64_t qkv_weight;
    uint64_t qkv_bias;
    uint64_t q_norm;
    uint64_t k_norm;
    uint64_t attn_proj_weight;
    uint64_t attn_proj_bias;
    uint64_t norm2;
    uint64_t gate_weight;
    uint64_t gate_bias;
    uint64_t up_weight;
    uint64_t up_bias;
    uint64_t down_weight;
    uint64_t down_bias;
} ds4_glm53_vision_layer_weights;

typedef struct {
    uint64_t patch_weight;
    uint64_t patch_bias;
    uint64_t post_norm;
    uint64_t downsample_weight;
    uint64_t downsample_bias;
    uint64_t merger_proj;
    uint64_t merger_norm;
    uint64_t merger_norm_bias;
    uint64_t merger_gate;
    uint64_t merger_up;
    uint64_t merger_down;
    ds4_glm53_vision_layer_weights layer[DS4_GLM53_VISION_LAYERS];
} ds4_glm53_vision_weights;
#endif

#define DS4_CORE_VIT_MAX_LAYERS 64
typedef struct {
    uint64_t ln1_w, ln1_b, q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b, ln2_w, ln2_b, up_w, up_b, down_w, down_b;
    uint32_t q_type, k_type, v_type, out_type, up_type, down_type;
    bool global;
} ds4_gpu_core_vit_layer;
typedef struct {
    const void *map;
    uint64_t size;
    uint32_t n_embd, n_ff, n_head, head_dim, in_patch, n_layer, merge, n_out, mm0_out, mm1_out, pos_side;
    uint32_t mm0_type, mm1_type, mm2_type;
    float eps, rope_theta;
    bool gelu_tanh;
    uint64_t patch_w, pre_ln_w, pre_ln_b, post_ln_w, post_ln_b, mm0_w, mm1_w, mm2_w;
    uint64_t patch_b, pre_norm_w, mm0_b, mm2_b, newline_w, pos_w;
    ds4_gpu_core_vit_layer layer[DS4_CORE_VIT_MAX_LAYERS];
} ds4_gpu_core_vit_weights;
int ds4_gpu_core_vit_encode(const ds4_gpu_core_vit_weights *w, const float *patches, uint32_t rows,
                            uint32_t grid_h, uint32_t grid_w, const float *pos_embed, const int32_t *perm,
                            const int32_t *inv_perm, const int32_t *pos_wh, const uint32_t *seg_end,
                            uint32_t n_seg, float *out);
void ds4_gpu_core_vit_window_order(uint32_t grid_h, uint32_t grid_w, uint32_t win, int32_t *perm,
                                   int32_t *inv, int32_t *pos_wh, uint32_t *seg_end, uint32_t *n_seg);
void ds4_gpu_core_vit_pos_embed(const float *table, uint32_t side, uint32_t n_embd,
                                uint32_t grid_h, uint32_t grid_w, float *out);

static inline bool ds4_gpu_vision_attention_head_dim_supported(uint32_t head_dim) {
    return head_dim == 64u || head_dim == 72u || head_dim == 96u;
}

int ds4_gpu_vision_attention_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        uint32_t              rows,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 scale);

int ds4_gpu_glm53_vision_encode(
        float                          *out,
        const float                    *patches,
        uint32_t                        grid_h,
        uint32_t                        grid_w,
        const void                     *model_map,
        uint64_t                        model_size,
        const ds4_glm53_vision_weights *weights);

#ifndef DS4_DEEPSEEK4_VISION_TYPES_DEFINED
#define DS4_DEEPSEEK4_VISION_TYPES_DEFINED
#define DS4_DEEPSEEK4_VISION_LAYERS 32u
#define DS4_DEEPSEEK4_LANGUAGE_LAYERS 43u
#define DS4_DEEPSEEK4_MTP_LAYERS 3u

typedef struct {
    uint64_t norm1;
    uint64_t qkv_weight;
    uint64_t qkv_bias;
    uint64_t attn_proj_weight;
    uint64_t attn_proj_bias;
    uint64_t norm2;
    uint64_t mlp_w1;
    uint64_t mlp_w2;
} ds4_deepseek4_vision_layer_weights;

typedef struct {
    uint64_t patch_weight;
    uint64_t patch_bias;
    uint64_t post_norm;
    uint64_t aligner_w1;
    uint64_t aligner_w1_bias;
    uint64_t aligner_w2;
    uint64_t aligner_w2_bias;
    uint64_t image_start;
    uint64_t image_pad;
    uint64_t image_newline;
    uint64_t image_end;
    uint64_t visual_router_bias[DS4_DEEPSEEK4_LANGUAGE_LAYERS];
    uint64_t mtp_visual_router_bias[DS4_DEEPSEEK4_MTP_LAYERS];
    uint64_t hash_router_bias[3];
    ds4_deepseek4_vision_layer_weights layer[DS4_DEEPSEEK4_VISION_LAYERS];
    uint32_t projection_dim;
} ds4_deepseek4_vision_weights;
#endif

int ds4_gpu_core_dsvision_encode(
        float                              *out,
        const float                        *patches,
        uint32_t                            grid_h,
        uint32_t                            grid_w,
        const void                         *model_map,
        uint64_t                            model_size,
        const ds4_deepseek4_vision_weights *weights);

int ds4_gpu_glm53_scatter_image_hc(
        ds4_gpu_tensor       *hc,
        const ds4_gpu_tensor *image,
        uint32_t              dst_row,
        uint32_t              image_row,
        uint32_t              rows,
        uint32_t              total_rows,
        uint32_t              n_embd,
        uint32_t              n_hc);

int ds4_gpu_glm53_kda_decode_sessions(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor *const *conv_state,
        ds4_gpu_tensor *const *recurrent_state,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *raw_gate,
        const ds4_gpu_tensor *raw_beta,
        const ds4_gpu_tensor *output_gate,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_conv_offset,
        uint64_t              k_conv_offset,
        uint64_t              v_conv_offset,
        uint64_t              a_log_offset,
        uint64_t              dt_bias_offset,
        uint64_t              output_norm_offset,
        uint32_t              n_heads,
        uint32_t              n_rows,
        float                 gate_lower_bound,
        float                 norm_eps);
int ds4_gpu_glm53_kda_decode(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *conv_state,
        ds4_gpu_tensor       *recurrent_state,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *raw_gate,
        const ds4_gpu_tensor *raw_beta,
        const ds4_gpu_tensor *output_gate,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_conv_offset,
        uint64_t              k_conv_offset,
        uint64_t              v_conv_offset,
        uint64_t              a_log_offset,
        uint64_t              dt_bias_offset,
        uint64_t              output_norm_offset,
        uint32_t              n_heads,
        uint32_t              n_rows,
        float                 gate_lower_bound,
        float                 norm_eps);

int ds4_gpu_glm53_kda_prefill(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *out_half,
        ds4_gpu_tensor       *conv_state,
        ds4_gpu_tensor       *recurrent_state,
        ds4_gpu_tensor       *q,
        ds4_gpu_tensor       *k,
        ds4_gpu_tensor       *v,
        ds4_gpu_tensor       *raw_gate,
        const ds4_gpu_tensor *raw_beta,
        const ds4_gpu_tensor *output_gate,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_conv_offset,
        uint64_t              k_conv_offset,
        uint64_t              v_conv_offset,
        uint64_t              a_log_offset,
        uint64_t              dt_bias_offset,
        uint64_t              output_norm_offset,
        uint32_t              n_heads,
        uint32_t              n_tokens,
        float                 gate_lower_bound,
        float                 norm_eps);

#define DS4_GPU_GLM53_KDA_WINDOW_ROWS 8u

typedef struct ds4_gpu_glm53_kda_kept {
    ds4_gpu_tensor *q;
    ds4_gpu_tensor *k;
    ds4_gpu_tensor *v;
    ds4_gpu_tensor *raw_gate;
    ds4_gpu_tensor *raw_beta;
} ds4_gpu_glm53_kda_kept;

int ds4_gpu_glm53_kda_window(
        ds4_gpu_tensor               *out,
        ds4_gpu_tensor               *out_half,
        const ds4_gpu_tensor         *conv_state,
        ds4_gpu_tensor               *conv_next,
        const ds4_gpu_tensor         *recurrent_state,
        ds4_gpu_tensor               *recurrent_next,
        ds4_gpu_tensor               *q,
        ds4_gpu_tensor               *k,
        ds4_gpu_tensor               *v,
        ds4_gpu_tensor               *raw_gate,
        const ds4_gpu_tensor         *raw_beta,
        const ds4_gpu_tensor         *output_gate,
        const ds4_gpu_glm53_kda_kept *kept,
        const void                   *model_map,
        uint64_t                      model_size,
        uint64_t                      q_conv_offset,
        uint64_t                      k_conv_offset,
        uint64_t                      v_conv_offset,
        uint64_t                      a_log_offset,
        uint64_t                      dt_bias_offset,
        uint64_t                      output_norm_offset,
        uint32_t                      n_heads,
        uint32_t                      n_tokens,
        float                         gate_lower_bound,
        float                         norm_eps);

int ds4_gpu_glm53_kda_window_keep(
        ds4_gpu_tensor               *scratch,
        const ds4_gpu_tensor         *conv_state,
        ds4_gpu_tensor               *conv_next,
        const ds4_gpu_tensor         *recurrent_state,
        ds4_gpu_tensor               *recurrent_next,
        const ds4_gpu_glm53_kda_kept *kept,
        const void                   *model_map,
        uint64_t                      model_size,
        uint64_t                      q_conv_offset,
        uint64_t                      k_conv_offset,
        uint64_t                      v_conv_offset,
        uint64_t                      a_log_offset,
        uint64_t                      dt_bias_offset,
        uint32_t                      n_heads,
        uint32_t                      n_keep,
        float                         gate_lower_bound);

int ds4_gpu_glm53_dfly_acorr_block_add_tensor(
        ds4_gpu_tensor       *ctx_read,
        const ds4_gpu_tensor *q_abs,
        const ds4_gpu_tensor *block_latents,
        const ds4_gpu_tensor *gate_logits,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_bias_offset,
        uint64_t              rel_bias_offset,
        uint64_t              sink_offset,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              slot,
        uint32_t              bias_stride,
        float                 scale);

typedef struct ds4_decode_graph_key {
    uint32_t il;
    uint32_t island;
    uint32_t variant;
    uint32_t _pad;
    void    *cur_hc;
    void    *after_attn_hc;
    void    *after_ffn_hc;
    void    *attn_norm;
} ds4_decode_graph_key;

int  ds4_gpu_decode_graphs_supported(void);
int  ds4_gpu_decode_graph_begin(const ds4_decode_graph_key *key);
int  ds4_gpu_decode_graph_end(const ds4_decode_graph_key *key);
void ds4_gpu_decode_graph_abort(const ds4_decode_graph_key *key);
void ds4_gpu_decode_graphs_invalidate(void);

#define DS4_QWEN4_HC_CHUNKS 8
int ds4_gpu_core_matvec_q8_0_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
                                            uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x);
int ds4_gpu_core_matvec_q4_0_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
                                            uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x);
int ds4_gpu_core_matmul_q4_0_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
                                            uint32_t in_dim, uint32_t out_dim,
                                            const ds4_gpu_tensor *x, uint32_t n_rows);
int ds4_gpu_core_matvec_q4_0_weights_gated_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
                                                  uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x,
                                                  const ds4_gpu_tensor *stop_flag);
int ds4_gpu_core_matvec_q4_0_swiglu_gated_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *wg,
                                                 const ds4_gpu_tensor *wu, uint32_t in_dim, uint32_t out_dim,
                                                 const ds4_gpu_tensor *x, const ds4_gpu_tensor *stop_flag);
int ds4_gpu_core_matvec_q4_0_pair_gated_tensor(ds4_gpu_tensor *out0, ds4_gpu_tensor *out1,
                                               const ds4_gpu_tensor *w0, const ds4_gpu_tensor *w1,
                                               uint32_t in_dim, uint32_t out0_dim, uint32_t out1_dim,
                                               const ds4_gpu_tensor *x, const ds4_gpu_tensor *stop_flag);
int ds4_gpu_core_matvec_q4_0_grouped_gated_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
                                                  uint32_t in_dim, uint32_t out_dim, uint32_t n_groups,
                                                  const ds4_gpu_tensor *x, const ds4_gpu_tensor *stop_flag);
int ds4_gpu_core_argmax_tensor(ds4_gpu_tensor *out_idx, ds4_gpu_tensor *scratch,
                               const ds4_gpu_tensor *logits, uint32_t n_vocab);
int ds4_gpu_core_argmax_prob_tensor(ds4_gpu_tensor *out_idx, ds4_gpu_tensor *out_prob, ds4_gpu_tensor *scratch,
                                    const ds4_gpu_tensor *logits, uint32_t n_vocab);
int ds4_gpu_core_argmax_prob_gated_tensor(ds4_gpu_tensor *out_idx, ds4_gpu_tensor *out_prob, ds4_gpu_tensor *scratch,
                                          const ds4_gpu_tensor *logits, uint32_t n_vocab,
                                          const ds4_gpu_tensor *stop_flag);
int ds4_gpu_core_conf_update_tensor(ds4_gpu_tensor *state, const ds4_gpu_tensor *prob, float tau, float keep_tau);
int ds4_gpu_core_argmax_rows_tensor(ds4_gpu_tensor *out_idx, const ds4_gpu_tensor *logits,
                                    uint32_t n_vocab, uint32_t n_rows);
int ds4_gpu_core_index_map_tensor(ds4_gpu_tensor *idx, const ds4_gpu_tensor *map, uint32_t n_map);
int ds4_gpu_core_fill_causal_keys_tensor(
        ds4_gpu_tensor *const *keys,
        uint32_t               n_keys,
        ds4_gpu_tensor        *ac_sel,
        uint32_t               at,
        uint32_t               n);
int ds4_gpu_qwen4_decode_fusions_enabled(void);
int ds4_gpu_qwen4_hc_combine_norm_tensor(
        ds4_gpu_tensor *next_R, const ds4_gpu_tensor *blk, const ds4_gpu_tensor *old_inj,
        ds4_gpu_tensor *xn, ds4_gpu_tensor *inj_part, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t gamma_offset, uint64_t inject_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc, uint32_t n_inject, float eps);
int ds4_gpu_qwen4_q8_pair_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight0_offset,
        uint64_t                weight1_offset,
        uint64_t                in_dim,
        uint64_t                out0_dim,
        uint64_t                out1_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);
int ds4_gpu_qwen4_hc_norm_tensor(
        ds4_gpu_tensor *xn, ds4_gpu_tensor *inj_part, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t gamma_offset, uint64_t inject_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc, uint32_t n_inject, float eps,
        ds4_gpu_tensor *xn_h);
int ds4_gpu_qwen4_hc_mix_rows_takes(uint32_t n_tokens, uint32_t weight_type, uint32_t n_rank);
int ds4_gpu_qwen4_rows_forms_disabled(void);
int ds4_gpu_qwen4_hc_gate_mix_tensor(
        ds4_gpu_tensor *mixed, const ds4_gpu_tensor *xn, const ds4_gpu_tensor *lo,
        const void *model_map, uint64_t model_size, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc, uint32_t n_rank);
int ds4_gpu_qwen4_hc_gate_mix_nsg_tensor(
        ds4_gpu_tensor *mixed, const ds4_gpu_tensor *xn, const ds4_gpu_tensor *lo,
        const void *model_map, uint64_t model_size, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc, uint32_t n_rank, uint32_t nsg);
int ds4_gpu_qwen4_hc_combine_tensor(
        ds4_gpu_tensor *R, const ds4_gpu_tensor *out, const ds4_gpu_tensor *inj,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc);
#if !defined(DS4_ROCM_BUILD)
int ds4_gpu_qwen4_matmul_q8_0_hc_combine_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *R, const ds4_gpu_tensor *inj,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
        uint32_t n_tok, uint32_t n_hc);
#endif
int ds4_gpu_qwen4_conv_stream_tensor(
        ds4_gpu_tensor *x, ds4_gpu_tensor *state,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t n_tokens, uint32_t n_channels, uint32_t conv_kernel, bool apply_silu);
int ds4_gpu_qwen4_gdn_prep_tensor(
        ds4_gpu_tensor *qkv, ds4_gpu_tensor *a, ds4_gpu_tensor *b,
        const void *model_map, uint64_t model_size, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint32_t n_tokens, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim);
void ds4_gpu_set_verify_rows_exact(uint32_t rows);
uint32_t ds4_gpu_verify_rows_exact(void);
int ds4_gpu_qwen4_gdn_scan_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *state, const ds4_gpu_tensor *qkv,
        const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
        uint32_t n_tokens, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        ds4_gpu_tensor *snap_state, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_state, uint32_t snap2_tok,
        ds4_gpu_tensor *snap3_state, uint32_t snap3_tok);
int ds4_gpu_core_concat_rows_tensor(
        ds4_gpu_tensor *dst, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
        uint32_t n_rows, uint32_t a_cols, uint32_t b_cols);
int ds4_gpu_qwen4_gdn_out_tensor(
        ds4_gpu_tensor *o, const ds4_gpu_tensor *z,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t n_tokens, uint32_t n_head, uint32_t head_dim, float eps,
        ds4_gpu_tensor *o_h, uint32_t f32_from);
int ds4_gpu_qwen4_ple_gate_tensor(
        ds4_gpu_tensor *gated, ds4_gpu_tensor *normed, const ds4_gpu_tensor *R,
        const ds4_gpu_tensor *key, const ds4_gpu_tensor *value,
        const void *model_map, uint64_t model_size,
        uint64_t g_key_offset, uint64_t g_query_offset, uint64_t g_conv_offset,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc, float eps);
int ds4_gpu_qwen4_ple_conv_tensor(
        ds4_gpu_tensor *R, const ds4_gpu_tensor *gated, const ds4_gpu_tensor *normed,
        ds4_gpu_tensor *history, const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_channels, uint32_t conv_kernel, uint32_t dilation,
        ds4_gpu_tensor *snap_history, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_history, uint32_t snap2_tok,
        ds4_gpu_tensor *snap3_history, uint32_t snap3_tok);
int ds4_gpu_qwen4_multi_gemv_tensor(
        const ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t in_dim, uint32_t n_out,
        ds4_gpu_tensor *const *outs, const void *model_map, uint64_t model_size,
        const uint64_t *offsets, const uint32_t *types, const uint32_t *out_rows);
int ds4_gpu_qwen4_q_multi_gemv_tensor(
        ds4_gpu_tensor *q_out, uint64_t q_offset, uint32_t q_rows,
        const ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t in_dim, uint32_t n_out,
        ds4_gpu_tensor *const *outs, const void *model_map, uint64_t model_size,
        const uint64_t *offsets, const uint32_t *types, const uint32_t *out_rows);
int ds4_gpu_qwen4_router_topk_tensor(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size, uint64_t gate_offset,
        uint32_t gate_type, uint32_t in_dim, ds4_gpu_tensor *shared_gate,
        uint32_t n_tokens, uint32_t n_expert, uint32_t n_used);
void ds4_gpu_qwen4_set_rope(const float *freq, uint32_t n_pairs, float mscale);
int ds4_gpu_qwen4_attn_prep_tensor(
        ds4_gpu_tensor *q_out, ds4_gpu_tensor *gate_out, ds4_gpu_tensor *k_cache, ds4_gpu_tensor *v_cache,
        ds4_gpu_tensor *iq_out, ds4_gpu_tensor *ik_cache,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kproj, const ds4_gpu_tensor *vproj,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *ik, const ds4_gpu_tensor *pos3,
        const void *model_map, uint64_t model_size,
        uint64_t g_q_offset, uint64_t g_k_offset, uint64_t g_iq_offset,
        uint32_t n_tokens, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rot,
        uint32_t n_idx_head, uint32_t idx_dim, uint32_t pos0, uint32_t cache_cap,
        float rope_base, float eps);
int ds4_gpu_core_attn_prep_tensor(
        ds4_gpu_tensor *q_out, ds4_gpu_tensor *gate_out, ds4_gpu_tensor *k_cache, ds4_gpu_tensor *v_cache,
        ds4_gpu_tensor *iq_out, ds4_gpu_tensor *ik_cache,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kproj, const ds4_gpu_tensor *vproj,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *ik, const ds4_gpu_tensor *pos3,
        const void *model_map, uint64_t model_size,
        uint64_t g_q_offset, uint64_t g_k_offset, uint64_t g_iq_offset,
        uint32_t n_tokens, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rot,
        uint32_t n_idx_head, uint32_t idx_dim, uint32_t pos0, uint32_t cache_cap,
        float rope_base, float eps, const float *rope_freq, float rope_mscale);
int ds4_gpu_qwen4_idx_block_key_tensor(
        ds4_gpu_tensor *block_key, const ds4_gpu_tensor *ik_cache, const ds4_gpu_tensor *pos3,
        const void *model_map, uint64_t model_size, uint64_t g_ik_offset,
        uint32_t block0, uint32_t n_blocks, uint32_t ratio, uint32_t idx_dim, uint32_t n_rot,
        float rope_base, float eps);
int ds4_gpu_core_indexer_block_scores_tensor(
        ds4_gpu_tensor *score, ds4_gpu_tensor *tile_max, const ds4_gpu_tensor *iq, const ds4_gpu_tensor *block_key,
        uint32_t n_tokens, uint32_t n_blocks, uint32_t n_idx_head, uint32_t idx_dim,
        uint32_t pos0, uint32_t ratio);
int ds4_gpu_core_indexer_topk_radix_tensor(
        ds4_gpu_tensor *sel, const ds4_gpu_tensor *score, const ds4_gpu_tensor *tile_max,
        uint32_t n_blocks, uint32_t n_tokens, uint32_t top_k);
int ds4_gpu_core_expand_block_selection_tensor(
        ds4_gpu_tensor *sel_tokens, ds4_gpu_tensor *n_sel, const ds4_gpu_tensor *sel_blocks,
        uint32_t n_tokens, uint32_t n_sel_blocks, uint32_t ratio, uint32_t pos0, uint32_t sel_stride);
uint64_t ds4_gpu_core_gqa_attn_part_floats(uint32_t n_tokens, uint32_t n_head, uint32_t head_dim);
int ds4_gpu_qwen4_attn_decode_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *sel_tokens, const ds4_gpu_tensor *n_sel, ds4_gpu_tensor *part,
        uint32_t n_tokens, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t pos0, bool use_sel, uint32_t sel_stride, float scale);
int ds4_gpu_core_gqa_attn_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *sel_tokens, const ds4_gpu_tensor *n_sel, ds4_gpu_tensor *part,
        uint32_t n_tokens, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t pos0, bool use_sel, uint32_t sel_stride, float scale,
        uint32_t kv_window0, uint32_t kv_window_stride);
int ds4_gpu_core_moe_mv_mid_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim,
        uint64_t shared_gate_offset, uint64_t shared_up_offset, uint32_t shared_type);
int ds4_gpu_core_moe_mv_down_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t ff_dim, uint32_t out_dim,
        uint64_t shared_down_offset, uint32_t shared_type);
int ds4_gpu_core_moe_mv_down_reduce_tensor(
        ds4_gpu_tensor *part, ds4_gpu_tensor *out, ds4_gpu_tensor *R,
        const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *shared_gate, const ds4_gpu_tensor *inj,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t ff_dim,
        uint32_t out_dim, uint64_t shared_down_offset, uint32_t shared_type, uint32_t n_hc);
int ds4_gpu_core_moe_mv_down_reduce_sh_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *R,
        const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *shared_gate, const ds4_gpu_tensor *sh_out, const ds4_gpu_tensor *inj,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t ff_dim,
        uint32_t out_dim, uint32_t n_hc);
int ds4_gpu_core_moe_mv_shared_mid_q8_t1_tensor(
        ds4_gpu_tensor *sh_mid, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size,
        uint64_t shared_gate_offset, uint64_t shared_up_offset,
        uint32_t in_dim, uint32_t ff_dim);
int ds4_gpu_core_moe_mv_shared_down_q8_t1_tensor(
        ds4_gpu_tensor *sh_out, const ds4_gpu_tensor *sh_mid,
        const void *model_map, uint64_t model_size,
        uint64_t shared_down_offset, uint32_t ff_dim, uint32_t out_dim);
int ds4_gpu_core_moe_mv_mid_streamed_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const ds4_gpu_stream_expert_table *table, const int32_t *expert_ids, uint32_t n_ids,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_slots, uint32_t in_dim, uint32_t ff_dim);
int ds4_gpu_core_moe_mv_mid_relu2_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim, float clamp_scale);
int ds4_gpu_core_moe_mv_mid_streamed_relu2_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const ds4_gpu_stream_expert_table *table, const int32_t *expert_ids, uint32_t n_ids,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_slots, uint32_t in_dim, uint32_t ff_dim,
        float clamp_scale);
int ds4_gpu_core_moe_mv_down_streamed_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const ds4_gpu_stream_expert_table *table, const int32_t *expert_ids, uint32_t n_ids,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_slots, uint32_t ff_dim, uint32_t out_dim);
int ds4_gpu_core_moe_mv_mid_grouped_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, uint32_t list_cap,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim);
int ds4_gpu_core_moe_mv_down_grouped_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, uint32_t list_cap,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t ff_dim, uint32_t out_dim);
int ds4_gpu_core_moe_mv_mid_direct_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim,
        uint64_t shared_gate_offset, uint64_t shared_up_offset, uint32_t shared_type);
int ds4_gpu_core_moe_mv_mid_direct_rows_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim,
        uint64_t shared_gate_offset, uint64_t shared_up_offset, uint32_t shared_type, uint32_t rows_a_simdgroup);
int ds4_gpu_core_moe_mv_down_direct_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t ff_dim, uint32_t out_dim,
        uint64_t shared_down_offset, uint32_t shared_type);
bool ds4_gpu_core_moe_mv_tiled_enabled(void);
uint64_t ds4_gpu_core_moe_mv_tiled_shared_fast_calls(void);
bool ds4_gpu_core_moe_mv_tiled_supported(
        uint32_t gate_type, uint32_t down_type, uint32_t n_total_expert,
        uint32_t n_tokens, uint32_t n_slots, uint32_t in_dim, uint32_t ff_dim);
int ds4_gpu_core_moe_mv_tiles_plan_tensor(
        const ds4_gpu_tensor *selected, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t gate_type, uint32_t down_type, uint32_t ff_dim, uint32_t out_dim,
        uint32_t own_first, uint32_t own_count);
int ds4_gpu_core_moe_mv_mid_tiled_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim, float swiglu_clamp,
        uint64_t shared_gate_offset, uint64_t shared_up_offset, uint32_t shared_type);
int ds4_gpu_core_moe_mv_mid_relu2_tiled_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim, float clamp_scale);
int ds4_gpu_core_moe_mv_down_tiled_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t ff_dim, uint32_t out_dim,
        uint64_t shared_down_offset, uint32_t shared_type);
int ds4_gpu_core_moe_tiled_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
        uint32_t gate_type, uint32_t up_type, uint32_t down_type,
        uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        uint32_t n_total_expert, uint32_t n_slots, float swiglu_clamp, uint32_t layer_index,
        const ds4_gpu_tensor *x, uint32_t n_tokens, ds4_gpu_moe_sum_format sum_format);
int ds4_gpu_core_moe_reduce_norm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *part, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *selected, int partial_i64,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t n_slots, uint32_t part_stride, uint32_t dim, float eps);
int ds4_gpu_core_moe_exact_add_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint32_t n);
int ds4_gpu_core_moe_exact_to_f32_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *in, uint32_t n);
int ds4_gpu_core_moe_exact_add_compact_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a,
                                             const ds4_gpu_tensor *b, uint32_t rows, uint32_t dim);
int ds4_gpu_core_moe_exact_to_f32_compact_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
                                                uint32_t rows, uint32_t dim);
int ds4_gpu_core_moe_router_sigmoid_topk_tensor(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, const ds4_gpu_tensor *logits,
        const void *model_map, uint64_t model_size, uint64_t bias_offset,
        uint32_t n_tokens, uint32_t n_expert, uint32_t n_used, float floor);
int ds4_gpu_core_kv_store_tensor(
        ds4_gpu_tensor *k_cache, ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        uint32_t n_tokens, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t cap, uint32_t pos0, bool ring);
int ds4_gpu_core_rope_span_tensor(
        ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t n_head, uint32_t head_dim, uint32_t rot_dim,
        uint32_t rot_offset, uint32_t pos0, uint32_t n_ctx_orig, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow, const char *label);
int ds4_gpu_core_indexer_scores_batch_grouped_tensor(
        ds4_gpu_tensor *scores, const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache, uint32_t n_rows, uint32_t n_tokens, uint32_t pos0,
        uint32_t row_group_size, uint32_t n_head, uint32_t head_dim, float scale, uint32_t key_format,
        bool tiled_f32);
int ds4_gpu_core_indexer_scores_batch_tensor(
        ds4_gpu_tensor *scores, const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache, uint32_t n_rows, uint32_t n_tokens, uint32_t pos0,
        uint32_t pool_size, uint32_t n_head, uint32_t head_dim, float scale, uint32_t key_format);
int ds4_gpu_core_kv_store_at_tensor(
        ds4_gpu_tensor *k_cache, ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        uint32_t n_tokens, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t cap, uint32_t pos0, bool ring, const ds4_gpu_tensor *pos_base);
#define DS4_GPU_ROUND_ARENA_WORDS 40u
#define DS4_GPU_ROUND_RING_WORDS 18u
#define DS4_GPU_ROUND_MAX_ROWS 16u
int ds4_gpu_core_round_accept_tensor(ds4_gpu_tensor *arena, const ds4_gpu_tensor *stops, uint32_t n_stops,
                                     ds4_gpu_tensor *ring, uint32_t ring_slots);
int ds4_gpu_core_window_mask_tensor(
        ds4_gpu_tensor *mask, uint32_t n_tokens, uint32_t cap, uint32_t window, uint32_t pos0, uint32_t n_keys);
int ds4_gpu_core_attention_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *mask,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_keys, uint32_t cap,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim);
int ds4_gpu_core_attention_decode_causal_ok(uint32_t n_tokens, uint32_t pos0, uint32_t n_head, uint32_t n_head_kv,
                                            uint32_t head_dim);
int ds4_gpu_core_attention_decode_window_ok(uint32_t n_tokens, uint32_t pos0, uint32_t n_keys, uint32_t cap,
                                            uint32_t window, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim);
int ds4_gpu_core_attention_decode_window_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_keys, uint32_t cap, uint32_t window,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim);
int ds4_gpu_core_attention_decode_rows_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *mask,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_keys, uint32_t cap,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim);
int ds4_gpu_core_rms_norm_residual_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *stream, const ds4_gpu_tensor *branch,
        const void *model_map, uint64_t model_size,
        uint64_t scale_offset, uint64_t alpha_offset, uint64_t beta_offset,
        uint32_t n, uint32_t rows, float eps);
int ds4_gpu_core_rms_norm_residual_norm_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *norm_out, const ds4_gpu_tensor *stream, const ds4_gpu_tensor *branch,
        const void *model_map, uint64_t model_size,
        uint64_t scale_offset, uint64_t alpha_offset, uint64_t beta_offset, uint64_t norm_offset,
        uint32_t n, uint32_t rows, float eps, float norm_eps);
int ds4_gpu_core_rms_norm_gate_rows_tensor(
        ds4_gpu_tensor *x, const ds4_gpu_tensor *gate, uint32_t rows, uint32_t n, float eps);
int ds4_gpu_core_moe_reduce_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *part, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *shared_gate, const ds4_gpu_tensor *shared, ds4_gpu_tensor *R, const ds4_gpu_tensor *inj,
        uint32_t n_tokens, uint32_t n_slots, uint32_t part_stride, uint32_t dim, uint32_t n_hc);
int ds4_gpu_core_moe_tp_owner_mask_tensor(ds4_gpu_tensor *selected, uint32_t n,
                                       uint32_t first, uint32_t count);
void ds4_gpu_core_moe_set_expert_window(uint32_t first, uint32_t count);
int ds4_gpu_core_moe_routed_rows_disabled(void);
void ds4_gpu_qwen4_set_attn_kv_window(uint32_t kv0, uint32_t kv_stride);
int ds4_gpu_qwen4_matmul_q8_0_cols_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              col0,
        uint64_t              cols,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);
int ds4_gpu_core_moe_reduce_owned_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *part, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *shared_gate, const ds4_gpu_tensor *shared, const ds4_gpu_tensor *selected,
        uint32_t n_tokens, uint32_t n_slots, uint32_t part_stride, uint32_t dim);
int ds4_gpu_core_moe_build_lists_tensor(
        ds4_gpu_tensor *lists, ds4_gpu_tensor *counts, const ds4_gpu_tensor *selected,
        uint32_t n_tokens, uint32_t n_slots, uint32_t n_expert, uint32_t list_cap);
int ds4_gpu_core_moe_mm_mid_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t n_out,
        uint32_t in_dim, uint32_t ff_dim, uint32_t list_cap);
int ds4_gpu_core_moe_mm_mid_sorted_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t n_out,
        uint32_t in_dim, uint32_t ff_dim, uint32_t list_cap);
int ds4_gpu_core_moe_mm_down_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t n_out,
        uint32_t ff_dim, uint32_t out_dim, uint32_t list_cap);
int ds4_gpu_core_moe_mm_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
        uint32_t gate_type, uint32_t up_type, uint32_t down_type,
        uint64_t gate_expert_bytes, uint64_t gate_row_bytes, uint64_t up_expert_bytes,
        uint64_t down_expert_bytes, uint64_t down_row_bytes,
        uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        uint32_t n_total_expert, uint32_t n_expert, float swiglu_clamp,
        const ds4_gpu_tensor *x, uint32_t n_tokens);
bool ds4_gpu_core_moe_mm_relu2_bf16_available(void);
int ds4_gpu_core_moe_mm_relu2_bf16_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        ds4_gpu_tensor *owned_out, ds4_gpu_tensor *scratch_xs, ds4_gpu_tensor *scratch_mids,
        const void *model_map, uint64_t model_size,
        uint64_t up_offset, uint64_t down_offset,
        uint32_t up_type, uint32_t down_type,
        uint32_t n_total_expert, uint32_t own_first, uint32_t own_count,
        uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim, uint32_t out_dim, float clamp_scale);
int ds4_gpu_qwen4_gdn_front_tensor(
        ds4_gpu_tensor *qkv, ds4_gpu_tensor *state, const ds4_gpu_tensor *mixed,
        ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
        const void *model_map, uint64_t model_size, uint64_t conv_offset,
        uint64_t alpha_offset, uint64_t beta_offset, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t conv_kernel, uint32_t in_dim, ds4_gpu_tensor *snap_state, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_state, uint32_t snap2_tok,
        ds4_gpu_tensor *snap3_state, uint32_t snap3_tok);
int ds4_gpu_qwen4_gdn_one_tensor(
        ds4_gpu_tensor *qkv, ds4_gpu_tensor *hist, const ds4_gpu_tensor *mixed,
        ds4_gpu_tensor *ga, ds4_gpu_tensor *gb, ds4_gpu_tensor *state, ds4_gpu_tensor *out, const ds4_gpu_tensor *z,
        const void *model_map, uint64_t model_size, uint64_t conv_offset,
        uint64_t alpha_offset, uint64_t beta_offset, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint64_t norm_offset, uint32_t weight_type, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t conv_kernel, uint32_t in_dim, float eps, bool gated);
int ds4_gpu_qwen4_gdn_front_window_tensor(
        ds4_gpu_tensor *qkv, ds4_gpu_tensor *state, const ds4_gpu_tensor *mixed,
        ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
        const void *model_map, uint64_t model_size, uint64_t conv_offset,
        uint64_t alpha_offset, uint64_t beta_offset, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t conv_kernel, uint32_t in_dim, ds4_gpu_tensor *snap_state, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_state, uint32_t snap2_tok,
        ds4_gpu_tensor *snap3_state, uint32_t snap3_tok);
int ds4_gpu_qwen4_gdn_front_rows_tensor(
        ds4_gpu_tensor *qkv, const ds4_gpu_tensor *mixed, ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
        const void *model_map, uint64_t model_size, uint64_t conv_offset,
        uint64_t alpha_offset, uint64_t beta_offset, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint32_t weight_type, const ds4_gpu_tensor *table, uint64_t entry0,
        const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows, uint32_t n_batch_rows,
        uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim, uint32_t conv_kernel, uint32_t in_dim);
int ds4_gpu_qwen4_vision_encode(float *out, const float *patches, const float *pos_embed, uint32_t n_patches,
                                uint32_t grid_w, const void *model_map, uint64_t model_size,
                                const ds4_qwen4_vision_weights *w);
int ds4_gpu_qwen4_dense_mm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t in_dim, uint32_t out_rows);
int ds4_gpu_qwen4_hc_lo_act_tensor(ds4_gpu_tensor *lo_act, const ds4_gpu_tensor *lo,
                                   uint32_t n_tokens, uint32_t n_hc, uint32_t n_rank);
uint64_t ds4_gpu_matmul_core_rows(uint64_t n_tok);
uint64_t ds4_gpu_matmul_half_rows(uint64_t n_tok);
void ds4_gpu_qwen4_hc_norm_half_rows(uint32_t rows);
int ds4_gpu_qwen4_hc_mix_rows_half_tensor(ds4_gpu_tensor *mixed, const ds4_gpu_tensor *u,
                                          const ds4_gpu_tensor *xn_h, uint32_t n_tokens, uint32_t n_embd,
                                          uint32_t n_hc, ds4_gpu_tensor *mixed_h);
int ds4_gpu_qwen4_hc_mix_rows_tensor(ds4_gpu_tensor *mixed, const ds4_gpu_tensor *u, const ds4_gpu_tensor *xn,
                                     uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc,
                                     ds4_gpu_tensor *mixed_h);
int ds4_gpu_qwen4_mtp_stage_tensor(
        ds4_gpu_tensor *cat, const ds4_gpu_tensor *e, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t g_e_offset, uint64_t g_h_offset,
        uint32_t n_embd, uint32_t n_hc, float eps);
int ds4_gpu_qwen4_mtp_combine_tensor(
        ds4_gpu_tensor *R_out, const ds4_gpu_tensor *proj, uint32_t n_embd, uint32_t n_hc);
int ds4_gpu_qwen4_mtp_stage_rows_tensor(
        ds4_gpu_tensor *cat, const ds4_gpu_tensor *e, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t g_e_offset, uint64_t g_h_offset,
        uint32_t n_embd, uint32_t n_hc, float eps, uint32_t n_tokens);
int ds4_gpu_qwen4_mtp_combine_rows_tensor(
        ds4_gpu_tensor *R_out, const ds4_gpu_tensor *proj, uint32_t n_embd, uint32_t n_hc, uint32_t n_tokens);
enum { DS4_GPU_QWEN4_PLE_NGRAM_MAX = 8, DS4_GPU_QWEN4_PLE_HEADS_MAX = 64 };
typedef struct {
    uint64_t mult[DS4_GPU_QWEN4_PLE_NGRAM_MAX];
    uint32_t head_offset[DS4_GPU_QWEN4_PLE_HEADS_MAX];
    uint32_t head_vocab[DS4_GPU_QWEN4_PLE_HEADS_MAX];
    int32_t prev[DS4_GPU_QWEN4_PLE_NGRAM_MAX];
    uint32_t n_ngram, per, n_heads;
    int32_t eos;
} ds4_gpu_qwen4_ple_hash;
int ds4_gpu_qwen4_ple_rows_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *bad, const ds4_gpu_tensor *tokens,
        const void *table_map, uint64_t table_map_bytes, uint64_t table_rows, uint32_t row_width,
        uint32_t n_tokens, const ds4_gpu_qwen4_ple_hash *hash);

int ds4_gpu_dflash_hc_capture_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *hc,
        uint32_t n_embd, uint32_t n_hc, uint32_t rows,
        uint32_t out_stride, uint32_t out_offset);
int ds4_gpu_dflash_conv_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *dyn,
        const void *model_map, uint64_t model_size, uint64_t base_offset,
        uint32_t n_embd, uint32_t group_size, uint32_t rows, uint32_t site);
int ds4_gpu_dflash_head_norm_rope_tensor(
        ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t rows, uint32_t n_heads, uint32_t head_dim,
        uint32_t pos0, float theta, float eps, bool rope);
int ds4_gpu_dflash_store_kv_tensor(
        ds4_gpu_tensor *ring_k, ds4_gpu_tensor *ring_v,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        uint32_t rows, uint32_t kv_dim, uint32_t pos0, uint32_t cap);
int ds4_gpu_dflash_store_kv_bf16_tensor(
        ds4_gpu_tensor *ring_k, ds4_gpu_tensor *ring_v,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        uint32_t rows, uint32_t n_kv_heads, uint32_t head_dim, uint32_t pos0, uint32_t cap);
int ds4_gpu_dflash_attention_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *scores, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *block_k, const ds4_gpu_tensor *block_v,
        const ds4_gpu_tensor *ring_k, const ds4_gpu_tensor *ring_v,
        uint32_t rows, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
        uint32_t cap, uint32_t block_pos, uint32_t ctx_lo, uint32_t n_ctx,
        uint32_t window);
int ds4_gpu_dflash_attention_causal_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *scores, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *block_k, const ds4_gpu_tensor *block_v,
        const ds4_gpu_tensor *ring_k, const ds4_gpu_tensor *ring_v,
        uint32_t rows, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
        uint32_t cap, uint32_t block_pos, uint32_t ctx_lo, uint32_t n_ctx,
        uint32_t window, bool causal);
int ds4_gpu_dflash_attention_flash_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *block_k, const ds4_gpu_tensor *block_v,
        const ds4_gpu_tensor *ring_k, const ds4_gpu_tensor *ring_v,
        uint32_t rows, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
        uint32_t cap, uint32_t block_pos, uint32_t ctx_lo, uint32_t n_ctx,
        uint32_t window, bool causal, bool kv_bf16);
int ds4_gpu_dflash_topk_tensor(
        ds4_gpu_tensor *values, ds4_gpu_tensor *indices, const ds4_gpu_tensor *x,
        uint32_t n, uint32_t rows, uint32_t k);

void ds4_gpu_pipeline_keepalive_start(void);
void ds4_gpu_pipeline_keepalive_idle(int idle);
void ds4_gpu_pipeline_keepalive_stop(void);
int ds4_gpu_bench_dispatch_modes(double peak_bw_gbs);

#ifdef __cplusplus
}
#endif

#endif
