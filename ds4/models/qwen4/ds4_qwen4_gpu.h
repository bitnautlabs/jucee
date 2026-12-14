#ifndef DS4_QWEN4_GPU_H
#define DS4_QWEN4_GPU_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* layer: own: Qwen3.8's attention prep and QSA block-key pooling fused in one rows dispatch */
int ds4_gpu_qwen4_attn_prep_block_rows_tensor(
        ds4_gpu_tensor *q_out, ds4_gpu_tensor *gate_out, ds4_gpu_tensor *iq_out,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kproj, const ds4_gpu_tensor *vproj,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *ik,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        const void *model_map, uint64_t model_size,
        uint64_t g_q_offset, uint64_t g_k_offset, uint64_t g_iq_offset, uint64_t g_ik_offset,
        uint32_t ratio, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rot,
        uint32_t n_idx_head, uint32_t idx_dim, float rope_base, float eps);

/* layer: own: Qwen3.8's batched gated delta-net scan and gated RMS-norm fused per (value head, session) */
int ds4_gpu_qwen4_gdn_scan_out_rows_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *ga, const ds4_gpu_tensor *gb,
        const ds4_gpu_tensor *z, const void *model_map, uint64_t model_size, uint64_t norm_offset,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows,
        uint32_t n_batch_rows, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t qkv_stride, uint32_t out_stride, float eps);

typedef struct {
    ds4_gpu_tensor *frontier;
    uint32_t r_row;
    uint32_t prime_slot;
} ds4_gpu_qwen4_mtp_frontier_row;

/* layer: own: Qwen3.8's batched MTP frontier gather and save in one compute dispatch */
int ds4_gpu_qwen4_mtp_frontier_swap_tensor(
        ds4_gpu_tensor *hc_u, const ds4_gpu_tensor *R,
        ds4_gpu_tensor *table, uint64_t table_offset,
        const ds4_gpu_qwen4_mtp_frontier_row *rows, uint32_t n_rows,
        uint32_t n_prime, uint32_t n_r_rows, uint32_t hc_dim);

#define DS4_GPU_QWEN4_GDN_ROW_SNAP2_BYTES 64u

typedef struct {
    ds4_gpu_tensor *snap2_state;
    ds4_gpu_tensor *snap2_hist;
} ds4_gpu_qwen4_gdn_snap2;

/* layer: own: Qwen3.8's delta-net row table with second-draft snapshot addresses for depth-2 batch verify */
int ds4_gpu_qwen4_gdn_rows_stage_snap2(
        ds4_gpu_tensor *table, uint64_t entry0,
        const ds4_gpu_qwen4_gdn_row *rows, const ds4_gpu_qwen4_gdn_snap2 *snap2, uint32_t n_rows);

/* layer: own: Qwen3.8's n-gram convolution row table with second-draft snapshot addresses for depth-2 batch verify */
int ds4_gpu_qwen4_ple_rows_stage_snap2(
        ds4_gpu_tensor *table, uint64_t entry0,
        const ds4_gpu_qwen4_gdn_row *rows, const ds4_gpu_qwen4_gdn_snap2 *snap2, uint32_t n_rows);

#ifdef __cplusplus
}
#endif

#endif
