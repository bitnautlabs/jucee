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
void ds4_gpu_qwen4_set_gdn_vh0(uint32_t vh0);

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

/* layer: own: Qwen3.8's device policy for 4-output-per-threadgroup hyper-connection decode kernels */
int ds4_gpu_qwen4_prefer_nr4_hc(void);

/* layer: own: Qwen3.8's cold-DRAM device policy for 4-output-per-threadgroup hyper-connection down projection by token count */
int ds4_gpu_qwen4_hc_down_prefer_nr4(uint32_t n_tokens);

/* layer: own: Qwen3.8's cold-DRAM device policy for tiled MoE verify vs direct_rows by token count */
int ds4_gpu_qwen4_moe_prefer_tiled(uint32_t n_tokens);

/* layer: own: Qwen3.8's 4-row-per-threadgroup F16 hyper-connection down projection across 1 to 8 rows with 0-ULP reduction */
int ds4_gpu_qwen4_hc_down_f16_tensor(
        ds4_gpu_tensor *out, uint32_t dst_stride,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint64_t in_dim, uint64_t width, const ds4_gpu_tensor *x, uint32_t n_rows);

/* layer: own: Qwen3.8's NAX prefill shared-expert Q8_0 gate+up+SwiGLU with optional FP16 output for down projection */
int ds4_gpu_qwen4_shared_mid_q8_0_tensor(
        ds4_gpu_tensor *out_mid, ds4_gpu_tensor *out_mid_half, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t n_tokens, uint32_t in_dim, uint32_t out_dim);

#ifdef __cplusplus
}
#endif

#endif
