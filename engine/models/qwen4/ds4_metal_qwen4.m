#include "models/qwen4/ds4_qwen4_gpu.h"

int ds4_gpu_qwen4_matmul_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_gpu_matmul_q8_0_tensor_impl(out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_tok,
        ds4_gpu_device_name_contains("M3 Ultra"));
}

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
        uint64_t              n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if ((in_dim & 31u) || (col0 & 31u) || (cols & 31u) || cols == 0 || col0 + cols > in_dim) return 0;
    return ds4_gpu_matmul_q8_0_legacy_tensor(out, model_map, model_size,
                                             weight_offset + col0 / 32u * 34u, cols, out_dim,
                                             in_dim / 32u * 34u, x, n_tok, false, false);
}

/* layer: own: Qwen3.8's rows forms, whether they run or the forms before them */
int ds4_gpu_qwen4_rows_forms_disabled(void) {
    static int off = -1;
    if (off < 0) {
        const char *e = getenv("DS4_METAL_DISABLE_QWEN4_ROWS_FORMS");
        off = e && e[0] && strcmp(e, "0") != 0;
        if (off) {
            fprintf(stderr, "ds4: Qwen3.8 runs the forms before its rows forms: the session batches' delta-net "
                            "front as alpha/beta projections, convolution and prep, their n-gram convolution a session "
                            "at a time and their output projection's add a row at a time at 2 to 8 rows, and the "
                            "hyper-connection gate mix at 5 to 8 rows in pairs or a row at a time wherever it runs "
                            "(the session batches, a verify window, the batch drafter); one-row decode is unchanged "
                            "(DS4_METAL_DISABLE_QWEN4_ROWS_FORMS=1)\n");
        }
    }
    return off;
}

static bool qwen4_combine_rows_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DS4_QWEN4_COMBINE_ROWS"); on = !(e && strcmp(e, "0") == 0); }
    return on != 0 && !ds4_gpu_qwen4_rows_forms_disabled();
}

int ds4_gpu_qwen4_matmul_q8_0_hc_combine_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *R,
        const ds4_gpu_tensor *inj,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_tok,
        uint32_t              n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if ((in_dim & 31u) != 0 || in_dim > UINT32_MAX || out_dim == 0 || out_dim > UINT32_MAX ||
        n_tok == 0 || n_hc == 0 || n_hc > 8u) return 0;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> rbuf = ds4_gpu_tensor_buffer(R);
        id<MTLBuffer> ibuf = ds4_gpu_tensor_buffer(inj);
        if (!xbuf || !outbuf || !rbuf || !ibuf ||
            ds4_gpu_tensor_bytes(x) < (uint64_t)n_tok * in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < (uint64_t)n_tok * out_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(R) < (uint64_t)n_tok * out_dim * n_hc * sizeof(float) ||
            ds4_gpu_tensor_bytes(inj) < (uint64_t)n_tok * n_hc * DS4_QWEN4_HC_CHUNKS * n_hc * sizeof(float)) {
            fprintf(stderr, "ds4: Metal Q8_0 combine matvec received undersized buffers\n");
            return 0;
        }
        const uint64_t row_bytes = in_dim / 32u * 34u;
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, weight_bytes, &inner_offset);
        if (!wbuf) return 0;
        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        mv_args.ne11 = mv_args.ne1 = (int32_t)n_tok;
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        if (out_dim > 65536u) mv_dispatch.nsg = 8;
        mv_args.nr0 = mv_dispatch.nr0;
        struct { uint32_t n_embd, n_hc; } hc_args = { (uint32_t)out_dim, n_hc };
        const bool rows = n_tok >= 2u && n_tok <= 8u && qwen4_combine_rows_on();
        char fn[48];
        if (rows) snprintf(fn, sizeof(fn), "kernel_qwen4_mv_q8_0_hc_combine_tok%u", n_tok);
        else snprintf(fn, sizeof(fn), "kernel_qwen4_mv_q8_0_hc_combine");
        if (rows) mv_dispatch.smem = 32u * (NSUInteger)mv_dispatch.nr0 * n_tok * sizeof(float);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, mv_dispatch.nsg);
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setBuffer:rbuf offset:ds4_gpu_tensor_offset(R) atIndex:4];
        [enc setBuffer:ibuf offset:ds4_gpu_tensor_offset(inj) atIndex:5];
        [enc setBytes:&hc_args length:sizeof(hc_args) atIndex:6];
        [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) / (NSUInteger)mv_dispatch.nr0,
                                              rows ? 1u : (NSUInteger)n_tok, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, rows ? "Q8_0 combine rows matvec" : "Q8_0 combine matvec") ? 1 : 0;
    }
}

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
        uint64_t                n_tok) {
    if (n_tok > 1u && ds4_gpu_device_name_contains("M3 Ultra")) return 0;
    return ds4_gpu_matmul_q8_0_pair_impl(out0, out1, model_map, model_size, weight0_offset, weight1_offset, in_dim, out0_dim, out1_dim, x, n_tok, true, false);
}

enum {
    QWEN4_K_HC_NORM_F16 = 0,
    QWEN4_K_HC_NORM_F32,
    QWEN4_K_HC_NORM_Q8,
    QWEN4_K_HC_NORM_REUSE_F16,
    QWEN4_K_HC_NORM_REUSE_F32,
    QWEN4_K_HC_NORM_REUSE_Q8,
    QWEN4_K_HC_GATE_MIX_F16,
    QWEN4_K_HC_GATE_MIX_F16_PF,
    QWEN4_K_HC_GATE_MIX_Q8_PF,
    QWEN4_K_HC_GATE_MIX_F32,
    QWEN4_K_HC_GATE_MIX_Q8,
    QWEN4_K_HC_GATE_MIX_PAIR_F16,
    QWEN4_K_HC_GATE_MIX_PAIR_F16_PF,
    QWEN4_K_HC_GATE_MIX_PAIR_F32,
    QWEN4_K_HC_GATE_MIX_PAIR_Q8,
    QWEN4_K_HC_GATE_MIX_QUAD_F16_PF,
    QWEN4_K_HC_GATE_MIX_TRI_F16_PF,
    QWEN4_K_HC_GATE_MIX_ROWS5_F16_PF,
    QWEN4_K_HC_GATE_MIX_ROWS6_F16_PF,
    QWEN4_K_HC_GATE_MIX_ROWS7_F16_PF,
    QWEN4_K_HC_GATE_MIX_ROWS8_F16_PF,
    QWEN4_K_MULTI_GEMV,
    QWEN4_K_HC_COMBINE,
    QWEN4_K_CONV_STREAM,
    QWEN4_K_GDN_PREP,
    QWEN4_K_GDN_SCAN,
    QWEN4_K_GDN_SCAN_R4,
    QWEN4_K_GDN_OUT,
    QWEN4_K_PLE_GATE,
    QWEN4_K_PLE_CONV,
    QWEN4_K_ROUTER,
    QWEN4_K_IDX_BLOCK_KEY,
    QWEN4_K_HC_COMBINE_NORM,
    QWEN4_K_MTP_STAGE,
    QWEN4_K_MTP_COMBINE,
    QWEN4_K_GDN_FRONT,
    QWEN4_K_DENSE_MM,
    QWEN4_K_DENSE_MM_REDUCE,
    QWEN4_K_BATCH_MM_Q8_T1,
    QWEN4_K_BATCH_MM_Q8_T2,
    QWEN4_K_GDN_SCAN_ROWS,
    QWEN4_K_CONV_STREAM_ROWS,
    QWEN4_K_GDN_SCAN_ROWS2,
    QWEN4_K_CONV_STREAM_ROWS2,
    QWEN4_K_GDN_FRONT_ROWS,
    QWEN4_K_ATTN_PREP_ROWS,
    QWEN4_K_IDX_BLOCK_KEY_ROWS,
    QWEN4_K_IDX_SCORE_ROWS,
    QWEN4_K_IDX_SELECT_ROWS,
    QWEN4_K_IDX_EXPAND_ROWS,
    QWEN4_K_ATTN_DECODE_ROWS_NPT8,
    QWEN4_K_ATTN_DECODE_ROWS_NPT4,
    QWEN4_K_ATTN_DECODE_ROWS_6X2_NPT8,
    QWEN4_K_ATTN_DECODE_ROWS_6X2_NPT4,
    QWEN4_K_ATTN_MERGE_ROWS_NPT8,
    QWEN4_K_ATTN_MERGE_ROWS_NPT4,
    QWEN4_K_ATTN_MERGE_ROWS_MAX16_NPT8,
    QWEN4_K_ATTN_MERGE_ROWS_MAX16_NPT4,
    QWEN4_K_HC_LO_ACT,
    QWEN4_K_HC_MIX_ROWS,
    QWEN4_K_HC_MIX_ROWS_HX,
    QWEN4_K_VIS_PATCH_FINISH,
    QWEN4_K_VIS_LAYERNORM,
    QWEN4_K_VIS_QKV_ROPE,
    QWEN4_K_VIS_BIAS_RESIDUAL,
    QWEN4_K_VIS_BIAS_ACT,
    QWEN4_K_MTP_STAGE_ROWS,
    QWEN4_K_MTP_COMBINE_ROWS,
    QWEN4_K_HC_NORM_F16_SBF16,
    QWEN4_K_HC_NORM_F32_SBF16,
    QWEN4_K_HC_NORM_Q8_SBF16,
    QWEN4_K_HC_NORM_REUSE_F16_SBF16,
    QWEN4_K_HC_NORM_REUSE_F32_SBF16,
    QWEN4_K_HC_NORM_REUSE_Q8_SBF16,
    QWEN4_K_HC_COMBINE_SBF16,
    QWEN4_K_PLE_GATE_SBF16,
    QWEN4_K_PLE_CONV_SBF16,
    QWEN4_K_PLE_CONV_ROWS,
    QWEN4_K_PLE_CONV_ROWS_SBF16,
    QWEN4_K_GDN_FRONT_WINDOW,
    QWEN4_K_GDN_ONE,
    QWEN4_K_PLE_ROWS,
    QWEN4_K_PLE_GATHER,
    QWEN4_K_HC_GATE_MIX_VEC4_ONE,
    QWEN4_K_HC_GATE_MIX_VEC4_ROWS2,
    QWEN4_K_HC_GATE_MIX_VEC4_ROWS3,
    QWEN4_K_HC_GATE_MIX_VEC4_ROWS4,
    QWEN4_K_HC_GATE_MIX_VEC4_ROWS5,
    QWEN4_K_HC_GATE_MIX_VEC4_ROWS6,
    QWEN4_K_HC_GATE_MIX_VEC4_ROWS7,
    QWEN4_K_HC_GATE_MIX_VEC4_ROWS8,
    QWEN4_K_MULTI_GEMV_TOK2,
    QWEN4_K_MULTI_GEMV_TOK3,
    QWEN4_K_MULTI_GEMV_TOK4,
    QWEN4_K_MULTI_GEMV_TOK5,
    QWEN4_K_MULTI_GEMV_TOK6,
    QWEN4_K_MULTI_GEMV_TOK7,
    QWEN4_K_MULTI_GEMV_TOK8,
    QWEN4_K_MULTI_GEMV_TOK16,
    QWEN4_K_ATTN_PREP_ROWS_FAST,
    QWEN4_K_ATTN_PREP_BLOCK_ROWS,
    QWEN4_K_ATTN_MERGE_ROWS_FAST_NPT8,
    QWEN4_K_ATTN_MERGE_ROWS_FAST_NPT4,
    QWEN4_K_GDN_FRONT_ROWS_SHARED2,
    QWEN4_K_GDN_FRONT_ROWS_SHARED3,
    QWEN4_K_GDN_FRONT_ROWS_SHARED4,
    QWEN4_K_GDN_FRONT_ROWS_SHARED5,
    QWEN4_K_GDN_FRONT_ROWS_SHARED6,
    QWEN4_K_GDN_FRONT_ROWS_SHARED7,
    QWEN4_K_GDN_FRONT_ROWS_SHARED8,
    QWEN4_K_GDN_SCAN_OUT_ROWS,
    QWEN4_K_ROUTER_FAST,
    QWEN4_K_MTP_FRONTIER_SWAP,
    QWEN4_K_GDN_WY_PREP,
    QWEN4_K_GDN_WY_SCAN,
    QWEN4_K_PLE_CONV_2D,
    QWEN4_K_PLE_CONV_2D_SBF16,
    QWEN4_K_PLE_CONV_HIST,
    QWEN4_K_GDN_SCAN_NORM_ONE,
    QWEN4_K_HC_GATE_MIX_VEC4_NR4_ONE,
    QWEN4_K_HC_GATE_MIX_VEC4_NR4_ROWS2,
    QWEN4_K_HC_GATE_MIX_VEC4_NR4_ROWS3,
    QWEN4_K_HC_GATE_MIX_VEC4_NR4_ROWS4,
    QWEN4_K_HC_GATE_MIX_VEC4_NR2_ROWS5,
    QWEN4_K_HC_GATE_MIX_VEC4_NR2_ROWS6,
    QWEN4_K_HC_GATE_MIX_VEC4_NR2_ROWS7,
    QWEN4_K_HC_GATE_MIX_VEC4_NR2_ROWS8,
    QWEN4_K_HC_DOWN_F16_NR4_TOK1,
    QWEN4_K_HC_DOWN_F16_NR4_TOK2,
    QWEN4_K_HC_DOWN_F16_NR4_TOK3,
    QWEN4_K_HC_DOWN_F16_NR4_TOK4,
    QWEN4_K_HC_DOWN_F16_NR4_TOK5,
    QWEN4_K_HC_DOWN_F16_NR4_TOK6,
    QWEN4_K_HC_DOWN_F16_NR4_TOK7,
    QWEN4_K_HC_DOWN_F16_NR4_TOK8,
    QWEN4_K_COUNT,
};

static const char *const qwen4_kernel_names[QWEN4_K_COUNT] = {
    "kernel_qwen4_hc_norm_f16",
    "kernel_qwen4_hc_norm_f32",
    "kernel_qwen4_hc_norm_q8",
    "kernel_qwen4_hc_norm_reuse_f16",
    "kernel_qwen4_hc_norm_reuse_f32",
    "kernel_qwen4_hc_norm_reuse_q8",
    "kernel_qwen4_hc_gate_mix_f16",
    "kernel_qwen4_hc_gate_mix_f16_pf",
    "kernel_qwen4_hc_gate_mix_q8_pf",
    "kernel_qwen4_hc_gate_mix_f32",
    "kernel_qwen4_hc_gate_mix_q8",
    "kernel_qwen4_hc_gate_mix_pair_f16",
    "kernel_qwen4_hc_gate_mix_pair_f16_pf",
    "kernel_qwen4_hc_gate_mix_pair_f32",
    "kernel_qwen4_hc_gate_mix_pair_q8",
    "kernel_qwen4_hc_gate_mix_quad_f16_pf",
    "kernel_qwen4_hc_gate_mix_tri_f16_pf",
    "kernel_qwen4_hc_gate_mix_rows5_f16_pf",
    "kernel_qwen4_hc_gate_mix_rows6_f16_pf",
    "kernel_qwen4_hc_gate_mix_rows7_f16_pf",
    "kernel_qwen4_hc_gate_mix_rows8_f16_pf",
    "kernel_qwen4_multi_gemv",
    "kernel_qwen4_hc_combine",
    "kernel_qwen4_conv_stream",
    "kernel_qwen4_gdn_prep",
    "kernel_qwen4_gdn_scan",
    "kernel_qwen4_gdn_scan_r4",
    "kernel_qwen4_gdn_out",
    "kernel_qwen4_ple_gate",
    "kernel_qwen4_ple_conv",
    "kernel_qwen4_router_topk",
    "kernel_qwen4_idx_block_key",
    "kernel_qwen4_hc_combine_norm_f16",
    "kernel_qwen4_mtp_stage",
    "kernel_qwen4_mtp_combine",
    "kernel_qwen4_gdn_front",
    "kernel_qwen4_dense_mm",
    "kernel_qwen4_dense_mm_reduce",
    "kernel_qwen4_batch_mm_q8_t1",
    "kernel_qwen4_batch_mm_q8_t2",
    "kernel_qwen4_gdn_scan_rows",
    "kernel_qwen4_conv_stream_rows",
    "kernel_qwen4_gdn_scan_rows2",
    "kernel_qwen4_conv_stream_rows2",
    "kernel_qwen4_gdn_front_rows",
    "kernel_qwen4_attn_prep_rows",
    "kernel_qwen4_idx_block_key_rows",
    "kernel_qwen4_idx_score_rows",
    "kernel_qwen4_idx_select_rows",
    "kernel_qwen4_idx_expand_rows",
    "kernel_qwen4_attn_decode_rows_npt8",
    "kernel_qwen4_attn_decode_rows_npt4",
    "kernel_qwen4_attn_decode_rows_6x2_npt8",
    "kernel_qwen4_attn_decode_rows_6x2_npt4",
    "kernel_qwen4_attn_merge_rows_npt8",
    "kernel_qwen4_attn_merge_rows_npt4",
    "kernel_qwen4_attn_merge_rows_max16_npt8",
    "kernel_qwen4_attn_merge_rows_max16_npt4",
    "kernel_qwen4_hc_lo_act",
    "kernel_qwen4_hc_mix_rows",
    "kernel_qwen4_hc_mix_rows_hx",
    "kernel_qwen4_vis_patch_finish",
    "kernel_core_vit_layernorm",
    "kernel_qwen4_vis_qkv_rope",
    "kernel_core_vit_bias_residual",
    "kernel_qwen4_vis_bias_act",
    "kernel_qwen4_mtp_stage_rows",
    "kernel_qwen4_mtp_combine_rows",
    "kernel_qwen4_hc_norm_f16_sbf16",
    "kernel_qwen4_hc_norm_f32_sbf16",
    "kernel_qwen4_hc_norm_q8_sbf16",
    "kernel_qwen4_hc_norm_reuse_f16_sbf16",
    "kernel_qwen4_hc_norm_reuse_f32_sbf16",
    "kernel_qwen4_hc_norm_reuse_q8_sbf16",
    "kernel_qwen4_hc_combine_sbf16",
    "kernel_qwen4_ple_gate_sbf16",
    "kernel_qwen4_ple_conv_sbf16",
    "kernel_qwen4_ple_conv_rows",
    "kernel_qwen4_ple_conv_rows_sbf16",
    "kernel_qwen4_gdn_front_window",
    "kernel_qwen4_gdn_one",
    "kernel_qwen4_ple_rows",
    "kernel_qwen4_ple_gather",
    "kernel_qwen4_hc_gate_mix_vec4_one",
    "kernel_qwen4_hc_gate_mix_vec4_rows2",
    "kernel_qwen4_hc_gate_mix_vec4_rows3",
    "kernel_qwen4_hc_gate_mix_vec4_rows4",
    "kernel_qwen4_hc_gate_mix_vec4_rows5",
    "kernel_qwen4_hc_gate_mix_vec4_rows6",
    "kernel_qwen4_hc_gate_mix_vec4_rows7",
    "kernel_qwen4_hc_gate_mix_vec4_rows8",
    "kernel_qwen4_multi_gemv_tok2",
    "kernel_qwen4_multi_gemv_tok3",
    "kernel_qwen4_multi_gemv_tok4",
    "kernel_qwen4_multi_gemv_tok5",
    "kernel_qwen4_multi_gemv_tok6",
    "kernel_qwen4_multi_gemv_tok7",
    "kernel_qwen4_multi_gemv_tok8",
    "kernel_qwen4_multi_gemv_tok16",
    "kernel_qwen4_attn_prep_rows_fast",
    "kernel_qwen4_attn_prep_block_rows",
    "kernel_qwen4_attn_merge_rows_fast_npt8",
    "kernel_qwen4_attn_merge_rows_fast_npt4",
    "kernel_qwen4_gdn_front_rows_shared2",
    "kernel_qwen4_gdn_front_rows_shared3",
    "kernel_qwen4_gdn_front_rows_shared4",
    "kernel_qwen4_gdn_front_rows_shared5",
    "kernel_qwen4_gdn_front_rows_shared6",
    "kernel_qwen4_gdn_front_rows_shared7",
    "kernel_qwen4_gdn_front_rows_shared8",
    "kernel_qwen4_gdn_scan_out_rows",
    "kernel_qwen4_router_topk_fast",
    "kernel_qwen4_mtp_frontier_swap",
    "kernel_qwen4_gdn_wy_prep",
    "kernel_qwen4_gdn_wy_scan",
    "kernel_qwen4_ple_conv_2d",
    "kernel_qwen4_ple_conv_2d_sbf16",
    "kernel_qwen4_ple_conv_hist_update",
    "kernel_qwen4_gdn_scan_norm_one",
    "kernel_qwen4_hc_gate_mix_vec4_nr4_one",
    "kernel_qwen4_hc_gate_mix_vec4_nr4_rows2",
    "kernel_qwen4_hc_gate_mix_vec4_nr4_rows3",
    "kernel_qwen4_hc_gate_mix_vec4_nr4_rows4",
    "kernel_qwen4_hc_gate_mix_vec4_nr2_rows5",
    "kernel_qwen4_hc_gate_mix_vec4_nr2_rows6",
    "kernel_qwen4_hc_gate_mix_vec4_nr2_rows7",
    "kernel_qwen4_hc_gate_mix_vec4_nr2_rows8",
    "kernel_qwen4_hc_down_f16_nr4_tok1",
    "kernel_qwen4_hc_down_f16_nr4_tok2",
    "kernel_qwen4_hc_down_f16_nr4_tok3",
    "kernel_qwen4_hc_down_f16_nr4_tok4",
    "kernel_qwen4_hc_down_f16_nr4_tok5",
    "kernel_qwen4_hc_down_f16_nr4_tok6",
    "kernel_qwen4_hc_down_f16_nr4_tok7",
    "kernel_qwen4_hc_down_f16_nr4_tok8",
};

static id<MTLComputePipelineState> g_qwen4_pipelines[QWEN4_K_COUNT];
static id<MTLBuffer> g_qwen4_gdn_wy_scratch;
static NSUInteger g_qwen4_gdn_wy_scratch_cap;
#define QWEN4_ATTN_ROWS_MAX 64

static int qwen4_dispatch_resident(int kernel, const void *args, size_t args_len,
                                   const ds4_core_bind *binds, int n_binds,
                                   MTLSize grid, MTLSize tg, NSUInteger tg_mem,
                                   const ds4_core_bind *resident, uint32_t n_resident) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = nil;
        if (!g_qwen4_pipelines[kernel]) {
            g_qwen4_pipelines[kernel] = ds4_gpu_get_pipeline(qwen4_kernel_names[kernel]);
            if (!g_qwen4_pipelines[kernel]) {
                static int source_skew_note;
                if (!source_skew_note) {
                    source_skew_note = 1;
                    fprintf(stderr,
                        "ds4: Qwen3.8 kernel '%s' is absent from the compiled Metal sources.\n"
                        "ds4: Metal sources are loaded from ./metal at startup, so a binary newer\n"
                        "ds4: than the working directory's metal/ files (e.g. run from an older\n"
                        "ds4: checkout) produces this error. Run from the matching checkout, update\n"
                        "ds4: metal/, or point DS4_METAL_QWEN4_SOURCE at a current qwen4.metal.\n",
                        qwen4_kernel_names[kernel]);
                }
                return 0;
            }
        }
        pipeline = g_qwen4_pipelines[kernel];
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:args_len atIndex:0];
        for (int i = 0; i < n_binds; i++) {
            [enc setBuffer:binds[i].buf offset:binds[i].off atIndex:(NSUInteger)(i + 1)];
        }
        if (tg_mem) [enc setThreadgroupMemoryLength:tg_mem atIndex:0];
        if (n_resident) {
            id<MTLResource> res[QWEN4_ATTN_ROWS_MAX * 6u];
            if (n_resident > sizeof(res) / sizeof(res[0])) return 0;
            for (uint32_t i = 0; i < n_resident; i++) res[i] = resident[i].buf;
            [enc useResources:res count:n_resident usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        }
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, qwen4_kernel_names[kernel]);
    }
}

static int qwen4_dispatch(int kernel, const void *args, size_t args_len,
                          const ds4_core_bind *binds, int n_binds,
                          MTLSize grid, MTLSize tg, NSUInteger tg_mem) {
    return qwen4_dispatch_resident(kernel, args, args_len, binds, n_binds, grid, tg, tg_mem, NULL, 0u);
}

static uint64_t qwen4_hc_row_bytes(uint32_t weight_type, uint64_t n) {
    return weight_type == 1u ? n * 2u : weight_type == 0u ? n * 4u : weight_type == 8u ? (n / 32u) * 34u : 0u;
}

static int qwen4_hc_kernel(uint32_t weight_type, int k16, int k32, int kq8) {
    return weight_type == 1u ? k16 : weight_type == 0u ? k32 : kq8;
}

int ds4_gpu_qwen4_decode_fusions_enabled(void) {
    const int override = ds4_gpu_env_bool("DS4_QWEN4_DECODE_FUSIONS");
    return override >= 0 ? override : ds4_gpu_device_name_contains("M3 Ultra");
}

int ds4_gpu_qwen4_hc_combine_norm_tensor(
        ds4_gpu_tensor *next_R, const ds4_gpu_tensor *blk, const ds4_gpu_tensor *old_inj,
        ds4_gpu_tensor *xn, ds4_gpu_tensor *inj_part, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t gamma_offset, uint64_t inject_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc, uint32_t n_inject, float eps) {
    const uint64_t dim = (uint64_t)n_embd * n_hc;
    const uint64_t wrow = qwen4_hc_row_bytes(weight_type, dim);
    struct { uint32_t n_tokens, n_embd, n_hc, n_inject; float eps; uint32_t pad0, pad1, pad2; } args =
        { n_tokens, n_embd, n_hc, n_inject, eps, 0, 0, 0 };
    ds4_core_bind b[8];
    if (weight_type != 1u || n_inject != n_hc) return 0;
    if (ds4_gpu_tensor_buffer(next_R) == ds4_gpu_tensor_buffer(R) ||
        ds4_gpu_tensor_buffer(inj_part) == ds4_gpu_tensor_buffer(old_inj)) return 0;
    if (n_tokens == 0 || n_embd == 0 || n_hc == 0 || n_hc > 8 || n_inject > 4 || wrow == 0 || (dim % 32) != 0 ||
        !ds4_core_bind_tensor(&b[0], R, n_tokens * dim * sizeof(float), "hc norm input") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, gamma_offset, dim * sizeof(float), "hc norm gamma") ||
        !ds4_core_bind_tensor(&b[3], xn, n_tokens * dim * sizeof(float), "hc norm output")) {
        return 0;
    }
    if (n_inject) {
        if (!ds4_core_bind_weight(&b[2], model_map, model_size, inject_offset, (uint64_t)n_inject * wrow, "hc inject") ||
            !ds4_core_bind_tensor(&b[4], inj_part,
                               (uint64_t)n_tokens * n_hc * DS4_QWEN4_HC_CHUNKS * n_inject * sizeof(float),
                               "hc inject partials")) {
            return 0;
        }
    } else {
        b[2] = b[1];
        b[4] = b[3];
    }
    if (!ds4_core_bind_tensor(&b[5], next_R, (uint64_t)n_tokens * dim * sizeof(float), "combine norm next R") ||
        !ds4_core_bind_tensor(&b[6], blk, (uint64_t)n_tokens * n_embd * sizeof(float), "combine norm block") ||
        !ds4_core_bind_tensor(&b[7], old_inj,
                              (uint64_t)n_tokens * n_hc * DS4_QWEN4_HC_CHUNKS * n_hc * sizeof(float),
                              "combine norm old inject")) return 0;
    args.pad2 = ((b[0].off | b[1].off | b[3].off | b[5].off | b[6].off) & 15u) == 0u && (b[2].off & 7u) == 0u ? 1u : 0u;
    return qwen4_dispatch(QWEN4_K_HC_COMBINE_NORM, &args, sizeof(args), b, 8,
        MTLSizeMake(n_hc * DS4_QWEN4_HC_CHUNKS, n_tokens, 1), MTLSizeMake(128, 1, 1), 0);
}

static inline bool qwen4_w10_on(void) {
    const char *e = getenv("DS4_QWEN4_W10");
    return !(e && e[0] && strcmp(e, "0") == 0);
}

static uint32_t g_qwen4_hc_norm_half_rows;

void ds4_gpu_qwen4_hc_norm_half_rows(uint32_t rows) {
    g_qwen4_hc_norm_half_rows = rows;
}

int ds4_gpu_qwen4_hc_norm_tensor(
        ds4_gpu_tensor *xn, ds4_gpu_tensor *inj_part, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t gamma_offset, uint64_t inject_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc, uint32_t n_inject, float eps,
        ds4_gpu_tensor *xn_h) {
    const uint64_t dim = (uint64_t)n_embd * n_hc;
    const uint64_t wrow = qwen4_hc_row_bytes(weight_type, dim);
    const uint32_t skip_rows = xn_h ? (g_qwen4_hc_norm_half_rows < n_tokens ? g_qwen4_hc_norm_half_rows : n_tokens) : 0u;
    struct { uint32_t n_tokens, n_embd, n_hc, n_inject; float eps; uint32_t write_half, skip_f32_rows, pad2; } args =
        { n_tokens, n_embd, n_hc, n_inject, eps, xn_h ? 1u : 0u, skip_rows, 0 };
    ds4_core_bind b[6];
    const int sbf = ds4_gpu_tensor_is_stream_bf16(R);
    if (n_tokens == 0 || n_embd == 0 || n_hc == 0 || n_hc > 8 || n_inject > 4 || wrow == 0 || (dim % 32) != 0 ||
        !ds4_core_bind_tensor(&b[0], R, n_tokens * dim * (sbf ? 2u : sizeof(float)), "hc norm input") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, gamma_offset, dim * sizeof(float), "hc norm gamma") ||
        !ds4_core_bind_tensor(&b[3], xn, n_tokens * dim * sizeof(float), "hc norm output")) {
        return 0;
    }
    if (n_inject) {
        if (!ds4_core_bind_weight(&b[2], model_map, model_size, inject_offset, (uint64_t)n_inject * wrow, "hc inject") ||
            !ds4_core_bind_tensor(&b[4], inj_part,
                               (uint64_t)n_tokens * n_hc * DS4_QWEN4_HC_CHUNKS * n_inject * sizeof(float),
                               "hc inject partials")) {
            return 0;
        }
    } else {
        b[2] = b[1];
        b[4] = b[3];
    }
    if (xn_h) {
        if (!ds4_core_bind_tensor(&b[5], xn_h, n_tokens * dim * sizeof(uint16_t), "hc norm half output")) return 0;
    } else {
        b[5] = b[3];
    }
    bool reuse = false;
    if (n_tokens > 2u) {
        const char *reuse_env = getenv("DS4_QWEN4_HC_NORM_REUSE");
        if (reuse_env != NULL && strcmp(reuse_env, "1") == 0) {
            reuse = true;
        } else if (reuse_env == NULL || strcmp(reuse_env, "0") != 0) {
            reuse = n_embd == 2560u && n_hc == 4u && n_inject == 4u &&
                    ((n_tokens >= 8192u && (ds4_gpu_device_name_contains("M3 Ultra") ||
                                          ds4_gpu_device_is_m5_apple_silicon())) ||
                     (n_tokens >= 128u && (core_moe_m5_ultra_tuning() ||
                                           (qwen4_w10_on() && ds4_gpu_device_is_m5_apple_silicon()))));
        }
    }
    const int kernel = sbf
        ? (reuse ? qwen4_hc_kernel(weight_type, QWEN4_K_HC_NORM_REUSE_F16_SBF16, QWEN4_K_HC_NORM_REUSE_F32_SBF16,
                                   QWEN4_K_HC_NORM_REUSE_Q8_SBF16)
                 : qwen4_hc_kernel(weight_type, QWEN4_K_HC_NORM_F16_SBF16, QWEN4_K_HC_NORM_F32_SBF16,
                                   QWEN4_K_HC_NORM_Q8_SBF16))
        : reuse
        ? qwen4_hc_kernel(weight_type, QWEN4_K_HC_NORM_REUSE_F16, QWEN4_K_HC_NORM_REUSE_F32, QWEN4_K_HC_NORM_REUSE_Q8)
        : qwen4_hc_kernel(weight_type, QWEN4_K_HC_NORM_F16, QWEN4_K_HC_NORM_F32, QWEN4_K_HC_NORM_Q8);
    const NSUInteger ralign = sbf ? 7u : 15u;
    args.pad2 = (weight_type == 1u && (b[0].off & ralign) == 0u &&
                 ((b[1].off | b[3].off) & 15u) == 0u &&
                 (b[2].off & 7u) == 0u && (!xn_h || (b[5].off & 7u) == 0u)) ? 1u : 0u;
    return qwen4_dispatch(kernel, &args, sizeof(args), b, 6,
                          MTLSizeMake(reuse ? n_hc : n_hc * DS4_QWEN4_HC_CHUNKS, n_tokens, 1), MTLSizeMake(128, 1, 1), 0);
}

/* layer: own: Qwen3.8's hyper-connection gate mix, which of its row forms takes a row count */
int ds4_gpu_qwen4_hc_mix_rows_takes(uint32_t n_tokens, uint32_t weight_type, uint32_t n_rank) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    static int on = -1;
    if (on < 0) { const char *e = getenv("DS4_QWEN4_HC_MIX_ROWS"); on = !(e && strcmp(e, "0") == 0); }
    const int quad_override = ds4_gpu_env_bool("DS4_QWEN4_HC_QUAD");
    return on && !ds4_gpu_qwen4_rows_forms_disabled() && n_tokens >= 5u && n_tokens <= 8u && weight_type == 1u &&
           (uint64_t)n_rank * 2u * n_tokens * sizeof(float) <= (uint64_t)[g_device maxThreadgroupMemoryLength] &&
           (quad_override >= 0 ? quad_override > 0 : ds4_gpu_device_is_m5_apple_silicon());
}

static bool qwen4_gate_mix_fits(int kernel, uint32_t nsg) {
    if (nsg <= 4u) return true;
    if (!g_qwen4_pipelines[kernel]) g_qwen4_pipelines[kernel] = ds4_gpu_get_pipeline(qwen4_kernel_names[kernel]);
    return g_qwen4_pipelines[kernel] && nsg * 32u <= g_qwen4_pipelines[kernel].maxTotalThreadsPerThreadgroup;
}

static uint32_t qwen4_gate_mix_rows_nsg(int kernel) {
    static int want = -1;
    if (want < 0) {
        const char *e = getenv("DS4_METAL_QWEN4_GATE_MIX_NSG");
        want = e && strcmp(e, "4") == 0 ? 4 : e && strcmp(e, "8") == 0 ? 8 : e && strcmp(e, "16") == 0 ? 16 :
               ds4_gpu_device_name_contains("M5 Ultra") ? 8 : 4;
    }
    if (!qwen4_gate_mix_fits(kernel, (uint32_t)want)) {
        static bool said_fit;
        if (!said_fit) {
            said_fit = true;
            fprintf(stderr, "ds4: Qwen3.8 hyper-connection gate mix %s cannot hold %d simdgroups a threadgroup; it "
                            "runs 4\n", qwen4_kernel_names[kernel], want);
        }
        return 4u;
    }
    static bool said;
    if (!said && want != 4) {
        said = true;
        fprintf(stderr, "ds4: Qwen3.8 hyper-connection gate mix runs %d simdgroups a threadgroup at 3 to 8 rows, each "
                        "output's sum as at 4 (DS4_METAL_QWEN4_GATE_MIX_NSG=4 runs 4)\n", want);
    }
    return (uint32_t)want;
}

int ds4_gpu_qwen4_hc_gate_mix_tensor(
        ds4_gpu_tensor *mixed, const ds4_gpu_tensor *xn, const ds4_gpu_tensor *lo,
        const void *model_map, uint64_t model_size, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc, uint32_t n_rank) {
    return ds4_gpu_qwen4_hc_gate_mix_nsg_tensor(mixed, xn, lo, model_map, model_size, up_offset, weight_type,
                                                n_tokens, n_embd, n_hc, n_rank, 0u);
}

/* layer: own: Qwen3.8's hyper-connection gate mix with its row forms' simdgroup count chosen by the caller */
int ds4_gpu_qwen4_hc_gate_mix_nsg_tensor(
        ds4_gpu_tensor *mixed, const ds4_gpu_tensor *xn, const ds4_gpu_tensor *lo,
        const void *model_map, uint64_t model_size, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc, uint32_t n_rank, uint32_t nsg_req) {
    const uint64_t dim = (uint64_t)n_embd * n_hc;
    const uint64_t wrow = qwen4_hc_row_bytes(weight_type, n_rank);
    struct { uint32_t n_tokens, n_embd, n_hc, n_rank; } args = { n_tokens, n_embd, n_hc, n_rank };
    ds4_core_bind b[4];
    if (n_tokens == 0 || n_hc != 4 || (n_rank % 4) != 0 || wrow == 0 || (weight_type == 8u && (n_rank % 32) != 0) ||
        nsg_req > 16u ||
        !ds4_core_bind_tensor(&b[0], xn, n_tokens * dim * sizeof(float), "hc gate input") ||
        !ds4_core_bind_tensor(&b[1], lo, (uint64_t)n_tokens * n_rank * sizeof(float), "hc gate lowrank") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, up_offset, dim * wrow, "hc up") ||
        !ds4_core_bind_tensor(&b[3], mixed, (uint64_t)n_tokens * n_embd * sizeof(float), "hc mixed")) {
        return 0;
    }
    const bool pair = n_tokens == 2u && getenv("DS4_QWEN4_NO_HC_PAIR") == NULL;
    const int quad_override = ds4_gpu_env_bool("DS4_QWEN4_HC_QUAD");
    const bool quad = n_tokens == 4u && weight_type == 1u &&
        (quad_override >= 0 ? quad_override > 0 : ds4_gpu_device_is_m5_apple_silicon());
    const bool tri = n_tokens == 3u && weight_type == 1u &&
        (quad_override >= 0 ? quad_override > 0 : ds4_gpu_device_is_m5_apple_silicon());
    const bool rows = ds4_gpu_qwen4_hc_mix_rows_takes(n_tokens, weight_type, n_rank);
    const int prefetch_override = ds4_gpu_env_bool("DS4_QWEN4_HC_MIX_PREFETCH");
    const bool prefetch = (weight_type == 1u || weight_type == 8u) &&
        (prefetch_override >= 0 ? prefetch_override > 0 : ds4_gpu_device_is_m5_apple_silicon());
    const int vec4_override = ds4_gpu_env_bool("DS4_QWEN4_HC_MIX_VEC4");
    const bool vec4 = weight_type == 1u && (n_rank % 32u) == 0u && (vec4_override < 0 || vec4_override > 0);
    const int nr4_override = ds4_gpu_env_bool("DS4_QWEN4_HC_MIX_NR4");
    const bool vec4_nr = vec4 && nsg_req == 0u && n_rank <= 512u &&
        getenv("DS4_METAL_DISABLE_QWEN4_HC_MIX_NR4") == NULL &&
        (nr4_override >= 0 ? nr4_override > 0 : ds4_gpu_qwen4_prefer_nr4_hc() != 0);
    const bool grouped = pair || quad || tri || rows;
    const int rows_override = ds4_gpu_env_bool("DS4_QWEN4_HC_MIX_ROWS");
    if (vec4 && n_tokens > 8u && (rows_override < 0 || rows_override > 0) &&
        !ds4_gpu_qwen4_rows_forms_disabled() &&
        (uint64_t)n_rank * 8u * sizeof(float) <= (uint64_t)[g_device maxThreadgroupMemoryLength]) {
        const uint32_t default_nsg_w = n_embd == 2560u && n_rank == 320u &&
            ds4_gpu_device_name_contains("M3 Ultra") ? 16u : 4u;
        for (uint32_t off = 0; off < n_tokens;) {
            const uint32_t rem = n_tokens - off;
            const uint32_t chunk = rem <= 8u ? rem : rem <= 16u ? (rem + 1u) / 2u : 8u;
            ds4_core_bind b_sub[4];
            for (int j = 0; j < 4; j++) b_sub[j] = b[j];
            b_sub[0].off += (NSUInteger)((uint64_t)off * dim * sizeof(float));
            b_sub[1].off += (NSUInteger)((uint64_t)off * n_rank * sizeof(float));
            b_sub[3].off += (NSUInteger)((uint64_t)off * n_embd * sizeof(float));
            args.n_tokens = chunk;
            if (vec4_nr) {
                const int k_nr = chunk == 1u ? QWEN4_K_HC_GATE_MIX_VEC4_NR4_ONE :
                    chunk <= 4u ? QWEN4_K_HC_GATE_MIX_VEC4_NR4_ROWS2 + (int)(chunk - 2u) :
                                  QWEN4_K_HC_GATE_MIX_VEC4_NR2_ROWS5 + (int)(chunk - 5u);
                if (qwen4_gate_mix_fits(k_nr, 8u)) {
                    const uint32_t cols_tg = chunk <= 4u ? 32u : 16u;
                    if (!qwen4_dispatch(k_nr, &args, sizeof(args), b_sub, 4,
                                        MTLSizeMake((n_embd + cols_tg - 1u) / cols_tg, 1u, 1),
                                        MTLSizeMake(256u, 1, 1),
                                        (NSUInteger)n_rank * chunk * sizeof(float))) {
                        return 0;
                    }
                    off += chunk;
                    continue;
                }
            }
            const int k_sub = chunk == 1u ? QWEN4_K_HC_GATE_MIX_VEC4_ONE :
                QWEN4_K_HC_GATE_MIX_VEC4_ROWS2 + (int)(chunk - 2u);
            if (nsg_req && (chunk == 1u || !qwen4_gate_mix_fits(k_sub, nsg_req))) return 0;
            const uint32_t nsg_sub = chunk == 1u ? 4u : nsg_req ? nsg_req
                : chunk == 2u ? (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_HC_PAIR_NSG", default_nsg_w, 1u, 16u)
                : qwen4_gate_mix_rows_nsg(k_sub);
            if (!qwen4_dispatch(k_sub, &args, sizeof(args), b_sub, 4,
                                MTLSizeMake((n_embd + nsg_sub - 1u) / nsg_sub, 1u, 1),
                                MTLSizeMake(nsg_sub * 32u, 1, 1),
                                chunk == 1u ? 0u : (NSUInteger)n_rank * chunk * sizeof(float))) {
                return 0;
            }
            off += chunk;
        }
        return 1;
    }
    const bool vec4_grouped = vec4 && grouped && n_tokens >= 2u && n_tokens <= 8u &&
        (uint64_t)n_rank * n_tokens * sizeof(float) <= (uint64_t)[g_device maxThreadgroupMemoryLength];
    if (vec4_nr) {
        const int k_nr = vec4_grouped
            ? (n_tokens <= 4u ? QWEN4_K_HC_GATE_MIX_VEC4_NR4_ROWS2 + (int)(n_tokens - 2u)
                              : QWEN4_K_HC_GATE_MIX_VEC4_NR2_ROWS5 + (int)(n_tokens - 5u))
            : QWEN4_K_HC_GATE_MIX_VEC4_NR4_ONE;
        const uint32_t rows_mem = vec4_grouped ? n_tokens : 1u;
        if ((uint64_t)n_rank * rows_mem * sizeof(float) <= (uint64_t)[g_device maxThreadgroupMemoryLength] &&
            qwen4_gate_mix_fits(k_nr, 8u)) {
            const uint32_t cols_tg = (!vec4_grouped || n_tokens <= 4u) ? 32u : 16u;
            return qwen4_dispatch(k_nr, &args, sizeof(args), b, 4,
                                  MTLSizeMake((n_embd + cols_tg - 1u) / cols_tg,
                                              vec4_grouped ? 1u : n_tokens, 1),
                                  MTLSizeMake(256u, 1, 1),
                                  (NSUInteger)n_rank * rows_mem * sizeof(float));
        }
    }
    const int kernel = vec4_grouped ? QWEN4_K_HC_GATE_MIX_VEC4_ROWS2 + (int)(n_tokens - 2u)
                            : vec4 ? QWEN4_K_HC_GATE_MIX_VEC4_ONE
                            : rows ? QWEN4_K_HC_GATE_MIX_ROWS5_F16_PF + (int)(n_tokens - 5u)
                            : quad ? QWEN4_K_HC_GATE_MIX_QUAD_F16_PF
                            : tri ? QWEN4_K_HC_GATE_MIX_TRI_F16_PF
                            : pair ? (prefetch && weight_type == 1u ? QWEN4_K_HC_GATE_MIX_PAIR_F16_PF
                                        : qwen4_hc_kernel(weight_type, QWEN4_K_HC_GATE_MIX_PAIR_F16,
                                              QWEN4_K_HC_GATE_MIX_PAIR_F32, QWEN4_K_HC_GATE_MIX_PAIR_Q8))
                            : prefetch ? (weight_type == 1u ? QWEN4_K_HC_GATE_MIX_F16_PF
                                                            : QWEN4_K_HC_GATE_MIX_Q8_PF)
                            : qwen4_hc_kernel(weight_type, QWEN4_K_HC_GATE_MIX_F16, QWEN4_K_HC_GATE_MIX_F32,
                                       QWEN4_K_HC_GATE_MIX_Q8);
    const uint32_t default_nsg = n_embd == 2560u && n_rank == 320u &&
        ds4_gpu_device_name_contains("M3 Ultra") ? 16u : 4u;
    const bool use_grouped = vec4 ? vec4_grouped : grouped;
    if (nsg_req && (!use_grouped || !qwen4_gate_mix_fits(kernel, nsg_req))) return 0;
    const uint32_t nsg = nsg_req && use_grouped ? nsg_req :
        pair && use_grouped ? (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_HC_PAIR_NSG", default_nsg, 1u, 16u) :
        (rows || quad || tri) && use_grouped ? qwen4_gate_mix_rows_nsg(kernel) : 4u;
    const NSUInteger tg_mem = vec4_grouped ? (NSUInteger)n_rank * n_tokens * sizeof(float) :
        vec4 ? 0u :
        rows ? (NSUInteger)n_rank * 2u * n_tokens * sizeof(float) :
        quad ? (NSUInteger)n_rank * 8u * sizeof(float) :
        tri ? (NSUInteger)n_rank * 6u * sizeof(float) :
        pair ? (NSUInteger)n_rank * 4u * sizeof(float) : 0u;
    return qwen4_dispatch(kernel, &args, sizeof(args), b, 4,
                          MTLSizeMake((n_embd + nsg - 1u) / nsg,
                                      use_grouped ? 1u : n_tokens, 1),
                          MTLSizeMake(nsg * 32u, 1, 1),
                          tg_mem);
}

int ds4_gpu_qwen4_hc_combine_tensor(
        ds4_gpu_tensor *R, const ds4_gpu_tensor *out, const ds4_gpu_tensor *inj,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc) {
    struct { uint32_t n_tokens, n_embd, n_hc, pad0; } args = { n_tokens, n_embd, n_hc, 0 };
    ds4_core_bind b[3];
    if (n_tokens == 0 || n_hc == 0 || n_hc > 8 ||
        !ds4_core_bind_tensor(&b[0], R, (uint64_t)n_tokens * n_embd * n_hc * (ds4_gpu_tensor_is_stream_bf16(R) ? 2u : sizeof(float)),
                           "hc combine residual") ||
        !ds4_core_bind_tensor(&b[1], out, (uint64_t)n_tokens * n_embd * sizeof(float), "hc combine block output") ||
        !ds4_core_bind_tensor(&b[2], inj, (uint64_t)n_tokens * n_hc * DS4_QWEN4_HC_CHUNKS * n_hc * sizeof(float),
                           "hc combine inject")) {
        return 0;
    }
    const bool sbf = ds4_gpu_tensor_is_stream_bf16(R) != 0;
    const bool vec4 = (n_embd & 3u) == 0u && (b[1].off & 15u) == 0u && (b[0].off & (sbf ? 7u : 15u)) == 0u;
    args.pad0 = vec4 ? 1u : 0u;
    const uint32_t nw = vec4 ? (n_embd >> 2) : n_embd;
    return qwen4_dispatch(sbf ? QWEN4_K_HC_COMBINE_SBF16 : QWEN4_K_HC_COMBINE,
                          &args, sizeof(args), b, 3,
                          MTLSizeMake((nw + 255) / 256, n_tokens, 1), MTLSizeMake(256, 1, 1), 0);
}

static bool qwen4_prefill_reuse(uint32_t n_tokens, bool allow_m5) {
    if (n_tokens <= 8u) return false;
    const int override = ds4_gpu_env_bool("DS4_QWEN4_PREFILL_REUSE");
    return override >= 0 ? override > 0 :
        (n_tokens >= 1024u && ds4_gpu_device_name_contains("M3 Ultra")) ||
        (allow_m5 && n_tokens >= 128u && ds4_gpu_device_is_m5_apple_silicon());
}

int ds4_gpu_qwen4_conv_stream_tensor(
        ds4_gpu_tensor *x, ds4_gpu_tensor *state,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t n_tokens, uint32_t n_channels, uint32_t conv_kernel, bool apply_silu) {
    struct { uint32_t n_tokens, n_channels, conv_kernel, apply_silu; } args =
        { n_tokens, n_channels, conv_kernel, apply_silu ? 1u : 0u };
    ds4_core_bind b[3];
    if (n_tokens == 0 || n_channels == 0 || conv_kernel < 2 || conv_kernel > 4 ||
        !ds4_core_bind_tensor(&b[0], x, (uint64_t)n_tokens * n_channels * sizeof(float), "conv input") ||
        !ds4_core_bind_tensor(&b[1], state, (uint64_t)(conv_kernel - 1) * n_channels * sizeof(float), "conv state") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, weight_offset,
                           (uint64_t)n_channels * conv_kernel * sizeof(float), "conv weight")) {
        return 0;
    }
    const uint64_t blocks = ((uint64_t)n_tokens + 63u) / 64u;
    const uint64_t total = blocks * (conv_kernel - 1u) * n_channels;
    if (total <= (1u << 28) && qwen4_prefill_reuse(n_tokens, true)) {
        if (!ds4_gpu_ensure_scratch_buffer(&g_qwen4_conv_halo_buffer, &g_qwen4_conv_halo_bytes,
                                          (NSUInteger)(total * 4u), "convolution block history")) return 0;
        const BOOL saved_conc = ds4_core_mm_pause_conc();
        const char *names[] = {"kernel_qwen4_conv_halo", "kernel_qwen4_conv_blocked"};
        int ok = 1;
        for (int stage = 0; ok && stage < 2; stage++) {
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(names[stage]);
            if (!pipeline) { ok = 0; break; }
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) { ok = 0; break; }
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            if (!enc) { ok = 0; break; }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b[0].buf offset:b[0].off atIndex:1];
            [enc setBuffer:b[1].buf offset:b[1].off atIndex:2];
            if (stage) [enc setBuffer:b[2].buf offset:b[2].off atIndex:3];
            [enc setBuffer:g_qwen4_conv_halo_buffer offset:0 atIndex:stage ? 4 : 3];
            const uint64_t work = stage ? blocks * n_channels : total;
            [enc dispatchThreadgroups:MTLSizeMake((work + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_finish_command_buffer(cb, owned, names[stage])) ok = 0;
        }
        ds4_core_mm_resume_conc(saved_conc);
        return ok;
    }
    return qwen4_dispatch(QWEN4_K_CONV_STREAM, &args, sizeof(args), b, 3,
                          MTLSizeMake((n_channels + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

int ds4_gpu_qwen4_gdn_prep_tensor(
        ds4_gpu_tensor *qkv, ds4_gpu_tensor *a, ds4_gpu_tensor *b,
        const void *model_map, uint64_t model_size, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint32_t n_tokens, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim) {
    const uint64_t conv_dim = (uint64_t)(2u * n_k_head + n_v_head) * head_dim;
    struct { uint32_t n_tokens, n_k_head, n_v_head, head_dim; } args = { n_tokens, n_k_head, n_v_head, head_dim };
    ds4_core_bind bd[5];
    if (n_tokens == 0 || head_dim < 32 || head_dim > 128 || (head_dim % 32) != 0 ||
        !ds4_core_bind_tensor(&bd[0], qkv, n_tokens * conv_dim * sizeof(float), "gdn qkv") ||
        !ds4_core_bind_tensor(&bd[1], a, (uint64_t)n_tokens * n_v_head * sizeof(float), "gdn alpha") ||
        !ds4_core_bind_tensor(&bd[2], b, (uint64_t)n_tokens * n_v_head * sizeof(float), "gdn beta") ||
        !ds4_core_bind_weight(&bd[3], model_map, model_size, ssm_a_offset, (uint64_t)n_v_head * sizeof(float), "ssm_a") ||
        !ds4_core_bind_weight(&bd[4], model_map, model_size, dt_bias_offset, (uint64_t)n_v_head * sizeof(float),
                           "dt_bias")) {
        return 0;
    }
    return qwen4_dispatch(QWEN4_K_GDN_PREP, &args, sizeof(args), bd, 5,
                          MTLSizeMake(n_k_head, n_tokens, 1), MTLSizeMake(32, 1, 1), 0);
}

static __thread uint32_t g_qwen4_gdn_vh0;

/* layer: own: Qwen 4 GDN cyclic value-head offset for tensor-parallel slices */
void ds4_gpu_qwen4_set_gdn_vh0(uint32_t vh0) {
    g_qwen4_gdn_vh0 = vh0;
}

int ds4_gpu_qwen4_gdn_scan_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *state, const ds4_gpu_tensor *qkv,
        const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
        uint32_t n_tokens, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        ds4_gpu_tensor *snap_state, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_state, uint32_t snap2_tok,
        ds4_gpu_tensor *snap3_state, uint32_t snap3_tok) {
    const uint64_t conv_dim = (uint64_t)(2u * n_k_head + n_v_head) * head_dim;
    const uint32_t vh0 = g_qwen4_gdn_vh0;
    struct { uint32_t n_tokens, n_k_head, n_v_head, head_dim, snap_tok, snap2_tok, snap3_tok, pad; } args =
        { n_tokens, n_k_head, n_v_head, head_dim,
          snap_state ? snap_tok : UINT32_MAX, snap2_state ? snap2_tok : UINT32_MAX,
          snap3_state ? snap3_tok : UINT32_MAX, vh0 };
    const uint64_t state_bytes = (uint64_t)n_v_head * head_dim * head_dim * sizeof(float);
    ds4_core_bind bd[8];
    if (n_tokens == 0 || head_dim < 32 || head_dim > 128 || (head_dim % 32) != 0 || n_k_head == 0 ||
        !ds4_core_bind_tensor(&bd[0], qkv, n_tokens * conv_dim * sizeof(float), "gdn scan qkv") ||
        !ds4_core_bind_tensor(&bd[1], a, (uint64_t)n_tokens * n_v_head * sizeof(float), "gdn scan g") ||
        !ds4_core_bind_tensor(&bd[2], b, (uint64_t)n_tokens * n_v_head * sizeof(float), "gdn scan beta") ||
        !ds4_core_bind_tensor(&bd[3], state, state_bytes, "gdn state") ||
        !ds4_core_bind_tensor(&bd[4], out, (uint64_t)n_tokens * n_v_head * head_dim * sizeof(float), "gdn scan output")) {
        return 0;
    }
    if (snap_state) {
        if (!ds4_core_bind_tensor(&bd[5], snap_state, state_bytes, "gdn snapshot")) return 0;
    } else {
        bd[5] = bd[3];
    }
    if (snap2_state) {
        if (!ds4_core_bind_tensor(&bd[6], snap2_state, state_bytes, "gdn snapshot 2")) return 0;
    } else {
        bd[6] = bd[3];
    }
    if (snap3_state) {
        if (!ds4_core_bind_tensor(&bd[7], snap3_state, state_bytes, "gdn snapshot 3")) return 0;
    } else {
        bd[7] = bd[3];
    }
    if (head_dim == 128u && n_tokens >= 256u && !g_quality_mode && !snap_state && !snap2_state && !snap3_state &&
        ds4_gpu_mpp_available() && getenv("DS4_QWEN4_DISABLE_GDN_WY") == NULL) {
        const uint32_t total_chunks = (n_tokens + 63u) / 64u;
        const uint32_t def_wave = core_moe_m5_ultra_tuning() ? 64u : 32u;
        const uint32_t cap_wave = (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_GDN_WY_WAVE", def_wave, 1u, 128u);
        const uint32_t max_wave_chunks = total_chunks < cap_wave ? total_chunks : cap_wave;
        const uint64_t nch = (uint64_t)n_v_head * max_wave_chunks;
        const uint64_t off_w = 0ull;
        const uint64_t sz_w = (nch * 64u * 128u * sizeof(uint16_t) + 255ull) & ~255ull;
        const uint64_t off_k = off_w + sz_w;
        const uint64_t sz_k = sz_w;
        const uint64_t off_u = off_k + sz_k;
        const uint64_t sz_u = sz_w;
        const uint64_t off_q = off_u + sz_u;
        const uint64_t sz_q = sz_w;
        const uint64_t off_qkt = off_q + sz_q;
        const uint64_t sz_qkt = (nch * 64u * 64u * sizeof(uint16_t) + 255ull) & ~255ull;
        const uint64_t off_dec = off_qkt + sz_qkt;
        const uint64_t sz_dec = (nch * sizeof(float) + 255ull) & ~255ull;
        const uint64_t total_bytes = off_dec + sz_dec;
        if (ds4_gpu_ensure_scratch_buffer(&g_qwen4_gdn_wy_scratch, &g_qwen4_gdn_wy_scratch_cap,
                                          (NSUInteger)total_bytes, "qwen4 gdn wy scratch")) {
            for (uint32_t c0 = 0u; c0 < total_chunks; c0 += max_wave_chunks) {
                const uint32_t wc = total_chunks - c0 < max_wave_chunks ? total_chunks - c0 : max_wave_chunks;
                const struct { uint32_t n_tokens, tok0, n_chunks, n_k_head, n_v_head, pad0, pad1, pad2; } wy = {
                    n_tokens, c0 * 64u, wc, n_k_head, n_v_head, vh0, 0u, 0u
                };
                ds4_core_bind bp[9] = {
                    bd[0], bd[1], bd[2],
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_w },
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_k },
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_u },
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_q },
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_qkt },
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_dec },
                };
                if (!qwen4_dispatch(QWEN4_K_GDN_WY_PREP, &wy, sizeof(wy), bp, 9,
                                    MTLSizeMake(wc, n_v_head, 1), MTLSizeMake(128, 1, 1), 0)) {
                    return 0;
                }
                ds4_core_bind bs[8] = {
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_w },
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_k },
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_u },
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_q },
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_qkt },
                    { g_qwen4_gdn_wy_scratch, (NSUInteger)off_dec },
                    bd[3], bd[4],
                };
                if (!qwen4_dispatch(QWEN4_K_GDN_WY_SCAN, &wy, sizeof(wy), bs, 8,
                                    MTLSizeMake(4, n_v_head, 1), MTLSizeMake(128, 1, 1), 0)) {
                    return 0;
                }
            }
            return 1;
        }
    }
    const bool decode_r4 = (n_tokens <= 2u || n_tokens <= g_verify_rows_exact) &&
        getenv("DS4_QWEN4_NO_GDN_R4") == NULL;
    if (head_dim == 128u && (n_tokens > 8u || decode_r4)) {
        const uint32_t default_nsg = n_tokens == 2u && ds4_gpu_device_name_contains("M3 Ultra") ? 8u : 1u;
        const uint32_t prefill_default_nsg =
            n_tokens >= 8192u && n_k_head == 16u && n_v_head == 48u &&
            ds4_gpu_device_name_contains("M3 Ultra") ? 4u : 1u;
        const uint32_t nsg = n_tokens <= 2u ?
            (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_GDN_NSG", default_nsg, 1u, 8u) :
            (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_GDN_PREFILL_NSG", prefill_default_nsg, 1u, 8u);
        return qwen4_dispatch(QWEN4_K_GDN_SCAN_R4, &args, sizeof(args), bd, 8,
                              MTLSizeMake((head_dim + 4u * nsg - 1u) / (4u * nsg), n_v_head, 1),
                              MTLSizeMake(32u * nsg, 1, 1), 0);
    }
    return qwen4_dispatch(QWEN4_K_GDN_SCAN, &args, sizeof(args), bd, 8,
                          MTLSizeMake(head_dim, n_v_head, 1), MTLSizeMake(32, 1, 1), 0);
}

static ds4_gpu_tensor *g_qwen4_gdn_slots;
static uint32_t g_qwen4_gdn_slots_last[64];
static uint32_t g_qwen4_gdn_slots_last_n;

static int qwen4_gdn_slots_stage(const uint32_t *slots, uint32_t n_rows) {
    if (!g_qwen4_gdn_slots) {
        g_qwen4_gdn_slots = ds4_gpu_tensor_alloc(64u * sizeof(uint32_t));
        g_qwen4_gdn_slots_last_n = 0u;
        if (!g_qwen4_gdn_slots) return 0;
    }
    const uint64_t slot_bytes = (uint64_t)n_rows * sizeof(uint32_t);
    if (g_qwen4_gdn_slots_last_n == n_rows &&
        memcmp(g_qwen4_gdn_slots_last, slots, (size_t)slot_bytes) == 0) {
        return 1;
    }
    if (ds4_gpu_tensor_write(g_qwen4_gdn_slots, 0, slots, slot_bytes) == 0) {
        g_qwen4_gdn_slots_last_n = 0u;
        return 0;
    }
    memcpy(g_qwen4_gdn_slots_last, slots, (size_t)slot_bytes);
    g_qwen4_gdn_slots_last_n = n_rows;
    return 1;
}

int ds4_gpu_qwen4_gdn_scan_rows_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *state_pool,
        const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *ga, const ds4_gpu_tensor *gb,
        const uint32_t *slots, uint32_t n_rows,
        uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t state_stride, uint32_t qkv_stride, uint32_t out_stride) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (head_dim != 128u || n_rows == 0u || n_rows > 64u) return 0;

    struct { uint32_t n_rows, n_k_head, n_v_head, head_dim, state_stride, qkv_stride, out_stride, pad0; } args =
        { n_rows, n_k_head, n_v_head, head_dim, state_stride, qkv_stride, out_stride, g_qwen4_gdn_vh0 };

    const uint64_t slot_bytes = (uint64_t)n_rows * sizeof(uint32_t);
    if (!qwen4_gdn_slots_stage(slots, n_rows)) return 0;

    ds4_core_bind b[6];
    if (!ds4_core_bind_tensor(&b[0], qkv, (uint64_t)n_rows * qkv_stride * sizeof(float), "gdn rows qkv") ||
        !ds4_core_bind_tensor(&b[1], ga, (uint64_t)n_rows * n_v_head * sizeof(float), "gdn rows decay") ||
        !ds4_core_bind_tensor(&b[2], gb, (uint64_t)n_rows * n_v_head * sizeof(float), "gdn rows beta") ||
        !ds4_core_bind_tensor(&b[3], state_pool, 0, "gdn rows state pool") ||
        !ds4_core_bind_tensor(&b[4], out, (uint64_t)n_rows * out_stride * sizeof(float), "gdn rows output") ||
        !ds4_core_bind_tensor(&b[5], g_qwen4_gdn_slots, slot_bytes, "gdn rows slots")) {
        return 0;
    }
    const uint32_t nsg = 1u;
    return qwen4_dispatch(QWEN4_K_GDN_SCAN_ROWS, &args, sizeof(args), b, 6,
                          MTLSizeMake((head_dim + 4u * nsg - 1u) / (4u * nsg), n_v_head, n_rows),
                          MTLSizeMake(32u * nsg, 1, 1), 0);
}

int ds4_gpu_qwen4_conv_stream_rows_tensor(
        ds4_gpu_tensor *x, ds4_gpu_tensor *hist_pool,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        const uint32_t *slots, uint32_t n_rows, uint32_t n_channels,
        uint32_t conv_kernel, uint32_t state_stride, uint32_t x_stride, int apply_silu) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_rows == 0u || n_rows > 64u || conv_kernel < 2u || conv_kernel > 4u) return 0;

    struct { uint32_t n_rows, n_channels, conv_kernel, apply_silu, state_stride, x_stride, pad0, pad1; } args =
        { n_rows, n_channels, conv_kernel, apply_silu ? 1u : 0u, state_stride, x_stride, 0, 0 };

    const uint64_t slot_bytes = (uint64_t)n_rows * sizeof(uint32_t);
    if (!qwen4_gdn_slots_stage(slots, n_rows)) return 0;

    ds4_core_bind b[4];
    if (!ds4_core_bind_tensor(&b[0], x, (uint64_t)n_rows * x_stride * sizeof(float), "conv rows x") ||
        !ds4_core_bind_tensor(&b[1], hist_pool, 0, "conv rows history pool") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, weight_offset,
                           (uint64_t)n_channels * conv_kernel * sizeof(float), "conv rows weight") ||
        !ds4_core_bind_tensor(&b[3], g_qwen4_gdn_slots, slot_bytes, "conv rows slots")) {
        return 0;
    }
    return qwen4_dispatch(QWEN4_K_CONV_STREAM_ROWS, &args, sizeof(args), b, 4,
                          MTLSizeMake((n_channels + 255u) / 256u, n_rows, 1), MTLSizeMake(256, 1, 1), 0);
}

static uint64_t qwen4_tensor_address(const ds4_gpu_tensor *t);

typedef struct {
    uint64_t state, hist, snap_state, snap_hist;
    uint64_t snap2_state, snap2_hist;
    uint32_t row0, n_tok, pad0, pad1;
} qwen4_gdn_row_entry;

_Static_assert(sizeof(qwen4_gdn_row_entry) == DS4_GPU_QWEN4_GDN_ROW_SNAP2_BYTES,
               "qwen4_gdn_row_entry must match DS4_GPU_QWEN4_GDN_ROW_SNAP2_BYTES");

static __thread uint64_t g_qwen4_snap2_entry0[2] = { UINT64_MAX, UINT64_MAX };
static __thread const void *g_qwen4_snap2_res[2][QWEN4_ATTN_ROWS_MAX * 2u];
static __thread uint32_t g_qwen4_snap2_res_n[2];

static int qwen4_rows_stage(ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_gdn_row *rows,
                            const ds4_gpu_qwen4_gdn_snap2 *snap2, uint32_t n_rows, bool need_state) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!rows || n_rows == 0u || n_rows > QWEN4_ATTN_ROWS_MAX) return 0;
    const uint32_t slot = (uint32_t)((entry0 / 16u) & 1u);
    g_qwen4_snap2_entry0[slot] = entry0;
    g_qwen4_snap2_res_n[slot] = 0u;
    qwen4_gdn_row_entry e[QWEN4_ATTN_ROWS_MAX];
    for (uint32_t i = 0; i < n_rows; i++) {
        const ds4_gpu_tensor *s2_state = snap2 ? snap2[i].snap2_state : NULL;
        const ds4_gpu_tensor *s2_hist = snap2 ? snap2[i].snap2_hist : NULL;
        e[i].state = qwen4_tensor_address(rows[i].state);
        e[i].hist = qwen4_tensor_address(rows[i].hist);
        e[i].snap_state = qwen4_tensor_address(rows[i].snap_state);
        e[i].snap_hist = qwen4_tensor_address(rows[i].snap_hist);
        e[i].snap2_state = qwen4_tensor_address(s2_state);
        e[i].snap2_hist = qwen4_tensor_address(s2_hist);
        if ((need_state ? !e[i].state : rows[i].state && !e[i].state) || !e[i].hist ||
            (rows[i].snap_state && !e[i].snap_state) ||
            (rows[i].snap_hist && !e[i].snap_hist) ||
            (s2_state && !e[i].snap2_state) ||
            (s2_hist && !e[i].snap2_hist) ||
            rows[i].n_tok == 0u || rows[i].n_tok > 3u) {
            g_qwen4_snap2_res_n[slot] = 0u;
            return 0;
        }
        if (s2_state) g_qwen4_snap2_res[slot][g_qwen4_snap2_res_n[slot]++] = (__bridge const void *)ds4_gpu_tensor_buffer(s2_state);
        if (s2_hist) g_qwen4_snap2_res[slot][g_qwen4_snap2_res_n[slot]++] = (__bridge const void *)ds4_gpu_tensor_buffer(s2_hist);
        e[i].row0 = rows[i].row0;
        e[i].n_tok = rows[i].n_tok;
        e[i].pad0 = e[i].pad1 = 0u;
    }
    return ds4_gpu_tensor_write(table, entry0 * sizeof(e[0]), e, (uint64_t)n_rows * sizeof(e[0]));
}

/* layer: own: Qwen3.8's delta-net row table, each session's state, history and rows */
int ds4_gpu_qwen4_gdn_rows_stage(ds4_gpu_tensor *table, uint64_t entry0,
                                 const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows) {
    return qwen4_rows_stage(table, entry0, rows, NULL, n_rows, true);
}

/* layer: own: Qwen3.8's delta-net row table with second-draft snapshot addresses for depth-2 batch verify */
int ds4_gpu_qwen4_gdn_rows_stage_snap2(ds4_gpu_tensor *table, uint64_t entry0,
                                       const ds4_gpu_qwen4_gdn_row *rows,
                                       const ds4_gpu_qwen4_gdn_snap2 *snap2, uint32_t n_rows) {
    return qwen4_rows_stage(table, entry0, rows, snap2, n_rows, true);
}

/* layer: own: Qwen3.8's n-gram convolution row table, each session's history and rows */
int ds4_gpu_qwen4_ple_rows_stage(ds4_gpu_tensor *table, uint64_t entry0,
                                 const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows) {
    return qwen4_rows_stage(table, entry0, rows, NULL, n_rows, false);
}

/* layer: own: Qwen3.8's n-gram convolution row table with second-draft snapshot addresses for depth-2 batch verify */
int ds4_gpu_qwen4_ple_rows_stage_snap2(ds4_gpu_tensor *table, uint64_t entry0,
                                       const ds4_gpu_qwen4_gdn_row *rows,
                                       const ds4_gpu_qwen4_gdn_snap2 *snap2, uint32_t n_rows) {
    return qwen4_rows_stage(table, entry0, rows, snap2, n_rows, false);
}

static uint32_t qwen4_gdn_rows_resident(ds4_core_bind *out, const ds4_gpu_qwen4_gdn_row *rows,
                                        uint32_t n_rows, uint64_t entry0) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < n_rows; i++) {
        const ds4_gpu_tensor *ts[4] = { rows[i].state, rows[i].hist, rows[i].snap_state, rows[i].snap_hist };
        for (int j = 0; j < 4; j++) {
            if (!ts[j]) continue;
            out[n].buf = ds4_gpu_tensor_buffer(ts[j]);
            out[n].off = 0;
            n++;
        }
    }
    const uint32_t slot = (uint32_t)((entry0 / 16u) & 1u);
    if (g_qwen4_snap2_entry0[slot] == entry0) {
        for (uint32_t i = 0; i < g_qwen4_snap2_res_n[slot]; i++) {
            out[n].buf = (__bridge id<MTLBuffer>)g_qwen4_snap2_res[slot][i];
            out[n].off = 0;
            n++;
        }
    }
    return n;
}

static bool qwen4_bind_gdn_rows(ds4_core_bind *b, const ds4_gpu_tensor *table, uint64_t entry0, uint32_t n_rows) {
    const uint64_t off = entry0 * sizeof(qwen4_gdn_row_entry);
    if (!table || !ds4_gpu_tensor_buffer(table) ||
        ds4_gpu_tensor_bytes(table) < off + (uint64_t)n_rows * sizeof(qwen4_gdn_row_entry)) {
        fprintf(stderr, "ds4: Qwen3.8 GDN row table is missing or undersized\n");
        return false;
    }
    b->buf = ds4_gpu_tensor_buffer(table);
    b->off = ds4_gpu_tensor_offset(table) + (NSUInteger)off;
    return true;
}

int ds4_gpu_qwen4_gdn_scan_rows2_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *ga, const ds4_gpu_tensor *gb,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows,
        uint32_t n_batch_rows, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t qkv_stride, uint32_t out_stride) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (head_dim != 128u || n_rows == 0u || n_rows > QWEN4_ATTN_ROWS_MAX) return 0;
    struct { uint32_t n_rows, n_k_head, n_v_head, head_dim, state_stride, qkv_stride, out_stride, pad0; } args =
        { n_rows, n_k_head, n_v_head, head_dim, 0u, qkv_stride, out_stride, g_qwen4_gdn_vh0 };
    ds4_core_bind b[5], res[QWEN4_ATTN_ROWS_MAX * 6u];
    if (!ds4_core_bind_tensor(&b[0], qkv, (uint64_t)n_batch_rows * qkv_stride * sizeof(float), "gdn rows qkv") ||
        !ds4_core_bind_tensor(&b[1], ga, (uint64_t)n_batch_rows * n_v_head * sizeof(float), "gdn rows decay") ||
        !ds4_core_bind_tensor(&b[2], gb, (uint64_t)n_batch_rows * n_v_head * sizeof(float), "gdn rows beta") ||
        !ds4_core_bind_tensor(&b[3], out, (uint64_t)n_batch_rows * out_stride * sizeof(float), "gdn rows output") ||
        !qwen4_bind_gdn_rows(&b[4], table, entry0, n_rows)) {
        return 0;
    }
    const uint32_t nsg = 1u;
    return qwen4_dispatch_resident(QWEN4_K_GDN_SCAN_ROWS2, &args, sizeof(args), b, 5,
                                   MTLSizeMake((head_dim + 4u * nsg - 1u) / (4u * nsg), n_v_head, n_rows),
                                   MTLSizeMake(32u * nsg, 1, 1), 0, res,
                                   qwen4_gdn_rows_resident(res, rows, n_rows, entry0));
}

/* layer: own: Qwen3.8's batched gated delta-net scan and gated RMS-norm fused per (value head, session) */
int ds4_gpu_qwen4_gdn_scan_out_rows_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *ga, const ds4_gpu_tensor *gb,
        const ds4_gpu_tensor *z, const void *model_map, uint64_t model_size, uint64_t norm_offset,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows,
        uint32_t n_batch_rows, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t qkv_stride, uint32_t out_stride, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!rows || head_dim != 128u || n_rows == 0u || n_rows > QWEN4_ATTN_ROWS_MAX ||
        n_k_head == 0u || n_v_head == 0u || out_stride != n_v_head * head_dim) {
        return 0;
    }
    for (uint32_t i = 0; i < n_rows; i++) {
        if (rows[i].n_tok == 0u || rows[i].n_tok > 3u || rows[i].row0 + rows[i].n_tok > n_batch_rows) return 0;
    }
    struct { uint32_t n_rows, n_k_head, n_v_head, head_dim, qkv_stride, out_stride; float eps; uint32_t pad0; } args =
        { n_rows, n_k_head, n_v_head, head_dim, qkv_stride, out_stride, eps, g_qwen4_gdn_vh0 };
    ds4_core_bind b[7], res[QWEN4_ATTN_ROWS_MAX * 6u];
    const uint64_t out_bytes = (uint64_t)n_batch_rows * out_stride * sizeof(float);
    if (!ds4_core_bind_tensor(&b[0], qkv, (uint64_t)n_batch_rows * qkv_stride * sizeof(float), "gdn scan out qkv") ||
        !ds4_core_bind_tensor(&b[1], ga, (uint64_t)n_batch_rows * n_v_head * sizeof(float), "gdn scan out decay") ||
        !ds4_core_bind_tensor(&b[2], gb, (uint64_t)n_batch_rows * n_v_head * sizeof(float), "gdn scan out beta") ||
        !ds4_core_bind_tensor(&b[3], z, out_bytes, "gdn scan out gate") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, norm_offset, (uint64_t)head_dim * sizeof(float),
                              "gdn scan out norm") ||
        !ds4_core_bind_tensor(&b[5], out, out_bytes, "gdn scan out output") ||
        !qwen4_bind_gdn_rows(&b[6], table, entry0, n_rows)) {
        return 0;
    }
    const uint32_t nsg = (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_GDN_SCAN_OUT_NSG", 4u, 1u, 8u);
    return qwen4_dispatch_resident(QWEN4_K_GDN_SCAN_OUT_ROWS, &args, sizeof(args), b, 7,
                                   MTLSizeMake(n_v_head, n_rows, 1), MTLSizeMake(32u * nsg, 1, 1), 0,
                                   res, qwen4_gdn_rows_resident(res, rows, n_rows, entry0));
}

int ds4_gpu_qwen4_conv_stream_rows2_tensor(
        ds4_gpu_tensor *x, const void *model_map, uint64_t model_size, uint64_t weight_offset,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows,
        uint32_t n_batch_rows, uint32_t n_channels, uint32_t conv_kernel, uint32_t x_stride, int apply_silu) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_rows == 0u || n_rows > QWEN4_ATTN_ROWS_MAX || conv_kernel < 2u || conv_kernel > 4u) return 0;
    struct { uint32_t n_rows, n_channels, conv_kernel, apply_silu, state_stride, x_stride, pad0, pad1; } args =
        { n_rows, n_channels, conv_kernel, apply_silu ? 1u : 0u, 0u, x_stride, 0, 0 };
    ds4_core_bind b[3], res[QWEN4_ATTN_ROWS_MAX * 6u];
    if (!ds4_core_bind_tensor(&b[0], x, (uint64_t)n_batch_rows * x_stride * sizeof(float), "conv rows x") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, weight_offset,
                           (uint64_t)n_channels * conv_kernel * sizeof(float), "conv rows weight") ||
        !qwen4_bind_gdn_rows(&b[2], table, entry0, n_rows)) {
        return 0;
    }
    return qwen4_dispatch_resident(QWEN4_K_CONV_STREAM_ROWS2, &args, sizeof(args), b, 3,
                                   MTLSizeMake((n_channels + 255u) / 256u, n_rows, 1), MTLSizeMake(256, 1, 1), 0,
                                   res, qwen4_gdn_rows_resident(res, rows, n_rows, entry0));
}

int ds4_gpu_qwen4_gdn_out_tensor(
        ds4_gpu_tensor *o, const ds4_gpu_tensor *z,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t n_tokens, uint32_t n_head, uint32_t head_dim, float eps,
        ds4_gpu_tensor *o_h, uint32_t f32_from) {
    struct { uint32_t n_tokens, n_head, head_dim; float eps; uint32_t write_half, f32_from; } args =
        { n_tokens, n_head, head_dim, eps, o_h ? 1u : 0u, o_h ? f32_from : 0u };
    ds4_core_bind b[4];
    const uint64_t n = (uint64_t)n_tokens * n_head * head_dim;
    if (n_tokens == 0 || head_dim < 32 || (head_dim % 32) != 0 ||
        !ds4_core_bind_tensor(&b[0], o, n * sizeof(float), "gdn out") ||
        !ds4_core_bind_tensor(&b[1], z, n * sizeof(float), "gdn gate") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, weight_offset, (uint64_t)head_dim * sizeof(float),
                           "ssm_norm")) {
        return 0;
    }
    if (o_h) {
        if (!ds4_core_bind_tensor(&b[3], o_h, n * sizeof(uint16_t), "gdn out half")) return 0;
    } else {
        b[3] = b[0];
    }
    return qwen4_dispatch(QWEN4_K_GDN_OUT, &args, sizeof(args), b, 4,
                          MTLSizeMake(n_head, n_tokens, 1), MTLSizeMake(32, 1, 1), 0);
}

int ds4_gpu_qwen4_ple_gate_tensor(
        ds4_gpu_tensor *gated, ds4_gpu_tensor *normed, const ds4_gpu_tensor *R,
        const ds4_gpu_tensor *key, const ds4_gpu_tensor *value,
        const void *model_map, uint64_t model_size,
        uint64_t g_key_offset, uint64_t g_query_offset, uint64_t g_conv_offset,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc, float eps) {
    const uint64_t dim = (uint64_t)n_embd * n_hc;
    struct { uint32_t n_tokens, n_embd, n_hc; float eps; } args = { n_tokens, n_embd, n_hc, eps };
    ds4_core_bind b[8];
    if (n_tokens == 0 ||
        !ds4_core_bind_tensor(&b[0], R, n_tokens * dim * (ds4_gpu_tensor_is_stream_bf16(R) ? 2u : sizeof(float)), "ple residual") ||
        !ds4_core_bind_tensor(&b[1], key, n_tokens * dim * sizeof(float), "ple key") ||
        !ds4_core_bind_tensor(&b[2], value, (uint64_t)n_tokens * n_embd * sizeof(float), "ple value") ||
        !ds4_core_bind_weight(&b[3], model_map, model_size, g_key_offset, dim * sizeof(float), "ple norm_key") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, g_query_offset, dim * sizeof(float), "ple norm_query") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, g_conv_offset, dim * sizeof(float), "ple norm_conv") ||
        !ds4_core_bind_tensor(&b[6], gated, n_tokens * dim * sizeof(float), "ple gated") ||
        !ds4_core_bind_tensor(&b[7], normed, n_tokens * dim * sizeof(float), "ple normed")) {
        return 0;
    }
    return qwen4_dispatch(ds4_gpu_tensor_is_stream_bf16(R) ? QWEN4_K_PLE_GATE_SBF16 : QWEN4_K_PLE_GATE,
                          &args, sizeof(args), b, 8,
                          MTLSizeMake(n_hc, n_tokens, 1), MTLSizeMake(256, 1, 1), 0);
}

int ds4_gpu_qwen4_ple_conv_tensor(
        ds4_gpu_tensor *R, const ds4_gpu_tensor *gated, const ds4_gpu_tensor *normed,
        ds4_gpu_tensor *history, const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_channels, uint32_t conv_kernel, uint32_t dilation,
        ds4_gpu_tensor *snap_history, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_history, uint32_t snap2_tok,
        ds4_gpu_tensor *snap3_history, uint32_t snap3_tok) {
    const uint32_t wsize = weight_type == 1u ? 2u : weight_type == 0u ? 4u : 0u;
    struct { uint32_t n_tokens, n_channels, conv_kernel, dilation, weight_f16, snap_tok, snap2_tok, snap3_tok; } args =
        { n_tokens, n_channels, conv_kernel, dilation, weight_type == 1u ? 1u : 0u,
          snap_history ? snap_tok : UINT32_MAX, snap2_history ? snap2_tok : UINT32_MAX,
          snap3_history ? snap3_tok : UINT32_MAX };
    if (wsize == 0) return 0;
    const uint64_t rows = (uint64_t)n_tokens * n_channels * sizeof(float);
    const uint32_t hist = (conv_kernel - 1u) * dilation;
    ds4_core_bind b[8];
    if (n_tokens == 0 || conv_kernel < 2 || conv_kernel > 4 || dilation == 0 || hist > 9 ||
        !ds4_core_bind_tensor(&b[0], R, ds4_gpu_tensor_is_stream_bf16(R) ? rows / 2u : rows, "ple residual") ||
        !ds4_core_bind_tensor(&b[1], gated, rows, "ple gated") ||
        !ds4_core_bind_tensor(&b[2], normed, rows, "ple normed") ||
        !ds4_core_bind_tensor(&b[3], history, (uint64_t)hist * n_channels * sizeof(float), "ple history") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, weight_offset,
                           (uint64_t)n_channels * conv_kernel * wsize, "ple conv weight")) {
        return 0;
    }
    if (snap_history) {
        if (!ds4_core_bind_tensor(&b[5], snap_history,
                               (uint64_t)(conv_kernel - 1) * dilation * n_channels * sizeof(float), "ple snapshot")) {
            return 0;
        }
    } else {
        b[5] = b[3];
    }
    if (snap2_history) {
        if (!ds4_core_bind_tensor(&b[6], snap2_history,
                               (uint64_t)(conv_kernel - 1) * dilation * n_channels * sizeof(float), "ple snapshot 2")) {
            return 0;
        }
    } else {
        b[6] = b[3];
    }
    if (snap3_history) {
        if (!ds4_core_bind_tensor(&b[7], snap3_history,
                               (uint64_t)(conv_kernel - 1) * dilation * n_channels * sizeof(float), "ple snapshot 3")) {
            return 0;
        }
    } else {
        b[7] = b[3];
    }
    if (!g_batch_encoder_concurrent && n_tokens >= 64u && !snap_history && !snap2_history && !snap3_history) {
        if (!qwen4_dispatch(ds4_gpu_tensor_is_stream_bf16(R) ? QWEN4_K_PLE_CONV_2D_SBF16 : QWEN4_K_PLE_CONV_2D,
                            &args, sizeof(args), b, 5,
                            MTLSizeMake((n_channels + 255) / 256, (n_tokens + 3u) / 4u, 1),
                            MTLSizeMake(256, 1, 1), 0)) {
            return 0;
        }
        ds4_core_bind hb[2] = { b[2], b[3] };
        return qwen4_dispatch(QWEN4_K_PLE_CONV_HIST, &args, sizeof(args), hb, 2,
                              MTLSizeMake((n_channels + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), 0);
    }
    return qwen4_dispatch(ds4_gpu_tensor_is_stream_bf16(R) ? QWEN4_K_PLE_CONV_SBF16 : QWEN4_K_PLE_CONV,
                          &args, sizeof(args), b, 8,
                          MTLSizeMake((n_channels + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

/* layer: own: Qwen3.8's n-gram convolution, each session's rows of a batch through the one-row kernel's own code */
int ds4_gpu_qwen4_ple_conv_rows_tensor(
        ds4_gpu_tensor *R, const ds4_gpu_tensor *gated, const ds4_gpu_tensor *normed,
        const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t weight_type,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows,
        uint32_t n_batch_rows, uint32_t n_channels, uint32_t conv_kernel, uint32_t dilation) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t wsize = weight_type == 1u ? 2u : weight_type == 0u ? 4u : 0u;
    const uint32_t hist = (conv_kernel - 1u) * dilation;
    struct { uint32_t n_rows, n_channels, conv_kernel, dilation, weight_f16, pad0, pad1, pad2; } args =
        { n_rows, n_channels, conv_kernel, dilation, weight_type == 1u ? 1u : 0u, 0u, 0u, 0u };
    if (wsize == 0 || !rows || n_rows == 0u || n_rows > QWEN4_ATTN_ROWS_MAX || conv_kernel < 2 || conv_kernel > 4 ||
        dilation == 0 || hist > 9) {
        return 0;
    }
    const uint64_t hist_bytes = (uint64_t)hist * n_channels * sizeof(float);
    for (uint32_t i = 0; i < n_rows; i++) {
        if (!rows[i].hist || ds4_gpu_tensor_bytes(rows[i].hist) < hist_bytes ||
            (rows[i].snap_hist && ds4_gpu_tensor_bytes(rows[i].snap_hist) < hist_bytes) ||
            rows[i].n_tok == 0u || rows[i].row0 + rows[i].n_tok > n_batch_rows) {
            return 0;
        }
    }
    const uint64_t row_bytes = (uint64_t)n_batch_rows * n_channels * sizeof(float);
    ds4_core_bind b[5], res[QWEN4_ATTN_ROWS_MAX * 6u];
    if (!ds4_core_bind_tensor(&b[0], R, ds4_gpu_tensor_is_stream_bf16(R) ? row_bytes / 2u : row_bytes, "ple rows residual") ||
        !ds4_core_bind_tensor(&b[1], gated, row_bytes, "ple rows gated") ||
        !ds4_core_bind_tensor(&b[2], normed, row_bytes, "ple rows normed") ||
        !ds4_core_bind_weight(&b[3], model_map, model_size, weight_offset,
                              (uint64_t)n_channels * conv_kernel * wsize, "ple rows conv weight") ||
        !qwen4_bind_gdn_rows(&b[4], table, entry0, n_rows)) {
        return 0;
    }
    return qwen4_dispatch_resident(ds4_gpu_tensor_is_stream_bf16(R) ? QWEN4_K_PLE_CONV_ROWS_SBF16 : QWEN4_K_PLE_CONV_ROWS,
                                   &args, sizeof(args), b, 5,
                                   MTLSizeMake((n_channels + 255) / 256, n_rows, 1), MTLSizeMake(256, 1, 1), 0,
                                   res, qwen4_gdn_rows_resident(res, rows, n_rows, entry0));
}

int ds4_gpu_qwen4_router_topk_tensor(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size, uint64_t gate_offset,
        uint32_t gate_type, uint32_t in_dim, ds4_gpu_tensor *shared_gate,
        uint32_t n_tokens, uint32_t n_expert, uint32_t n_used) {
    const uint32_t gate_bytes = in_dim ? core_moe_expert_row_bytes(gate_type, in_dim) : 0u;
    struct { uint32_t n_tokens, n_expert, n_used, gate_type, in_dim, pad0, pad1, pad2; } args =
        { n_tokens, n_expert, n_used, gate_type, in_dim, 0, 0, 0 };
    ds4_core_bind b[6];
    if (n_tokens == 0 || n_expert == 0 || n_expert > 512 || n_used == 0 || n_used > n_expert || n_used > 16 ||
        (in_dim && gate_bytes == 0) ||
        !ds4_core_bind_tensor(&b[0], logits, (uint64_t)n_tokens * n_expert * sizeof(float), "router logits") ||
        !ds4_core_bind_tensor(&b[1], selected, (uint64_t)n_tokens * n_used * sizeof(int32_t), "router selected") ||
        !ds4_core_bind_tensor(&b[2], weights, (uint64_t)n_tokens * n_used * sizeof(float), "router weights")) {
        return 0;
    }
    if (in_dim) {
        if (!ds4_core_bind_tensor(&b[3], x, (uint64_t)n_tokens * in_dim * sizeof(float), "router input") ||
            !ds4_core_bind_weight(&b[4], model_map, model_size, gate_offset, gate_bytes, "shared gate row") ||
            !ds4_core_bind_tensor(&b[5], shared_gate, (uint64_t)n_tokens * sizeof(float), "shared gate logit")) {
            return 0;
        }
    } else {
        b[3] = b[0];
        b[4] = b[0];
        b[5] = b[2];
    }
    const int fast_override = ds4_gpu_env_bool("DS4_QWEN4_ROUTER_TOPK_FAST");
    const bool fast = fast_override < 0 || fast_override > 0;
    return qwen4_dispatch(fast ? QWEN4_K_ROUTER_FAST : QWEN4_K_ROUTER, &args, sizeof(args), b, 6,
                          MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(fast ? 128 : 256, 1, 1), 0);
}

static ds4_core_rope_override g_qwen4_rope = { .mscale = 1.0f };

void ds4_gpu_qwen4_set_rope(const float *freq, uint32_t n_pairs, float mscale) {
    core_rope_override_set(&g_qwen4_rope, freq, n_pairs, mscale);
}

static void qwen4_rope_fill(float *freq, float *mscale, uint32_t n_rot, float base) {
    core_rope_override_fill(&g_qwen4_rope, freq, mscale, n_rot, base);
}

int ds4_gpu_qwen4_attn_prep_tensor(
        ds4_gpu_tensor *q_out, ds4_gpu_tensor *gate_out, ds4_gpu_tensor *k_cache, ds4_gpu_tensor *v_cache,
        ds4_gpu_tensor *iq_out, ds4_gpu_tensor *ik_cache,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kproj, const ds4_gpu_tensor *vproj,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *ik, const ds4_gpu_tensor *pos3,
        const void *model_map, uint64_t model_size,
        uint64_t g_q_offset, uint64_t g_k_offset, uint64_t g_iq_offset,
        uint32_t n_tokens, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rot,
        uint32_t n_idx_head, uint32_t idx_dim, uint32_t pos0, uint32_t cache_cap,
        float rope_base, float eps) {
    float rope_freq[32], rope_mscale;
    qwen4_rope_fill(rope_freq, &rope_mscale, n_rot, rope_base);
    return ds4_gpu_core_attn_prep_tensor(q_out, gate_out, k_cache, v_cache, iq_out, ik_cache, qg, kproj, vproj,
                                         iq, ik, pos3, model_map, model_size, g_q_offset, g_k_offset,
                                         g_iq_offset, n_tokens, n_head, n_head_kv, head_dim, n_rot, n_idx_head,
                                         idx_dim, pos0, cache_cap, rope_base, eps, rope_freq, rope_mscale);
}

/* layer: own: Qwen3.8's QSA block keys, its pooled indexer format */
int ds4_gpu_qwen4_idx_block_key_tensor(
        ds4_gpu_tensor *block_key, const ds4_gpu_tensor *ik_cache, const ds4_gpu_tensor *pos3,
        const void *model_map, uint64_t model_size, uint64_t g_ik_offset,
        uint32_t block0, uint32_t n_blocks, uint32_t ratio, uint32_t idx_dim, uint32_t n_rot,
        float rope_base, float eps) {
    struct { uint32_t block0, n_blocks, ratio, idx_dim, n_rot; float rope_base, eps; uint32_t pad0;
             float rope_mscale; float rope_freq[32]; } args =
        { block0, n_blocks, ratio, idx_dim, n_rot, rope_base, eps, 0, 1.0f, { 0 } };
    qwen4_rope_fill(args.rope_freq, &args.rope_mscale, n_rot, rope_base);
    const uint64_t n_keys = ((uint64_t)block0 + n_blocks) * ratio;
    ds4_core_bind b[4];
    if (n_blocks == 0 || ratio == 0 || idx_dim < 32 || idx_dim > 128 || (idx_dim % 32) != 0 || n_rot > idx_dim ||
        !ds4_core_bind_tensor(&b[0], ik_cache, n_keys * idx_dim * sizeof(float), "indexer k cache") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, g_ik_offset, (uint64_t)idx_dim * sizeof(float),
                           "indexer k_norm") ||
        !ds4_core_bind_tensor(&b[2], pos3, n_keys * 16u, "rope positions") ||
        !ds4_core_bind_tensor(&b[3], block_key, ((uint64_t)block0 + n_blocks) * idx_dim * 2u, "block keys")) {
        return 0;
    }
    return qwen4_dispatch(QWEN4_K_IDX_BLOCK_KEY, &args, sizeof(args), b, 4,
                          MTLSizeMake(n_blocks, 1, 1), MTLSizeMake(32, 1, 1), 0);
}

static uint32_t g_qwen4_attn_kv0;
static uint32_t g_qwen4_attn_kv_stride;

void ds4_gpu_qwen4_set_attn_kv_window(uint32_t kv0, uint32_t kv_stride) {
    g_qwen4_attn_kv0 = kv0;
    g_qwen4_attn_kv_stride = kv_stride;
}

int ds4_gpu_qwen4_attn_decode_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *sel_tokens, const ds4_gpu_tensor *n_sel, ds4_gpu_tensor *part,
        uint32_t n_tokens, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t pos0, bool use_sel, uint32_t sel_stride, float scale) {
    return ds4_gpu_core_gqa_attn_tensor(out, q, gate, k_cache, v_cache, sel_tokens, n_sel, part, n_tokens, n_head,
                                        n_head_kv, head_dim, pos0, use_sel, sel_stride, scale, g_qwen4_attn_kv0,
                                        g_qwen4_attn_kv_stride);
}

typedef struct {
    uint64_t k_cache, v_cache, ik_cache, block_key, pos3;
    uint32_t pos, n_blocks, use_sel, pad0;
} qwen4_attn_row_entry;

static uint64_t qwen4_tensor_address(const ds4_gpu_tensor *t) {
    return t ? ds4_gpu_buffer_address(ds4_gpu_tensor_buffer(t), ds4_gpu_tensor_offset(t)) : 0u;
}

int ds4_gpu_qwen4_attn_rows_stage(ds4_gpu_tensor *table, uint64_t entry0,
                                  const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows, uint32_t ratio) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!rows || n_rows == 0u || n_rows > QWEN4_ATTN_ROWS_MAX || ratio == 0u) return 0;
    qwen4_attn_row_entry e[QWEN4_ATTN_ROWS_MAX];
    for (uint32_t i = 0; i < n_rows; i++) {
        e[i].k_cache = qwen4_tensor_address(rows[i].k_cache);
        e[i].v_cache = qwen4_tensor_address(rows[i].v_cache);
        e[i].ik_cache = qwen4_tensor_address(rows[i].ik_cache);
        e[i].block_key = qwen4_tensor_address(rows[i].block_key);
        e[i].pos3 = qwen4_tensor_address(rows[i].pos3);
        if (!e[i].k_cache || !e[i].v_cache || !e[i].ik_cache || !e[i].block_key || !e[i].pos3) {
            fprintf(stderr, "ds4: Qwen3.8 attention rows need GPU buffer addresses (macOS 13+)\n");
            return 0;
        }
        e[i].pos = rows[i].pos;
        e[i].n_blocks = (rows[i].pos + 1u) / ratio;
        e[i].use_sel = rows[i].use_sel ? 1u : 0u;
        e[i].pad0 = 0u;
    }
    return ds4_gpu_tensor_write(table, entry0 * sizeof(e[0]), e, (uint64_t)n_rows * sizeof(e[0]));
}

static bool qwen4_bind_rows(ds4_core_bind *b, const ds4_gpu_tensor *table, uint64_t entry0, uint32_t n_rows) {
    const uint64_t off = entry0 * sizeof(qwen4_attn_row_entry);
    if (!table || !ds4_gpu_tensor_buffer(table) ||
        ds4_gpu_tensor_bytes(table) < off + (uint64_t)n_rows * sizeof(qwen4_attn_row_entry)) {
        fprintf(stderr, "ds4: Qwen3.8 attention row table is missing or undersized\n");
        return false;
    }
    b->buf = ds4_gpu_tensor_buffer(table);
    b->off = ds4_gpu_tensor_offset(table) + (NSUInteger)off;
    return true;
}

static uint32_t qwen4_rows_resident(ds4_core_bind *out, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < n_rows; i++) {
        const ds4_gpu_tensor *ts[5] = { rows[i].k_cache, rows[i].v_cache, rows[i].ik_cache,
                                        rows[i].block_key, rows[i].pos3 };
        for (int j = 0; j < 5; j++) { out[n].buf = ds4_gpu_tensor_buffer(ts[j]); out[n].off = 0; n++; }
    }
    return n;
}

int ds4_gpu_qwen4_attn_prep_rows_tensor(
        ds4_gpu_tensor *q_out, ds4_gpu_tensor *gate_out, ds4_gpu_tensor *iq_out,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kproj, const ds4_gpu_tensor *vproj,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *ik,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        const void *model_map, uint64_t model_size,
        uint64_t g_q_offset, uint64_t g_k_offset, uint64_t g_iq_offset,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rot,
        uint32_t n_idx_head, uint32_t idx_dim, float rope_base, float eps) {
    struct {
        uint32_t n_tokens, n_head, n_head_kv, head_dim, n_rot, n_idx_head, idx_dim, pos0, cache_cap;
        float rope_base, eps; uint32_t pad0; float rope_mscale; float rope_freq[32];
    } args = { n_rows, n_head, n_head_kv, head_dim, n_rot, n_idx_head, idx_dim, 0u, 0u,
               rope_base, eps, 0, 1.0f, { 0 } };
    qwen4_rope_fill(args.rope_freq, &args.rope_mscale, n_rot, rope_base);
    const uint64_t q_bytes = (uint64_t)n_rows * n_head * head_dim * sizeof(float);
    const uint64_t kv_bytes = (uint64_t)n_rows * n_head_kv * head_dim * sizeof(float);
    const uint64_t iq_bytes = (uint64_t)n_rows * n_idx_head * idx_dim * sizeof(float);
    ds4_core_bind b[12], res[QWEN4_ATTN_ROWS_MAX * 5u];
    if (n_rows == 0 || n_rows > QWEN4_ATTN_ROWS_MAX || head_dim < 32 || head_dim > 256 || (head_dim % 32) != 0 ||
        idx_dim < 32 || idx_dim > 128 || (idx_dim % 32) != 0 || n_rot > 64 || (n_rot % 2) != 0 ||
        n_rot > idx_dim || n_head_kv == 0 || (n_head % n_head_kv) != 0) {
        return 0;
    }
    if (!ds4_core_bind_tensor(&b[0], qg, 2u * q_bytes, "attn rows q/gate projection") ||
        !ds4_core_bind_tensor(&b[1], kproj, kv_bytes, "attn rows k projection") ||
        !ds4_core_bind_tensor(&b[2], vproj, kv_bytes, "attn rows v projection") ||
        !ds4_core_bind_tensor(&b[3], iq, iq_bytes, "indexer rows q projection") ||
        !ds4_core_bind_tensor(&b[4], ik, (uint64_t)n_rows * idx_dim * sizeof(float), "indexer rows k projection") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, g_q_offset, (uint64_t)head_dim * sizeof(float), "attn q_norm") ||
        !ds4_core_bind_weight(&b[6], model_map, model_size, g_k_offset, (uint64_t)head_dim * sizeof(float), "attn k_norm") ||
        !ds4_core_bind_weight(&b[7], model_map, model_size, g_iq_offset, (uint64_t)idx_dim * sizeof(float), "indexer q_norm") ||
        !ds4_core_bind_tensor(&b[8], q_out, q_bytes, "attn rows q") ||
        !ds4_core_bind_tensor(&b[9], gate_out, q_bytes, "attn rows gate") ||
        !ds4_core_bind_tensor(&b[10], iq_out, iq_bytes, "indexer rows q") ||
        !qwen4_bind_rows(&b[11], table, entry0, n_rows)) {
        return 0;
    }
    const int fast_override = ds4_gpu_env_bool("DS4_QWEN4_ATTN_PREP_FAST");
    const bool fast = fast_override < 0 || fast_override > 0;
    return qwen4_dispatch_resident(fast ? QWEN4_K_ATTN_PREP_ROWS_FAST : QWEN4_K_ATTN_PREP_ROWS,
                                   &args, sizeof(args), b, 12,
                                   MTLSizeMake(n_head + n_head_kv + n_idx_head + 1u, n_rows, 1), MTLSizeMake(32, 1, 1), 0,
                                   res, qwen4_rows_resident(res, rows, n_rows));
}

/* layer: own: Qwen3.8's attention prep and QSA block-key pooling fused in one rows dispatch */
int ds4_gpu_qwen4_attn_prep_block_rows_tensor(
        ds4_gpu_tensor *q_out, ds4_gpu_tensor *gate_out, ds4_gpu_tensor *iq_out,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kproj, const ds4_gpu_tensor *vproj,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *ik,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        const void *model_map, uint64_t model_size,
        uint64_t g_q_offset, uint64_t g_k_offset, uint64_t g_iq_offset, uint64_t g_ik_offset,
        uint32_t ratio, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rot,
        uint32_t n_idx_head, uint32_t idx_dim, float rope_base, float eps) {
    struct {
        struct {
            uint32_t n_tokens, n_head, n_head_kv, head_dim, n_rot, n_idx_head, idx_dim, pos0, cache_cap;
            float rope_base, eps; uint32_t pad0; float rope_mscale; float rope_freq[32];
        } prep;
        uint32_t ratio, pad0;
    } args = { { n_rows, n_head, n_head_kv, head_dim, n_rot, n_idx_head, idx_dim, 0u, 0u,
                 rope_base, eps, 0, 1.0f, { 0 } }, ratio, 0u };
    qwen4_rope_fill(args.prep.rope_freq, &args.prep.rope_mscale, n_rot, rope_base);
    const uint64_t q_bytes = (uint64_t)n_rows * n_head * head_dim * sizeof(float);
    const uint64_t kv_bytes = (uint64_t)n_rows * n_head_kv * head_dim * sizeof(float);
    const uint64_t iq_bytes = (uint64_t)n_rows * n_idx_head * idx_dim * sizeof(float);
    ds4_core_bind b[13], res[QWEN4_ATTN_ROWS_MAX * 5u];
    if (n_rows == 0 || n_rows > QWEN4_ATTN_ROWS_MAX || ratio == 0 || head_dim < 32 || head_dim > 256 ||
        (head_dim % 32) != 0 || idx_dim < 32 || idx_dim > 128 || (idx_dim % 32) != 0 || n_rot > 64 ||
        (n_rot % 2) != 0 || n_rot > idx_dim || n_head_kv == 0 || (n_head % n_head_kv) != 0) {
        return 0;
    }
    if (!ds4_core_bind_tensor(&b[0], qg, 2u * q_bytes, "attn rows q/gate projection") ||
        !ds4_core_bind_tensor(&b[1], kproj, kv_bytes, "attn rows k projection") ||
        !ds4_core_bind_tensor(&b[2], vproj, kv_bytes, "attn rows v projection") ||
        !ds4_core_bind_tensor(&b[3], iq, iq_bytes, "indexer rows q projection") ||
        !ds4_core_bind_tensor(&b[4], ik, (uint64_t)n_rows * idx_dim * sizeof(float), "indexer rows k projection") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, g_q_offset, (uint64_t)head_dim * sizeof(float), "attn q_norm") ||
        !ds4_core_bind_weight(&b[6], model_map, model_size, g_k_offset, (uint64_t)head_dim * sizeof(float), "attn k_norm") ||
        !ds4_core_bind_weight(&b[7], model_map, model_size, g_iq_offset, (uint64_t)idx_dim * sizeof(float), "indexer q_norm") ||
        !ds4_core_bind_weight(&b[8], model_map, model_size, g_ik_offset, (uint64_t)idx_dim * sizeof(float), "indexer k_norm") ||
        !ds4_core_bind_tensor(&b[9], q_out, q_bytes, "attn rows q") ||
        !ds4_core_bind_tensor(&b[10], gate_out, q_bytes, "attn rows gate") ||
        !ds4_core_bind_tensor(&b[11], iq_out, iq_bytes, "indexer rows q") ||
        !qwen4_bind_rows(&b[12], table, entry0, n_rows)) {
        return 0;
    }
    return qwen4_dispatch_resident(QWEN4_K_ATTN_PREP_BLOCK_ROWS, &args, sizeof(args), b, 13,
                                   MTLSizeMake(n_head + n_head_kv + n_idx_head + 1u, n_rows, 1), MTLSizeMake(32, 1, 1), 0,
                                   res, qwen4_rows_resident(res, rows, n_rows));
}

/* layer: own: Qwen3.8's QSA block keys, its pooled indexer format */
int ds4_gpu_qwen4_idx_block_key_rows_tensor(
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        const void *model_map, uint64_t model_size, uint64_t g_ik_offset,
        uint32_t ratio, uint32_t idx_dim, uint32_t n_rot, float rope_base, float eps) {
    struct { uint32_t block0, n_blocks, ratio, idx_dim, n_rot; float rope_base, eps; uint32_t pad0;
             float rope_mscale; float rope_freq[32]; } args =
        { 0u, n_rows, ratio, idx_dim, n_rot, rope_base, eps, 0, 1.0f, { 0 } };
    qwen4_rope_fill(args.rope_freq, &args.rope_mscale, n_rot, rope_base);
    ds4_core_bind b[2], res[QWEN4_ATTN_ROWS_MAX * 5u];
    if (n_rows == 0 || n_rows > QWEN4_ATTN_ROWS_MAX || ratio == 0 || idx_dim < 32 || idx_dim > 128 ||
        (idx_dim % 32) != 0 || n_rot > idx_dim ||
        !ds4_core_bind_weight(&b[0], model_map, model_size, g_ik_offset, (uint64_t)idx_dim * sizeof(float), "indexer k_norm") ||
        !qwen4_bind_rows(&b[1], table, entry0, n_rows)) {
        return 0;
    }
    return qwen4_dispatch_resident(QWEN4_K_IDX_BLOCK_KEY_ROWS, &args, sizeof(args), b, 2,
                                   MTLSizeMake(n_rows, 1, 1), MTLSizeMake(32, 1, 1), 0,
                                   res, qwen4_rows_resident(res, rows, n_rows));
}

int ds4_gpu_qwen4_idx_score_rows_tensor(
        ds4_gpu_tensor *score, ds4_gpu_tensor *tile_max, const ds4_gpu_tensor *iq,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        uint32_t n_block_stride, uint32_t n_idx_head, uint32_t idx_dim, uint32_t ratio) {
    struct { uint32_t n_tokens, n_blocks, n_idx_head, idx_dim, pos0, ratio, pad0, pad1; } args =
        { n_rows, n_block_stride, n_idx_head, idx_dim, 0u, ratio, 0, 0 };
    const uint32_t n_tiles = (n_block_stride + 7u) / 8u;
    ds4_core_bind b[4], res[QWEN4_ATTN_ROWS_MAX * 5u];
    if (n_rows == 0 || n_rows > QWEN4_ATTN_ROWS_MAX || n_block_stride == 0 || ratio == 0 ||
        n_idx_head * idx_dim > 512u || (idx_dim & 3u) != 0u ||
        !ds4_core_bind_tensor(&b[0], iq, (uint64_t)n_rows * n_idx_head * idx_dim * sizeof(float), "indexer rows q") ||
        !ds4_core_bind_tensor(&b[1], score, (uint64_t)n_rows * n_block_stride * sizeof(float), "indexer rows scores") ||
        !ds4_core_bind_tensor(&b[2], tile_max, (uint64_t)n_rows * n_tiles * sizeof(uint32_t), "indexer rows tile maxima") ||
        !qwen4_bind_rows(&b[3], table, entry0, n_rows)) {
        return 0;
    }
    return qwen4_dispatch_resident(QWEN4_K_IDX_SCORE_ROWS, &args, sizeof(args), b, 4,
                                   MTLSizeMake((n_block_stride + 127) / 128, n_rows, 1), MTLSizeMake(128, 1, 1), 0,
                                   res, qwen4_rows_resident(res, rows, n_rows));
}

int ds4_gpu_qwen4_idx_select_rows_tensor(
        ds4_gpu_tensor *sel, const ds4_gpu_tensor *score, const ds4_gpu_tensor *tile_max,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        uint32_t n_block_stride, uint32_t top_k) {
    struct { uint32_t n_tokens, n_blocks, top_k, pad0; } args = { n_rows, n_block_stride, top_k, 0 };
    const uint32_t n_tiles = (n_block_stride + 7u) / 8u;
    ds4_core_bind b[4];
    if (n_rows == 0 || n_rows > QWEN4_ATTN_ROWS_MAX || top_k == 0 || top_k > n_block_stride ||
        !ds4_core_bind_tensor(&b[0], score, (uint64_t)n_rows * n_block_stride * sizeof(float), "indexer rows scores") ||
        !ds4_core_bind_tensor(&b[1], tile_max, (uint64_t)n_rows * n_tiles * sizeof(uint32_t), "indexer rows tile maxima") ||
        !ds4_core_bind_tensor(&b[2], sel, (uint64_t)n_rows * top_k * sizeof(int32_t), "rows selected blocks") ||
        !qwen4_bind_rows(&b[3], table, entry0, n_rows)) {
        return 0;
    }
    (void)rows;
    return qwen4_dispatch(QWEN4_K_IDX_SELECT_ROWS, &args, sizeof(args), b, 4,
                          MTLSizeMake(n_rows, 1, 1), MTLSizeMake(1024, 1, 1), 0);
}

int ds4_gpu_qwen4_idx_expand_rows_tensor(
        ds4_gpu_tensor *sel_tokens, ds4_gpu_tensor *n_sel, const ds4_gpu_tensor *sel_blocks,
        const ds4_gpu_tensor *table, uint64_t entry0, uint32_t n_rows,
        uint32_t n_sel_blocks, uint32_t ratio, uint32_t sel_stride) {
    struct { uint32_t n_tokens, n_sel_blocks, ratio, pos0, sel_stride, tail_at, fill_to, no_count; } args =
        { n_rows, n_sel_blocks, ratio, 0u, sel_stride, 0, 0, 0 };
    ds4_core_bind b[4];
    if (n_rows == 0 || n_rows > QWEN4_ATTN_ROWS_MAX || ratio == 0 || sel_stride < n_sel_blocks * ratio + ratio - 1u ||
        !ds4_core_bind_tensor(&b[0], sel_blocks, (uint64_t)n_rows * n_sel_blocks * sizeof(int32_t), "rows selected blocks") ||
        !ds4_core_bind_tensor(&b[1], sel_tokens, (uint64_t)n_rows * sel_stride * sizeof(int32_t), "rows selected tokens") ||
        !ds4_core_bind_tensor(&b[2], n_sel, (uint64_t)n_rows * sizeof(uint32_t), "rows selected counts") ||
        !qwen4_bind_rows(&b[3], table, entry0, n_rows)) {
        return 0;
    }
    return qwen4_dispatch(QWEN4_K_IDX_EXPAND_ROWS, &args, sizeof(args), b, 4,
                          MTLSizeMake(n_rows, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

int ds4_gpu_qwen4_attn_decode_rows_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *sel_tokens, const ds4_gpu_tensor *n_sel, ds4_gpu_tensor *part,
        const ds4_gpu_tensor *table, uint64_t entry0, const ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t sel_stride, float scale) {
    const uint32_t kv_stride = g_qwen4_attn_kv_stride > n_head_kv ? g_qwen4_attn_kv_stride : 0u;
    const uint32_t kv0 = kv_stride ? g_qwen4_attn_kv0 : 0u;
    if (kv_stride && kv0 + n_head_kv > kv_stride) return 0;
    struct { uint32_t n_tokens, n_head, n_head_kv, head_dim, pos0, use_sel, sel_stride; float scale;
             uint32_t n_splits, keys_per_split, kv0, kv_stride; } args =
        { n_rows, n_head, n_head_kv, head_dim, 0u, 0u, sel_stride, scale,
          CORE_GQA_ATTN_MAX_SPLITS, core_gqa_attn_split_keys(), kv0, kv_stride };
    const uint64_t q_bytes = (uint64_t)n_rows * n_head * head_dim * sizeof(float);
    const uint64_t part_bytes = ds4_gpu_core_gqa_attn_part_floats(n_rows, n_head, head_dim) * sizeof(float);
    ds4_core_bind b[7], res[QWEN4_ATTN_ROWS_MAX * 5u];
    if (n_rows == 0 || n_rows > QWEN4_ATTN_ROWS_MAX || n_head_kv == 0 || (n_head % n_head_kv) != 0 ||
        n_head / n_head_kv > 12 || (head_dim != 128 && head_dim != 256) ||
        !ds4_core_bind_tensor(&b[0], q, q_bytes, "attn rows q") ||
        !ds4_core_bind_tensor(&b[1], gate, q_bytes, "attn rows gate") ||
        !ds4_core_bind_tensor(&b[2], sel_tokens, (uint64_t)n_rows * sel_stride * sizeof(int32_t), "rows selected tokens") ||
        !ds4_core_bind_tensor(&b[3], n_sel, (uint64_t)n_rows * sizeof(uint32_t), "rows selected counts") ||
        !ds4_core_bind_tensor(&b[4], out, q_bytes, "attn rows out") ||
        !ds4_core_bind_tensor(&b[5], part, part_bytes, "attn rows partials") ||
        !qwen4_bind_rows(&b[6], table, entry0, n_rows)) {
        return 0;
    }
    const bool npt8 = head_dim == 256u;
    const bool use_6x2 = core_gqa_attn_use_6x2();
    const int kdec = use_6x2
        ? (npt8 ? QWEN4_K_ATTN_DECODE_ROWS_6X2_NPT8 : QWEN4_K_ATTN_DECODE_ROWS_6X2_NPT4)
        : (npt8 ? QWEN4_K_ATTN_DECODE_ROWS_NPT8 : QWEN4_K_ATTN_DECODE_ROWS_NPT4);
    const uint32_t decode_nsg = use_6x2 ? CORE_GQA_ATTN_NSG_6X2 : CORE_GQA_ATTN_NSG;
    if (!qwen4_dispatch_resident(kdec,
                                 &args, sizeof(args), b, 7,
                                 MTLSizeMake(CORE_GQA_ATTN_MAX_SPLITS, n_head_kv, n_rows),
                                 MTLSizeMake(32 * decode_nsg, 1, 1), 0,
                                 res, qwen4_rows_resident(res, rows, n_rows))) {
        return 0;
    }
    ds4_core_bind mb[4] = { b[5], b[1], b[4], b[6] };
    const int merge_fast_override = ds4_gpu_env_bool("DS4_QWEN4_ATTN_MERGE_FAST");
    const bool merge_fast = merge_fast_override < 0 || merge_fast_override > 0;
    const bool max16 = core_gqa_attn_use_merge_max16();
    const int km = merge_fast
        ? (npt8 ? QWEN4_K_ATTN_MERGE_ROWS_FAST_NPT8 : QWEN4_K_ATTN_MERGE_ROWS_FAST_NPT4)
        : max16
        ? (npt8 ? QWEN4_K_ATTN_MERGE_ROWS_MAX16_NPT8 : QWEN4_K_ATTN_MERGE_ROWS_MAX16_NPT4)
        : (npt8 ? QWEN4_K_ATTN_MERGE_ROWS_NPT8 : QWEN4_K_ATTN_MERGE_ROWS_NPT4);
    return qwen4_dispatch(km,
                          &args, sizeof(args), mb, 4,
                          MTLSizeMake(n_head, n_rows, 1), MTLSizeMake(head_dim, 1, 1), 0);
}

int ds4_gpu_qwen4_mtp_stage_tensor(
        ds4_gpu_tensor *cat, const ds4_gpu_tensor *e, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t g_e_offset, uint64_t g_h_offset,
        uint32_t n_embd, uint32_t n_hc, float eps) {
    struct { uint32_t n_embd, n_hc, pad0; float eps; } args = { n_embd, n_hc, 0u, eps };
    ds4_core_bind b[5];
    if (n_embd == 0 || n_hc == 0 ||
        !ds4_core_bind_tensor(&b[0], e, (uint64_t)n_embd * sizeof(float), "mtp embedding") ||
        !ds4_core_bind_tensor(&b[1], R, (uint64_t)n_embd * n_hc * sizeof(float), "mtp streams") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, g_e_offset, (uint64_t)n_embd * sizeof(float), "mtp enorm") ||
        !ds4_core_bind_weight(&b[3], model_map, model_size, g_h_offset, (uint64_t)n_embd * n_hc * sizeof(float),
                           "mtp hnorm") ||
        !ds4_core_bind_tensor(&b[4], cat, (uint64_t)(n_hc + 1u) * 2u * n_embd * sizeof(float), "mtp concat")) {
        return 0;
    }
    return qwen4_dispatch(QWEN4_K_MTP_STAGE, &args, sizeof(args), b, 5,
                          MTLSizeMake(n_hc + 1u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

int ds4_gpu_qwen4_mtp_combine_tensor(
        ds4_gpu_tensor *R_out, const ds4_gpu_tensor *proj, uint32_t n_embd, uint32_t n_hc) {
    struct { uint32_t n_embd, n_hc; } args = { n_embd, n_hc };
    ds4_core_bind b[2];
    if (n_embd == 0 || n_hc == 0 ||
        !ds4_core_bind_tensor(&b[0], proj, (uint64_t)(n_hc + 1u) * n_embd * sizeof(float), "mtp projection") ||
        !ds4_core_bind_tensor(&b[1], R_out, (uint64_t)n_embd * n_hc * sizeof(float), "mtp residual")) {
        return 0;
    }
    const uint32_t n = n_embd * n_hc;
    return qwen4_dispatch(QWEN4_K_MTP_COMBINE, &args, sizeof(args), b, 2,
                          MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

int ds4_gpu_qwen4_mtp_stage_rows_tensor(
        ds4_gpu_tensor *cat, const ds4_gpu_tensor *e, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t g_e_offset, uint64_t g_h_offset,
        uint32_t n_embd, uint32_t n_hc, float eps, uint32_t n_tokens) {
    struct { uint32_t n_embd, n_hc, pad0; float eps; } args = { n_embd, n_hc, 0u, eps };
    ds4_core_bind b[5];
    if (n_embd == 0 || n_hc == 0 || n_tokens == 0 ||
        !ds4_core_bind_tensor(&b[0], e, (uint64_t)n_tokens * n_embd * sizeof(float), "mtp rows embeddings") ||
        !ds4_core_bind_tensor(&b[1], R, (uint64_t)n_tokens * n_embd * n_hc * sizeof(float), "mtp rows streams") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, g_e_offset, (uint64_t)n_embd * sizeof(float), "mtp enorm") ||
        !ds4_core_bind_weight(&b[3], model_map, model_size, g_h_offset, (uint64_t)n_embd * n_hc * sizeof(float),
                           "mtp hnorm") ||
        !ds4_core_bind_tensor(&b[4], cat, (uint64_t)n_tokens * (n_hc + 1u) * 2u * n_embd * sizeof(float),
                           "mtp rows concat")) {
        return 0;
    }
    return qwen4_dispatch(QWEN4_K_MTP_STAGE_ROWS, &args, sizeof(args), b, 5,
                          MTLSizeMake(n_hc + 1u, n_tokens, 1), MTLSizeMake(256, 1, 1), 0);
}

int ds4_gpu_qwen4_mtp_combine_rows_tensor(
        ds4_gpu_tensor *R_out, const ds4_gpu_tensor *proj, uint32_t n_embd, uint32_t n_hc, uint32_t n_tokens) {
    struct { uint32_t n_embd, n_hc, n_tokens, pad; } args = { n_embd, n_hc, n_tokens, 0u };
    ds4_core_bind b[2];
    if (n_embd == 0 || n_hc == 0 || n_tokens == 0 ||
        !ds4_core_bind_tensor(&b[0], proj, (uint64_t)n_tokens * (n_hc + 1u) * n_embd * sizeof(float), "mtp rows projection") ||
        !ds4_core_bind_tensor(&b[1], R_out, (uint64_t)n_tokens * n_embd * n_hc * sizeof(float), "mtp rows residual")) {
        return 0;
    }
    const uint64_t n = (uint64_t)n_embd * n_hc * n_tokens;
    if (n > UINT32_MAX) return 0;
    return qwen4_dispatch(QWEN4_K_MTP_COMBINE_ROWS, &args, sizeof(args), b, 2,
                          MTLSizeMake((NSUInteger)((n + 255u) / 256u), 1, 1), MTLSizeMake(256, 1, 1), 0);
}

/* layer: own: Qwen3.8's batched MTP frontier gather and save in one compute dispatch */
int ds4_gpu_qwen4_mtp_frontier_swap_tensor(
        ds4_gpu_tensor *hc_u, const ds4_gpu_tensor *R,
        ds4_gpu_tensor *table, uint64_t table_offset,
        const ds4_gpu_qwen4_mtp_frontier_row *rows, uint32_t n_rows,
        uint32_t n_prime, uint32_t n_r_rows, uint32_t hc_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!R || !table || !rows || n_rows == 0u || n_rows > QWEN4_ATTN_ROWS_MAX ||
        n_prime > n_rows || n_r_rows == 0u || hc_dim == 0u || (hc_dim % 4u) != 0u ||
        (table_offset % 8u) != 0u) {
        return 0;
    }
    const uint64_t row_bytes = (uint64_t)hc_dim * sizeof(float);
    typedef struct {
        uint64_t frontier;
        uint32_t r_row;
        uint32_t prime_slot;
    } qwen4_mtp_frontier_entry;
    qwen4_mtp_frontier_entry entries[QWEN4_ATTN_ROWS_MAX];
    ds4_core_bind res[QWEN4_ATTN_ROWS_MAX];
    for (uint32_t i = 0; i < n_rows; i++) {
        if (!rows[i].frontier || rows[i].r_row >= n_r_rows ||
            (rows[i].prime_slot != UINT32_MAX && rows[i].prime_slot >= n_prime) ||
            ds4_gpu_tensor_bytes(rows[i].frontier) < row_bytes) {
            return 0;
        }
        const uint64_t addr = qwen4_tensor_address(rows[i].frontier);
        if (!addr || (addr % 16u) != 0u) return 0;
        entries[i].frontier = addr;
        entries[i].r_row = rows[i].r_row;
        entries[i].prime_slot = rows[i].prime_slot;
        res[i].buf = ds4_gpu_tensor_buffer(rows[i].frontier);
        res[i].off = 0;
    }
    const uint64_t table_bytes = (uint64_t)n_rows * sizeof(entries[0]);
    if (table_offset > ds4_gpu_tensor_bytes(table) || table_bytes > ds4_gpu_tensor_bytes(table) - table_offset) {
        return 0;
    }
    if (!ds4_gpu_tensor_write(table, table_offset, entries, table_bytes)) return 0;
    ds4_core_bind b[3];
    const ds4_gpu_tensor *dst_u = n_prime ? hc_u : R;
    if (!dst_u ||
        !ds4_core_bind_tensor(&b[0], dst_u, n_prime ? (uint64_t)n_prime * row_bytes : 0u, "mtp frontier gather") ||
        !ds4_core_bind_tensor(&b[1], R, (uint64_t)n_r_rows * row_bytes, "mtp frontier R") ||
        !ds4_gpu_tensor_buffer(table)) {
        return 0;
    }
    b[2].buf = ds4_gpu_tensor_buffer(table);
    b[2].off = ds4_gpu_tensor_offset(table) + (NSUInteger)table_offset;
    const uint32_t n_vec4 = hc_dim / 4u;
    struct { uint32_t n_rows, n_vec4, n_prime, pad0; } args = { n_rows, n_vec4, n_prime, 0u };
    return qwen4_dispatch_resident(QWEN4_K_MTP_FRONTIER_SWAP, &args, sizeof(args), b, 3,
                                   MTLSizeMake((n_vec4 + 255u) / 256u, n_rows, 1), MTLSizeMake(256, 1, 1), 0,
                                   res, n_rows);
}

/* layer: own: Qwen3.8's n-gram ids hashed from the history and a round's tokens and their table rows read, for its GPU round */
int ds4_gpu_qwen4_ple_rows_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *bad, const ds4_gpu_tensor *tokens,
        const void *table_map, uint64_t table_map_bytes, uint64_t table_rows, uint32_t row_width,
        uint32_t n_tokens, const ds4_gpu_qwen4_ple_hash *hash) {
    struct { ds4_gpu_qwen4_ple_hash hash; uint32_t n_tokens, width, pad0, pad1; } args;
    ds4_core_bind b[4];
    if (!hash || n_tokens == 0 || row_width == 0 || table_rows == 0 || hash->per == 0 ||
        hash->n_ngram < 2u || hash->n_ngram > DS4_GPU_QWEN4_PLE_NGRAM_MAX ||
        hash->n_heads == 0 || hash->n_heads > DS4_GPU_QWEN4_PLE_HEADS_MAX ||
        hash->n_heads != (hash->n_ngram - 1u) * hash->per ||
        !ds4_core_bind_tensor(&b[0], tokens, (uint64_t)n_tokens * sizeof(int32_t), "n-gram round tokens") ||
        !ds4_core_bind_weight(&b[1], table_map, table_map_bytes, 0, table_rows * row_width * sizeof(uint16_t),
                              "n-gram table") ||
        !ds4_core_bind_tensor(&b[2], out, (uint64_t)n_tokens * hash->n_heads * row_width * sizeof(float),
                              "n-gram rows") ||
        !ds4_core_bind_tensor(&b[3], bad, sizeof(uint32_t), "n-gram non-finite flag")) {
        return 0;
    }
    for (uint32_t h = 0; h < hash->n_heads; h++) {
        if (hash->head_vocab[h] == 0 || (uint64_t)hash->head_offset[h] + hash->head_vocab[h] > table_rows) return 0;
    }
    args.hash = *hash;
    args.n_tokens = n_tokens;
    args.width = row_width;
    args.pad0 = args.pad1 = 0;
    return qwen4_dispatch(QWEN4_K_PLE_ROWS, &args, sizeof(args), b, 4,
                          MTLSizeMake(hash->n_heads, n_tokens, 1), MTLSizeMake(32, 1, 1), 0);
}

/* layer: own: Qwen3.8's batched n-gram table rows gathered on the GPU from host-hashed ids */
int ds4_gpu_qwen4_ple_gather_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *bad, const ds4_gpu_tensor *ids,
        const void *table_map, uint64_t table_map_bytes, uint64_t table_rows, uint32_t row_width,
        uint32_t n_heads, uint32_t n_rows) {
    struct { uint64_t table_rows; uint32_t n_heads, n_rows, width, pad0; } args;
    ds4_core_bind b[4];
    if (n_rows == 0 || n_heads == 0 || n_heads > DS4_GPU_QWEN4_PLE_HEADS_MAX ||
        row_width == 0 || table_rows == 0 ||
        table_rows > UINT64_MAX / ((uint64_t)row_width * sizeof(uint16_t)) ||
        (uint64_t)n_rows > UINT64_MAX / ((uint64_t)n_heads * row_width * sizeof(float))) {
        return 0;
    }
    const uint64_t ids_bytes = (uint64_t)n_rows * n_heads * sizeof(uint32_t);
    const uint64_t table_bytes = table_rows * row_width * sizeof(uint16_t);
    const uint64_t out_bytes = (uint64_t)n_rows * n_heads * row_width * sizeof(float);
    if (!ds4_core_bind_tensor(&b[0], ids, ids_bytes, "n-gram batch ids") ||
        !ds4_core_bind_weight(&b[1], table_map, table_map_bytes, 0, table_bytes, "n-gram table") ||
        !ds4_core_bind_tensor(&b[2], out, out_bytes, "n-gram batch rows") ||
        !ds4_core_bind_tensor(&b[3], bad, sizeof(uint32_t), "n-gram non-finite flag")) {
        return 0;
    }
    args.table_rows = table_rows;
    args.n_heads = n_heads;
    args.n_rows = n_rows;
    args.width = row_width;
    args.pad0 = 0;
    return qwen4_dispatch(QWEN4_K_PLE_GATHER, &args, sizeof(args), b, 4,
                          MTLSizeMake(n_heads, n_rows, 1), MTLSizeMake(32, 1, 1), 0);
}

static NSUInteger qwen4_gdn_front_threads(void) {
    const uint64_t nth = ds4_gpu_env_u64("DS4_QWEN4_GDN_FRONT_THREADS",
                                         ds4_gpu_device_is_m5_apple_silicon() ? 1024u : 256u, 96u, 1024u);
    return (NSUInteger)(nth / 32u * 32u);
}

static int qwen4_gdn_front_dispatch(
        int kernel, ds4_gpu_tensor *qkv, ds4_gpu_tensor *state, const ds4_gpu_tensor *mixed,
        ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
        const void *model_map, uint64_t model_size, uint64_t conv_offset,
        uint64_t alpha_offset, uint64_t beta_offset, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t conv_kernel, uint32_t in_dim, ds4_gpu_tensor *snap_state, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_state, uint32_t snap2_tok,
        ds4_gpu_tensor *snap3_state, uint32_t snap3_tok) {
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    struct { uint32_t n_tokens, n_k_head, n_v_head, head_dim, conv_kernel, weight_type, in_dim, row_bytes,
                      snap_tok, snap2_tok, snap3_tok, pad; } args =
        { n_tokens, n_k_head, n_v_head, head_dim, conv_kernel, weight_type, in_dim, row_bytes,
          snap_state ? snap_tok : UINT32_MAX, snap2_state ? snap2_tok : UINT32_MAX,
          snap3_state ? snap3_tok : UINT32_MAX, 0 };
    const uint64_t conv_dim = 2ull * n_k_head * head_dim + (uint64_t)n_v_head * head_dim;
    const uint64_t state_bytes = (uint64_t)(conv_kernel - 1) * conv_dim * sizeof(float);
    const uint64_t proj_bytes = (uint64_t)n_v_head * row_bytes;
    const uint64_t vhead_bytes = (uint64_t)n_v_head * sizeof(float);
    ds4_core_bind b[13];
    if (n_tokens == 0 || n_k_head == 0 || head_dim % 32 != 0 || n_v_head % n_k_head != 0 ||
        conv_kernel < 2 || conv_kernel > 4 || row_bytes == 0 ||
        !ds4_core_bind_tensor(&b[0], qkv, (uint64_t)n_tokens * conv_dim * sizeof(float), "gdn front qkv") ||
        !ds4_core_bind_tensor(&b[1], state, state_bytes, "gdn front conv state") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, conv_offset, conv_dim * conv_kernel * sizeof(float),
                           "gdn front conv weight") ||
        !ds4_core_bind_tensor(&b[3], mixed, (uint64_t)n_tokens * in_dim * sizeof(float), "gdn front input") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, alpha_offset, proj_bytes, "gdn front alpha") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, beta_offset, proj_bytes, "gdn front beta") ||
        !ds4_core_bind_weight(&b[6], model_map, model_size, ssm_a_offset, vhead_bytes, "gdn front ssm_a") ||
        !ds4_core_bind_weight(&b[7], model_map, model_size, dt_bias_offset, vhead_bytes, "gdn front dt_bias") ||
        !ds4_core_bind_tensor(&b[8], ga, (uint64_t)n_tokens * n_v_head * sizeof(float), "gdn front decay") ||
        !ds4_core_bind_tensor(&b[9], gb, (uint64_t)n_tokens * n_v_head * sizeof(float), "gdn front beta out")) {
        return 0;
    }
    if (snap_state) {
        if (!ds4_core_bind_tensor(&b[10], snap_state, state_bytes, "gdn front snapshot")) return 0;
    } else {
        b[10] = b[1];
    }
    if (snap2_state) {
        if (!ds4_core_bind_tensor(&b[11], snap2_state, state_bytes, "gdn front snapshot 2")) return 0;
    } else {
        b[11] = b[1];
    }
    if (snap3_state) {
        if (!ds4_core_bind_tensor(&b[12], snap3_state, state_bytes, "gdn front snapshot 3")) return 0;
    } else {
        b[12] = b[1];
    }
    return qwen4_dispatch(kernel, &args, sizeof(args), b, 13,
                          MTLSizeMake(n_k_head, 1, 1), MTLSizeMake(qwen4_gdn_front_threads(), 1, 1), 0);
}

/* layer: own: Qwen3.8's gated delta-net front, a row at a time: its convolution history, alpha and beta dots, q and k norms */
int ds4_gpu_qwen4_gdn_front_tensor(
        ds4_gpu_tensor *qkv, ds4_gpu_tensor *state, const ds4_gpu_tensor *mixed,
        ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
        const void *model_map, uint64_t model_size, uint64_t conv_offset,
        uint64_t alpha_offset, uint64_t beta_offset, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t conv_kernel, uint32_t in_dim, ds4_gpu_tensor *snap_state, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_state, uint32_t snap2_tok,
        ds4_gpu_tensor *snap3_state, uint32_t snap3_tok) {
    return qwen4_gdn_front_dispatch(QWEN4_K_GDN_FRONT, qkv, state, mixed, ga, gb, model_map, model_size, conv_offset,
                                    alpha_offset, beta_offset, ssm_a_offset, dt_bias_offset, weight_type, n_tokens,
                                    n_k_head, n_v_head, head_dim, conv_kernel, in_dim, snap_state, snap_tok,
                                    snap2_state, snap2_tok, snap3_state, snap3_tok);
}

static NSUInteger qwen4_gdn_one_threads(uint32_t per_k) {
    if (!g_qwen4_pipelines[QWEN4_K_GDN_ONE])
        g_qwen4_pipelines[QWEN4_K_GDN_ONE] = ds4_gpu_get_pipeline(qwen4_kernel_names[QWEN4_K_GDN_ONE]);
    if (!g_qwen4_pipelines[QWEN4_K_GDN_ONE]) return 0;
    const NSUInteger cap = g_qwen4_pipelines[QWEN4_K_GDN_ONE].maxTotalThreadsPerThreadgroup / 32u * 32u;
    const NSUInteger want = qwen4_gdn_front_threads();
    const NSUInteger nth = want < cap ? want : cap;
    return nth >= 32u * (per_k > 3u ? per_k : 3u) ? nth : 0u;
}

/* layer: own: Qwen3.8's one-row gated delta-net in one dispatch a key head: the front, the scan and, asked, the gated norm */
int ds4_gpu_qwen4_gdn_one_tensor(
        ds4_gpu_tensor *qkv, ds4_gpu_tensor *hist, const ds4_gpu_tensor *mixed,
        ds4_gpu_tensor *ga, ds4_gpu_tensor *gb, ds4_gpu_tensor *state, ds4_gpu_tensor *out, const ds4_gpu_tensor *z,
        const void *model_map, uint64_t model_size, uint64_t conv_offset,
        uint64_t alpha_offset, uint64_t beta_offset, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint64_t norm_offset, uint32_t weight_type, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t conv_kernel, uint32_t in_dim, float eps, bool gated) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (head_dim != 128u || n_k_head == 0 || n_v_head % n_k_head != 0 || conv_kernel < 2 || conv_kernel > 4 ||
        getenv("DS4_QWEN4_NO_GDN_R4") != NULL || ds4_gpu_env_u64("DS4_QWEN4_GDN_NSG", 1u, 1u, 8u) != 1u) return 0;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    const NSUInteger nth = qwen4_gdn_one_threads(n_v_head / n_k_head);
    struct { uint32_t n_tokens, n_k_head, n_v_head, head_dim, conv_kernel, weight_type, in_dim, row_bytes,
                      snap_tok, snap2_tok, snap3_tok, pad; float eps; uint32_t gated; } args =
        { 1u, n_k_head, n_v_head, head_dim, conv_kernel, weight_type, in_dim, row_bytes,
          UINT32_MAX, UINT32_MAX, UINT32_MAX, 0, eps, gated ? 1u : 0u };
    const uint64_t conv_dim = 2ull * n_k_head * head_dim + (uint64_t)n_v_head * head_dim;
    const uint64_t vd = (uint64_t)n_v_head * head_dim;
    const uint64_t vhead_bytes = (uint64_t)n_v_head * sizeof(float);
    ds4_core_bind b[14];
    if (row_bytes == 0 || nth == 0 ||
        !ds4_core_bind_tensor(&b[0], qkv, conv_dim * sizeof(float), "gdn one qkv") ||
        !ds4_core_bind_tensor(&b[1], hist, (uint64_t)(conv_kernel - 1) * conv_dim * sizeof(float), "gdn one conv state") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, conv_offset, conv_dim * conv_kernel * sizeof(float),
                              "gdn one conv weight") ||
        !ds4_core_bind_tensor(&b[3], mixed, (uint64_t)in_dim * sizeof(float), "gdn one input") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, alpha_offset, (uint64_t)n_v_head * row_bytes, "gdn one alpha") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, beta_offset, (uint64_t)n_v_head * row_bytes, "gdn one beta") ||
        !ds4_core_bind_weight(&b[6], model_map, model_size, ssm_a_offset, vhead_bytes, "gdn one ssm_a") ||
        !ds4_core_bind_weight(&b[7], model_map, model_size, dt_bias_offset, vhead_bytes, "gdn one dt_bias") ||
        !ds4_core_bind_tensor(&b[8], ga, vhead_bytes, "gdn one decay") ||
        !ds4_core_bind_tensor(&b[9], gb, vhead_bytes, "gdn one beta out") ||
        !ds4_core_bind_tensor(&b[10], state, vd * head_dim * sizeof(float), "gdn one state") ||
        !ds4_core_bind_tensor(&b[11], out, vd * sizeof(float), "gdn one output") ||
        !ds4_core_bind_tensor(&b[12], z, vd * sizeof(float), "gdn one gate") ||
        !ds4_core_bind_weight(&b[13], model_map, model_size, norm_offset, (uint64_t)head_dim * sizeof(float),
                              "gdn one norm")) {
        return 0;
    }
    if (n_v_head >= 32u && !g_batch_encoder_concurrent && getenv("DS4_QWEN4_GDN_ONE_LEGACY") == NULL) {
        struct { uint32_t n_tokens, n_k_head, n_v_head, head_dim, conv_kernel, weight_type, in_dim, row_bytes,
                          snap_tok, snap2_tok, snap3_tok, pad; } fargs =
            { 1u, n_k_head, n_v_head, head_dim, conv_kernel, weight_type, in_dim, row_bytes,
              UINT32_MAX, UINT32_MAX, UINT32_MAX, 0 };
        ds4_core_bind fb[13] = {
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[1], b[1], b[1]
        };
        const NSUInteger fnth = qwen4_gdn_front_threads();
        if (!qwen4_dispatch(QWEN4_K_GDN_FRONT, &fargs, sizeof(fargs), fb, 13,
                            MTLSizeMake(n_k_head, 1, 1), MTLSizeMake(fnth < 256u ? 256u : fnth, 1, 1), 0))
            return 0;
        struct { uint32_t n_k_head, n_v_head, gated; float eps; } sargs =
            { n_k_head, n_v_head, gated ? 1u : 0u, eps };
        ds4_core_bind sb[7] = { b[0], b[8], b[9], b[10], b[11], b[12], b[13] };
        return qwen4_dispatch(QWEN4_K_GDN_SCAN_NORM_ONE, &sargs, sizeof(sargs), sb, 7,
                              MTLSizeMake(n_v_head, 1, 1), MTLSizeMake(256, 1, 1), 0);
    }
    return qwen4_dispatch(QWEN4_K_GDN_ONE, &args, sizeof(args), b, 14,
                          MTLSizeMake(n_k_head, 1, 1), MTLSizeMake(nth, 1, 1), 0);
}

/* layer: own: Qwen3.8's gated delta-net front over a window's rows, each channel convolved through them in turn */
int ds4_gpu_qwen4_gdn_front_window_tensor(
        ds4_gpu_tensor *qkv, ds4_gpu_tensor *state, const ds4_gpu_tensor *mixed,
        ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
        const void *model_map, uint64_t model_size, uint64_t conv_offset,
        uint64_t alpha_offset, uint64_t beta_offset, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        uint32_t conv_kernel, uint32_t in_dim, ds4_gpu_tensor *snap_state, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_state, uint32_t snap2_tok,
        ds4_gpu_tensor *snap3_state, uint32_t snap3_tok) {
    return qwen4_gdn_front_dispatch(QWEN4_K_GDN_FRONT_WINDOW, qkv, state, mixed, ga, gb, model_map, model_size,
                                    conv_offset, alpha_offset, beta_offset, ssm_a_offset, dt_bias_offset, weight_type,
                                    n_tokens, n_k_head, n_v_head, head_dim, conv_kernel, in_dim, snap_state, snap_tok,
                                    snap2_state, snap2_tok, snap3_state, snap3_tok);
}

/* layer: own: Qwen3.8's gated delta-net front, each session's rows of a batch through the one-row front's own code */
int ds4_gpu_qwen4_gdn_front_rows_tensor(
        ds4_gpu_tensor *qkv, const ds4_gpu_tensor *mixed, ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
        const void *model_map, uint64_t model_size, uint64_t conv_offset,
        uint64_t alpha_offset, uint64_t beta_offset, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint32_t weight_type, const ds4_gpu_tensor *table, uint64_t entry0,
        const ds4_gpu_qwen4_gdn_row *rows, uint32_t n_rows, uint32_t n_batch_rows,
        uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim, uint32_t conv_kernel, uint32_t in_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    struct { uint32_t n_rows, n_k_head, n_v_head, head_dim, conv_kernel, weight_type, in_dim, row_bytes; } args =
        { n_rows, n_k_head, n_v_head, head_dim, conv_kernel, weight_type, in_dim, row_bytes };
    const uint64_t conv_dim = 2ull * n_k_head * head_dim + (uint64_t)n_v_head * head_dim;
    const uint64_t state_bytes = (uint64_t)(conv_kernel - 1) * conv_dim * sizeof(float);
    const uint64_t proj_bytes = (uint64_t)n_v_head * row_bytes;
    const uint64_t vhead_bytes = (uint64_t)n_v_head * sizeof(float);
    if (!rows || n_rows == 0u || n_rows > QWEN4_ATTN_ROWS_MAX || n_k_head == 0 || head_dim % 32 != 0 ||
        n_v_head % n_k_head != 0 || conv_kernel < 2 || conv_kernel > 4 || row_bytes == 0) {
        return 0;
    }
    for (uint32_t i = 0; i < n_rows; i++) {
        if (!rows[i].hist || ds4_gpu_tensor_bytes(rows[i].hist) < state_bytes ||
            (rows[i].snap_hist && ds4_gpu_tensor_bytes(rows[i].snap_hist) < state_bytes) ||
            rows[i].n_tok == 0u || rows[i].row0 + rows[i].n_tok > n_batch_rows) {
            return 0;
        }
    }
    ds4_core_bind b[10], res[QWEN4_ATTN_ROWS_MAX * 6u];
    if (!ds4_core_bind_tensor(&b[0], qkv, (uint64_t)n_batch_rows * conv_dim * sizeof(float), "gdn front rows qkv") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, conv_offset, conv_dim * conv_kernel * sizeof(float),
                           "gdn front rows conv weight") ||
        !ds4_core_bind_tensor(&b[2], mixed, (uint64_t)n_batch_rows * in_dim * sizeof(float), "gdn front rows input") ||
        !ds4_core_bind_weight(&b[3], model_map, model_size, alpha_offset, proj_bytes, "gdn front rows alpha") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, beta_offset, proj_bytes, "gdn front rows beta") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, ssm_a_offset, vhead_bytes, "gdn front rows ssm_a") ||
        !ds4_core_bind_weight(&b[6], model_map, model_size, dt_bias_offset, vhead_bytes, "gdn front rows dt_bias") ||
        !ds4_core_bind_tensor(&b[7], ga, (uint64_t)n_batch_rows * n_v_head * sizeof(float), "gdn front rows decay") ||
        !ds4_core_bind_tensor(&b[8], gb, (uint64_t)n_batch_rows * n_v_head * sizeof(float), "gdn front rows beta out") ||
        !qwen4_bind_gdn_rows(&b[9], table, entry0, n_rows)) {
        return 0;
    }
    bool all_one = n_rows >= 2u && n_rows <= 8u && head_dim <= 128u;
    for (uint32_t i = 0; i < n_rows && all_one; i++) {
        if (rows[i].n_tok != 1u) all_one = false;
    }
    const int shared_override = ds4_gpu_env_bool("DS4_QWEN4_GDN_FRONT_SHARED");
    if (all_one && (shared_override < 0 || shared_override > 0)) {
        return qwen4_dispatch_resident(QWEN4_K_GDN_FRONT_ROWS_SHARED2 + (int)(n_rows - 2u), &args, sizeof(args), b, 10,
                                       MTLSizeMake(n_k_head, 2u + n_v_head / n_k_head, 1), MTLSizeMake(128, 1, 1), 0,
                                       res, qwen4_gdn_rows_resident(res, rows, n_rows, entry0));
    }
    return qwen4_dispatch_resident(QWEN4_K_GDN_FRONT_ROWS, &args, sizeof(args), b, 10,
                                   MTLSizeMake(n_rows, n_k_head, 1), MTLSizeMake(qwen4_gdn_front_threads(), 1, 1), 0,
                                   res, qwen4_gdn_rows_resident(res, rows, n_rows, entry0));
}

int ds4_gpu_qwen4_multi_gemv_tensor(
        const ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t in_dim, uint32_t n_out,
        ds4_gpu_tensor *const *outs, const void *model_map, uint64_t model_size,
        const uint64_t *offsets, const uint32_t *types, const uint32_t *out_rows) {
    struct { uint32_t n_tokens, in_dim, n_out, pad0, rows[4], types[4], row_bytes[4]; } args = {0};
    ds4_core_bind b[9];
    if (!x || n_tokens == 0 || in_dim == 0 || (in_dim % 32) != 0 || n_out == 0 || n_out > 4 ||
        !ds4_core_bind_tensor(&b[0], x, (uint64_t)n_tokens * in_dim * sizeof(float), "multi gemv input")) {
        return 0;
    }
    args.n_tokens = n_tokens;
    args.in_dim = in_dim;
    args.n_out = n_out;
    uint32_t total = 0;
    for (uint32_t i = 0; i < 4; i++) {
        if (i < n_out) {
            const uint32_t rb = core_moe_expert_row_bytes(types[i], in_dim);
            if (rb == 0 || out_rows[i] == 0 ||
                !ds4_core_bind_weight(&b[1 + i], model_map, model_size, offsets[i], (uint64_t)rb * out_rows[i],
                                   "multi gemv weight") ||
                !ds4_core_bind_tensor(&b[5 + i], outs[i], (uint64_t)n_tokens * out_rows[i] * sizeof(float),
                                   "multi gemv output")) {
                return 0;
            }
            args.rows[i] = out_rows[i];
            args.types[i] = types[i];
            args.row_bytes[i] = rb;
            total += out_rows[i];
        } else {
            b[1 + i] = b[1];
            b[5 + i] = b[5];
        }
    }
    const int mg_override = ds4_gpu_env_bool("DS4_QWEN4_MULTI_GEMV_ROWS");
    if (n_tokens >= 2u && (mg_override < 0 || mg_override > 0)) {
        if (n_tokens <= 16u) {
            const int kernel = n_tokens <= 8u
                ? QWEN4_K_MULTI_GEMV_TOK2 + (int)(n_tokens - 2u)
                : QWEN4_K_MULTI_GEMV_TOK16;
            return qwen4_dispatch(kernel, &args, sizeof(args), b, 9,
                                  MTLSizeMake((total + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1), 0);
        }
        for (uint32_t off = 0; off < n_tokens; off += 16u) {
            const uint32_t chunk = n_tokens - off < 16u ? n_tokens - off : 16u;
            ds4_core_bind b_sub[9];
            for (int j = 0; j < 9; j++) b_sub[j] = b[j];
            b_sub[0].off += (NSUInteger)((uint64_t)off * in_dim * sizeof(float));
            for (uint32_t i = 0; i < n_out; i++) {
                b_sub[5 + i].off += (NSUInteger)((uint64_t)off * out_rows[i] * sizeof(float));
            }
            for (uint32_t i = n_out; i < 4u; i++) b_sub[5 + i] = b_sub[5];
            args.n_tokens = chunk;
            const int rc = chunk == 1u
                ? qwen4_dispatch(QWEN4_K_MULTI_GEMV, &args, sizeof(args), b_sub, 9,
                                 MTLSizeMake((total + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1), 0)
                : qwen4_dispatch(chunk <= 8u ? QWEN4_K_MULTI_GEMV_TOK2 + (int)(chunk - 2u)
                                             : QWEN4_K_MULTI_GEMV_TOK16,
                                 &args, sizeof(args), b_sub, 9,
                                 MTLSizeMake((total + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1), 0);
            if (!rc) return 0;
        }
        return 1;
    }
    return qwen4_dispatch(QWEN4_K_MULTI_GEMV, &args, sizeof(args), b, 9,
                          MTLSizeMake((total + 7) / 8, n_tokens, 1), MTLSizeMake(128, 1, 1), 0);
}

/* layer: own: Qwen3.8's attention projections, q's Q8_0 matvec beside its k, v and indexer rows in one dispatch */
int ds4_gpu_qwen4_q_multi_gemv_tensor(
        ds4_gpu_tensor *q_out, uint64_t q_offset, uint32_t q_rows,
        const ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t in_dim, uint32_t n_out,
        ds4_gpu_tensor *const *outs, const void *model_map, uint64_t model_size,
        const uint64_t *offsets, const uint32_t *types, const uint32_t *out_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!q_out || !x || n_tokens == 0 || n_tokens > 8u || in_dim == 0 || (in_dim % 32u) != 0 ||
        q_rows == 0 || q_rows > 65536u || n_out == 0 || n_out > 4u) return 0;
    const ds4_gpu_mv_dispatch d = ds4_gpu_make_q8_0_mv_dispatch();
    if (ds4_gpu_q8_0_mv_nsg_for_k(d.nsg, in_dim) != 4 || d.nr0 != 2 || ds4_gpu_store_bf16_wanted()) return 0;
    if (n_tokens > 1u &&
        (g_rows_r8 || g_rows_r8_min_out != 0u || getenv("DS4_METAL_DISABLE_Q8_MV_TOK") != NULL ||
         (ds4_gpu_q8_rows_wins_at(n_tokens, in_dim, q_rows) && getenv("DS4_METAL_DISABLE_Q8_ROWS_REGS") == NULL)))
        return 0;
    struct { uint32_t n_tokens, in_dim, n_out, pad0, rows[4], types[4], row_bytes[4]; } args = {0};
    ds4_core_bind b[11];
    if (!ds4_core_bind_weight(&b[0], model_map, model_size, q_offset, (uint64_t)q_rows * (in_dim / 32u) * 34u,
                              "q multi gemv q weight") ||
        !ds4_core_bind_tensor(&b[1], x, (uint64_t)n_tokens * in_dim * sizeof(float), "q multi gemv input") ||
        !ds4_core_bind_tensor(&b[2], q_out, (uint64_t)n_tokens * q_rows * sizeof(float), "q multi gemv q output")) {
        return 0;
    }
    args.n_tokens = n_tokens;
    args.in_dim = in_dim;
    args.n_out = n_out;
    uint32_t total = 0;
    for (uint32_t i = 0; i < 4; i++) {
        if (i < n_out) {
            const uint32_t rb = core_moe_expert_row_bytes(types[i], in_dim);
            if (rb == 0 || out_rows[i] == 0 ||
                !ds4_core_bind_weight(&b[3 + i], model_map, model_size, offsets[i], (uint64_t)rb * out_rows[i],
                                      "q multi gemv weight") ||
                !ds4_core_bind_tensor(&b[7 + i], outs[i], (uint64_t)n_tokens * out_rows[i] * sizeof(float),
                                      "q multi gemv output")) {
                return 0;
            }
            args.rows[i] = out_rows[i];
            args.types[i] = types[i];
            args.row_bytes[i] = rb;
            total += out_rows[i];
        } else {
            b[3 + i] = b[3];
            b[7 + i] = b[7];
        }
    }
    @autoreleasepool {
        char fn[48];
        if (n_tokens == 1u) snprintf(fn, sizeof(fn), "kernel_qwen4_q_multi_gemv");
        else snprintf(fn, sizeof(fn), "kernel_qwen4_q_multi_gemv_tok%u", n_tokens);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, 4);
        if (!pipeline) return 0;
        ds4_gpu_q8_0_matvec_args qa = ds4_gpu_make_q8_0_mv_args(in_dim, q_rows);
        qa.nr0 = d.nr0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&qa length:sizeof(qa) atIndex:0];
        [enc setBytes:&args length:sizeof(args) atIndex:1];
        for (NSUInteger i = 0; i < 11u; i++) [enc setBuffer:b[i].buf offset:b[i].off atIndex:i + 2u];
        [enc setThreadgroupMemoryLength:32u * (NSUInteger)d.nr0 * n_tokens * sizeof(float) atIndex:0];
        const NSUInteger q_groups = ((NSUInteger)q_rows + (NSUInteger)d.nr0 - 1u) / (NSUInteger)d.nr0;
        const NSUInteger rest_groups = ((NSUInteger)total + 7u) / 8u;
        [enc dispatchThreadgroups:MTLSizeMake(q_groups + rest_groups * n_tokens, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Qwen3.8 q and multi gemv") ? 1 : 0;
    }
}

static ds4_gpu_tensor *g_qwen4_dense_mm_partials;
static uint64_t g_qwen4_dense_mm_partials_bytes;

static void qwen4_batch_release_scratch(void) {
    ds4_gpu_tensor_free(g_qwen4_dense_mm_partials);
    ds4_gpu_tensor_free(g_qwen4_gdn_slots);
    g_qwen4_dense_mm_partials = g_qwen4_gdn_slots = NULL;
    g_qwen4_dense_mm_partials_bytes = 0;
    g_qwen4_gdn_slots_last_n = 0u;
    g_qwen4_gdn_wy_scratch = nil;
    g_qwen4_gdn_wy_scratch_cap = 0;
    for (unsigned i = 0; i < QWEN4_K_COUNT; i++) g_qwen4_pipelines[i] = nil;
}

static bool qwen4_dense_mm_partials_ensure(uint64_t bytes) {
    if (g_qwen4_dense_mm_partials && g_qwen4_dense_mm_partials_bytes >= bytes) return true;
    if (g_qwen4_dense_mm_partials) {
        fprintf(stderr, "ds4: Qwen3.8 k-split scratch of %.1f MiB cannot grow to %.1f MiB mid-batch\n",
                ds4_gpu_mib(g_qwen4_dense_mm_partials_bytes), ds4_gpu_mib(bytes));
        return false;
    }
    const uint64_t grow = bytes > (64u << 20) ? bytes : (64u << 20);
    g_qwen4_dense_mm_partials = ds4_gpu_tensor_alloc(grow);
    if (!g_qwen4_dense_mm_partials) return false;
    g_qwen4_dense_mm_partials_bytes = grow;
    return true;
}

int ds4_gpu_qwen4_dense_mm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t in_dim, uint32_t out_rows) {
    const uint32_t row_bytes = weight_type == 0u ? in_dim * 4u : weight_type == 1u ? in_dim * 2u :
                               core_moe_expert_row_bytes(weight_type, in_dim);
    struct { uint32_t n_tokens, in_dim, out_rows, weight_type, row_bytes, n_split, pad1, pad2; } args =
        { n_tokens, in_dim, out_rows, weight_type, row_bytes, 1, qwen4_w10_on() ? 1u : 0u, 0 };
    ds4_core_bind b[3];
    if (n_tokens == 0 || row_bytes == 0 || (weight_type != 0u && weight_type != 1u && weight_type != 8u) ||
        (weight_type == 8u && (in_dim % 32) != 0) || (in_dim % 8) != 0 || out_rows == 0) {
        fprintf(stderr, "ds4: Qwen3.8 dense mm rejected type %u in %u out %u tokens %u\n",
                weight_type, in_dim, out_rows, n_tokens);
        return 0;
    }
    if (!ds4_core_bind_weight(&b[0], model_map, model_size, weight_offset, (uint64_t)row_bytes * out_rows,
                           "dense mm weight") ||
        !ds4_core_bind_tensor(&b[1], x, (uint64_t)n_tokens * in_dim * sizeof(float), "dense mm input") ||
        !ds4_core_bind_tensor(&b[2], out, (uint64_t)n_tokens * out_rows * sizeof(float), "dense mm output")) {
        return 0;
    }
    const uint32_t tiles = (out_rows + 31u) / 32u;
    const uint32_t threadgroups = tiles * ((n_tokens + 31u) / 32u);
    uint32_t n_split = 1u;
    if (!ds4_gpu_env_u64("DS4_QWEN4_NO_DENSE_MM_KSPLIT", 0u, 0u, 1u)) {
        const uint32_t nk = (in_dim + 31u) / 32u;
        const uint32_t target = 128u;
        const uint32_t want = threadgroups >= target ? 1u : (target + threadgroups - 1u) / threadgroups;
        n_split = want > nk / 4u ? (nk / 4u ? nk / 4u : 1u) : want;
        if (n_split > 64u) n_split = 64u;
    }
    args.n_split = n_split;
    if (n_split <= 1u) {
        return qwen4_dispatch(QWEN4_K_DENSE_MM, &args, sizeof(args), b, 3,
                              MTLSizeMake(tiles, (n_tokens + 31) / 32, 1), MTLSizeMake(128, 1, 1), 0);
    }

    const uint64_t plane = (uint64_t)n_tokens * out_rows * sizeof(float);
    if (!qwen4_dense_mm_partials_ensure(plane * n_split)) return 0;
    ds4_core_bind bp[3];
    bp[0] = b[0];
    bp[1] = b[1];
    if (!ds4_core_bind_tensor(&bp[2], g_qwen4_dense_mm_partials, plane * n_split, "dense mm partials")) {
        return 0;
    }
    const BOOL saved_conc = ds4_core_mm_pause_conc();
    int ok = qwen4_dispatch(QWEN4_K_DENSE_MM, &args, sizeof(args), bp, 3,
                            MTLSizeMake(tiles, (n_tokens + 31) / 32, n_split), MTLSizeMake(128, 1, 1), 0);
    if (ok) {
        ds4_core_bind br[2];
        br[0] = bp[2];
        br[1] = b[2];
        const uint64_t n = (uint64_t)n_tokens * out_rows;
        ok = qwen4_dispatch(QWEN4_K_DENSE_MM_REDUCE, &args, sizeof(args), br, 2,
                            MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1), MTLSizeMake(256, 1, 1), 0);
    }
    ds4_core_mm_resume_conc(saved_conc);
    return ok;
}

int ds4_gpu_qwen4_batch_mm_q8_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t n_tokens, uint32_t in_dim, uint32_t out_rows) {
    if ((n_tokens != 8u && n_tokens != 16u) || (in_dim % 32u) != 0 || (out_rows % 32u) != 0 || in_dim == 0) return 0;
    const uint32_t row_bytes = (in_dim / 32u) * 34u;
    const uint32_t nk = in_dim / 32u;
    const uint32_t simdgroups = out_rows / 32u;
    const uint32_t target = 640u;
    uint32_t n_split = simdgroups >= target ? 1u : (target + simdgroups - 1u) / simdgroups;
    if (n_split > nk / 4u) n_split = nk / 4u ? nk / 4u : 1u;
    if (n_split > 16u) n_split = 16u;
    struct { uint32_t n_tokens, in_dim, out_rows, weight_type, row_bytes, n_split, pad1, pad2; } args =
        { n_tokens, in_dim, out_rows, 8u, row_bytes, n_split, 0, 0 };
    ds4_core_bind b[3];
    if (!ds4_core_bind_weight(&b[0], model_map, model_size, weight_offset, (uint64_t)row_bytes * out_rows, "batch mm weight") ||
        !ds4_core_bind_tensor(&b[1], x, (uint64_t)n_tokens * in_dim * sizeof(float), "batch mm input") ||
        !ds4_core_bind_tensor(&b[2], out, (uint64_t)n_tokens * out_rows * sizeof(float), "batch mm output")) {
        return 0;
    }
    const MTLSize grid = MTLSizeMake((out_rows + 127u) / 128u, 1, n_split);
    const int kernel = n_tokens == 16u ? QWEN4_K_BATCH_MM_Q8_T2 : QWEN4_K_BATCH_MM_Q8_T1;
    if (n_split <= 1u) {
        return qwen4_dispatch(kernel, &args, sizeof(args), b, 3, grid, MTLSizeMake(128, 1, 1), 0);
    }
    const uint64_t plane = (uint64_t)n_tokens * out_rows * sizeof(float);
    if (!qwen4_dense_mm_partials_ensure(plane * n_split)) return 0;
    ds4_core_bind bp[3] = { b[0], b[1] };
    if (!ds4_core_bind_tensor(&bp[2], g_qwen4_dense_mm_partials, plane * n_split, "batch mm partials")) return 0;
    const BOOL saved_conc = ds4_core_mm_pause_conc();
    int ok = qwen4_dispatch(kernel, &args, sizeof(args), bp, 3, grid, MTLSizeMake(128, 1, 1), 0);
    if (ok) {
        ds4_core_bind br[2] = { bp[2], b[2] };
        const uint64_t n = (uint64_t)n_tokens * out_rows;
        ok = qwen4_dispatch(QWEN4_K_DENSE_MM_REDUCE, &args, sizeof(args), br, 2,
                            MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1), MTLSizeMake(256, 1, 1), 0);
    }
    ds4_core_mm_resume_conc(saved_conc);
    return ok;
}

typedef struct { uint32_t rows, width, grid_w, n_head, head_dim, mode; float eps, scale; } qwen4_vis_args;

typedef struct { uint32_t rows, width; float eps; } qwen4_vis_core_args;

static int qwen4_vis_core(int kernel, const qwen4_vis_args *a, ds4_core_bind *b, int n_bind, bool per_row) {
    const qwen4_vis_core_args c = { a->rows, a->width, a->eps };
    const uint64_t n = (uint64_t)a->rows * a->width;
    const int ok = qwen4_dispatch(kernel, &c, sizeof(c), b, n_bind,
                                  per_row ? MTLSizeMake(a->rows, 1, 1) : MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1),
                                  MTLSizeMake(256, 1, 1), 0);
    if (!ok) fprintf(stderr, "ds4: Qwen3.8 vision kernel %s failed\n", qwen4_kernel_names[kernel]);
    return ok;
}

static int qwen4_vis_rows(int kernel, const qwen4_vis_args *a, ds4_core_bind *b, int n_bind, uint32_t rows, uint32_t y) {
    const int ok = qwen4_dispatch(kernel, a, sizeof(*a), b, n_bind, MTLSizeMake(rows, y, 1),
                                  MTLSizeMake(256, 1, 1), 0);
    if (!ok) fprintf(stderr, "ds4: Qwen3.8 vision kernel %s failed\n", qwen4_kernel_names[kernel]);
    return ok;
}

static int qwen4_vis_elems(int kernel, const qwen4_vis_args *a, ds4_core_bind *b, int n_bind) {
    const uint64_t n = (uint64_t)a->rows * a->width;
    const int ok = qwen4_dispatch(kernel, a, sizeof(*a), b, n_bind, MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1),
                                  MTLSizeMake(256, 1, 1), 0);
    if (!ok) fprintf(stderr, "ds4: Qwen3.8 vision kernel %s failed\n", qwen4_kernel_names[kernel]);
    return ok;
}

static bool qwen4_vis_w(ds4_core_bind *b, const void *map, uint64_t size, uint64_t off, uint64_t n, const char *what) {
    return ds4_core_bind_weight(b, map, size, off, n * sizeof(float), what);
}

static bool qwen4_vis_t(ds4_core_bind *b, const ds4_gpu_tensor *t, uint64_t n, const char *what) {
    return ds4_core_bind_tensor(b, t, n * sizeof(float), what);
}

int ds4_gpu_qwen4_vision_encode(float *out, const float *patches, const float *pos_embed, uint32_t n_patches,
                                uint32_t grid_w, const void *map, uint64_t size, const ds4_qwen4_vision_weights *w) {
    if (!out || !patches || !pos_embed || !map || !w) return 0;
    const uint32_t E = w->n_embd, FF = w->n_ff, H = w->n_head, D = H ? E / H : 0, P = w->n_patch, M = w->n_merge;
    const uint32_t in_patch = 3u * P * P, mm = M * M, ME = E * mm, O = w->n_out;
    if (ds4_gpu_commands_active()) return 0;
    if (n_patches == 0 || mm == 0 || (n_patches % mm) != 0 || grid_w == 0 || (grid_w % M) != 0 ||
        (n_patches % grid_w) != 0 || ((n_patches / grid_w) % M) != 0 ||
        (D != 64u && D != 72u) || H * D != E || FF == 0 || O == 0 || (in_patch % 32) != 0 || (E % 32) != 0 ||
        n_patches > 65535u) {
        fprintf(stderr, "ds4: invalid Qwen3.8 vision encoder input\n");
        return 0;
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t merged = n_patches / mm;
    const uint64_t N = n_patches;
    ds4_gpu_tensor *patch = NULL, *a0 = NULL, *a1 = NULL, *pos = NULL, *x = NULL, *tmp = NULL, *qkv = NULL;
    ds4_gpu_tensor *q = NULL, *k = NULL, *v = NULL, *attn = NULL, *ffn = NULL, *m0 = NULL, *res = NULL;
    qwen4_vis_args a = { n_patches, E, grid_w, H, D, 0, w->eps, 1.0f / sqrtf((float)D) };
    ds4_core_bind b[5];
    int ok = 0;
#define QWEN4_VISION_ALLOC(name_, count_) do { \
        name_ = ds4_gpu_tensor_alloc((uint64_t)(count_) * sizeof(float)); \
        if (!(name_)) goto cleanup; \
    } while (0)
    QWEN4_VISION_ALLOC(patch, N * in_patch);
    QWEN4_VISION_ALLOC(a0, N * E);
    QWEN4_VISION_ALLOC(a1, N * E);
    QWEN4_VISION_ALLOC(pos, N * E);
    QWEN4_VISION_ALLOC(x, N * E);
    QWEN4_VISION_ALLOC(tmp, N * E);
    QWEN4_VISION_ALLOC(qkv, N * 3u * E);
    QWEN4_VISION_ALLOC(q, N * E);
    QWEN4_VISION_ALLOC(k, N * E);
    QWEN4_VISION_ALLOC(v, N * E);
    QWEN4_VISION_ALLOC(attn, N * E);
    QWEN4_VISION_ALLOC(ffn, N * FF);
    QWEN4_VISION_ALLOC(m0, (uint64_t)merged * ME);
    QWEN4_VISION_ALLOC(res, (uint64_t)merged * O);
#undef QWEN4_VISION_ALLOC
    if (!ds4_gpu_tensor_write(patch, 0, patches, N * in_patch * sizeof(float)) ||
        !ds4_gpu_tensor_write(pos, 0, pos_embed, N * E * sizeof(float))) goto cleanup;
    if (!ds4_gpu_begin_commands()) goto cleanup;
    ok = ds4_gpu_qwen4_dense_mm_tensor(a0, patch, map, size, w->patch_w0, w->patch_type, n_patches, in_patch, E) &&
         ds4_gpu_qwen4_dense_mm_tensor(a1, patch, map, size, w->patch_w1, w->patch_type, n_patches, in_patch, E) &&
         qwen4_vis_t(&b[0], a0, N * E, "vision patch a0") &&
         qwen4_vis_t(&b[1], a1, N * E, "vision patch a1") &&
         qwen4_vis_w(&b[2], map, size, w->patch_b, E, "vision patch bias") &&
         qwen4_vis_t(&b[3], pos, N * E, "vision pos") &&
         qwen4_vis_t(&b[4], x, N * E, "vision x") &&
         qwen4_vis_elems(QWEN4_K_VIS_PATCH_FINISH, &a, b, 5);
    for (uint32_t il = 0; ok && il < DS4_QWEN4_VISION_LAYERS; il++) {
        const ds4_qwen4_vision_layer_weights *l = &w->layer[il];
        a.rows = n_patches; a.width = E;
        ok = qwen4_vis_t(&b[0], x, N * E, "vision x") &&
             qwen4_vis_w(&b[1], map, size, l->ln1_w, E, "vision ln1") &&
             qwen4_vis_w(&b[2], map, size, l->ln1_b, E, "vision ln1 bias") &&
             qwen4_vis_t(&b[3], tmp, N * E, "vision tmp") &&
             qwen4_vis_core(QWEN4_K_VIS_LAYERNORM, &a, b, 4, true) &&
             ds4_gpu_qwen4_dense_mm_tensor(qkv, tmp, map, size, l->qkv_w, l->qkv_type, n_patches, E, 3u * E) &&
             qwen4_vis_t(&b[0], qkv, N * 3u * E, "vision qkv") &&
             qwen4_vis_w(&b[1], map, size, l->qkv_b, 3u * E, "vision qkv bias") &&
             qwen4_vis_t(&b[2], q, N * E, "vision q") &&
             qwen4_vis_t(&b[3], k, N * E, "vision k") &&
             qwen4_vis_t(&b[4], v, N * E, "vision v") &&
             qwen4_vis_rows(QWEN4_K_VIS_QKV_ROPE, &a, b, 5, n_patches, 1) &&
             ds4_gpu_vision_attention_tensor(attn, q, k, v, n_patches, H, D, a.scale) &&
             ds4_gpu_qwen4_dense_mm_tensor(tmp, attn, map, size, l->out_w, l->out_type, n_patches, E, E) &&
             qwen4_vis_t(&b[0], x, N * E, "vision x") &&
             qwen4_vis_t(&b[1], tmp, N * E, "vision tmp") &&
             qwen4_vis_w(&b[2], map, size, l->out_b, E, "vision out bias") &&
             qwen4_vis_core(QWEN4_K_VIS_BIAS_RESIDUAL, &a, b, 3, false) &&
             qwen4_vis_t(&b[0], x, N * E, "vision x") &&
             qwen4_vis_w(&b[1], map, size, l->ln2_w, E, "vision ln2") &&
             qwen4_vis_w(&b[2], map, size, l->ln2_b, E, "vision ln2 bias") &&
             qwen4_vis_t(&b[3], tmp, N * E, "vision tmp") &&
             qwen4_vis_core(QWEN4_K_VIS_LAYERNORM, &a, b, 4, true) &&
             ds4_gpu_qwen4_dense_mm_tensor(ffn, tmp, map, size, l->up_w, l->up_type, n_patches, E, FF);
        if (!ok) break;
        a.width = FF; a.mode = 0;
        ok = qwen4_vis_t(&b[0], ffn, N * FF, "vision ffn") &&
             qwen4_vis_w(&b[1], map, size, l->up_b, FF, "vision up bias") &&
             qwen4_vis_elems(QWEN4_K_VIS_BIAS_ACT, &a, b, 2) &&
             ds4_gpu_qwen4_dense_mm_tensor(tmp, ffn, map, size, l->down_w, l->down_type, n_patches, FF, E);
        a.width = E;
        ok = ok && qwen4_vis_t(&b[0], x, N * E, "vision x") &&
             qwen4_vis_t(&b[1], tmp, N * E, "vision tmp") &&
             qwen4_vis_w(&b[2], map, size, l->down_b, E, "vision down bias") &&
             qwen4_vis_core(QWEN4_K_VIS_BIAS_RESIDUAL, &a, b, 3, false);
    }
    if (ok) {
        a.rows = n_patches; a.width = E;
        ok = qwen4_vis_t(&b[0], x, N * E, "vision x") &&
             qwen4_vis_w(&b[1], map, size, w->post_ln_w, E, "vision post ln") &&
             qwen4_vis_w(&b[2], map, size, w->post_ln_b, E, "vision post ln bias") &&
             qwen4_vis_t(&b[3], tmp, N * E, "vision tmp") &&
             qwen4_vis_core(QWEN4_K_VIS_LAYERNORM, &a, b, 4, true) &&
             ds4_gpu_qwen4_dense_mm_tensor(m0, tmp, map, size, w->mm0_w, w->mm0_type, merged, ME, ME);
        a.rows = merged; a.width = ME; a.mode = 1;
        ok = ok && qwen4_vis_t(&b[0], m0, (uint64_t)merged * ME, "vision merger") &&
             qwen4_vis_w(&b[1], map, size, w->mm0_b, ME, "vision merger bias") &&
             qwen4_vis_elems(QWEN4_K_VIS_BIAS_ACT, &a, b, 2) &&
             ds4_gpu_qwen4_dense_mm_tensor(res, m0, map, size, w->mm2_w, w->mm2_type, merged, ME, O);
        ok = ok && ds4_gpu_core_add_row_bias_f32_tensor(res, map, size, w->mm2_b, merged, O);
    }
    if (!ds4_gpu_end_commands()) ok = 0;
    if (ok) ok = ds4_gpu_tensor_read(res, 0, out, (uint64_t)merged * O * sizeof(float));
cleanup:
    ds4_gpu_tensor_free(res);
    ds4_gpu_tensor_free(m0);
    ds4_gpu_tensor_free(ffn);
    ds4_gpu_tensor_free(attn);
    ds4_gpu_tensor_free(v);
    ds4_gpu_tensor_free(k);
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(qkv);
    ds4_gpu_tensor_free(tmp);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(pos);
    ds4_gpu_tensor_free(a1);
    ds4_gpu_tensor_free(a0);
    ds4_gpu_tensor_free(patch);
    return ok;
}

int ds4_gpu_qwen4_hc_lo_act_tensor(ds4_gpu_tensor *lo_act, const ds4_gpu_tensor *lo,
                                   uint32_t n_tokens, uint32_t n_hc, uint32_t n_rank) {
    struct { uint32_t n_tokens, n_embd, n_hc, n_rank, write_half; } args = { n_tokens, 0, n_hc, n_rank, 0 };
    ds4_core_bind b[2];
    const uint64_t n = (uint64_t)n_tokens * n_rank;
    if (n == 0 || n_hc == 0 ||
        !ds4_core_bind_tensor(&b[0], lo, n * sizeof(float), "hc lo") ||
        !ds4_core_bind_tensor(&b[1], lo_act, n * sizeof(float), "hc lo act")) {
        return 0;
    }
    return qwen4_dispatch(QWEN4_K_HC_LO_ACT, &args, sizeof(args), b, 2,
                          MTLSizeMake((n + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

int ds4_gpu_qwen4_hc_mix_rows_half_tensor(ds4_gpu_tensor *mixed, const ds4_gpu_tensor *u,
                                          const ds4_gpu_tensor *xn_h, uint32_t n_tokens, uint32_t n_embd,
                                          uint32_t n_hc, ds4_gpu_tensor *mixed_h) {
    struct { uint32_t n_tokens, n_embd, n_hc, n_rank, write_half; } args =
        { n_tokens, n_embd, n_hc, 0, mixed_h ? 1u : 0u };
    ds4_core_bind b[4];
    const uint64_t dim = (uint64_t)n_embd * n_hc;
    if (n_tokens == 0 || n_embd == 0 || n_hc == 0 ||
        !ds4_core_bind_tensor(&b[0], u, (uint64_t)n_tokens * dim * sizeof(float), "hc u") ||
        !ds4_core_bind_tensor(&b[1], xn_h, (uint64_t)n_tokens * dim * sizeof(uint16_t), "hc xn half") ||
        !ds4_core_bind_tensor(&b[2], mixed, (uint64_t)n_tokens * n_embd * sizeof(float), "hc mixed")) {
        return 0;
    }
    if (mixed_h) {
        if (!ds4_core_bind_tensor(&b[3], mixed_h, (uint64_t)n_tokens * n_embd * sizeof(uint16_t), "hc mixed half")) return 0;
    } else {
        b[3] = b[2];
    }
    const bool vec4 = (n_embd & 3u) == 0u && ((b[0].off | b[2].off) & 15u) == 0u && (b[1].off & 7u) == 0u &&
        (!mixed_h || (b[3].off & 7u) == 0u);
    args.n_rank = vec4 ? 1u : 0u;
    const uint32_t nw = vec4 ? (n_embd >> 2) : n_embd;
    return qwen4_dispatch(QWEN4_K_HC_MIX_ROWS_HX, &args, sizeof(args), b, 4,
                          MTLSizeMake((nw + 255) / 256, n_tokens, 1), MTLSizeMake(256, 1, 1), 0);
}

int ds4_gpu_qwen4_hc_mix_rows_tensor(ds4_gpu_tensor *mixed, const ds4_gpu_tensor *u, const ds4_gpu_tensor *xn,
                                     uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc,
                                     ds4_gpu_tensor *mixed_h) {
    struct { uint32_t n_tokens, n_embd, n_hc, n_rank, write_half; } args =
        { n_tokens, n_embd, n_hc, 0, mixed_h ? 1u : 0u };
    ds4_core_bind b[4];
    const uint64_t dim = (uint64_t)n_embd * n_hc;
    if (n_tokens == 0 || n_embd == 0 || n_hc == 0 ||
        !ds4_core_bind_tensor(&b[0], u, (uint64_t)n_tokens * dim * sizeof(float), "hc u") ||
        !ds4_core_bind_tensor(&b[1], xn, (uint64_t)n_tokens * dim * sizeof(float), "hc xn") ||
        !ds4_core_bind_tensor(&b[2], mixed, (uint64_t)n_tokens * n_embd * sizeof(float), "hc mixed")) {
        return 0;
    }
    if (mixed_h) {
        if (!ds4_core_bind_tensor(&b[3], mixed_h, (uint64_t)n_tokens * n_embd * sizeof(uint16_t), "hc mixed half")) return 0;
    } else {
        b[3] = b[2];
    }
    const bool vec4 = (n_embd & 3u) == 0u && ((b[0].off | b[1].off | b[2].off) & 15u) == 0u &&
        (!mixed_h || (b[3].off & 7u) == 0u);
    args.n_rank = vec4 ? 1u : 0u;
    const uint32_t nw = vec4 ? (n_embd >> 2) : n_embd;
    return qwen4_dispatch(QWEN4_K_HC_MIX_ROWS, &args, sizeof(args), b, 4,
                          MTLSizeMake((nw + 255) / 256, n_tokens, 1), MTLSizeMake(256, 1, 1), 0);
}

/* layer: own: Qwen3.8's device policy for 4-output-per-threadgroup hyper-connection decode kernels */
int ds4_gpu_qwen4_prefer_nr4_hc(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (qwen4_w10_on() && ds4_gpu_device_is_m5_apple_silicon()) return 0;
    return !ds4_gpu_device_name_contains("Ultra") ? 1 : 0;
}

/* layer: own: Qwen3.8's cold-DRAM device policy for 4-output-per-threadgroup hyper-connection down projection by token count */
int ds4_gpu_qwen4_hc_down_prefer_nr4(uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (qwen4_w10_on() && ds4_gpu_device_is_m5_apple_silicon()) {
        return n_tokens >= 1u && n_tokens <= 2u ? 1 : 0;
    }
    return !ds4_gpu_device_name_contains("Ultra") ? 1 : 0;
}

/* layer: own: Qwen3.8's cold-DRAM device policy for tiled MoE verify vs direct_rows by token count */
int ds4_gpu_qwen4_moe_prefer_tiled(uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return n_tokens >= 4u && n_tokens <= 16u ? 1 : 0;
    if (!qwen4_w10_on() || !ds4_gpu_device_is_m5_apple_silicon()) {
        return n_tokens >= 4u && n_tokens <= 16u ? 1 : 0;
    }
    if (ds4_gpu_device_name_contains("Ultra")) {
        return (n_tokens == 2u || n_tokens >= 4u) && n_tokens <= 16u ? 1 : 0;
    }
    return n_tokens >= 2u && n_tokens <= 16u ? 1 : 0;
}

/* layer: own: Qwen3.8's 4-output-per-threadgroup F16 hyper-connection down projection across 1 to 8 rows */
int ds4_gpu_qwen4_hc_down_f16_tensor(
        ds4_gpu_tensor *out, uint32_t dst_stride,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint64_t in_dim, uint64_t width, const ds4_gpu_tensor *x, uint32_t n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || in_dim < 32u || (in_dim & 3u) != 0u || width == 0 || n_rows == 0 ||
        dst_stride < width || in_dim > UINT32_MAX || width > UINT32_MAX) return 0;
    ds4_core_bind b[3];
    const uint64_t w_bytes = width * in_dim * sizeof(uint16_t);
    const uint64_t x_bytes = (uint64_t)n_rows * in_dim * sizeof(float);
    const uint64_t out_bytes = ((uint64_t)(n_rows - 1u) * dst_stride + width) * sizeof(float);
    if (!ds4_core_bind_weight(&b[0], model_map, model_size, weight_offset, w_bytes, "qwen4 hc down weight") ||
        !ds4_core_bind_tensor(&b[1], x, x_bytes, "qwen4 hc down input") ||
        !ds4_core_bind_tensor(&b[2], out, out_bytes, "qwen4 hc down output")) {
        return 0;
    }
    if ((b[0].off & 7u) != 0u || (b[1].off & 15u) != 0u || (b[2].off & 3u) != 0u) return 0;
    const int16_t nsg = (int16_t)((in_dim + 127u) / 128u > 8u ? 8u : (in_dim + 127u) / 128u);
    @autoreleasepool {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) {
            (void)ds4_gpu_finish_command_buffer(cb, owned, "qwen4 hc down f16 nr4");
            return 0;
        }
        for (uint32_t done = 0u; done < n_rows; ) {
            const uint32_t chunk = ds4_gpu_tok8_chunk(n_rows - done);
            struct { uint32_t in_dim, width, dst_stride, n_rows; } args = {
                (uint32_t)in_dim, (uint32_t)width, dst_stride, chunk,
            };
            const int kernel = QWEN4_K_HC_DOWN_F16_NR4_TOK1 + (int)(chunk - 1u);
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(qwen4_kernel_names[kernel], nsg);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                (void)ds4_gpu_finish_command_buffer(cb, owned, "qwen4 hc down f16 nr4");
                return 0;
            }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b[0].buf offset:b[0].off atIndex:1];
            [enc setBuffer:b[1].buf offset:b[1].off + (NSUInteger)((uint64_t)done * in_dim * sizeof(float)) atIndex:2];
            [enc setBuffer:b[2].buf offset:b[2].off + (NSUInteger)((uint64_t)done * dst_stride * sizeof(float)) atIndex:3];
            [enc setThreadgroupMemoryLength:32u * 4u * (NSUInteger)chunk * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)width + 3u) / 4u, 1u, 1u)
                 threadsPerThreadgroup:MTLSizeMake(32u, (NSUInteger)nsg, 1u)];
            done += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "qwen4 hc down f16 nr4");
    }
}

/* layer: own: Qwen3.8's fused NAX Q8_0 shared-expert gate+up+SwiGLU writing both F32 sh_mid and F16 sh_gate */
int ds4_gpu_qwen4_shared_mid_q8_0_tensor(
        ds4_gpu_tensor *out_mid, ds4_gpu_tensor *out_mid_half, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t n_tokens, uint32_t in_dim, uint32_t out_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_mpp_available() || getenv("DS4_METAL_DISABLE_QWEN4_SHARED_MID_NAX") != NULL) return 0;
    if (!out_mid || !x || !model_map || n_tokens == 0 || in_dim == 0 || out_dim == 0 || (in_dim % 32u) != 0) return 0;
    const uint32_t row_bytes = (in_dim / 32u) * 34u;
    const uint64_t w_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t in_span = (uint64_t)n_tokens * in_dim;
    const uint64_t out_span = (uint64_t)n_tokens * out_dim;
    ds4_core_bind bw_g, bw_u, bx, bout, bouth;
    if (!ds4_core_bind_weight(&bw_g, model_map, model_size, gate_offset, w_bytes, "qwen4 shared gate") ||
        !ds4_core_bind_weight(&bw_u, model_map, model_size, up_offset, w_bytes, "qwen4 shared up") ||
        !ds4_core_bind_tensor(&bx, x, in_span * sizeof(float), "qwen4 shared input") ||
        !ds4_core_bind_tensor(&bout, out_mid, out_span * sizeof(float), "qwen4 shared mid")) {
        return 0;
    }
    if (out_mid_half) {
        if (!ds4_core_bind_tensor(&bouth, out_mid_half, out_span * sizeof(uint16_t), "qwen4 shared mid half")) return 0;
    } else {
        bouth = bout;
    }
    @autoreleasepool {
        const bool bm64 = n_tokens >= 256u;
        const char *kname = bm64 ? "kernel_qwen4_shared_mid_q8_0_nax_bm64"
                                 : "kernel_qwen4_shared_mid_q8_0_nax_bm32";
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(kname);
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        const ds4_gpu_tensor *ext_xh = ds4_core_mm_half_rows_of(x, in_span);
        id<MTLBuffer> halfbuf = nil;
        NSUInteger halfoff = 0;
        const BOOL saved_conc = ds4_core_mm_pause_conc();
        if (ext_xh) {
            halfbuf = ds4_gpu_tensor_buffer(ext_xh);
            halfoff = (NSUInteger)ds4_gpu_tensor_offset(ext_xh);
        } else {
            void *const cb_key = ds4_core_mm_cb_key(cb);
            const bool held = g_core_mm_same_input && !g_core_mm_x_half_holds.is_bf16 &&
                g_core_mm_x_half_holds.xh == NULL &&
                g_core_mm_x_half_holds.cb == cb_key &&
                g_core_mm_x_half_holds.half == (__bridge void *)g_core_mm_x_half &&
                g_core_mm_x_half_holds.xbuf == (__bridge void *)bx.buf &&
                g_core_mm_x_half_holds.xoff == bx.off &&
                in_span <= g_core_mm_x_half_holds.span;
            if (!held) {
                id<MTLComputePipelineState> convert = ds4_gpu_get_pipeline("kernel_core_f32_to_f16");
                if (!convert ||
                    !ds4_gpu_ensure_scratch_buffer(&g_core_mm_x_half, &g_core_mm_x_half_bytes,
                                                   (NSUInteger)(in_span * sizeof(uint16_t)),
                                                   "core matmul half activations")) {
                    ds4_core_mm_resume_conc(saved_conc);
                    (void)ds4_gpu_finish_command_buffer(cb, owned, "qwen4 shared mid abort");
                    return 0;
                }
                id<MTLComputeCommandEncoder> cenc = ds4_gpu_compute_encoder(cb);
                [cenc setComputePipelineState:convert];
                [cenc setBuffer:bx.buf offset:bx.off atIndex:0];
                [cenc setBuffer:g_core_mm_x_half offset:0 atIndex:1];
                [cenc setBytes:&in_span length:sizeof(in_span) atIndex:2];
                [cenc dispatchThreadgroups:MTLSizeMake((NSUInteger)((in_span + 1023u) / 1024u), 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, cenc);
                if (g_core_mm_same_input) {
                    g_core_mm_x_half_holds.cb = cb_key;
                    g_core_mm_x_half_holds.xbuf = (__bridge void *)bx.buf;
                    g_core_mm_x_half_holds.half = (__bridge void *)g_core_mm_x_half;
                    g_core_mm_x_half_holds.xoff = bx.off;
                    g_core_mm_x_half_holds.span = in_span;
                    g_core_mm_x_half_holds.xh = NULL;
                    g_core_mm_x_half_holds.is_bf16 = false;
                }
            }
            halfbuf = g_core_mm_x_half;
            halfoff = 0;
        }
        if (!halfbuf || (halfoff & 7u) != 0u) {
            ds4_core_mm_resume_conc(saved_conc);
            (void)ds4_gpu_finish_command_buffer(cb, owned, "qwen4 shared mid align abort");
            return 0;
        }
        struct {
            uint32_t n_tokens, in_dim, out_dim, row_bytes, write_half, pad0, pad1, pad2;
        } args = {
            n_tokens, in_dim, out_dim, row_bytes, out_mid_half ? 1u : 0u, 0, 0, 0,
        };
        const NSUInteger bm = bm64 ? 64u : 32u;
        const NSUInteger threads = bm64 ? 128u : 64u;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bw_g.buf offset:bw_g.off atIndex:1];
        [enc setBuffer:bw_u.buf offset:bw_u.off atIndex:2];
        [enc setBuffer:halfbuf offset:halfoff atIndex:3];
        [enc setBuffer:bout.buf offset:bout.off atIndex:4];
        [enc setBuffer:bouth.buf offset:bouth.off atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_tokens + bm - 1u) / bm,
                                              ((NSUInteger)out_dim + 31u) / 32u, 1)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        ds4_core_mm_resume_conc(saved_conc);
        return ds4_gpu_finish_command_buffer(cb, owned, kname) ? 1 : 0;
    }
}
