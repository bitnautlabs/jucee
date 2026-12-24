#include "models/mistral5/ds4_mistral5_gpu.h"

enum {
    M5_K_WIDE_MIX,
    M5_K_WIDE_WRITE,
    M5_K_RELU2,
    M5_K_GDP_CONV,
    M5_K_GDP_CONV3,
    M5_K_GDP_GATES,
    M5_K_GDP_SCAN,
    M5_K_GDP_NORM_GATE,
    M5_K_SEL_COUNTS,
    M5_K_SEL_IDENTITY,
    M5_K_ROUTER,
    M5_K_WEIGHTED_SUM,
    M5_K_WEIGHTED_SUM_MASKED,
    M5_K_LAYERNORM,
    M5_K_MOE_GATHER,
    M5_K_MOE_SCATTER,
    M5_K_IDX_SCORES_BLOCK,
    M5_K_GDP_CONV3_SNAP,
    M5_K_GDP_SCAN_SNAP,
    M5_K_GDP_SCAN_PF,
    M5_K_IDX_SCORES_NAX,
    M5_K_CONCAT2,
    M5_K_GDP_WY_PREP,
    M5_K_GDP_WY_SCAN,
    M5_K_IDX_PACK_HALF,
    M5_K_WIDE_WRITE_MIX,
    M5_K_ADD_WIDE_WRITE,
    M5_K_WIDE_MIX2,
    M5_K_GDP_DECODE_FUSED,
    M5_K_WEIGHTED_SUM_NORM,
    M5_K_WIDE_WRITE_MIX_EX,
    M5_K_GDP_CONV3_VEC4,
    M5_K_IDX_SCORES_ROWS,
    M5_K_MOE_GATE_LATENT_MV_T1,
    M5_K_MOE_GATE_LATENT_MV_T2,
    M5_K_MOE_GATE_LATENT_MV_T3,
    M5_K_MOE_GATE_LATENT_MV_T4,
    M5_K_MOE_GATE_LATENT_MV_T5,
    M5_K_MOE_GATE_LATENT_MV_T6,
    M5_K_MOE_GATE_LATENT_MV_T7,
    M5_K_MOE_GATE_LATENT_MV_T8,
    M5_K_GDP_WY_SCAN_V32,
    M5_K_WEIGHTED_SUM_MASKED_I64,
    M5_K_F32_TO_EXACT_I64,
    M5_K_COUNT,
};

static id<MTLComputePipelineState> g_m5_pipes[M5_K_COUNT];
static id<MTLBuffer> g_m5_gdp_wy_scratch;
static NSUInteger g_m5_gdp_wy_scratch_cap;
static id<MTLBuffer> g_m5_idx_half_scratch;
static NSUInteger g_m5_idx_half_scratch_cap;

static void m5_metal_release_scratch(void) {
    for (int i = 0; i < M5_K_COUNT; i++) g_m5_pipes[i] = nil;
    g_m5_gdp_wy_scratch = nil;
    g_m5_gdp_wy_scratch_cap = 0;
    g_m5_idx_half_scratch = nil;
    g_m5_idx_half_scratch_cap = 0;
}

static const char *const g_m5_kernel_names[M5_K_COUNT] = {
    "kernel_m5_wide_mix_norm",
    "kernel_m5_wide_write",
    "kernel_m5_clamped_relu2",
    "kernel_m5_gdp_conv_silu",
    "kernel_m5_gdp_conv3_silu",
    "kernel_m5_gdp_gates",
    "kernel_m5_gdp_scan",
    "kernel_m5_gdp_norm_gate",
    "kernel_m5_sel_counts",
    "kernel_m5_sel_identity",
    "kernel_m5_router_topk",
    "kernel_m5_weighted_sum",
    "kernel_m5_weighted_sum_masked",
    "kernel_m5_layernorm",
    "kernel_m5_moe_gather",
    "kernel_m5_moe_scatter",
    "kernel_m5_idx_scores_block",
    "kernel_m5_gdp_conv3_silu_snap",
    "kernel_m5_gdp_scan_snap",
    "kernel_m5_gdp_scan_pf",
    "kernel_m5_idx_scores_nax",
    "kernel_m5_concat2",
    "kernel_m5_gdp_wy_prep",
    "kernel_m5_gdp_wy_scan",
    "kernel_m5_idx_pack_half",
    "kernel_m5_wide_write_mix_norm",
    "kernel_m5_add_wide_write",
    "kernel_m5_wide_mix_norm2",
    "kernel_m5_gdp_decode_fused",
    "kernel_m5_weighted_sum_rms_norm",
    "kernel_m5_wide_write_mix_norm_ex",
    "kernel_m5_gdp_conv3_silu_vec4",
    "kernel_m5_idx_scores_rows",
    "kernel_m5_moe_gate_latent_mv_t1",
    "kernel_m5_moe_gate_latent_mv_t2",
    "kernel_m5_moe_gate_latent_mv_t3",
    "kernel_m5_moe_gate_latent_mv_t4",
    "kernel_m5_moe_gate_latent_mv_t5",
    "kernel_m5_moe_gate_latent_mv_t6",
    "kernel_m5_moe_gate_latent_mv_t7",
    "kernel_m5_moe_gate_latent_mv_t8",
    "kernel_m5_gdp_wy_scan_v32",
    "kernel_m5_weighted_sum_masked_i64",
    "kernel_m5_f32_to_exact_i64",
};

static int m5_dispatch(int k, const void *args, size_t args_len, const ds4_core_bind *binds, int n_binds,
                       MTLSize grid, MTLSize tg, NSUInteger tg_mem) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        if (!g_m5_pipes[k]) {
            g_m5_pipes[k] = ds4_gpu_get_pipeline(g_m5_kernel_names[k]);
            if (!g_m5_pipes[k]) {
                fprintf(stderr, "ds4: mistral5 Metal kernel '%s' was not found in the compiled sources\n",
                        g_m5_kernel_names[k]);
                return 0;
            }
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:g_m5_pipes[k]];
        [enc setBytes:args length:args_len atIndex:0];
        for (int i = 0; i < n_binds; i++)
            [enc setBuffer:binds[i].buf offset:binds[i].off atIndex:(NSUInteger)(i + 1)];
        if (tg_mem) [enc setThreadgroupMemoryLength:tg_mem atIndex:0];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, g_m5_kernel_names[k]);
    }
}

struct ds4_metal_args_m5_wide {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_streams;
    float eps;
    float max_forget;
    uint32_t pad0;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_wide_mix_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *streams,
                             const void *model_map, uint64_t model_size, uint64_t read_logit_offset,
                             uint64_t weight_offset, uint32_t n_tokens, uint32_t n_embd,
                             uint32_t n_streams, float eps) {
    struct ds4_metal_args_m5_wide a = { n_tokens, n_embd, n_streams, eps, 0.0f, 0u };
    ds4_core_bind b[5];
    if (n_streams == 0u || n_streams > 4u ||
        !ds4_core_bind_tensor(&b[0], streams, (uint64_t)n_tokens * n_streams * n_embd * sizeof(float), "m5 streams") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, read_logit_offset,
                              (uint64_t)n_streams * sizeof(float), "m5 read logits") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, weight_offset,
                              (uint64_t)n_embd * sizeof(float), "m5 norm weight") ||
        !ds4_core_bind_tensor(&b[3], out, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 norm out"))
        return 0;
    const bool vec4 = (n_embd & 3u) == 0u && n_embd <= 4096u && ((b[0].off | b[2].off | b[3].off) & 15u) == 0u;
    a.pad0 = vec4 ? 1u : 0u;
    return m5_dispatch(M5_K_WIDE_MIX, &a, sizeof(a), b, 4,
                       MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(vec4 ? 256u : 512u, 1, 1), 0);
}

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_wide_mix_norm2(ds4_gpu_tensor *out0, ds4_gpu_tensor *out1,
                              const ds4_gpu_tensor *streams, const void *model_map,
                              uint64_t model_size, uint64_t read_logit_offset0,
                              uint64_t weight_offset0, uint64_t read_logit_offset1,
                              uint64_t weight_offset1, uint32_t n_tokens, uint32_t n_embd,
                              uint32_t n_streams, float eps) {
    struct ds4_metal_args_m5_wide a = { n_tokens, n_embd, n_streams, eps, 0.0f, 0u };
    ds4_core_bind b[7];
    if (n_streams == 0u || n_streams > 4u ||
        !ds4_core_bind_tensor(&b[0], streams, (uint64_t)n_tokens * n_streams * n_embd * sizeof(float), "m5 streams") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, read_logit_offset0,
                              (uint64_t)n_streams * sizeof(float), "m5 read logits 0") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, weight_offset0,
                              (uint64_t)n_embd * sizeof(float), "m5 norm weight 0") ||
        !ds4_core_bind_tensor(&b[3], out0, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 norm out 0") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, read_logit_offset1,
                              (uint64_t)n_streams * sizeof(float), "m5 read logits 1") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, weight_offset1,
                              (uint64_t)n_embd * sizeof(float), "m5 norm weight 1") ||
        !ds4_core_bind_tensor(&b[6], out1, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 norm out 1"))
        return 0;
    const bool vec4 = (n_embd & 3u) == 0u && n_embd <= 4096u &&
        ((b[0].off | b[2].off | b[3].off | b[5].off | b[6].off) & 15u) == 0u;
    a.pad0 = vec4 ? 1u : 0u;
    return m5_dispatch(M5_K_WIDE_MIX2, &a, sizeof(a), b, 7,
                       MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(vec4 ? 256u : 512u, 1, 1), 0);
}

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_wide_write(ds4_gpu_tensor *streams, const ds4_gpu_tensor *update,
                          const void *model_map, uint64_t model_size, uint64_t write_logit_offset,
                          uint64_t retention_offset, uint32_t n_tokens, uint32_t n_embd,
                          uint32_t n_streams, float max_forget) {
    struct ds4_metal_args_m5_wide a = { n_tokens, n_embd, n_streams, 0.0f, max_forget, 0u };
    ds4_core_bind b[5];
    if (n_streams == 0u || n_streams > 4u ||
        !ds4_core_bind_tensor(&b[0], streams, (uint64_t)n_tokens * n_streams * n_embd * sizeof(float), "m5 streams") ||
        !ds4_core_bind_tensor(&b[1], update, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 update") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, write_logit_offset,
                              (uint64_t)n_streams * sizeof(float), "m5 write logits") ||
        !ds4_core_bind_weight(&b[3], model_map, model_size, retention_offset,
                              (uint64_t)n_streams * sizeof(float), "m5 retention logits"))
        return 0;
    const bool vec4 = (n_embd & 3u) == 0u && ((b[0].off | b[1].off) & 15u) == 0u;
    a.pad0 = vec4 ? 1u : 0u;
    const uint32_t nw = vec4 ? (n_embd >> 2) : n_embd;
    return m5_dispatch(M5_K_WIDE_WRITE, &a, sizeof(a), b, 4,
                       MTLSizeMake((nw + 255u) / 256u, n_tokens, 1), MTLSizeMake(256, 1, 1), 0);
}

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_wide_write_mix_norm(ds4_gpu_tensor *out, ds4_gpu_tensor *streams, const ds4_gpu_tensor *update,
                                   const void *model_map, uint64_t model_size,
                                   uint64_t write_logit_offset, uint64_t retention_offset,
                                   uint64_t read_logit_offset, uint64_t norm_weight_offset,
                                   uint32_t n_tokens, uint32_t n_embd, uint32_t n_streams,
                                   float eps, float max_forget) {
    struct ds4_metal_args_m5_wide a = { n_tokens, n_embd, n_streams, eps, max_forget, 0u };
    ds4_core_bind b[7];
    if (n_streams == 0u || n_streams > 4u ||
        !ds4_core_bind_tensor(&b[0], streams, (uint64_t)n_tokens * n_streams * n_embd * sizeof(float), "m5 streams") ||
        !ds4_core_bind_tensor(&b[1], update, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 update") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, write_logit_offset,
                              (uint64_t)n_streams * sizeof(float), "m5 write logits") ||
        !ds4_core_bind_weight(&b[3], model_map, model_size, retention_offset,
                              (uint64_t)n_streams * sizeof(float), "m5 retention logits") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, read_logit_offset,
                              (uint64_t)n_streams * sizeof(float), "m5 read logits") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, norm_weight_offset,
                              (uint64_t)n_embd * sizeof(float), "m5 norm weight") ||
        !ds4_core_bind_tensor(&b[6], out, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 norm out"))
        return 0;
    const bool vec4 = (n_embd & 3u) == 0u && n_embd <= 4096u &&
        ((b[0].off | b[1].off | b[5].off | b[6].off) & 15u) == 0u;
    a.pad0 = vec4 ? 1u : 0u;
    return m5_dispatch(M5_K_WIDE_WRITE_MIX, &a, sizeof(a), b, 7,
                       MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(vec4 ? 256u : 512u, 1, 1), 0);
}

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_add_wide_write(ds4_gpu_tensor *streams, const ds4_gpu_tensor *in0, const ds4_gpu_tensor *in1,
                              const void *model_map, uint64_t model_size,
                              uint64_t write_logit_offset, uint64_t retention_offset,
                              uint32_t n_tokens, uint32_t n_embd, uint32_t n_streams, float max_forget) {
    struct ds4_metal_args_m5_wide a = { n_tokens, n_embd, n_streams, 0.0f, max_forget, 0u };
    ds4_core_bind b[5];
    if (n_streams == 0u || n_streams > 4u ||
        !ds4_core_bind_tensor(&b[0], streams, (uint64_t)n_tokens * n_streams * n_embd * sizeof(float), "m5 streams") ||
        !ds4_core_bind_tensor(&b[1], in0, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 add in0") ||
        !ds4_core_bind_tensor(&b[2], in1, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 add in1") ||
        !ds4_core_bind_weight(&b[3], model_map, model_size, write_logit_offset,
                              (uint64_t)n_streams * sizeof(float), "m5 write logits") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, retention_offset,
                              (uint64_t)n_streams * sizeof(float), "m5 retention logits"))
        return 0;
    const bool vec4 = (n_embd & 3u) == 0u && ((b[0].off | b[1].off | b[2].off) & 15u) == 0u;
    a.pad0 = vec4 ? 1u : 0u;
    const uint32_t nw = vec4 ? (n_embd >> 2) : n_embd;
    return m5_dispatch(M5_K_ADD_WIDE_WRITE, &a, sizeof(a), b, 5,
                       MTLSizeMake((nw + 255u) / 256u, n_tokens, 1), MTLSizeMake(256, 1, 1), 0);
}

/* layer: own: Mistral 5 cross-layer fused (add_)wide_write + single/dual wide_mix_norm dispatch */
int ds4_gpu_m5_wide_write_mix_norm_ex(ds4_gpu_tensor *out0, ds4_gpu_tensor *out1, ds4_gpu_tensor *streams,
                                      const ds4_gpu_tensor *in0, const ds4_gpu_tensor *in1,
                                      const void *model_map, uint64_t model_size,
                                      uint64_t write_logit_offset, uint64_t retention_offset,
                                      uint64_t read_logit_offset0, uint64_t norm_weight_offset0,
                                      uint64_t read_logit_offset1, uint64_t norm_weight_offset1,
                                      uint32_t n_tokens, uint32_t n_embd, uint32_t n_streams,
                                      float eps, float max_forget) {
    struct ds4_metal_args_m5_wide a = { n_tokens, n_embd, n_streams, eps, max_forget, 0u };
    ds4_core_bind b[11];
    if (n_tokens == 0u || n_streams == 0u || n_streams > 4u || !streams || !in0 || !out0 ||
        !ds4_core_bind_tensor(&b[0], streams, (uint64_t)n_tokens * n_streams * n_embd * sizeof(float), "m5 ex streams") ||
        !ds4_core_bind_tensor(&b[1], in0, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 ex in0") ||
        !ds4_core_bind_weight(&b[3], model_map, model_size, write_logit_offset,
                              (uint64_t)n_streams * sizeof(float), "m5 ex write logits") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, retention_offset,
                              (uint64_t)n_streams * sizeof(float), "m5 ex ret logits") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, read_logit_offset0,
                              (uint64_t)n_streams * sizeof(float), "m5 ex read logits 0") ||
        !ds4_core_bind_weight(&b[6], model_map, model_size, norm_weight_offset0,
                              (uint64_t)n_embd * sizeof(float), "m5 ex norm weight 0") ||
        !ds4_core_bind_tensor(&b[7], out0, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 ex out0"))
        return 0;
    if (in1) {
        if (!ds4_core_bind_tensor(&b[2], in1, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 ex in1")) return 0;
    } else {
        b[2] = b[1];
    }
    if (out1) {
        if (!ds4_core_bind_weight(&b[8], model_map, model_size, read_logit_offset1,
                                  (uint64_t)n_streams * sizeof(float), "m5 ex read logits 1") ||
            !ds4_core_bind_weight(&b[9], model_map, model_size, norm_weight_offset1,
                                  (uint64_t)n_embd * sizeof(float), "m5 ex norm weight 1") ||
            !ds4_core_bind_tensor(&b[10], out1, (uint64_t)n_tokens * n_embd * sizeof(float), "m5 ex out1"))
            return 0;
    } else {
        b[8] = b[5];
        b[9] = b[6];
        b[10] = b[7];
    }
    const bool vec4 = (n_embd & 3u) == 0u && n_embd <= 4096u &&
        ((b[0].off | b[1].off | b[2].off | b[6].off | b[7].off | b[9].off | b[10].off) & 15u) == 0u;
    a.pad0 = (vec4 ? 1u : 0u) | (in1 ? 2u : 0u) | (out1 ? 4u : 0u);
    return m5_dispatch(M5_K_WIDE_WRITE_MIX_EX, &a, sizeof(a), b, 11,
                       MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(vec4 ? 256u : 512u, 1, 1), 0);
}

struct ds4_metal_args_m5_relu2 {
    uint32_t n;
    float scale;
    uint32_t vec4;
    uint32_t pad0;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_clamped_relu2(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t n, float scale) {
    struct ds4_metal_args_m5_relu2 a = { n, scale, 0u, 0u };
    ds4_core_bind b[2];
    if (!n || !ds4_core_bind_tensor(&b[0], x, (uint64_t)n * sizeof(float), "m5 relu2 in") ||
        !ds4_core_bind_tensor(&b[1], out, (uint64_t)n * sizeof(float), "m5 relu2 out"))
        return 0;
    const bool vec4 = (n & 3u) == 0u && ((b[0].off | b[1].off) & 15u) == 0u;
    a.vec4 = vec4 ? 1u : 0u;
    const uint32_t nw = vec4 ? (n >> 2) : n;
    return m5_dispatch(M5_K_RELU2, &a, sizeof(a), b, 2,
                       MTLSizeMake((nw + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

struct ds4_metal_args_m5_gdp_conv {
    uint32_t n_tokens;
    uint32_t channels;
    uint32_t conv;
    uint32_t pad0;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_gdp_conv_silu(ds4_gpu_tensor *out, ds4_gpu_tensor *state, const ds4_gpu_tensor *x,
                             const void *model_map, uint64_t model_size, uint64_t weight_offset,
                             uint32_t n_tokens, uint32_t channels, uint32_t conv) {
    struct ds4_metal_args_m5_gdp_conv a = { n_tokens, channels, conv, 0u };
    ds4_core_bind b[4];
    if (conv < 2u || conv > 4u || channels == 0u ||
        !ds4_core_bind_tensor(&b[0], x, (uint64_t)n_tokens * channels * sizeof(float), "m5 conv in") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, weight_offset,
                              (uint64_t)channels * conv * sizeof(float), "m5 conv weight") ||
        !ds4_core_bind_tensor(&b[2], state, (uint64_t)channels * (conv - 1u) * sizeof(float), "m5 conv state") ||
        !ds4_core_bind_tensor(&b[3], out, (uint64_t)n_tokens * channels * sizeof(float), "m5 conv out"))
        return 0;
    return m5_dispatch(M5_K_GDP_CONV, &a, sizeof(a), b, 4,
                       MTLSizeMake((channels + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}


/* layer: own: Mistral 5 family kernel dispatch */
struct ds4_metal_args_m5_gdp_conv3 {
    uint32_t n_tokens;
    uint32_t c0, c1, c2;
    uint32_t conv;
    uint32_t pad0;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_gdp_conv3_silu(ds4_gpu_tensor *out0, ds4_gpu_tensor *state0, const ds4_gpu_tensor *x0,
                              ds4_gpu_tensor *out1, ds4_gpu_tensor *state1, const ds4_gpu_tensor *x1,
                              ds4_gpu_tensor *out2, ds4_gpu_tensor *state2, const ds4_gpu_tensor *x2,
                              const void *model_map, uint64_t model_size,
                              uint64_t woff0, uint64_t woff1, uint64_t woff2,
                              uint32_t n_tokens, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t conv) {
    struct ds4_metal_args_m5_gdp_conv3 a = { n_tokens, c0, c1, c2, conv, 0u };
    ds4_core_bind b[12];
    if (conv < 2u || conv > 4u || c0 == 0u || c1 == 0u || c2 == 0u ||
        !ds4_core_bind_tensor(&b[0], x0, (uint64_t)n_tokens * c0 * sizeof(float), "m5 conv3 q in") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, woff0,
                              (uint64_t)c0 * conv * sizeof(float), "m5 conv3 q weight") ||
        !ds4_core_bind_tensor(&b[2], state0, (uint64_t)c0 * (conv - 1u) * sizeof(float), "m5 conv3 q state") ||
        !ds4_core_bind_tensor(&b[3], out0, (uint64_t)n_tokens * c0 * sizeof(float), "m5 conv3 q out") ||
        !ds4_core_bind_tensor(&b[4], x1, (uint64_t)n_tokens * c1 * sizeof(float), "m5 conv3 k in") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, woff1,
                              (uint64_t)c1 * conv * sizeof(float), "m5 conv3 k weight") ||
        !ds4_core_bind_tensor(&b[6], state1, (uint64_t)c1 * (conv - 1u) * sizeof(float), "m5 conv3 k state") ||
        !ds4_core_bind_tensor(&b[7], out1, (uint64_t)n_tokens * c1 * sizeof(float), "m5 conv3 k out") ||
        !ds4_core_bind_tensor(&b[8], x2, (uint64_t)n_tokens * c2 * sizeof(float), "m5 conv3 v in") ||
        !ds4_core_bind_weight(&b[9], model_map, model_size, woff2,
                              (uint64_t)c2 * conv * sizeof(float), "m5 conv3 v weight") ||
        !ds4_core_bind_tensor(&b[10], state2, (uint64_t)c2 * (conv - 1u) * sizeof(float), "m5 conv3 v state") ||
        !ds4_core_bind_tensor(&b[11], out2, (uint64_t)n_tokens * c2 * sizeof(float), "m5 conv3 v out"))
        return 0;
    const uint64_t bytes0 = (uint64_t)n_tokens * c0 * sizeof(float);
    const uint64_t bytes1 = (uint64_t)n_tokens * c1 * sizeof(float);
    const uint64_t bytes2 = (uint64_t)n_tokens * c2 * sizeof(float);
    const bool disjoint0 = b[0].buf != b[3].buf || b[0].off + bytes0 <= b[3].off || b[3].off + bytes0 <= b[0].off;
    const bool disjoint1 = b[4].buf != b[7].buf || b[4].off + bytes1 <= b[7].off || b[7].off + bytes1 <= b[4].off;
    const bool disjoint2 = b[8].buf != b[11].buf || b[8].off + bytes2 <= b[11].off || b[11].off + bytes2 <= b[8].off;
    const bool par_t = n_tokens >= 32u && disjoint0 && disjoint1 && disjoint2;
    const uint32_t t_tile = par_t ? (n_tokens >= 64u ? 32u : 16u) : 0u;
    a.pad0 = t_tile;
    const bool vec4 = ((c0 | c1 | c2) & 3u) == 0u &&
        ((b[0].off | b[3].off | b[4].off | b[7].off | b[8].off | b[11].off) & 15u) == 0u &&
        getenv("DS4_M5_DISABLE_CONV3_VEC4") == NULL;
    if (vec4) {
        const uint32_t c4 = (c0 + c1 + c2) >> 2u;
        return m5_dispatch(M5_K_GDP_CONV3_VEC4, &a, sizeof(a), b, 12,
                           MTLSizeMake((c4 + 255u) / 256u,
                                       par_t ? (n_tokens + t_tile - 1u) / t_tile : 1u, 1),
                           MTLSizeMake(256, 1, 1), 0);
    }
    return m5_dispatch(M5_K_GDP_CONV3, &a, sizeof(a), b, 12,
                       MTLSizeMake((c0 + c1 + c2 + 255u) / 256u,
                                   par_t ? (n_tokens + t_tile - 1u) / t_tile : 1u, 1),
                       MTLSizeMake(256, 1, 1), 0);
}

struct ds4_metal_args_m5_gdp_conv3_snap {
    uint32_t n_tokens;
    uint32_t c0, c1, c2;
    uint32_t conv;
    uint32_t snap_tokens;
};

/* layer: own: Mistral 5 GDP conv3 state snapshot dispatch */
int ds4_gpu_m5_gdp_conv3_silu_snap(ds4_gpu_tensor *out0, ds4_gpu_tensor *state0, const ds4_gpu_tensor *x0,
                                   ds4_gpu_tensor *out1, ds4_gpu_tensor *state1, const ds4_gpu_tensor *x1,
                                   ds4_gpu_tensor *out2, ds4_gpu_tensor *state2, const ds4_gpu_tensor *x2,
                                   ds4_gpu_tensor *snap,
                                   const void *model_map, uint64_t model_size,
                                   uint64_t woff0, uint64_t woff1, uint64_t woff2,
                                   uint32_t n_tokens, uint32_t c0, uint32_t c1, uint32_t c2,
                                   uint32_t conv, uint32_t snap_tokens) {
    struct ds4_metal_args_m5_gdp_conv3_snap a = { n_tokens, c0, c1, c2, conv, snap_tokens };
    ds4_core_bind b[13];
    if (conv < 2u || conv > 4u || c0 == 0u || c1 == 0u || c2 == 0u || snap_tokens == 0u ||
        !ds4_core_bind_tensor(&b[0], x0, (uint64_t)n_tokens * c0 * sizeof(float), "m5 conv3 q in") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, woff0,
                              (uint64_t)c0 * conv * sizeof(float), "m5 conv3 q weight") ||
        !ds4_core_bind_tensor(&b[2], state0, (uint64_t)c0 * (conv - 1u) * sizeof(float), "m5 conv3 q state") ||
        !ds4_core_bind_tensor(&b[3], out0, (uint64_t)n_tokens * c0 * sizeof(float), "m5 conv3 q out") ||
        !ds4_core_bind_tensor(&b[4], x1, (uint64_t)n_tokens * c1 * sizeof(float), "m5 conv3 k in") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, woff1,
                              (uint64_t)c1 * conv * sizeof(float), "m5 conv3 k weight") ||
        !ds4_core_bind_tensor(&b[6], state1, (uint64_t)c1 * (conv - 1u) * sizeof(float), "m5 conv3 k state") ||
        !ds4_core_bind_tensor(&b[7], out1, (uint64_t)n_tokens * c1 * sizeof(float), "m5 conv3 k out") ||
        !ds4_core_bind_tensor(&b[8], x2, (uint64_t)n_tokens * c2 * sizeof(float), "m5 conv3 v in") ||
        !ds4_core_bind_weight(&b[9], model_map, model_size, woff2,
                              (uint64_t)c2 * conv * sizeof(float), "m5 conv3 v weight") ||
        !ds4_core_bind_tensor(&b[10], state2, (uint64_t)c2 * (conv - 1u) * sizeof(float), "m5 conv3 v state") ||
        !ds4_core_bind_tensor(&b[11], out2, (uint64_t)n_tokens * c2 * sizeof(float), "m5 conv3 v out") ||
        !ds4_core_bind_tensor(&b[12], snap,
                              (uint64_t)snap_tokens * (c0 + c1 + c2) * (conv - 1u) * sizeof(float), "m5 conv3 snap"))
        return 0;
    return m5_dispatch(M5_K_GDP_CONV3_SNAP, &a, sizeof(a), b, 13,
                       MTLSizeMake((c0 + c1 + c2 + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

struct ds4_metal_args_m5_gdp_gates {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t householder;
    uint32_t clamped;
    float lower_bound;
    float pad0;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_gdp_gates(ds4_gpu_tensor *g_out, ds4_gpu_tensor *beta_out,
                         const ds4_gpu_tensor *decay_logits, const ds4_gpu_tensor *beta_logits,
                         const void *model_map, uint64_t model_size, uint64_t a_log_offset,
                         uint64_t dt_bias_offset, uint32_t n_tokens, uint32_t n_heads,
                         uint32_t householder, uint32_t clamped, float lower_bound) {
    struct ds4_metal_args_m5_gdp_gates a = { n_tokens, n_heads, householder, clamped, lower_bound, 0.0f };
    ds4_core_bind b[6];
    if (!ds4_core_bind_tensor(&b[0], decay_logits, (uint64_t)n_tokens * n_heads * sizeof(float),
                              "m5 decay logits") ||
        !ds4_core_bind_tensor(&b[1], beta_logits,
                              (uint64_t)n_tokens * n_heads * householder * sizeof(float), "m5 beta logits") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, a_log_offset,
                              (uint64_t)n_heads * sizeof(float), "m5 a_log") ||
        !ds4_core_bind_weight(&b[3], model_map, model_size, dt_bias_offset,
                              (uint64_t)n_heads * sizeof(float), "m5 dt_bias") ||
        !ds4_core_bind_tensor(&b[4], g_out, (uint64_t)n_tokens * n_heads * sizeof(float), "m5 gates") ||
        !ds4_core_bind_tensor(&b[5], beta_out,
                              (uint64_t)n_tokens * n_heads * householder * sizeof(float), "m5 beta out"))
        return 0;
    const uint32_t n = n_tokens * n_heads;
    return m5_dispatch(M5_K_GDP_GATES, &a, sizeof(a), b, 6,
                       MTLSizeMake((n + 63u) / 64u, 1, 1), MTLSizeMake(64, 1, 1), 0);
}

struct ds4_metal_args_m5_gdp_scan {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t house;
    uint32_t key_dim;
    uint32_t value_dim;
    uint32_t pad0;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_gdp_scan(ds4_gpu_tensor *out, ds4_gpu_tensor *state, const ds4_gpu_tensor *q_conv,
                        const ds4_gpu_tensor *k_conv, const ds4_gpu_tensor *v_conv,
                        const ds4_gpu_tensor *g, const ds4_gpu_tensor *beta, uint32_t n_tokens,
                        uint32_t n_heads, uint32_t house, uint32_t key_dim, uint32_t value_dim) {
    struct ds4_metal_args_m5_gdp_scan a = { n_tokens, n_heads, house, key_dim, value_dim, 0u };
    ds4_core_bind b[7];
    if (key_dim != 128u || value_dim != 64u || house != 3u ||
        !ds4_core_bind_tensor(&b[0], q_conv, (uint64_t)n_tokens * n_heads * key_dim * sizeof(float), "m5 q conv") ||
        !ds4_core_bind_tensor(&b[1], k_conv,
                              (uint64_t)n_tokens * n_heads * house * key_dim * sizeof(float), "m5 k conv") ||
        !ds4_core_bind_tensor(&b[2], v_conv,
                              (uint64_t)n_tokens * n_heads * house * value_dim * sizeof(float), "m5 v conv") ||
        !ds4_core_bind_tensor(&b[3], g, (uint64_t)n_tokens * n_heads * sizeof(float), "m5 g") ||
        !ds4_core_bind_tensor(&b[4], beta,
                              (uint64_t)n_tokens * n_heads * house * sizeof(float), "m5 beta") ||
        !ds4_core_bind_tensor(&b[5], state, (uint64_t)n_heads * value_dim * key_dim * sizeof(float), "m5 state") ||
        !ds4_core_bind_tensor(&b[6], out,
                              (uint64_t)n_tokens * n_heads * value_dim * sizeof(float), "m5 scan out"))
        return 0;
    if (n_tokens >= 32u && !g_quality_mode && ds4_gpu_mpp_available() &&
        ((b[0].off | b[1].off | b[2].off | b[5].off | b[6].off) & 15u) == 0u &&
        getenv("DS4_M5_DISABLE_GDP_WY") == NULL) {
        const uint32_t total_chunks = (n_tokens + 15u) / 16u;
        const uint32_t def_wave = core_moe_m5_ultra_tuning() ? 64u : 32u;
        const uint32_t max_wave_chunks = (uint32_t)ds4_gpu_env_u64("DS4_M5_GDP_WY_WAVE", def_wave, 1u, 256u);
        const uint32_t alloc_chunks = total_chunks < max_wave_chunks ? total_chunks : max_wave_chunks;
        const uint64_t nch = (uint64_t)n_heads * alloc_chunks;
        const uint64_t off_w = 0u;
        const uint64_t sz_w = (nch * 48u * 128u * sizeof(uint16_t) + 255ull) & ~255ull;
        const uint64_t off_k = off_w + sz_w;
        const uint64_t sz_k = sz_w;
        const uint64_t off_u = off_k + sz_k;
        const uint64_t sz_u = (nch * 48u * 64u * sizeof(uint16_t) + 255ull) & ~255ull;
        const uint64_t off_q = off_u + sz_u;
        const uint64_t sz_q = (nch * 16u * 128u * sizeof(uint16_t) + 255ull) & ~255ull;
        const uint64_t off_qkt = off_q + sz_q;
        const uint64_t sz_qkt = (nch * 16u * 48u * sizeof(uint16_t) + 255ull) & ~255ull;
        const uint64_t off_dec = off_qkt + sz_qkt;
        const uint64_t sz_dec = (nch * sizeof(float) + 255ull) & ~255ull;
        const uint64_t total_bytes = off_dec + sz_dec;
        if (ds4_gpu_ensure_scratch_buffer(&g_m5_gdp_wy_scratch, &g_m5_gdp_wy_scratch_cap,
                                          (NSUInteger)total_bytes, "m5 gdp wy scratch")) {
            for (uint32_t c0 = 0u; c0 < total_chunks; c0 += max_wave_chunks) {
                const uint32_t wc = total_chunks - c0 < max_wave_chunks ? total_chunks - c0 : max_wave_chunks;
                const struct { uint32_t n_tokens, tok0, n_chunks, n_heads; } wy = {
                    n_tokens, c0 * 16u, wc, n_heads
                };
                ds4_core_bind bp[11] = {
                    b[0], b[1], b[2], b[3], b[4],
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_w },
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_k },
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_u },
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_q },
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_qkt },
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_dec },
                };
                if (!m5_dispatch(M5_K_GDP_WY_PREP, &wy, sizeof(wy), bp, 11,
                                 MTLSizeMake(wc, n_heads, 1), MTLSizeMake(128, 1, 1), 0)) {
                    return 0;
                }
                ds4_core_bind bs[8] = {
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_w },
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_k },
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_u },
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_q },
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_qkt },
                    { g_m5_gdp_wy_scratch, (NSUInteger)off_dec },
                    b[5], b[6],
                };
                const bool use_v32 = getenv("DS4_M5_GDP_WY_SCAN_V32") != NULL &&
                    getenv("DS4_M5_DISABLE_GDP_WY_SCAN_V32") == NULL;
                if (!m5_dispatch(use_v32 ? M5_K_GDP_WY_SCAN_V32 : M5_K_GDP_WY_SCAN, &wy, sizeof(wy), bs, 8,
                                 MTLSizeMake(use_v32 ? 2u : 4u, n_heads, 1), MTLSizeMake(128, 1, 1), 0)) {
                    return 0;
                }
            }
            return 1;
        }
    }
    if (n_tokens >= 16u && getenv("DS4_M5_DISABLE_GDP_WY") == NULL) {
        return m5_dispatch(M5_K_GDP_SCAN_PF, &a, sizeof(a), b, 7,
                           MTLSizeMake(value_dim / 4u, n_heads, 1), MTLSizeMake(32, 1, 1), 0);
    }
    return m5_dispatch(M5_K_GDP_SCAN, &a, sizeof(a), b, 7,
                       MTLSizeMake(value_dim / 16u, n_heads, 1), MTLSizeMake(128, 1, 1), 0);
}

struct ds4_metal_args_m5_gdp_scan_snap {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t house;
    uint32_t key_dim;
    uint32_t value_dim;
    uint32_t snap_tokens;
};

/* layer: own: Mistral 5 GDP scan state snapshot dispatch */
int ds4_gpu_m5_gdp_scan_snap(ds4_gpu_tensor *out, ds4_gpu_tensor *state, ds4_gpu_tensor *state_snap,
                             const ds4_gpu_tensor *q_conv, const ds4_gpu_tensor *k_conv,
                             const ds4_gpu_tensor *v_conv, const ds4_gpu_tensor *g,
                             const ds4_gpu_tensor *beta, uint32_t n_tokens, uint32_t n_heads,
                             uint32_t house, uint32_t key_dim, uint32_t value_dim, uint32_t snap_tokens) {
    struct ds4_metal_args_m5_gdp_scan_snap a = { n_tokens, n_heads, house, key_dim, value_dim, snap_tokens };
    ds4_core_bind b[8];
    if (key_dim != 128u || value_dim != 64u || house != 3u || snap_tokens == 0u ||
        !ds4_core_bind_tensor(&b[0], q_conv, (uint64_t)n_tokens * n_heads * key_dim * sizeof(float), "m5 q conv") ||
        !ds4_core_bind_tensor(&b[1], k_conv,
                              (uint64_t)n_tokens * n_heads * house * key_dim * sizeof(float), "m5 k conv") ||
        !ds4_core_bind_tensor(&b[2], v_conv,
                              (uint64_t)n_tokens * n_heads * house * value_dim * sizeof(float), "m5 v conv") ||
        !ds4_core_bind_tensor(&b[3], g, (uint64_t)n_tokens * n_heads * sizeof(float), "m5 g") ||
        !ds4_core_bind_tensor(&b[4], beta,
                              (uint64_t)n_tokens * n_heads * house * sizeof(float), "m5 beta") ||
        !ds4_core_bind_tensor(&b[5], state, (uint64_t)n_heads * value_dim * key_dim * sizeof(float), "m5 state") ||
        !ds4_core_bind_tensor(&b[6], out,
                              (uint64_t)n_tokens * n_heads * value_dim * sizeof(float), "m5 scan out") ||
        !ds4_core_bind_tensor(&b[7], state_snap,
                              (uint64_t)snap_tokens * n_heads * value_dim * key_dim * sizeof(float), "m5 state snap"))
        return 0;
    return m5_dispatch(M5_K_GDP_SCAN_SNAP, &a, sizeof(a), b, 8,
                       MTLSizeMake(value_dim / 16u, n_heads, 1), MTLSizeMake(128, 1, 1), 0);
}

struct ds4_metal_args_m5_gdp_norm_gate {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t head_dim;
    float eps;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_gdp_norm_gate(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *gate,
                             const void *model_map, uint64_t model_size, uint64_t weight_offset,
                             uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim, float eps) {
    struct ds4_metal_args_m5_gdp_norm_gate a = { n_tokens, n_heads, head_dim, eps };
    ds4_core_bind b[4];
    const uint64_t n = (uint64_t)n_tokens * n_heads * head_dim;
    if (!ds4_core_bind_tensor(&b[0], x, n * sizeof(float), "m5 gate norm x") ||
        !ds4_core_bind_tensor(&b[1], gate, n * sizeof(float), "m5 gate norm gate") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, weight_offset,
                              (uint64_t)n_heads * head_dim * sizeof(float), "m5 gate norm weight") ||
        !ds4_core_bind_tensor(&b[3], out, n * sizeof(float), "m5 gate norm out"))
        return 0;
    const uint32_t rows = n_tokens * n_heads;
    return m5_dispatch(M5_K_GDP_NORM_GATE, &a, sizeof(a), b, 4,
                       MTLSizeMake(rows, 1, 1), MTLSizeMake(32, 1, 1), 0);
}

struct ds4_metal_args_m5_gdp_decode {
    uint32_t n_heads;
    uint32_t conv;
    uint32_t clamped;
    float lower_bound;
    float eps;
    uint32_t pad0;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_gdp_decode_fused(ds4_gpu_tensor *out, ds4_gpu_tensor *conv_state,
                                ds4_gpu_tensor *ssm_state, const ds4_gpu_tensor *qraw,
                                const ds4_gpu_tensor *kraw, const ds4_gpu_tensor *vraw,
                                const ds4_gpu_tensor *gate_proj, const ds4_gpu_tensor *decay_logits,
                                const ds4_gpu_tensor *beta_logits, const void *model_map,
                                uint64_t model_size, uint64_t wq_off, uint64_t wk_off,
                                uint64_t wv_off, uint64_t a_log_off, uint64_t dt_bias_off,
                                uint64_t o_norm_off, uint32_t n_heads, uint32_t conv,
                                uint32_t clamped, float lower_bound, float eps) {
    struct ds4_metal_args_m5_gdp_decode a = { n_heads, conv, clamped, lower_bound, eps, 0u };
    ds4_core_bind b[15];
    const uint64_t qdim = (uint64_t)n_heads * 128u;
    const uint64_t kdim = qdim * 3u;
    const uint64_t vdim = (uint64_t)n_heads * 3u * 64u;
    const uint64_t odim = (uint64_t)n_heads * 64u;
    if (n_heads == 0u || conv < 2u || conv > 4u ||
        !ds4_core_bind_tensor(&b[0], qraw, qdim * sizeof(float), "m5 gdpf qraw") ||
        !ds4_core_bind_tensor(&b[1], kraw, kdim * sizeof(float), "m5 gdpf kraw") ||
        !ds4_core_bind_tensor(&b[2], vraw, vdim * sizeof(float), "m5 gdpf vraw") ||
        !ds4_core_bind_tensor(&b[3], gate_proj, odim * sizeof(float), "m5 gdpf gate") ||
        !ds4_core_bind_tensor(&b[4], decay_logits, (uint64_t)n_heads * sizeof(float), "m5 gdpf decay") ||
        !ds4_core_bind_tensor(&b[5], beta_logits, (uint64_t)n_heads * 3u * sizeof(float), "m5 gdpf beta") ||
        !ds4_core_bind_weight(&b[6], model_map, model_size, wq_off, qdim * conv * sizeof(float), "m5 gdpf wq") ||
        !ds4_core_bind_weight(&b[7], model_map, model_size, wk_off, kdim * conv * sizeof(float), "m5 gdpf wk") ||
        !ds4_core_bind_weight(&b[8], model_map, model_size, wv_off, vdim * conv * sizeof(float), "m5 gdpf wv") ||
        !ds4_core_bind_weight(&b[9], model_map, model_size, a_log_off, (uint64_t)n_heads * sizeof(float), "m5 gdpf a_log") ||
        !ds4_core_bind_weight(&b[10], model_map, model_size, dt_bias_off, (uint64_t)n_heads * sizeof(float), "m5 gdpf dt_bias") ||
        !ds4_core_bind_weight(&b[11], model_map, model_size, o_norm_off, odim * sizeof(float), "m5 gdpf o_norm") ||
        !ds4_core_bind_tensor(&b[12], conv_state, (qdim + kdim + vdim) * (conv - 1u) * sizeof(float), "m5 gdpf conv_state") ||
        !ds4_core_bind_tensor(&b[13], ssm_state, odim * 128u * sizeof(float), "m5 gdpf ssm_state") ||
        !ds4_core_bind_tensor(&b[14], out, odim * sizeof(float), "m5 gdpf out"))
        return 0;
    return m5_dispatch(M5_K_GDP_DECODE_FUSED, &a, sizeof(a), b, 15,
                       MTLSizeMake(1, n_heads, 1), MTLSizeMake(256, 1, 1), 0);
}

struct ds4_metal_args_m5_idx_scores {
    uint32_t n_tokens;
    uint32_t n_keys;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t pos0;
    float scale;
    uint32_t chunk;
    uint32_t pad0;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_idx_scores_block(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights,
                                const ds4_gpu_tensor *keys, uint32_t n_tokens, uint32_t n_keys,
                                uint32_t n_heads, uint32_t head_dim, uint32_t pos0, float scale) {
    struct ds4_metal_args_m5_idx_scores a = { n_tokens, n_keys, n_heads, head_dim, pos0, scale, 32u, 0u };
    ds4_core_bind b[4];
    if (n_tokens == 0u || n_keys == 0u || n_heads == 0u || n_heads > 4u || head_dim > 128u ||
        !ds4_core_bind_tensor(&b[0], q, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float), "m5 idx q") ||
        !ds4_core_bind_tensor(&b[1], weights, (uint64_t)n_tokens * n_heads * sizeof(float), "m5 idx w") ||
        !ds4_core_bind_tensor(&b[2], keys, (uint64_t)n_keys * head_dim * sizeof(float), "m5 idx keys") ||
        !ds4_core_bind_tensor(&b[3], scores, (uint64_t)n_tokens * n_keys * sizeof(float), "m5 idx scores"))
        return 0;
    if (head_dim == 128u && n_tokens >= 8u && ds4_gpu_mpp_available() && !g_quality_mode &&
        getenv("DS4_M5_DISABLE_IDX_NAX") == NULL) {
        const uint32_t t_pad = (n_tokens + 63u) & ~63u;
        const uint32_t k_pad = (n_keys + 127u) & ~127u;
        const uint64_t q_bytes = ((uint64_t)n_heads * t_pad * 128u * sizeof(uint16_t) + 255ull) & ~255ull;
        const uint64_t k_bytes = ((uint64_t)k_pad * 128u * sizeof(uint16_t) + 255ull) & ~255ull;
        if (ds4_gpu_ensure_scratch_buffer(&g_m5_idx_half_scratch, &g_m5_idx_half_scratch_cap,
                                          (NSUInteger)(q_bytes + k_bytes), "m5 idx half scratch")) {
            struct ds4_metal_args_m5_idx_scores pa = { n_tokens, n_keys, n_heads, head_dim, pos0, scale, t_pad, k_pad };
            ds4_core_bind pb[4] = {
                b[0], b[2],
                { g_m5_idx_half_scratch, 0u },
                { g_m5_idx_half_scratch, (NSUInteger)q_bytes },
            };
            const uint32_t pack_rows = n_heads * t_pad + k_pad;
            if (!m5_dispatch(M5_K_IDX_PACK_HALF, &pa, sizeof(pa), pb, 4,
                             MTLSizeMake((pack_rows + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1), 0))
                return 0;
            ds4_core_bind nb[4] = {
                { g_m5_idx_half_scratch, 0u },
                b[1],
                { g_m5_idx_half_scratch, (NSUInteger)q_bytes },
                b[3],
            };
            return m5_dispatch(M5_K_IDX_SCORES_NAX, &pa, sizeof(pa), nb, 4,
                               MTLSizeMake(t_pad / 64u, k_pad / 128u, 1),
                               MTLSizeMake(128, 1, 1), 0);
        }
    }
    return m5_dispatch(M5_K_IDX_SCORES_BLOCK, &a, sizeof(a), b, 4,
                       MTLSizeMake((n_tokens + 7u) / 8u, (n_keys + 31u) / 32u, 1),
                       MTLSizeMake(256, 1, 1), 0);
}

/* layer: own: Mistral 5 single-read 0-ULP multi-row indexer scores dispatch for T=1..8, H=4, D=128 */
int ds4_gpu_m5_idx_scores_rows(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights,
                               const ds4_gpu_tensor *keys, uint32_t n_tokens, uint32_t n_keys,
                               uint32_t n_heads, uint32_t head_dim, uint32_t pos0, float scale) {
    struct ds4_metal_args_m5_idx_scores a = { n_tokens, n_keys, n_heads, head_dim, pos0, scale, 0u, 0u };
    ds4_core_bind b[4];
    if (n_tokens == 0u || n_tokens > 8u || n_keys == 0u || n_heads != 4u || head_dim != 128u ||
        !isfinite(scale) || scale <= 0.0f || getenv("DS4_M5_DISABLE_IDX_ROWS") != NULL ||
        !ds4_core_bind_tensor(&b[0], q, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float), "m5 idx rows q") ||
        !ds4_core_bind_tensor(&b[1], weights, (uint64_t)n_tokens * n_heads * sizeof(float), "m5 idx rows w") ||
        !ds4_core_bind_tensor(&b[2], keys, (uint64_t)n_keys * head_dim * sizeof(float), "m5 idx rows keys") ||
        !ds4_core_bind_tensor(&b[3], scores, (uint64_t)n_tokens * n_keys * sizeof(float), "m5 idx rows scores"))
        return 0;
    return m5_dispatch(M5_K_IDX_SCORES_ROWS, &a, sizeof(a), b, 4,
                       MTLSizeMake((n_keys + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

struct ds4_metal_args_m5_sel {
    uint32_t n_tokens;
    uint32_t pos0;
    uint32_t topk;
    uint32_t n_keys;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_sel_counts(ds4_gpu_tensor *n_sel, uint32_t n_tokens, uint32_t pos0, uint32_t topk) {
    struct ds4_metal_args_m5_sel a = { n_tokens, pos0, topk, 0u };
    ds4_core_bind b[1];
    if (!ds4_core_bind_tensor(&b[0], n_sel, (uint64_t)n_tokens * sizeof(uint32_t), "m5 n_sel")) return 0;
    return m5_dispatch(M5_K_SEL_COUNTS, &a, sizeof(a), b, 1,
                       MTLSizeMake((n_tokens + 63u) / 64u, 1, 1), MTLSizeMake(64, 1, 1), 0);
}

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_sel_identity(ds4_gpu_tensor *sel, uint32_t n_tokens, uint32_t pos0, uint32_t topk) {
    struct ds4_metal_args_m5_sel a = { n_tokens, pos0, topk, 0u };
    ds4_core_bind b[1];
    if (!ds4_core_bind_tensor(&b[0], sel, (uint64_t)n_tokens * topk * sizeof(int32_t), "m5 sel identity")) return 0;
    const uint64_t rows = (uint64_t)n_tokens * topk;
    return m5_dispatch(M5_K_SEL_IDENTITY, &a, sizeof(a), b, 1,
                       MTLSizeMake((rows + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

struct ds4_metal_args_m5_router {
    uint32_t n_tokens;
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t bias_logit;
    float routed_scale;
    uint32_t pad0;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_router_topk(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights,
                           const ds4_gpu_tensor *logits, const void *model_map, uint64_t model_size,
                           uint64_t bias_offset, uint32_t n_tokens, uint32_t n_expert,
                           uint32_t n_used, uint32_t bias_logit, float routed_scale) {
    struct ds4_metal_args_m5_router a = { n_tokens, n_expert, n_used, bias_logit, routed_scale, 0u };
    ds4_core_bind b[4];
    if (n_expert == 0u || n_expert > 512u || n_used == 0u || n_used > n_expert ||
        !ds4_core_bind_tensor(&b[0], logits, (uint64_t)n_tokens * n_expert * sizeof(float), "m5 router logits") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, bias_offset,
                              (uint64_t)n_expert * sizeof(float), "m5 router bias") ||
        !ds4_core_bind_tensor(&b[2], selected, (uint64_t)n_tokens * n_used * sizeof(int32_t), "m5 router sel") ||
        !ds4_core_bind_tensor(&b[3], weights, (uint64_t)n_tokens * n_used * sizeof(float), "m5 router w"))
        return 0;
    const bool fast512 = n_expert == 512u && n_used <= 16u &&
        ((b[0].off | b[1].off) & 15u) == 0u && getenv("DS4_M5_DISABLE_FAST_ROUTER") == NULL;
    a.pad0 = fast512 ? 1u : 0u;
    const uint32_t nth = fast512 ? 128u : ((n_used <= 32u && n_expert > 64u) ? 256u : 32u);
    return m5_dispatch(M5_K_ROUTER, &a, sizeof(a), b, 4,
                       MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(nth, 1, 1), 0);
}

struct ds4_metal_args_m5_weighted_sum {
    uint32_t n_tokens;
    uint32_t n_used;
    uint32_t width;
    uint32_t pad0;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_weighted_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *parts,
                            const ds4_gpu_tensor *weights, uint32_t n_tokens, uint32_t n_used,
                            uint32_t width) {
    struct ds4_metal_args_m5_weighted_sum a = { n_tokens, n_used, width, 0u };
    ds4_core_bind b[3];
    if (!ds4_core_bind_tensor(&b[0], parts,
                              (uint64_t)n_tokens * n_used * width * sizeof(float), "m5 weighted parts") ||
        !ds4_core_bind_tensor(&b[1], weights, (uint64_t)n_tokens * n_used * sizeof(float), "m5 weighted w") ||
        !ds4_core_bind_tensor(&b[2], out, (uint64_t)n_tokens * width * sizeof(float), "m5 weighted out"))
        return 0;
    const bool vec4 = (width & 3u) == 0u && ((b[0].off | b[2].off) & 15u) == 0u;
    if (vec4) {
        a.pad0 = 1u;
        const uint32_t w4 = width >> 2;
        return m5_dispatch(M5_K_WEIGHTED_SUM, &a, sizeof(a), b, 3,
                           MTLSizeMake((w4 + 255u) / 256u, n_tokens, 1), MTLSizeMake(256, 1, 1), 0);
    }
    const uint64_t n = (uint64_t)n_tokens * width;
    return m5_dispatch(M5_K_WEIGHTED_SUM, &a, sizeof(a), b, 3,
                       MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_weighted_sum_masked(ds4_gpu_tensor *out, const ds4_gpu_tensor *parts,
                                   const ds4_gpu_tensor *weights, const ds4_gpu_tensor *selected,
                                   uint32_t n_tokens, uint32_t n_used, uint32_t width) {
    struct ds4_metal_args_m5_weighted_sum a = { n_tokens, n_used, width, 0u };
    ds4_core_bind b[4];
    if (!ds4_core_bind_tensor(&b[0], parts,
                              (uint64_t)n_tokens * n_used * width * sizeof(float), "m5 wsm parts") ||
        !ds4_core_bind_tensor(&b[1], weights, (uint64_t)n_tokens * n_used * sizeof(float), "m5 wsm w") ||
        !ds4_core_bind_tensor(&b[2], selected, (uint64_t)n_tokens * n_used * sizeof(int32_t), "m5 wsm sel") ||
        !ds4_core_bind_tensor(&b[3], out, (uint64_t)n_tokens * width * sizeof(float), "m5 wsm out"))
        return 0;
    const bool vec4 = (width & 3u) == 0u && ((b[0].off | b[3].off) & 15u) == 0u;
    if (vec4) {
        a.pad0 = 1u;
        const uint32_t w4 = width >> 2;
        return m5_dispatch(M5_K_WEIGHTED_SUM_MASKED, &a, sizeof(a), b, 4,
                           MTLSizeMake((w4 + 255u) / 256u, n_tokens, 1), MTLSizeMake(256, 1, 1), 0);
    }
    const uint64_t n = (uint64_t)n_tokens * width;
    return m5_dispatch(M5_K_WEIGHTED_SUM_MASKED, &a, sizeof(a), b, 4,
                       MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_weighted_sum_masked_i64(ds4_gpu_tensor *out_i64, const ds4_gpu_tensor *parts,
                                       const ds4_gpu_tensor *weights, const ds4_gpu_tensor *selected,
                                       uint32_t n_tokens, uint32_t n_used, uint32_t width) {
    struct ds4_metal_args_m5_weighted_sum a = { n_tokens, n_used, width, 0u };
    ds4_core_bind b[4];
    const uint64_t n = (uint64_t)n_tokens * width;
    if (!ds4_core_bind_tensor(&b[0], parts, n * n_used * sizeof(float), "m5 wsmi64 parts") ||
        !ds4_core_bind_tensor(&b[1], weights, (uint64_t)n_tokens * n_used * sizeof(float), "m5 wsmi64 w") ||
        !ds4_core_bind_tensor(&b[2], selected, (uint64_t)n_tokens * n_used * sizeof(int32_t), "m5 wsmi64 sel") ||
        !ds4_core_bind_tensor(&b[3], out_i64, n * sizeof(int64_t), "m5 wsmi64 out"))
        return 0;
    return m5_dispatch(M5_K_WEIGHTED_SUM_MASKED_I64, &a, sizeof(a), b, 4,
                       MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_f32_to_exact_i64(ds4_gpu_tensor *out_i64, const ds4_gpu_tensor *in_f32, uint32_t n) {
    ds4_core_bind b[2];
    if (n == 0u ||
        !ds4_core_bind_tensor(&b[0], in_f32, (uint64_t)n * sizeof(float), "m5 f2i64 in") ||
        !ds4_core_bind_tensor(&b[1], out_i64, (uint64_t)n * sizeof(int64_t), "m5 f2i64 out"))
        return 0;
    return m5_dispatch(M5_K_F32_TO_EXACT_I64, &n, sizeof(n), b, 2,
                       MTLSizeMake(((uint64_t)n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

struct ds4_metal_args_m5_weighted_sum_norm {
    uint32_t n_tokens;
    uint32_t n_used;
    uint32_t width;
    float eps;
    uint32_t vec4;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_weighted_sum_rms_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *parts,
                                     const ds4_gpu_tensor *weights, const void *model_map,
                                     uint64_t model_size, uint64_t norm_weight_offset,
                                     uint32_t n_tokens, uint32_t n_used, uint32_t width,
                                     float eps) {
    struct ds4_metal_args_m5_weighted_sum_norm a = { n_tokens, n_used, width, eps, 0u, 0u, 0u, 0u };
    ds4_core_bind b[4];
    if (width == 0u ||
        !ds4_core_bind_tensor(&b[0], parts,
                              (uint64_t)n_tokens * n_used * width * sizeof(float), "m5 wsn parts") ||
        !ds4_core_bind_tensor(&b[1], weights, (uint64_t)n_tokens * n_used * sizeof(float), "m5 wsn w") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, norm_weight_offset,
                              (uint64_t)width * sizeof(float), "m5 wsn norm") ||
        !ds4_core_bind_tensor(&b[3], out, (uint64_t)n_tokens * width * sizeof(float), "m5 wsn out"))
        return 0;
    const bool vec4 = (width & 3u) == 0u && width <= 4096u &&
        ((b[0].off | b[2].off | b[3].off) & 15u) == 0u;
    a.vec4 = vec4 ? 1u : 0u;
    const uint32_t nw = vec4 ? (width >> 2) : width;
    const uint32_t nth = nw <= 256u ? ((nw + 31u) & ~31u) : 256u;
    return m5_dispatch(M5_K_WEIGHTED_SUM_NORM, &a, sizeof(a), b, 4,
                       MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(nth, 1, 1), 0);
}

struct ds4_metal_args_m5_gate_latent {
    uint32_t n_tokens;
    uint32_t in_dim;
    uint32_t n_f32_out;
    uint32_t n_q8_out;
    uint32_t f32_tgs;
    uint32_t pad0;
};

/* layer: own: Mistral 5 joined F32 router gate + Q8_0 latent down matvec dispatch */
int ds4_gpu_m5_moe_gate_latent_mv(ds4_gpu_tensor *out_f32, ds4_gpu_tensor *out_q8, const ds4_gpu_tensor *x,
                                  const void *model_map, uint64_t model_size,
                                  uint64_t f32_weight_offset, uint32_t n_f32_out,
                                  uint64_t q8_weight_offset, uint32_t n_q8_out,
                                  uint32_t n_tokens, uint32_t in_dim) {
    if (n_tokens == 0u || n_tokens > 8u || in_dim == 0u || (in_dim & 127u) != 0u ||
        n_f32_out == 0u || n_q8_out == 0u || getenv("DS4_M5_NO_GATE_LATENT_JOIN") != NULL)
        return 0;
    const uint32_t f32_tgs = (n_f32_out + 3u) / 4u;
    const uint32_t q8_tgs = (n_q8_out + 3u) / 4u;
    struct ds4_metal_args_m5_gate_latent a = { n_tokens, in_dim, n_f32_out, n_q8_out, f32_tgs, 0u };
    const uint64_t q8_row_bytes = ((uint64_t)in_dim / 32u) * 34u;
    ds4_core_bind b[5];
    if (!ds4_core_bind_tensor(&b[0], x, (uint64_t)n_tokens * in_dim * sizeof(float), "m5 gl x") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, f32_weight_offset,
                              (uint64_t)n_f32_out * in_dim * sizeof(float), "m5 gl w_f32") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, q8_weight_offset,
                              (uint64_t)n_q8_out * q8_row_bytes, "m5 gl w_q8") ||
        !ds4_core_bind_tensor(&b[3], out_f32, (uint64_t)n_tokens * n_f32_out * sizeof(float), "m5 gl out_f32") ||
        !ds4_core_bind_tensor(&b[4], out_q8, (uint64_t)n_tokens * n_q8_out * sizeof(float), "m5 gl out_q8"))
        return 0;
    if (((b[0].off | b[1].off) & 15u) != 0u || (b[2].off & 1u) != 0u) return 0;
    return m5_dispatch(M5_K_MOE_GATE_LATENT_MV_T1 + (int)(n_tokens - 1u), &a, sizeof(a), b, 5,
                       MTLSizeMake(f32_tgs + q8_tgs, 1, 1), MTLSizeMake(128, 1, 1), 0);
}

/* layer: own: Mistral 5 5/6-way joined Q8_0 GDP and MQA matvec dispatch */
int ds4_gpu_m5_join6_q8_mv(uint32_t count, ds4_gpu_tensor *const *outs,
                           const uint64_t *weight_offsets, const uint64_t *out_dims,
                           const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                           uint32_t n_tokens, uint32_t in_dim) {
    enum { JOIN6_MAX = 6 };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!outs || !weight_offsets || !out_dims || !x || !model_map ||
        count < 2u || count > JOIN6_MAX || n_tokens == 0u || n_tokens > 8u ||
        in_dim == 0u || (in_dim % 32u) != 0u || ds4_gpu_store_bf16_wanted() ||
        getenv("DS4_M5_NO_JOIN6") != NULL)
        return 0;
    if (n_tokens >= 2u) {
        if (g_rows_r8 || g_rows_r8_min_out != 0u ||
            !ds4_gpu_matmul_q8_0_rows_read_weights_once(n_tokens) ||
            ds4_gpu_env_u64("DS4_CORE_MV_JOIN4_ROWS", 1u, 0u, 1u) == 0)
            return 0;
    }
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n_tokens * in_dim * sizeof(float)) return 0;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        if (!xbuf) return 0;
        ds4_gpu_mv_dispatch dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        dispatch.nsg = n_tokens == 1u
            ? ds4_gpu_matvec_join_nsg(in_dim)
            : ds4_gpu_q8_0_mv_nsg_for_k(dispatch.nsg, in_dim);
        if (n_tokens >= 2u)
            dispatch.smem = 32u * (NSUInteger)dispatch.nr0 * (NSUInteger)n_tokens * sizeof(float);
        id<MTLBuffer> wbuf[JOIN6_MAX] = { nil, nil, nil, nil, nil, nil };
        id<MTLBuffer> obuf[JOIN6_MAX] = { nil, nil, nil, nil, nil, nil };
        uint64_t inner[JOIN6_MAX] = { 0, 0, 0, 0, 0, 0 };
        ds4_gpu_q8_0_matvec_args args[JOIN6_MAX];
        struct { uint32_t end[JOIN6_MAX]; uint32_t pad[2]; } join = { { 0, 0, 0, 0, 0, 0 }, { 0, 0 } };
        uint64_t groups = 0;
        const uint64_t row_bytes = ((uint64_t)in_dim / 32u) * 34u;
        for (uint32_t i = 0u; i < count; i++) {
            const uint64_t od = out_dims[i];
            if (!outs[i] || od == 0u || od > 65536u ||
                ds4_gpu_tensor_bytes(outs[i]) < (uint64_t)n_tokens * od * sizeof(float))
                return 0;
            if (n_tokens >= 2u && ds4_gpu_q8_rows_wins_at(n_tokens, in_dim, od)) return 0;
            const uint64_t weight_bytes = od * row_bytes;
            if (weight_offsets[i] > model_size || weight_bytes > model_size - weight_offsets[i]) return 0;
            obuf[i] = ds4_gpu_tensor_buffer(outs[i]);
            wbuf[i] = ds4_gpu_wrap_model_range(model_map, model_size, weight_offsets[i], weight_bytes, &inner[i]);
            if (!obuf[i] || !wbuf[i]) return 0;
            args[i] = ds4_gpu_make_q8_0_mv_args(in_dim, od);
            args[i].nb01 = row_bytes;
            args[i].nr0 = dispatch.nr0;
            groups += (od + (uint64_t)dispatch.nr0 - 1u) / (uint64_t)dispatch.nr0;
            join.end[i] = (uint32_t)groups;
        }
        for (uint32_t i = count; i < JOIN6_MAX; i++) join.end[i] = (uint32_t)groups;

        char fn[48];
        if (n_tokens == 1u) snprintf(fn, sizeof(fn), "kernel_m5_join6_q8_mv");
        else snprintf(fn, sizeof(fn), "kernel_m5_join6_q8_mv_tok%u", (unsigned)n_tokens);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, dispatch.nsg);
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&join length:sizeof(join) atIndex:0];
        for (uint32_t slot = 0u; slot < JOIN6_MAX; slot++) {
            const uint32_t i = slot < count ? slot : count - 1u;
            [enc setBytes:&args[i] length:sizeof(args[i]) atIndex:(NSUInteger)(1u + slot)];
        }
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:7];
        for (uint32_t slot = 0u; slot < JOIN6_MAX; slot++) {
            const uint32_t i = slot < count ? slot : count - 1u;
            [enc setBuffer:wbuf[i] offset:(NSUInteger)inner[i] atIndex:(NSUInteger)(8u + slot)];
            [enc setBuffer:obuf[i] offset:ds4_gpu_tensor_offset(outs[i]) atIndex:(NSUInteger)(14u + slot)];
        }
        [enc setThreadgroupMemoryLength:dispatch.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, fn) ? 1 : 0;
    }
}

/* layer: own: Mistral 5 Q8_0 matvec with fused clamped_relu2 epilogue dispatch */
int ds4_gpu_m5_q8_0_relu2_mv(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                             uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
                             const ds4_gpu_tensor *x, uint32_t n_tokens, float clamp_scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || n_tokens == 0u || n_tokens > 8u ||
        in_dim == 0u || (in_dim & 31u) != 0u || out_dim == 0u ||
        !isfinite(clamp_scale) || clamp_scale <= 0.0f ||
        ds4_gpu_store_bf16_wanted() || getenv("DS4_M5_NO_Q8_RELU2_FUSE") != NULL)
        return 0;
    if (n_tokens >= 2u) {
        if (g_rows_r8 || g_rows_r8_min_out != 0u ||
            !ds4_gpu_matmul_q8_0_rows_read_weights_once(n_tokens) ||
            ds4_gpu_q8_rows_wins_at(n_tokens, in_dim, out_dim))
            return 0;
        if (n_tokens >= 4u) {
            bool measured = false;
            const char form = ds4_gpu_q8_exact_rows_form(n_tokens, in_dim, out_dim, true, &measured);
            if (form != 't') return 0;
        }
    }
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n_tokens * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_tokens * out_dim * sizeof(float))
        return 0;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        if (!xbuf || !outbuf) return 0;
        const uint64_t row_bytes = ((uint64_t)in_dim / 32u) * 34u;
        const uint64_t weight_bytes = (uint64_t)out_dim * row_bytes;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
        uint64_t inner = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, weight_bytes, &inner);
        if (!wbuf) return 0;
        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        mv_args.nb01 = row_bytes;
        mv_args.ne11 = mv_args.ne1 = (int32_t)n_tokens;
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        mv_dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(mv_dispatch.nsg, in_dim, out_dim);
        mv_args.nr0 = mv_dispatch.nr0;
        if (n_tokens >= 2u)
            mv_dispatch.smem = 32u * (NSUInteger)mv_dispatch.nr0 * (NSUInteger)n_tokens * sizeof(float);
        const uint64_t total_elems = (uint64_t)n_tokens * out_dim;
        const uint32_t vec4 = ((total_elems & 3u) == 0u && (ds4_gpu_tensor_offset(out) & 15u) == 0u) ? 1u : 0u;
        struct { float scale; uint32_t vec4; uint32_t pad0; uint32_t pad1; } ra = { clamp_scale, vec4, 0u, 0u };
        char fn[48];
        if (n_tokens == 1u) snprintf(fn, sizeof(fn), "kernel_m5_q8_0_relu2_mv");
        else snprintf(fn, sizeof(fn), "kernel_m5_q8_0_relu2_mv_tok%u", (unsigned)n_tokens);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, mv_dispatch.nsg);
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBytes:&ra length:sizeof(ra) atIndex:1];
        [enc setBuffer:wbuf offset:(NSUInteger)inner atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:4];
        [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) / (NSUInteger)mv_dispatch.nr0,
                                              1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, fn) ? 1 : 0;
    }
}

/* layer: own: Mistral 5 host read of already-synchronized verify logits during overlapped predraft */
int ds4_gpu_m5_read_synced_tensor_unwaited(const ds4_gpu_tensor *tensor, uint64_t offset,
                                           void *data, uint64_t bytes) {
    if (!tensor || (!data && bytes != 0u) || ds4_gpu_held_refuses("a host read")) return 0;
    if (!ds4_gpu_tp_pending_block()) return 0;
    const DS4MetalTensor *obj = ds4_gpu_tensor_const_obj(tensor);
    if (offset > obj->_bytes || bytes > obj->_bytes - offset) return 0;
    if (bytes != 0u) {
        memcpy(data, ds4_gpu_tensor_host_bytes(obj) + offset, (size_t)bytes);
    }
    return 1;
}

struct ds4_metal_args_m5_layernorm {
    uint32_t n_tokens;
    uint32_t width;
    float eps;
    uint32_t pad0;
};

/* layer: own: Mistral 5 family kernel dispatch */
int ds4_gpu_m5_layernorm(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                         const void *model_map, uint64_t model_size,
                         uint64_t weight_offset, uint64_t bias_offset,
                         uint32_t n_tokens, uint32_t width, float eps) {
    struct ds4_metal_args_m5_layernorm a = { n_tokens, width, eps, 0u };
    ds4_core_bind b[4];
    if (!ds4_core_bind_tensor(&b[0], x, (uint64_t)n_tokens * width * sizeof(float), "m5 ln x") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, weight_offset,
                              (uint64_t)width * sizeof(float), "m5 ln weight") ||
        !ds4_core_bind_weight(&b[2], model_map, model_size, bias_offset,
                              (uint64_t)width * sizeof(float), "m5 ln bias") ||
        !ds4_core_bind_tensor(&b[3], out, (uint64_t)n_tokens * width * sizeof(float), "m5 ln out"))
        return 0;
    const bool vec4 = (width & 3u) == 0u && width <= 4096u &&
        ((b[0].off | b[1].off | b[2].off | b[3].off) & 15u) == 0u;
    a.pad0 = vec4 ? 1u : 0u;
    return m5_dispatch(M5_K_LAYERNORM, &a, sizeof(a), b, 4,
                       MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

struct ds4_metal_args_m5_moe_io {
    uint32_t n_rows;
    uint32_t dim;
    uint32_t pad0;
    uint32_t pad1;
};

// layer: own: Mistral 5 grouped MoE row gather/scatter dispatch
int ds4_gpu_m5_moe_gather(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *idx,
                          uint32_t n_rows, uint32_t dim) {
    struct ds4_metal_args_m5_moe_io a = { n_rows, dim, 0u, 0u };
    ds4_core_bind b[3];
    if (!ds4_core_bind_tensor(&b[0], x, (uint64_t)n_rows * dim * sizeof(float), "m5 moe gather src") ||
        !ds4_core_bind_tensor(&b[1], idx, (uint64_t)n_rows * sizeof(int32_t), "m5 moe gather idx") ||
        !ds4_core_bind_tensor(&b[2], out, (uint64_t)n_rows * dim * sizeof(float), "m5 moe gather dst"))
        return 0;
    const uint64_t n = (uint64_t)n_rows * dim;
    return m5_dispatch(M5_K_MOE_GATHER, &a, sizeof(a), b, 3,
                       MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

// layer: own: Mistral 5 grouped MoE row gather/scatter dispatch
int ds4_gpu_m5_moe_scatter(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, const ds4_gpu_tensor *idx,
                           uint32_t n_rows, uint32_t dim) {
    struct ds4_metal_args_m5_moe_io a = { n_rows, dim, 0u, 0u };
    ds4_core_bind b[3];
    if (!ds4_core_bind_tensor(&b[0], dst, ds4_gpu_tensor_bytes(dst), "m5 moe scatter dst") ||
        !ds4_core_bind_tensor(&b[1], src, (uint64_t)n_rows * dim * sizeof(float), "m5 moe scatter src") ||
        !ds4_core_bind_tensor(&b[2], idx, (uint64_t)n_rows * sizeof(int32_t), "m5 moe scatter idx"))
        return 0;
    const uint64_t n = (uint64_t)n_rows * dim;
    return m5_dispatch(M5_K_MOE_SCATTER, &a, sizeof(a), b, 3,
                       MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

/* layer: own: Mistral 5 MTP embed-hidden concat dispatch */
int ds4_gpu_m5_concat2(ds4_gpu_tensor *out, const ds4_gpu_tensor *x0, const ds4_gpu_tensor *x1,
                       uint32_t n_rows, uint32_t dim) {
    struct ds4_metal_args_m5_moe_io a = { n_rows, dim, 0u, 0u };
    ds4_core_bind b[3];
    if (!n_rows || !dim ||
        !ds4_core_bind_tensor(&b[0], x0, (uint64_t)n_rows * dim * sizeof(float), "m5 concat x0") ||
        !ds4_core_bind_tensor(&b[1], x1, (uint64_t)n_rows * dim * sizeof(float), "m5 concat x1") ||
        !ds4_core_bind_tensor(&b[2], out, (uint64_t)n_rows * 2u * dim * sizeof(float), "m5 concat out"))
        return 0;
    const uint64_t n = (uint64_t)n_rows * 2u * dim;
    return m5_dispatch(M5_K_CONCAT2, &a, sizeof(a), b, 3,
                       MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0);
}
