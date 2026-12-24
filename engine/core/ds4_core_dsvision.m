typedef struct {
    uint32_t width;
    uint32_t rows;
} core_dsvision_rows_args;

typedef struct {
    uint32_t rows;
    uint32_t grid_width;
} core_dsvision_qkv_args;

typedef struct {
    uint32_t grid_height;
    uint32_t grid_width;
    uint32_t output_rows;
} core_dsvision_align_args;

static int core_dsvision_dispatch_qkv(
        ds4_gpu_tensor       *q,
        ds4_gpu_tensor       *k,
        ds4_gpu_tensor       *v,
        const ds4_gpu_tensor *qkv,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              bias_offset,
        uint32_t              rows,
        uint32_t              grid_width) {
    uint64_t bias_inner = 0;
    id<MTLBuffer> bias = core_gpu_weight_buffer(
            model_map, model_size, bias_offset, 3072u * sizeof(uint16_t),
            &bias_inner, "DeepSeek vision QKV bias");
    id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_core_dsvision_qkv_rope");
    if (!bias || !pipeline) return 0;
    core_dsvision_qkv_args args = { rows, grid_width };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(qkv)
            offset:ds4_gpu_tensor_offset(qkv) atIndex:1];
    [enc setBuffer:bias offset:(NSUInteger)bias_inner atIndex:2];
    [enc setBuffer:ds4_gpu_tensor_buffer(q)
            offset:ds4_gpu_tensor_offset(q) atIndex:3];
    [enc setBuffer:ds4_gpu_tensor_buffer(k)
            offset:ds4_gpu_tensor_offset(k) atIndex:4];
    [enc setBuffer:ds4_gpu_tensor_buffer(v)
            offset:ds4_gpu_tensor_offset(v) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 16u, 1)
         threadsPerThreadgroup:MTLSizeMake(32u, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned,
                                          "DeepSeek vision QKV");
}

static int core_dsvision_dispatch_two_rows(
        const char           *kernel,
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t              width,
        uint32_t              rows,
        const char           *label) {
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(kernel);
    if (!pipeline) return 0;
    core_dsvision_rows_args args = { width, rows };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(out)
            offset:ds4_gpu_tensor_offset(out) atIndex:1];
    [enc setBuffer:ds4_gpu_tensor_buffer(x)
            offset:ds4_gpu_tensor_offset(x) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(width, rows, 1)
         threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)width, 256u), 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, label);
}

static int core_dsvision_dispatch_round(
        ds4_gpu_tensor *x,
        uint32_t width,
        uint32_t rows) {
    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_pipeline("kernel_core_dsvision_round_bf16");
    if (!pipeline) return 0;
    core_dsvision_rows_args args = { width, rows };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(x)
            offset:ds4_gpu_tensor_offset(x) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(width, rows, 1)
         threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)width, 256u), 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned,
                                          "DeepSeek vision BF16 round");
}

static int core_dsvision_dispatch_aligner_reorder(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t              grid_height,
        uint32_t              grid_width,
        uint32_t              output_rows) {
    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_pipeline("kernel_core_dsvision_aligner_reorder");
    if (!pipeline) return 0;
    core_dsvision_align_args args = {
        grid_height, grid_width, output_rows
    };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(x)
            offset:ds4_gpu_tensor_offset(x) atIndex:1];
    [enc setBuffer:ds4_gpu_tensor_buffer(out)
            offset:ds4_gpu_tensor_offset(out) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(9216u, output_rows, 1)
         threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned,
                                          "DeepSeek vision aligner reorder");
}

static int core_dsvision_dispatch_gelu_bias(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              bias_offset,
        uint32_t              rows,
        uint32_t              width) {
    uint64_t bias_inner = 0;
    id<MTLBuffer> bias = core_gpu_weight_buffer(
            model_map, model_size, bias_offset, (uint64_t)width * sizeof(uint16_t),
            &bias_inner, "DeepSeek vision aligner bias");
    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_pipeline("kernel_core_dsvision_gelu_bias");
    if (!bias || !pipeline) return 0;
    core_dsvision_rows_args args = { width, rows };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(x)
            offset:ds4_gpu_tensor_offset(x) atIndex:1];
    [enc setBuffer:bias offset:(NSUInteger)bias_inner atIndex:2];
    [enc setBuffer:ds4_gpu_tensor_buffer(out)
            offset:ds4_gpu_tensor_offset(out) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(width, rows, 1)
         threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned,
                                          "DeepSeek vision aligner GELU");
}

static int core_dsvision_debug_dump(
        const char           *stage,
        const ds4_gpu_tensor *tensor,
        uint64_t              values) {
    const char *prefix = getenv("DS4_DEEPSEEK4_VISION_DEBUG_PREFIX");
    if (!prefix || !prefix[0]) return 1;
    if (!stage || !tensor || values > SIZE_MAX / sizeof(float)) return 0;
    const bool resume = ds4_gpu_commands_active();
    if (resume && !ds4_gpu_end_commands()) return 0;
    float *data = malloc((size_t)values * sizeof(float));
    if (!data) return 0;
    int ok = ds4_gpu_tensor_read(
            tensor, 0, data, values * sizeof(float)) != 0;
    char path[PATH_MAX];
    int length = snprintf(path, sizeof(path), "%s.%s.f32", prefix, stage);
    if (ok && (length < 0 || (size_t)length >= sizeof(path))) ok = 0;
    FILE *fp = ok ? fopen(path, "wb") : NULL;
    if (ok && (!fp || fwrite(data, sizeof(float), (size_t)values, fp) != values))
        ok = 0;
    if (fp && fclose(fp) != 0) ok = 0;
    free(data);
    if (resume && !ds4_gpu_begin_commands()) ok = 0;
    return ok;
}

int ds4_gpu_core_dsvision_encode(
        float                              *out,
        const float                        *patches,
        uint32_t                            grid_h,
        uint32_t                            grid_w,
        const void                         *model_map,
        uint64_t                            model_size,
        const ds4_deepseek4_vision_weights *weights) {
    g_core_gpu_vision_scope++;
    const int ok = core_dsvision_encode_body(out, patches, grid_h, grid_w, model_map, model_size, weights);
    g_core_gpu_vision_scope--;
    return ok;
}

static int core_dsvision_encode_body(
        float                              *out,
        const float                        *patches,
        uint32_t                            grid_h,
        uint32_t                            grid_w,
        const void                         *model_map,
        uint64_t                            model_size,
        const ds4_deepseek4_vision_weights *weights) {
    if (ds4_gpu_commands_active()) return 0;
    if (!out || !patches || !model_map || !weights || grid_h == 0u ||
        grid_w == 0u || grid_h > UINT32_MAX / grid_w) {
        fprintf(stderr, "ds4: invalid DeepSeek vision encoder input\n");
        return 0;
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t projection = weights->projection_dim ? weights->projection_dim : 4096u;
    if (projection != 4096u && projection != 5120u) return 0;
    const uint32_t rows = grid_h * grid_w;
    const uint32_t aligned_rows =
        ((grid_h + 2u) / 3u) * ((grid_w + 2u) / 3u);
    const uint64_t row1024 = (uint64_t)rows * 1024u;
    const uint64_t row2816 = (uint64_t)rows * 2816u;
    const uint64_t row3072 = (uint64_t)rows * 3072u;
    const uint64_t row5632 = (uint64_t)rows * 5632u;
    const uint64_t aligned_projection = (uint64_t)aligned_rows * projection;
    const uint64_t aligned9216 = (uint64_t)aligned_rows * 9216u;
    if (row5632 > SIZE_MAX / sizeof(float) ||
        aligned9216 > SIZE_MAX / sizeof(float)) return 0;

    ds4_gpu_tensor *patch = NULL, *a = NULL, *b = NULL, *qkv = NULL;
    ds4_gpu_tensor *q = NULL, *k = NULL, *v = NULL, *attn = NULL;
    ds4_gpu_tensor *mlp_w1 = NULL, *mlp_mid = NULL;
    ds4_gpu_tensor *align_in = NULL, *align_a = NULL, *align_b = NULL;
    int ok = 0;
#define DEEPSEEK4_VISION_ALLOC(name_, count_) do { \
        name_ = ds4_gpu_tensor_alloc((count_) * sizeof(float)); \
        if (!(name_)) goto cleanup; \
    } while (0)
    DEEPSEEK4_VISION_ALLOC(patch, (uint64_t)rows * 588u);
    DEEPSEEK4_VISION_ALLOC(a, row1024);
    DEEPSEEK4_VISION_ALLOC(b, row1024);
    DEEPSEEK4_VISION_ALLOC(qkv, row3072);
    DEEPSEEK4_VISION_ALLOC(q, row1024);
    DEEPSEEK4_VISION_ALLOC(k, row1024);
    DEEPSEEK4_VISION_ALLOC(v, row1024);
    DEEPSEEK4_VISION_ALLOC(attn, row1024);
    DEEPSEEK4_VISION_ALLOC(mlp_w1, row5632);
    DEEPSEEK4_VISION_ALLOC(mlp_mid, row2816);
    DEEPSEEK4_VISION_ALLOC(align_in, aligned9216);
    DEEPSEEK4_VISION_ALLOC(align_a, aligned_projection);
    DEEPSEEK4_VISION_ALLOC(align_b, aligned_projection);
#undef DEEPSEEK4_VISION_ALLOC
    if (!ds4_gpu_tensor_write(patch, 0, patches,
                              (uint64_t)rows * 588u * sizeof(float)) ||
        !ds4_gpu_begin_commands()) goto cleanup;
    ok = projection != 5120u || core_dsvision_dispatch_round(patch, 588u, rows);
    if (ok) ok = ds4_gpu_core_matmul_bf16(
            a, model_map, model_size, weights->patch_weight,
            588u, 1024u, patch, rows);
    if (ok) ok = core_vision_dispatch_bias(
            "kernel_core_vision_add_bias", a, NULL,
            model_map, model_size, weights->patch_bias,
            1024u, rows, "DeepSeek vision patch bias");
    if (ok) ok = core_dsvision_dispatch_round(a, 1024u, rows);
    if (ok) ok = core_dsvision_debug_dump(
            "patch_embed", a, row1024);

    ds4_gpu_tensor *cur = a;
    ds4_gpu_tensor *tmp = b;
    for (uint32_t il = 0; ok && il < DS4_DEEPSEEK4_VISION_LAYERS; il++) {
        const ds4_deepseek4_vision_layer_weights *w = &weights->layer[il];
        ok = core_vision_dispatch_rows(
                "kernel_core_vision_rms_bf16", tmp, cur,
                model_map, model_size, w->norm1,
                1024u, rows, 1.0e-6f, "DeepSeek vision norm1");
        if (ok) ok = core_dsvision_dispatch_round(tmp, 1024u, rows);
        if (ok && il == 0u) ok = core_dsvision_debug_dump(
                "block0_norm1", tmp, row1024);
        if (ok) ok = ds4_gpu_core_matmul_bf16(
                qkv, model_map, model_size, w->qkv_weight,
                1024u, 3072u, tmp, rows);
        if (ok && il == 0u) ok = core_dsvision_debug_dump(
                "block0_qkv", qkv, row3072);
        if (ok) ok = core_dsvision_dispatch_qkv(
                q, k, v, qkv, model_map, model_size,
                w->qkv_bias, rows, grid_w);
        if (ok && il == 0u) ok = core_dsvision_debug_dump(
                "block0_q", q, row1024);
        if (ok && il == 0u) ok = core_dsvision_debug_dump(
                "block0_k", k, row1024);
        if (ok && il == 0u) ok = core_dsvision_debug_dump(
                "block0_v", v, row1024);
        if (ok) ok = core_vision_dispatch_attention(attn, q, k, v, rows);
        if (ok) ok = core_dsvision_dispatch_round(attn, 1024u, rows);
        if (ok && il == 0u) ok = core_dsvision_debug_dump(
                "block0_attention", attn, row1024);
        if (ok) ok = ds4_gpu_core_matmul_bf16(
                tmp, model_map, model_size, w->attn_proj_weight,
                1024u, 1024u, attn, rows);
        if (ok) ok = core_vision_dispatch_bias(
                projection == 5120u ? "kernel_core_dsvision41_bias_residual" :
                                      "kernel_core_vision_bias_residual", tmp, cur,
                model_map, model_size, w->attn_proj_bias,
                1024u, rows, "DeepSeek vision attention bias");
        if (ok) ok = core_dsvision_dispatch_round(tmp, 1024u, rows);
        if (ok && il == 0u) ok = core_dsvision_debug_dump(
                "block0_attn_residual", tmp, row1024);
        ds4_gpu_tensor *swap = cur; cur = tmp; tmp = swap;

        if (ok) ok = core_vision_dispatch_rows(
                "kernel_core_vision_rms_bf16", tmp, cur,
                model_map, model_size, w->norm2,
                1024u, rows, 1.0e-6f, "DeepSeek vision norm2");
        if (ok) ok = core_dsvision_dispatch_round(tmp, 1024u, rows);
        if (ok && il == 0u) ok = core_dsvision_debug_dump(
                "block0_norm2", tmp, row1024);
        if (ok) ok = ds4_gpu_core_matmul_bf16(
                mlp_w1, model_map, model_size, w->mlp_w1,
                1024u, 5632u, tmp, rows);
        if (ok) ok = core_dsvision_dispatch_round(mlp_w1, 5632u, rows);
        if (ok && il == 0u) ok = core_dsvision_debug_dump(
                "block0_mlp_w1", mlp_w1, row5632);
        if (ok) ok = core_dsvision_dispatch_two_rows(
                projection == 5120u ? "kernel_core_dsvision41_swiglu_split" :
                                      "kernel_core_dsvision_swiglu_split",
                mlp_w1, mlp_mid, 2816u, rows,
                "DeepSeek vision SwiGLU");
        if (ok && il == 0u) ok = core_dsvision_debug_dump(
                "block0_mlp_mid", mlp_mid, row2816);
        if (ok) ok = ds4_gpu_core_matmul_bf16(
                tmp, model_map, model_size, w->mlp_w2,
                2816u, 1024u, mlp_mid, rows);
        if (ok) ok = core_dsvision_dispatch_round(tmp, 1024u, rows);
        if (ok) ok = core_dsvision_dispatch_two_rows(
                "kernel_core_dsvision_add_residual",
                tmp, cur, 1024u, rows,
                "DeepSeek vision MLP residual");
        swap = cur; cur = tmp; tmp = swap;
        if (ok && (il == 0u || il == 15u || il == 31u)) {
            char stage[24];
            snprintf(stage, sizeof(stage), "block%u", il);
            ok = core_dsvision_debug_dump(stage, cur, row1024);
        }
    }
    if (ok) ok = core_vision_dispatch_rows(
            "kernel_core_vision_rms_bf16", tmp, cur,
            model_map, model_size, weights->post_norm,
            1024u, rows, 1.0e-6f, "DeepSeek vision final norm");
    if (ok) ok = core_dsvision_dispatch_round(tmp, 1024u, rows);
    if (ok) ok = core_dsvision_debug_dump(
            "vision_norm", tmp, row1024);
    if (ok) ok = core_dsvision_dispatch_aligner_reorder(
            align_in, tmp, grid_h, grid_w, aligned_rows);
    if (ok) ok = ds4_gpu_core_matmul_bf16(
            align_a, model_map, model_size, weights->aligner_w1,
            9216u, projection, align_in, aligned_rows);
    if (ok) ok = core_dsvision_dispatch_gelu_bias(
            align_b, align_a, model_map, model_size,
            weights->aligner_w1_bias, aligned_rows, projection);
    if (ok) ok = ds4_gpu_core_matmul_bf16(
            align_a, model_map, model_size, weights->aligner_w2,
            projection, projection, align_b, aligned_rows);
    if (ok) ok = core_vision_dispatch_bias(
            "kernel_core_vision_add_bias", align_a, NULL,
            model_map, model_size, weights->aligner_w2_bias,
            projection, aligned_rows, "DeepSeek vision aligner output bias");
    if (ok) ok = core_dsvision_dispatch_round(
            align_a, projection, aligned_rows);
    if (ok) ok = core_dsvision_debug_dump(
            "aligned", align_a, aligned_projection);
    if (ok) ok = ds4_gpu_end_commands();
    else (void)ds4_gpu_end_commands();
    if (ok) ok = ds4_gpu_tensor_read(
            align_a, 0, out, aligned_projection * sizeof(float));

cleanup:
    ds4_gpu_tensor_free(align_b);
    ds4_gpu_tensor_free(align_a);
    ds4_gpu_tensor_free(align_in);
    ds4_gpu_tensor_free(mlp_mid);
    ds4_gpu_tensor_free(mlp_w1);
    ds4_gpu_tensor_free(attn);
    ds4_gpu_tensor_free(v);
    ds4_gpu_tensor_free(k);
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(qkv);
    ds4_gpu_tensor_free(b);
    ds4_gpu_tensor_free(a);
    ds4_gpu_tensor_free(patch);
    return ok;
}
