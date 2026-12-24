// layer: own: HY4-Flash's head mixes the four streams through one sigmoid gate, not the block's two
int ds4_gpu_hy4_hc_out_tensor(ds4_gpu_tensor *gate,
                              const ds4_gpu_tensor *mix,
                              const void *model_map, uint64_t model_size,
                              uint64_t scale_offset, uint64_t base_offset,
                              uint32_t n_embd, uint32_t n_hc, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!gate || !mix || !model_map || !rows || !n_embd || !n_hc) return 0;
    const uint64_t scale_bytes = sizeof(float);
    const uint64_t base_bytes = (uint64_t)n_hc * sizeof(float);
    if (scale_offset > model_size || scale_bytes > model_size - scale_offset ||
        base_offset > model_size || base_bytes > model_size - base_offset) return 0;
    uint64_t scale_inner = 0, base_inner = 0;
    id<MTLBuffer> scale = ds4_gpu_wrap_model_range(model_map, model_size, scale_offset,
                                                   scale_bytes, &scale_inner);
    id<MTLBuffer> base = ds4_gpu_wrap_model_range(model_map, model_size, base_offset,
                                                  base_bytes, &base_inner);
    if (!scale || !base) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_hc_out");
        if (!pipeline) return 0;
        const struct { uint32_t rows, n_embd, n_hc; float eps; } args = {
            rows, n_embd, n_hc, 1e-6f,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(mix) offset:ds4_gpu_tensor_offset(mix) atIndex:1];
        [enc setBuffer:scale offset:scale_inner atIndex:2];
        [enc setBuffer:base offset:base_inner atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:ds4_gpu_tensor_offset(gate) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((rows * n_hc + 63u) / 64u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 hyper-connection out");
    }
}

// layer: own: HY4-Flash's hyper-connection gates are two sigmoid pre and post gates, not a Sinkhorn split
int ds4_gpu_hy4_hc_pre_tensor(ds4_gpu_tensor *split,
                              const ds4_gpu_tensor *mix,
                              const void *model_map, uint64_t model_size,
                              uint64_t scale_offset, uint64_t base_offset,
                              uint32_t n_embd, uint32_t n_hc, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!split || !mix || !model_map || !rows || !n_embd || !n_hc) return 0;
    const uint64_t scale_bytes = (uint64_t)n_hc * sizeof(float);
    const uint64_t base_bytes = (uint64_t)2u * n_hc * sizeof(float);
    if (scale_offset > model_size || scale_bytes > model_size - scale_offset ||
        base_offset > model_size || base_bytes > model_size - base_offset) return 0;
    uint64_t scale_inner = 0, base_inner = 0;
    id<MTLBuffer> scale = ds4_gpu_wrap_model_range(model_map, model_size, scale_offset,
                                                   scale_bytes, &scale_inner);
    id<MTLBuffer> base = ds4_gpu_wrap_model_range(model_map, model_size, base_offset,
                                                  base_bytes, &base_inner);
    if (!scale || !base) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_hc_pre");
        if (!pipeline) return 0;
        const struct { uint32_t rows, n_embd, n_hc; float eps; } args = {
            rows, n_embd, n_hc, 1e-6f,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(mix) offset:ds4_gpu_tensor_offset(mix) atIndex:1];
        [enc setBuffer:scale offset:scale_inner atIndex:2];
        [enc setBuffer:base offset:base_inner atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(split) offset:ds4_gpu_tensor_offset(split) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((rows * n_hc + 63u) / 64u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 hyper-connection pre");
    }
}

// layer: own: HY4-Flash's block write scales each of the four streams by its post gate
int ds4_gpu_hy4_hc_post_tensor(ds4_gpu_tensor *hc,
                               const ds4_gpu_tensor *value,
                               const ds4_gpu_tensor *split,
                               const ds4_gpu_tensor *fn,
                               const ds4_gpu_tensor *scale,
                               const ds4_gpu_tensor *base,
                               uint32_t n_embd, uint32_t n_hc, uint32_t rows) {
    (void)fn; (void)scale; (void)base;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!hc || !value || !split || !rows || !n_embd || !n_hc) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_hc_post");
        if (!pipeline) return 0;
        const struct { uint32_t rows, n_embd, n_hc; float eps; } args = {
            rows, n_embd, n_hc, 1e-6f,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(value) offset:ds4_gpu_tensor_offset(value) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(split) offset:ds4_gpu_tensor_offset(split) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(hc) offset:ds4_gpu_tensor_offset(hc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((rows * n_embd + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 hyper-connection post");
    }
}

static int hy4_hc_norm_encode(const char *kernel, const char *label, const ds4_gpu_tensor *const in[2],
                              ds4_gpu_tensor *const out[2], const void *model_map, uint64_t model_size,
                              uint64_t weight_offset, uint32_t n_embd, uint32_t n_hc, uint32_t rows, float eps,
                              bool weight_third, const ds4_gpu_tensor *extra) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!in[0] || !in[1] || !out[0] || !out[1] || !rows || !n_embd || (n_embd & 3u) || !n_hc ||
        ds4_gpu_tensor_is_stream_bf16(in[0]) || ds4_gpu_tensor_is_stream_bf16(out[1])) return 0;
    const uint64_t w_bytes = (uint64_t)n_embd * sizeof(float);
    if (weight_offset > model_size || w_bytes > model_size - weight_offset) return 0;
    uint64_t w_inner = 0;
    id<MTLBuffer> w = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, w_bytes, &w_inner);
    if (!w) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(kernel);
        if (!pipeline) return 0;
        const struct { uint32_t rows, n_embd, n_hc; int32_t n; float eps; } args = {
            rows, n_embd, n_hc, (int32_t)n_embd, eps,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        const NSUInteger wi = weight_third ? 3u : 2u, ii = weight_third ? 2u : 3u;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(in[0]) offset:ds4_gpu_tensor_offset(in[0]) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(in[1]) offset:ds4_gpu_tensor_offset(in[1]) atIndex:ii];
        [enc setBuffer:w offset:(NSUInteger)w_inner atIndex:wi];
        [enc setBuffer:ds4_gpu_tensor_buffer(out[0]) offset:ds4_gpu_tensor_offset(out[0]) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(out[1]) offset:ds4_gpu_tensor_offset(out[1]) atIndex:5];
        if (extra) [enc setBuffer:ds4_gpu_tensor_buffer(extra) offset:ds4_gpu_tensor_offset(extra) atIndex:6];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(n_embd), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, label);
    }
}

// layer: own: HY4-Flash reads its four streams through the pre gates straight into the block's norm
int ds4_gpu_hy4_hc_read_norm_tensor(ds4_gpu_tensor *pre, ds4_gpu_tensor *normed, const ds4_gpu_tensor *hc,
                                    const ds4_gpu_tensor *split, const void *model_map, uint64_t model_size,
                                    uint64_t weight_offset, uint32_t n_embd, uint32_t n_hc, uint32_t rows,
                                    float eps) {
    const ds4_gpu_tensor *const in[2] = { hc, split };
    ds4_gpu_tensor *const out[2] = { pre, normed };
    return hy4_hc_norm_encode("kernel_hy4_hc_read_norm", "HY4 hyper-connection read and norm", in, out,
                              model_map, model_size, weight_offset, n_embd, n_hc, rows, eps, true, NULL);
}

static int hy4_hc_pre_read_encode(ds4_gpu_tensor *split, ds4_gpu_tensor *pre, ds4_gpu_tensor *normed,
                                  ds4_gpu_tensor *part, const ds4_gpu_tensor *hc, const void *model_map,
                                  uint64_t model_size, uint64_t fn_offset, uint64_t scale_offset,
                                  uint64_t base_offset, uint64_t norm_offset, uint32_t n_embd, uint32_t n_hc,
                                  uint32_t rows, float rms_eps, bool mixed) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!split || !pre || !normed || !part || !hc || !model_map || !rows || !n_embd || (n_embd & 3u) ||
        n_hc != 4u || ds4_gpu_tensor_is_stream_bf16(hc) || ds4_gpu_tensor_is_stream_bf16(normed) ||
        n_hc * n_embd > 64u * 256u) return 0;
    const uint32_t n = n_hc * n_embd, width = 256u, slices = (n + width - 1u) / width;
    const uint64_t fn_bytes = (uint64_t)2u * n_hc * n * sizeof(float), w_bytes = (uint64_t)n_embd * sizeof(float);
    const uint64_t scale_bytes = 2u * sizeof(float), base_bytes = (uint64_t)2u * n_hc * sizeof(float);
    if (fn_offset > model_size || fn_bytes > model_size - fn_offset ||
        scale_offset > model_size || scale_bytes > model_size - scale_offset ||
        base_offset > model_size || base_bytes > model_size - base_offset ||
        norm_offset > model_size || w_bytes > model_size - norm_offset ||
        ds4_gpu_tensor_bytes(part) < (uint64_t)rows * slices * 9u * sizeof(float)) return 0;
    uint64_t fn_inner = 0, scale_inner = 0, base_inner = 0, w_inner = 0;
    id<MTLBuffer> fn = ds4_gpu_wrap_model_range(model_map, model_size, fn_offset, fn_bytes, &fn_inner);
    id<MTLBuffer> scale = ds4_gpu_wrap_model_range(model_map, model_size, scale_offset, scale_bytes, &scale_inner);
    id<MTLBuffer> base = ds4_gpu_wrap_model_range(model_map, model_size, base_offset, base_bytes, &base_inner);
    id<MTLBuffer> w = ds4_gpu_wrap_model_range(model_map, model_size, norm_offset, w_bytes, &w_inner);
    if (!fn || !scale || !base || !w) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> mix = ds4_gpu_get_pipeline("kernel_hy4_hc_mix_part");
        id<MTLComputePipelineState> read = ds4_gpu_get_pipeline("kernel_hy4_hc_pre_read");
        if (!mix || !read) return 0;
        const struct { uint32_t rows, n, slices, width; } margs = { rows, n, slices, width };
        const struct { uint32_t rows, n_embd, slices; float rms_eps, gate_eps; } rargs = {
            rows, n_embd, slices, rms_eps, 1e-6f,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        if (!mixed) {
            [enc setComputePipelineState:mix];
            [enc setBytes:&margs length:sizeof(margs) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(hc) offset:ds4_gpu_tensor_offset(hc) atIndex:1];
            [enc setBuffer:fn offset:(NSUInteger)fn_inner atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(part) offset:ds4_gpu_tensor_offset(part) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(slices, rows, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
        }
        [enc setComputePipelineState:read];
        [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(hc) offset:ds4_gpu_tensor_offset(hc) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(part) offset:ds4_gpu_tensor_offset(part) atIndex:2];
        [enc setBuffer:scale offset:(NSUInteger)scale_inner atIndex:3];
        [enc setBuffer:base offset:(NSUInteger)base_inner atIndex:4];
        [enc setBuffer:w offset:(NSUInteger)w_inner atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(split) offset:ds4_gpu_tensor_offset(split) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(pre) offset:ds4_gpu_tensor_offset(pre) atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(normed) offset:ds4_gpu_tensor_offset(normed) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(n_embd), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 hyper-connection mix, gates and read");
    }
}

// layer: own: HY4-Flash mixes, gates and reads its four streams into the block's norm in two dispatches instead of four
int ds4_gpu_hy4_hc_pre_read_tensor(ds4_gpu_tensor *split, ds4_gpu_tensor *pre, ds4_gpu_tensor *normed,
                                   ds4_gpu_tensor *part, const ds4_gpu_tensor *hc, const void *model_map,
                                   uint64_t model_size, uint64_t fn_offset, uint64_t scale_offset,
                                   uint64_t base_offset, uint64_t norm_offset, uint32_t n_embd, uint32_t n_hc,
                                   uint32_t rows, float rms_eps) {
    return hy4_hc_pre_read_encode(split, pre, normed, part, hc, model_map, model_size, fn_offset, scale_offset,
                                  base_offset, norm_offset, n_embd, n_hc, rows, rms_eps, false);
}

// layer: own: HY4-Flash gates and reads its four streams from the mix the previous block's post already summed
int ds4_gpu_hy4_hc_read_mixed_tensor(ds4_gpu_tensor *split, ds4_gpu_tensor *pre, ds4_gpu_tensor *normed,
                                     const ds4_gpu_tensor *part, const ds4_gpu_tensor *hc, const void *model_map,
                                     uint64_t model_size, uint64_t fn_offset, uint64_t scale_offset,
                                     uint64_t base_offset, uint64_t norm_offset, uint32_t n_embd, uint32_t n_hc,
                                     uint32_t rows, float rms_eps) {
    return hy4_hc_pre_read_encode(split, pre, normed, (ds4_gpu_tensor *)part, hc, model_map, model_size, fn_offset,
                                  scale_offset, base_offset, norm_offset, n_embd, n_hc, rows, rms_eps, true);
}

// layer: own: HY4-Flash norms the block's output straight into its four streams through the post gates
int ds4_gpu_hy4_norm_hc_post_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *normed, const ds4_gpu_tensor *value,
                                    const ds4_gpu_tensor *value2, const ds4_gpu_tensor *split,
                                    const void *model_map, uint64_t model_size, uint64_t weight_offset,
                                    uint32_t n_embd, uint32_t n_hc, uint32_t rows, float eps) {
    const ds4_gpu_tensor *const in[2] = { value, split };
    ds4_gpu_tensor *const out[2] = { normed, hc };
    if (value2 && ds4_gpu_tensor_is_stream_bf16(value2)) return 0;
    return hy4_hc_norm_encode(value2 ? "kernel_hy4_norm_hc_post_add" : "kernel_hy4_norm_hc_post",
                              value2 ? "HY4 add, norm and hyper-connection post" : "HY4 norm and hyper-connection post",
                              in, out, model_map, model_size, weight_offset, n_embd, n_hc, rows, eps, false, value2);
}

static bool hy4_seam_rows_enabled(void) {
    const char *e = getenv("DS4_HY4_SEAM_ROWS");
    return !(e && !strcmp(e, "0"));
}

// layer: own: HY4-Flash norms the block's output into its four streams and sums the next block's stream mix from them on the mix's grid
int ds4_gpu_hy4_norm_hc_post_mix_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *normed, ds4_gpu_tensor *part,
                                        const ds4_gpu_tensor *value, const ds4_gpu_tensor *value2,
                                        const ds4_gpu_tensor *split, const void *model_map, uint64_t model_size,
                                        uint64_t weight_offset, uint64_t fn_offset, uint32_t n_embd, uint32_t n_hc,
                                        uint32_t rows, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t n = n_hc * n_embd, width = 256u, slices = n_embd ? (n + width - 1u) / width : 0u;
    const NSUInteger nth = ds4_gpu_rms_norm_threads(n_embd);
    if (!hc || !normed || !part || !value || !split || !model_map || !rows || !n_embd || (n_embd & 3u) ||
        n_hc != 4u || n_embd % width || nth < width || slices > 64u ||
        ds4_gpu_tensor_is_stream_bf16(value) || ds4_gpu_tensor_is_stream_bf16(hc) ||
        (value2 && ds4_gpu_tensor_is_stream_bf16(value2)) ||
        ds4_gpu_tensor_bytes(part) < (uint64_t)rows * slices * 9u * sizeof(float)) return 0;
    const uint64_t fn_bytes = (uint64_t)2u * n_hc * n * sizeof(float), w_bytes = (uint64_t)n_embd * sizeof(float);
    if (fn_offset > model_size || fn_bytes > model_size - fn_offset ||
        weight_offset > model_size || w_bytes > model_size - weight_offset) return 0;
    uint64_t fn_inner = 0, w_inner = 0;
    id<MTLBuffer> fn = ds4_gpu_wrap_model_range(model_map, model_size, fn_offset, fn_bytes, &fn_inner);
    id<MTLBuffer> w = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, w_bytes, &w_inner);
    if (!fn || !w) return 0;
    @autoreleasepool {
        const bool share_rows = rows >= 2u && rows <= 16u && nth == 1024u && hy4_seam_rows_enabled();
        id<MTLComputePipelineState> pipeline = share_rows
            ? ds4_gpu_get_pipeline(value2 ? "kernel_hy4_norm_hc_post_add_mix_rows" : "kernel_hy4_norm_hc_post_mix_rows")
            : nil;
        const bool use_rows = pipeline && [pipeline maxTotalThreadsPerThreadgroup] >= nth;
        if (!use_rows)
            pipeline = ds4_gpu_get_pipeline(value2 ? "kernel_hy4_norm_hc_post_add_mix" : "kernel_hy4_norm_hc_post_mix");
        if (!pipeline || [pipeline maxTotalThreadsPerThreadgroup] < nth) return 0;
        const struct { uint32_t rows, n_embd, n_hc; int32_t n; float eps; uint32_t slices, width; } args = {
            rows, n_embd, n_hc, (int32_t)n_embd, eps, slices, width,
        };
        const ds4_gpu_tensor *second = value2 ? value2 : value;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(value) offset:ds4_gpu_tensor_offset(value) atIndex:1];
        [enc setBuffer:w offset:(NSUInteger)w_inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(split) offset:ds4_gpu_tensor_offset(split) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(normed) offset:ds4_gpu_tensor_offset(normed) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(hc) offset:ds4_gpu_tensor_offset(hc) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(second) offset:ds4_gpu_tensor_offset(second) atIndex:6];
        [enc setBuffer:fn offset:(NSUInteger)fn_inner atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(part) offset:ds4_gpu_tensor_offset(part) atIndex:8];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(slices, use_rows ? 1u : rows, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, value2 ? "HY4 add, norm, hyper-connection post and mix"
                                                               : "HY4 norm, hyper-connection post and mix");
    }
}

// layer: own: HY4-Flash runs its post with the next block's stream mix only where both kernels take the post's thread count
int ds4_gpu_hy4_norm_hc_post_mix_available(uint32_t n_embd) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const NSUInteger nth = ds4_gpu_rms_norm_threads(n_embd);
    id<MTLComputePipelineState> post = ds4_gpu_get_pipeline("kernel_hy4_norm_hc_post_mix");
    id<MTLComputePipelineState> add = ds4_gpu_get_pipeline("kernel_hy4_norm_hc_post_add_mix");
    return post && add && n_embd && !(n_embd % 256u) && nth >= 256u && [post maxTotalThreadsPerThreadgroup] >= nth &&
           [add maxTotalThreadsPerThreadgroup] >= nth;
}

enum { HY4_SEAM_ROWS = 4096u };

static id<MTLBuffer> g_hy4_seam_ctl;

// layer: own: HY4-Flash's post counts its row's slices in and the last one reads the four streams for the next block, so the read needs no dispatch of its own
int ds4_gpu_hy4_norm_hc_post_mix_read_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *normed, ds4_gpu_tensor *part,
                                             const ds4_gpu_tensor *value, const ds4_gpu_tensor *value2,
                                             ds4_gpu_tensor *split, ds4_gpu_tensor *pre, const void *model_map,
                                             uint64_t model_size, uint64_t weight_offset, uint64_t fn_offset,
                                             uint64_t scale_offset, uint64_t base_offset, uint64_t norm_offset,
                                             uint32_t n_embd, uint32_t n_hc, uint32_t rows, float eps,
                                             float read_eps, bool *rode) {
    if (!rode) return 0;
    *rode = false;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t n = n_hc * n_embd, width = 256u, slices = n_embd ? (n + width - 1u) / width : 0u;
    const NSUInteger nth = ds4_gpu_rms_norm_threads(n_embd);
    const uint64_t w_bytes = (uint64_t)n_embd * sizeof(float);
    const bool fits = pre && rows <= HY4_SEAM_ROWS && !g_batch_encoder_concurrent && !g_verify_conc &&
                      scale_offset <= model_size && 2u * sizeof(float) <= model_size - scale_offset &&
                      base_offset <= model_size && (uint64_t)2u * n_hc * sizeof(float) <= model_size - base_offset &&
                      norm_offset <= model_size && w_bytes <= model_size - norm_offset &&
                      ds4_gpu_tensor_bytes(pre) >= (uint64_t)rows * n_embd * sizeof(float) &&
                      ds4_gpu_tensor_bytes(split) >= (uint64_t)rows * 2u * n_hc * sizeof(float) &&
                      ds4_gpu_tensor_bytes(normed) >= (uint64_t)rows * n_embd * sizeof(float);
    id<MTLComputePipelineState> pipeline = fits ? ds4_gpu_get_pipeline(value2 ? "kernel_hy4_norm_hc_post_add_mix_read"
                                                                              : "kernel_hy4_norm_hc_post_mix_read")
                                                : nil;
    if (!pipeline || [pipeline maxTotalThreadsPerThreadgroup] < nth)
        return ds4_gpu_hy4_norm_hc_post_mix_tensor(hc, normed, part, value, value2, split, model_map, model_size,
                                                   weight_offset, fn_offset, n_embd, n_hc, rows, eps);
    if (!hc || !normed || !part || !value || !split || !model_map || !rows || !n_embd || (n_embd & 3u) ||
        n_hc != 4u || n_embd % width || nth < width || slices > 64u ||
        ds4_gpu_tensor_is_stream_bf16(value) || ds4_gpu_tensor_is_stream_bf16(hc) ||
        (value2 && ds4_gpu_tensor_is_stream_bf16(value2)) ||
        ds4_gpu_tensor_bytes(part) < (uint64_t)rows * slices * 9u * sizeof(float)) return 0;
    const uint64_t fn_bytes = (uint64_t)2u * n_hc * n * sizeof(float);
    if (fn_offset > model_size || fn_bytes > model_size - fn_offset ||
        weight_offset > model_size || w_bytes > model_size - weight_offset) return 0;
    uint64_t fn_inner = 0, w_inner = 0, s_inner = 0, b_inner = 0, rw_inner = 0;
    id<MTLBuffer> fn = ds4_gpu_wrap_model_range(model_map, model_size, fn_offset, fn_bytes, &fn_inner);
    id<MTLBuffer> w = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, w_bytes, &w_inner);
    id<MTLBuffer> scale = ds4_gpu_wrap_model_range(model_map, model_size, scale_offset, 2u * sizeof(float), &s_inner);
    id<MTLBuffer> base = ds4_gpu_wrap_model_range(model_map, model_size, base_offset,
                                                  (uint64_t)2u * n_hc * sizeof(float), &b_inner);
    id<MTLBuffer> rw = ds4_gpu_wrap_model_range(model_map, model_size, norm_offset, w_bytes, &rw_inner);
    if (!fn || !w || !scale || !base || !rw) return 0;
    @autoreleasepool {
        const struct { uint32_t rows, n_embd, n_hc; int32_t n; float eps; uint32_t slices, width; } args = {
            rows, n_embd, n_hc, (int32_t)n_embd, eps, slices, width,
        };
        const struct { uint32_t rows, n_embd, slices; float rms_eps, gate_eps; } rargs = {
            rows, n_embd, slices, read_eps, 1e-6f,
        };
        const ds4_gpu_tensor *second = value2 ? value2 : value;
        id<MTLComputePipelineState> mix_rows = rows >= 2u && rows <= 16u && nth == 1024u && hy4_seam_rows_enabled()
            ? ds4_gpu_get_pipeline(value2 ? "kernel_hy4_norm_hc_post_add_mix_rows" : "kernel_hy4_norm_hc_post_mix_rows")
            : nil;
        id<MTLComputePipelineState> pre_read = mix_rows ? ds4_gpu_get_pipeline("kernel_hy4_hc_pre_read") : nil;
        if (mix_rows && pre_read && [mix_rows maxTotalThreadsPerThreadgroup] >= nth &&
            [pre_read maxTotalThreadsPerThreadgroup] >= nth) {
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
            if (!enc) return 0;
            [enc setComputePipelineState:mix_rows];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(value) offset:ds4_gpu_tensor_offset(value) atIndex:1];
            [enc setBuffer:w offset:(NSUInteger)w_inner atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(split) offset:ds4_gpu_tensor_offset(split) atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(normed) offset:ds4_gpu_tensor_offset(normed) atIndex:4];
            [enc setBuffer:ds4_gpu_tensor_buffer(hc) offset:ds4_gpu_tensor_offset(hc) atIndex:5];
            [enc setBuffer:ds4_gpu_tensor_buffer(second) offset:ds4_gpu_tensor_offset(second) atIndex:6];
            [enc setBuffer:fn offset:(NSUInteger)fn_inner atIndex:7];
            [enc setBuffer:ds4_gpu_tensor_buffer(part) offset:ds4_gpu_tensor_offset(part) atIndex:8];
            [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(slices, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:pre_read];
            [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(hc) offset:ds4_gpu_tensor_offset(hc) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(part) offset:ds4_gpu_tensor_offset(part) atIndex:2];
            [enc setBuffer:scale offset:(NSUInteger)s_inner atIndex:3];
            [enc setBuffer:base offset:(NSUInteger)b_inner atIndex:4];
            [enc setBuffer:rw offset:(NSUInteger)rw_inner atIndex:5];
            [enc setBuffer:ds4_gpu_tensor_buffer(split) offset:ds4_gpu_tensor_offset(split) atIndex:6];
            [enc setBuffer:ds4_gpu_tensor_buffer(pre) offset:ds4_gpu_tensor_offset(pre) atIndex:7];
            [enc setBuffer:ds4_gpu_tensor_buffer(normed) offset:ds4_gpu_tensor_offset(normed) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_finish_command_buffer(cb, owned, value2 ? "HY4 add, norm, post, mix rows and read"
                                                                 : "HY4 norm, post, mix rows and read"))
                return 0;
            *rode = true;
            return 1;
        }
        if (!g_hy4_seam_ctl) {
            g_hy4_seam_ctl = [g_device newBufferWithLength:HY4_SEAM_ROWS * sizeof(uint32_t)
                                                   options:MTLResourceStorageModeShared];
            if (!g_hy4_seam_ctl) return 0;
            memset([g_hy4_seam_ctl contents], 0, HY4_SEAM_ROWS * sizeof(uint32_t));
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(value) offset:ds4_gpu_tensor_offset(value) atIndex:1];
        [enc setBuffer:w offset:(NSUInteger)w_inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(split) offset:ds4_gpu_tensor_offset(split) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(normed) offset:ds4_gpu_tensor_offset(normed) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(hc) offset:ds4_gpu_tensor_offset(hc) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(second) offset:ds4_gpu_tensor_offset(second) atIndex:6];
        [enc setBuffer:fn offset:(NSUInteger)fn_inner atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(part) offset:ds4_gpu_tensor_offset(part) atIndex:8];
        [enc setBytes:&rargs length:sizeof(rargs) atIndex:9];
        [enc setBuffer:scale offset:(NSUInteger)s_inner atIndex:10];
        [enc setBuffer:base offset:(NSUInteger)b_inner atIndex:11];
        [enc setBuffer:rw offset:(NSUInteger)rw_inner atIndex:12];
        [enc setBuffer:ds4_gpu_tensor_buffer(pre) offset:ds4_gpu_tensor_offset(pre) atIndex:13];
        [enc setBuffer:g_hy4_seam_ctl offset:0 atIndex:14];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(slices, rows, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, value2 ? "HY4 add, norm, post, mix and the next read"
                                                             : "HY4 norm, post, mix and the next read"))
            return 0;
        *rode = true;
        return 1;
    }
}

enum { HY4_ATTN_THREADS = 256u, HY4_ATTN_HEADS = HY4_ATTN_THREADS / 32u, HY4_ATTN_BLOCK = 64u, HY4_ATTN_LAT = 512u,
       HY4_ATTN_ROT = 64u, HY4_ATTN_SPLIT_GROUPS = 128u };

static const uint64_t hy4_attention_split_bytes = 32ull << 20;

static uint32_t hy4_attention_splits(uint32_t rows, uint32_t n_head_run, uint32_t n_groups, uint32_t n_list,
                                     uint32_t n_latent) {
    const uint32_t blocks = (n_list + HY4_ATTN_BLOCK - 1u) / HY4_ATTN_BLOCK;
    const uint64_t part = (uint64_t)rows * n_head_run * blocks * (n_latent + 2u) * sizeof(float);
    return (uint64_t)rows * n_groups < HY4_ATTN_SPLIT_GROUPS && blocks > 1u && part <= hy4_attention_split_bytes
        ? blocks : 1u;
}

static id<MTLBuffer> g_hy4_attn_ctl;

// layer: own: HY4-Flash's split attention counts its blocks in on these counters
void ds4_gpu_hy4_attention_counters_reset(void) {
    if (g_hy4_attn_ctl) memset([g_hy4_attn_ctl contents], 0, HY4_ATTN_SPLIT_GROUPS * sizeof(uint32_t));
    if (g_hy4_seam_ctl) memset([g_hy4_seam_ctl contents], 0, HY4_SEAM_ROWS * sizeof(uint32_t));
}

// layer: faster than core: HY4-Flash's keys are 512 latent plus 64 rotary floats over 512 latent values with a sink; the core's attention reads half keys equal to its values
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
                                 uint32_t window, uint32_t top_k, bool sparse, bool ring_half) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q_abs || !q || !ring_latent || !ring_rot || !model_map || !rows || !n_head ||
        !n_head_run || head0 + n_head_run > n_head)
        return 0;
    if (n_latent != HY4_ATTN_LAT || n_rot > HY4_ATTN_ROT || n_rot % 32u != 0u || n_key < n_rot) return 0;
    if (ds4_gpu_tensor_bytes(q) < ((uint64_t)rows * n_head) * n_key * sizeof(float)) return 0;
    if (ds4_gpu_tensor_bytes(ring_latent) < (uint64_t)ring * n_latent * (ring_half ? 2u : 4u) ||
        ds4_gpu_tensor_bytes(ring_rot) < (uint64_t)ring * n_rot * (ring_half ? 2u : 4u)) return 0;
    const uint64_t sinks_bytes = (uint64_t)n_head * sizeof(float);
    if (sinks_offset > model_size || sinks_bytes > model_size - sinks_offset) return 0;
    uint64_t sinks_inner = 0;
    id<MTLBuffer> sinks = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset,
                                                   sinks_bytes, &sinks_inner);
    if (!sinks) return 0;
    if (sparse && !selected) return 0;
    @autoreleasepool {
        const bool wide = rows >= 32u && n_head_run % (2u * HY4_ATTN_HEADS) == 0u;
        const uint32_t group = wide ? 2u * HY4_ATTN_HEADS : HY4_ATTN_HEADS;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            wide ? (ring_half ? "kernel_hy4_attention16_h" : "kernel_hy4_attention16")
                 : (ring_half ? "kernel_hy4_attention_h" : "kernel_hy4_attention"));
        if (!pipeline) return 0;
        struct {
            uint32_t n_head, n_head_run, head0, n_latent, n_rot, ring, pos0, rows, window, top_k, sparse, q_head;
            float scale;
        } args = {
            n_head, n_head_run, head0, n_latent, n_rot, ring, pos0, rows, window, top_k, sparse ? 1u : 0u, n_key,
            1.0f / sqrtf((float)n_key),
        };
        const uint32_t n_groups = (n_head_run + group - 1u) / group;
        const uint32_t n_split = g_tape_rec ? 1u
            : hy4_attention_splits(rows, n_head_run,
                                   (n_head_run + HY4_ATTN_HEADS - 1u) / HY4_ATTN_HEADS,
                                   sparse ? top_k : window, n_latent);
        static id<MTLBuffer> g_hy4_attn_part;
        static NSUInteger g_hy4_attn_part_bytes;
        if (!g_hy4_attn_ctl) {
            g_hy4_attn_ctl = [g_device newBufferWithLength:HY4_ATTN_SPLIT_GROUPS * sizeof(uint32_t)
                                                   options:MTLResourceStorageModeShared];
            if (!g_hy4_attn_ctl) return 0;
            memset([g_hy4_attn_ctl contents], 0, HY4_ATTN_SPLIT_GROUPS * sizeof(uint32_t));
        }
        if (n_split > 1u) {
            if (g_batch_encoder_concurrent || g_verify_conc) {
                fprintf(stderr, "ds4: HY4 attention's split blocks merge through counters a serial encoder "
                                "orders; the batch encoder is concurrent\n");
                return 0;
            }
            const NSUInteger part_bytes =
                (NSUInteger)rows * n_head_run * n_split * (n_latent + 2u) * sizeof(float);
            if (!ds4_gpu_ensure_scratch_buffer(&g_hy4_attn_part, &g_hy4_attn_part_bytes, part_bytes,
                                               "hy4 attention partials"))
                return 0;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q_abs) offset:ds4_gpu_tensor_offset(q_abs) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(ring_latent) offset:ds4_gpu_tensor_offset(ring_latent) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(ring_rot) offset:ds4_gpu_tensor_offset(ring_rot) atIndex:4];
        [enc setBuffer:sinks offset:sinks_inner atIndex:5];
        if (sparse)
            [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:7];
        [enc setBuffer:n_split > 1u ? g_hy4_attn_part : ds4_gpu_tensor_buffer(heads)
                offset:n_split > 1u ? 0 : ds4_gpu_tensor_offset(heads) atIndex:8];
        [enc setBuffer:g_hy4_attn_ctl offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(n_split, n_groups, rows)
             threadsPerThreadgroup:MTLSizeMake(HY4_ATTN_THREADS, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 attention");
    }
}

// layer: own: HY4-Flash's prefill attention takes the tensor units where the device has them
bool ds4_gpu_hy4_attention_nax_available(void) {
    return (g_initialized || ds4_gpu_init()) && ds4_gpu_mpp_available() &&
           ds4_gpu_get_pipeline("kernel_hy4_attention_nax") != nil;
}

static id<MTLBuffer> g_hy4_nax_part;
static NSUInteger g_hy4_nax_part_bytes;
static id<MTLBuffer> g_hy4_sel_half_scratch;
static NSUInteger g_hy4_sel_half_scratch_cap;

static void hy4_metal_release_scratch(void) {
    g_hy4_nax_part = nil;
    g_hy4_nax_part_bytes = 0;
    g_hy4_sel_half_scratch = nil;
    g_hy4_sel_half_scratch_cap = 0;
}

static uint32_t hy4_nax_merge_nsg(uint32_t rows, uint32_t n_head_run) {
    const char *e = getenv("DS4_HY4_ATTN_MERGE_NSG");
    if (e && e[0]) {
        if (!strcmp(e, "1")) return 1u;
        if (!strcmp(e, "2")) return 2u;
        if (!strcmp(e, "4")) return 4u;
    }
    const uint64_t work = (uint64_t)rows * n_head_run;
    return work >= 64u ? 2u : 1u;
}

static uint32_t hy4_nax_batch_wave_max(bool sparse) {
    const char *e = getenv("DS4_HY4_ATTN_WAVE");
    if (e && e[0]) {
        char *end = NULL;
        const unsigned long v = strtoul(e, &end, 10);
        if (end != e && *end == '\0' && v >= 1ul && v <= 64ul) return (uint32_t)v;
    }
    return sparse ? 4u : 16u;
}

static id<MTLComputePipelineState> hy4_nax_merge_pipeline(bool batch, uint32_t nsg) {
    if (batch) {
        return ds4_gpu_get_pipeline(nsg == 4u ? "kernel_hy4_attention_nax_merge_batch_s4"
                                              : nsg == 2u ? "kernel_hy4_attention_nax_merge_batch_s2"
                                                          : "kernel_hy4_attention_nax_merge_batch_s1");
    }
    return ds4_gpu_get_pipeline(nsg == 4u ? "kernel_hy4_attention_nax_merge_s4"
                                          : nsg == 2u ? "kernel_hy4_attention_nax_merge_s2"
                                                      : "kernel_hy4_attention_nax_merge_s1");
}

// layer: faster than core: HY4-Flash's keys are 512 latent plus 64 rotary halves and its query keeps a low half; the core's tensor-unit attention reads 512-wide keys against a half query
static int ds4_gpu_hy4_attention_nax_impl(ds4_gpu_tensor *heads,
                                          const ds4_gpu_tensor *q_abs,
                                          const ds4_gpu_tensor *q,
                                          const ds4_gpu_tensor *ring_latent,
                                          const ds4_gpu_tensor *ring_rot,
                                          const void *model_map, uint64_t model_size, uint64_t sinks_offset,
                                          const ds4_gpu_tensor *selected,
                                          uint32_t n_head, uint32_t n_head_run, uint32_t head0,
                                          uint32_t n_latent, uint32_t n_rot, uint32_t n_key,
                                          uint32_t ring, uint32_t pos0, uint32_t rows,
                                          uint32_t window, uint32_t top_k, bool sparse, bool allow_f16) {
    enum { NAX_HEADS = 16u, NAX_THREADS = 128u, NAX_WIDE_THREADS = 384u, NAX_DEC_TILE = 32u, NAX_DEC_MAX_TILES = 128u };
    if ((!g_initialized && !ds4_gpu_init()) || !ds4_gpu_mpp_available()) return 0;
    if (!heads || !q_abs || !q || !ring_latent || !ring_rot || !model_map || !rows || !n_head ||
        !n_head_run || head0 > n_head || n_head_run > n_head - head0)
        return 0;
    if (n_latent != HY4_ATTN_LAT || n_rot != HY4_ATTN_ROT || n_key < n_rot) return 0;
    const uint64_t heads_rows = (uint64_t)rows * n_head;
    if (heads_rows > ds4_gpu_tensor_bytes(q) / sizeof(float) / n_key ||
        heads_rows > ds4_gpu_tensor_bytes(q_abs) / sizeof(float) / n_latent ||
        heads_rows > ds4_gpu_tensor_bytes(heads) / sizeof(float) / n_latent) return 0;
    if (ds4_gpu_tensor_bytes(ring_latent) < (uint64_t)ring * n_latent * sizeof(uint16_t) ||
        ds4_gpu_tensor_bytes(ring_rot) < (uint64_t)ring * n_rot * sizeof(uint16_t)) return 0;
    if (sparse && (!selected || (uint64_t)rows * top_k > ds4_gpu_tensor_bytes(selected) / sizeof(uint32_t)))
        return 0;
    const uint64_t sinks_bytes = (uint64_t)n_head * sizeof(float);
    if (sinks_offset > model_size || sinks_bytes > model_size - sinks_offset) return 0;
    uint64_t sinks_inner = 0;
    id<MTLBuffer> sinks = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, sinks_bytes, &sinks_inner);
    if (!sinks) return 0;
    @autoreleasepool {
        const uint32_t n_groups = (n_head_run + NAX_HEADS - 1u) / NAX_HEADS;
        const uint32_t n_tiles = ((sparse ? top_k : window) + NAX_DEC_TILE - 1u) / NAX_DEC_TILE;
        const uint64_t head_tiles = (uint64_t)rows * n_head_run * n_tiles;
        const uint64_t meta_bytes = head_tiles * 2u * sizeof(float);
        const uint64_t vals_off = (meta_bytes + 255ull) & ~255ull;
        const uint64_t part_bytes = vals_off + head_tiles * n_latent * sizeof(float);
        const bool dec = rows <= DS4_HY4_ATTN_NAX_FEW_ROWS && n_tiles;
        if (dec && (g_batch_encoder_concurrent || g_verify_conc)) {
            fprintf(stderr, "ds4: HY4-Flash's few-row attention shares its partials and needs a serial encoder\n");
            return 0;
        }
        if (dec && n_tiles > NAX_DEC_MAX_TILES) {
            fprintf(stderr, "ds4: HY4-Flash's few-row attention weighs at most %u key tiles, not %u\n",
                    (unsigned)NAX_DEC_MAX_TILES, n_tiles);
            return 0;
        }
        const char *const wide_off = getenv("DS4_HY4_ATTN_DEC_WIDE");
        id<MTLComputePipelineState> wide =
            dec && !(wide_off && !strcmp(wide_off, "0")) ? ds4_gpu_get_pipeline("kernel_hy4_attention_nax_dec_wide") : nil;
        if (wide && wide.maxTotalThreadsPerThreadgroup < NAX_WIDE_THREADS) wide = nil;
        const char *const f16_env = getenv("DS4_HY4_ATTN_F16");
        const bool f16_on = allow_f16
            ? (getenv("DS4_HY4_DISABLE_ATTN_F16") == NULL && !(f16_env && !strcmp(f16_env, "0")))
            : (f16_env != NULL && strcmp(f16_env, "0") != 0);
        const bool use_f16 = !dec && !g_quality_mode && (n_latent + n_rot) <= 576u && f16_on;
        id<MTLComputePipelineState> pipeline =
            wide ? wide : ds4_gpu_get_pipeline(dec ? "kernel_hy4_attention_nax_dec"
                                                   : (use_f16 ? "kernel_hy4_attention_nax_f16"
                                                              : "kernel_hy4_attention_nax"));
        const uint32_t merge_nsg = hy4_nax_merge_nsg(rows, n_head_run);
        id<MTLComputePipelineState> merge = dec ? hy4_nax_merge_pipeline(false, merge_nsg) : nil;
        if (!pipeline || (dec && !merge)) return 0;
        if (dec && !ds4_gpu_ensure_scratch_buffer(&g_hy4_nax_part, &g_hy4_nax_part_bytes, (NSUInteger)part_bytes,
                                                  "hy4 tensor-unit attention partials"))
            return 0;
        struct {
            uint32_t n_head, n_head_run, head0, n_latent, n_rot, ring, pos0, rows, window, top_k, sparse, q_head;
            float scale;
        } args = {
            n_head, n_head_run, head0, n_latent, n_rot, ring, pos0, rows, window, top_k, sparse ? 1u : 0u, n_key,
            1.0f / sqrtf((float)n_key),
        };
        static bool said[3];
        const int kind = wide ? 2 : dec ? 1 : 0;
        if (!said[kind]) {
            said[kind] = true;
            fprintf(stderr, "ds4: HY4-Flash attention runs on the tensor units%s (%u heads, %u rows)\n",
                    wide ? ", 32 keys a threadgroup of twelve simdgroups" : dec ? ", 32 keys a threadgroup" : "",
                    n_head_run, rows);
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q_abs) offset:ds4_gpu_tensor_offset(q_abs) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(ring_latent) offset:ds4_gpu_tensor_offset(ring_latent) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(ring_rot) offset:ds4_gpu_tensor_offset(ring_rot) atIndex:4];
        const ds4_gpu_tensor *list = sparse ? selected : heads;
        if (dec) {
            [enc setBuffer:ds4_gpu_tensor_buffer(list) offset:ds4_gpu_tensor_offset(list) atIndex:5];
            [enc setBuffer:g_hy4_nax_part offset:0 atIndex:6];
            [enc setBuffer:g_hy4_nax_part offset:(NSUInteger)vals_off atIndex:7];
        } else {
            [enc setBuffer:sinks offset:sinks_inner atIndex:5];
            [enc setBuffer:ds4_gpu_tensor_buffer(list) offset:ds4_gpu_tensor_offset(list) atIndex:6];
            [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:7];
        }
        [enc dispatchThreadgroups:MTLSizeMake(dec ? n_tiles : 1u, n_groups, rows)
             threadsPerThreadgroup:MTLSizeMake(wide ? NAX_WIDE_THREADS : NAX_THREADS, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (dec) {
            enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:merge];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:sinks offset:sinks_inner atIndex:1];
            [enc setBuffer:g_hy4_nax_part offset:0 atIndex:2];
            [enc setBuffer:g_hy4_nax_part offset:(NSUInteger)vals_off atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_head_run, 4u / merge_nsg, rows)
                 threadsPerThreadgroup:MTLSizeMake(32u * merge_nsg, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 attention on the tensor units");
    }
}

// layer: faster than core: HY4-Flash's keys are 512 latent plus 64 rotary halves and its query keeps a low half; the core's tensor-unit attention reads 512-wide keys against a half query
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
                                     uint32_t window, uint32_t top_k, bool sparse) {
    return ds4_gpu_hy4_attention_nax_impl(heads, q_abs, q, ring_latent, ring_rot, model_map, model_size,
                                          sinks_offset, selected, n_head, n_head_run, head0, n_latent, n_rot, n_key,
                                          ring, pos0, rows, window, top_k, sparse, false);
}

// layer: faster than core: HY4-Flash prefill attention caches scaled half queries in threadgroup memory across all key tiles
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
                                             uint32_t window, uint32_t top_k, bool sparse) {
    return ds4_gpu_hy4_attention_nax_impl(heads, q_abs, q, ring_latent, ring_rot, model_map, model_size,
                                          sinks_offset, selected, n_head, n_head_run, head0, n_latent, n_rot, n_key,
                                          ring, pos0, rows, window, top_k, sparse, true);
}

// layer: own: HY4-Flash's batched few-row attention takes the tensor units when the 12-simdgroup decode and merge kernels are present
bool ds4_gpu_hy4_attention_nax_batch_available(void) {
    const char *const wide_off = getenv("DS4_HY4_ATTN_DEC_WIDE");
    if ((wide_off && !strcmp(wide_off, "0")) || (!g_initialized && !ds4_gpu_init()) || !ds4_gpu_mpp_available())
        return false;
    id<MTLComputePipelineState> wide = ds4_gpu_get_pipeline("kernel_hy4_attention_nax_dec_wide_batch");
    return wide && [wide maxTotalThreadsPerThreadgroup] >= 384u &&
           hy4_nax_merge_pipeline(true, 1u) != nil &&
           hy4_nax_merge_pipeline(true, 2u) != nil &&
           hy4_nax_merge_pipeline(true, 4u) != nil;
}

// layer: own: HY4-Flash runs heterogeneous batch sessions' tensor-unit attention in packed waves over one private partial buffer
int ds4_gpu_hy4_attention_nax_batch_tensor(ds4_gpu_tensor *heads,
                                           const ds4_gpu_tensor *q_abs,
                                           const ds4_gpu_tensor *q,
                                           const ds4_gpu_hy4_attn_row *desc,
                                           const void *model_map, uint64_t model_size, uint64_t sinks_offset,
                                           const ds4_gpu_tensor *selected, uint32_t sel_stride,
                                           uint32_t n_head, uint32_t n_head_run, uint32_t head0,
                                           uint32_t n_latent, uint32_t n_rot, uint32_t n_key,
                                           uint32_t rows, uint32_t window, bool sparse) {
    enum { NAX_HEADS = 16u, NAX_WIDE_THREADS = 384u, NAX_DEC_TILE = 32u, NAX_DEC_MAX_TILES = 128u, CHUNK_MAX = 64u };
    if (!ds4_gpu_hy4_attention_nax_batch_available()) return 0;
    if (g_batch_encoder_concurrent || g_verify_conc || g_tape_rec) return 0;
    if (!heads || !q_abs || !q || !desc || !model_map || !rows || !n_head || !n_head_run ||
        head0 > n_head || n_head_run > n_head - head0)
        return 0;
    if (n_latent != HY4_ATTN_LAT || n_rot != HY4_ATTN_ROT || n_key < n_rot) return 0;
    const uint64_t heads_rows = (uint64_t)rows * n_head;
    if (heads_rows > ds4_gpu_tensor_bytes(q) / sizeof(float) / n_key ||
        heads_rows > ds4_gpu_tensor_bytes(q_abs) / sizeof(float) / n_latent ||
        heads_rows > ds4_gpu_tensor_bytes(heads) / sizeof(float) / n_latent) return 0;
    if (sparse && (!selected || !sel_stride || (uint64_t)rows * sel_stride > ds4_gpu_tensor_bytes(selected) / sizeof(uint32_t)))
        return 0;
    const uint64_t sinks_bytes = (uint64_t)n_head * sizeof(float);
    if (sinks_offset > model_size || sinks_bytes > model_size - sinks_offset) return 0;
    uint64_t sinks_inner = 0;
    id<MTLBuffer> sinks = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, sinks_bytes, &sinks_inner);
    if (!sinks) return 0;
    typedef struct {
        uint64_t ring_latent, ring_rot;
        uint32_t ring, pos0, top_k, n_tiles, part_tile0, pad0;
    } hy4_attn_row_metal;
    @autoreleasepool {
        id<MTLComputePipelineState> wide = ds4_gpu_get_pipeline("kernel_hy4_attention_nax_dec_wide_batch");
        if (!wide || [wide maxTotalThreadsPerThreadgroup] < NAX_WIDE_THREADS) return 0;
        const uint32_t n_groups = (n_head_run + NAX_HEADS - 1u) / NAX_HEADS;
        const uint32_t wave_max = hy4_nax_batch_wave_max(sparse);
        const float scale = 1.0f / sqrtf((float)n_key);
        uint32_t max_wave_tiles = 0u;
        for (uint32_t r0 = 0; r0 < rows; r0 += wave_max) {
            const uint32_t cn = rows - r0 < wave_max ? rows - r0 : wave_max;
            uint32_t total_tiles = 0u;
            for (uint32_t i = 0; i < cn; i++) {
                const ds4_gpu_hy4_attn_row *row = &desc[r0 + i];
                const uint32_t n_list = sparse ? row->top_k : window;
                const uint32_t n_tiles = (n_list + NAX_DEC_TILE - 1u) / NAX_DEC_TILE;
                if (!row->ring || !row->ring_latent || !row->ring_rot || !n_tiles || n_tiles > NAX_DEC_MAX_TILES ||
                    (sparse && row->top_k > sel_stride))
                    return 0;
                if (ds4_gpu_tensor_bytes(row->ring_latent) < (uint64_t)row->ring * n_latent * sizeof(uint16_t) ||
                    ds4_gpu_tensor_bytes(row->ring_rot) < (uint64_t)row->ring * n_rot * sizeof(uint16_t))
                    return 0;
                const uint64_t la = ds4_gpu_buffer_address(ds4_gpu_tensor_buffer(row->ring_latent),
                                                           ds4_gpu_tensor_offset(row->ring_latent));
                const uint64_t ra = ds4_gpu_buffer_address(ds4_gpu_tensor_buffer(row->ring_rot),
                                                           ds4_gpu_tensor_offset(row->ring_rot));
                if (!la || !ra || (la & 7u) != 0u || (ra & 7u) != 0u) return 0;
                total_tiles += n_tiles;
            }
            if (total_tiles > max_wave_tiles) max_wave_tiles = total_tiles;
            if (!hy4_nax_merge_pipeline(true, hy4_nax_merge_nsg(cn, n_head_run))) return 0;
        }
        const uint64_t peak_head_tiles = (uint64_t)max_wave_tiles * n_head_run;
        const uint64_t peak_meta_bytes = peak_head_tiles * 2u * sizeof(float);
        const uint64_t peak_vals_off = (peak_meta_bytes + 255ull) & ~255ull;
        const uint64_t peak_part_bytes = peak_vals_off + peak_head_tiles * n_latent * sizeof(float);
        if (!ds4_gpu_ensure_scratch_buffer(&g_hy4_nax_part, &g_hy4_nax_part_bytes, (NSUInteger)peak_part_bytes,
                                           "hy4 tensor-unit attention partials"))
            return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        for (uint32_t r0 = 0; r0 < rows; r0 += wave_max) {
            const uint32_t cn = rows - r0 < wave_max ? rows - r0 : wave_max;
            hy4_attn_row_metal mdesc[CHUNK_MAX];
            id<MTLResource> res[2u * CHUNK_MAX];
            uint32_t total_tiles = 0u, max_tiles = 0u;
            for (uint32_t i = 0; i < cn; i++) {
                const ds4_gpu_hy4_attn_row *row = &desc[r0 + i];
                const uint32_t n_list = sparse ? row->top_k : window;
                const uint32_t n_tiles = (n_list + NAX_DEC_TILE - 1u) / NAX_DEC_TILE;
                id<MTLBuffer> lbuf = ds4_gpu_tensor_buffer(row->ring_latent);
                id<MTLBuffer> rbuf = ds4_gpu_tensor_buffer(row->ring_rot);
                const uint64_t la = ds4_gpu_buffer_address(lbuf, ds4_gpu_tensor_offset(row->ring_latent));
                const uint64_t ra = ds4_gpu_buffer_address(rbuf, ds4_gpu_tensor_offset(row->ring_rot));
                mdesc[i] = (hy4_attn_row_metal){
                    la, ra, row->ring, row->pos0, sparse ? row->top_k : 0u, n_tiles, total_tiles, 0u,
                };
                total_tiles += n_tiles;
                if (n_tiles > max_tiles) max_tiles = n_tiles;
                res[2u * i] = lbuf;
                res[2u * i + 1u] = rbuf;
            }
            const uint64_t head_tiles = (uint64_t)total_tiles * n_head_run;
            const uint64_t meta_bytes = head_tiles * 2u * sizeof(float);
            const uint64_t vals_off = (meta_bytes + 255ull) & ~255ull;
            const uint32_t merge_nsg = hy4_nax_merge_nsg(cn, n_head_run);
            id<MTLComputePipelineState> merge = hy4_nax_merge_pipeline(true, merge_nsg);
            const struct {
                uint32_t n_head, n_head_run, head0, n_latent, n_rot, rows, window, sparse, q_head, sel_stride;
                float scale;
                uint32_t pad0;
            } args = {
                n_head, n_head_run, head0, n_latent, n_rot, cn, window, sparse ? 1u : 0u, n_key,
                sparse ? sel_stride : 0u, scale, 0u,
            };
            const NSUInteger qa_off = ds4_gpu_tensor_offset(q_abs) + (NSUInteger)((uint64_t)r0 * n_head * n_latent * sizeof(float));
            const NSUInteger q_off = ds4_gpu_tensor_offset(q) + (NSUInteger)((uint64_t)r0 * n_head * n_key * sizeof(float));
            const NSUInteger h_off = ds4_gpu_tensor_offset(heads) + (NSUInteger)((uint64_t)r0 * n_head * n_latent * sizeof(float));
            const ds4_gpu_tensor *list = sparse ? selected : heads;
            const NSUInteger l_off = sparse
                ? ds4_gpu_tensor_offset(selected) + (NSUInteger)((uint64_t)r0 * sel_stride * sizeof(uint32_t))
                : ds4_gpu_tensor_offset(heads);
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:wide];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBytes:mdesc length:(NSUInteger)cn * sizeof(mdesc[0]) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(q_abs) offset:qa_off atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:q_off atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(list) offset:l_off atIndex:4];
            [enc setBuffer:g_hy4_nax_part offset:0 atIndex:5];
            [enc setBuffer:g_hy4_nax_part offset:(NSUInteger)vals_off atIndex:6];
            [enc useResources:res count:2u * cn usage:MTLResourceUsageRead];
            [enc dispatchThreadgroups:MTLSizeMake(max_tiles, n_groups, cn)
                 threadsPerThreadgroup:MTLSizeMake(NAX_WIDE_THREADS, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:merge];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBytes:mdesc length:(NSUInteger)cn * sizeof(mdesc[0]) atIndex:1];
            [enc setBuffer:sinks offset:sinks_inner atIndex:2];
            [enc setBuffer:g_hy4_nax_part offset:0 atIndex:3];
            [enc setBuffer:g_hy4_nax_part offset:(NSUInteger)vals_off atIndex:4];
            [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:h_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_head_run, 4u / merge_nsg, cn)
                 threadsPerThreadgroup:MTLSizeMake(32u * merge_nsg, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 batch attention on the tensor units");
    }
}

// layer: own: HY4-Flash's key pool sums four positions through its compressor
int ds4_gpu_hy4_pool_write_tensor(ds4_gpu_tensor *pool,
                                  const ds4_gpu_tensor *value,
                                  const ds4_gpu_tensor *gate,
                                  const ds4_gpu_tensor *carry,
                                  const void *model_map, uint64_t model_size,
                                  uint64_t ape_offset,
                                  uint32_t width, uint32_t pos0, uint32_t rows,
                                  uint32_t ratio, uint32_t first_pool, uint32_t n_new) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!pool || !value || !gate || !carry || !model_map || !width || !ratio || ratio > 64u) return 0;
    if (!n_new) return 1;
    const uint64_t ape_bytes = (uint64_t)ratio * width * sizeof(float);
    if (ape_offset > model_size || ape_bytes > model_size - ape_offset) return 0;
    uint64_t ape_inner = 0;
    id<MTLBuffer> ape = ds4_gpu_wrap_model_range(model_map, model_size, ape_offset, ape_bytes, &ape_inner);
    if (!ape) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_pool_write");
        if (!pipeline) return 0;
        const struct { uint32_t rows, width, pos0, ratio, first_pool, n_new; } args = {
            rows, width, pos0, ratio, first_pool, n_new,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(value) offset:ds4_gpu_tensor_offset(value) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:ds4_gpu_tensor_offset(gate) atIndex:2];
        [enc setBuffer:ape offset:ape_inner atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(carry) offset:ds4_gpu_tensor_offset(carry) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(pool) offset:ds4_gpu_tensor_offset(pool) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((n_new * width + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 key pool");
    }
}

// layer: own: HY4-Flash keeps the members of its open key-pool group for the next step
int ds4_gpu_hy4_pool_carry_tensor(ds4_gpu_tensor *carry,
                                  const ds4_gpu_tensor *value,
                                  const ds4_gpu_tensor *gate,
                                  uint32_t width, uint32_t pos0, uint32_t rows, uint32_t ratio) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!carry || !value || !gate || !width || !rows || !ratio) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_pool_carry");
        if (!pipeline) return 0;
        const struct { uint32_t rows, width, pos0, ratio, first_pool, n_new; } args = {
            rows, width, pos0, ratio, 0, 0,
        };
        const uint32_t keep = rows < ratio ? rows : ratio;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(value) offset:ds4_gpu_tensor_offset(value) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:ds4_gpu_tensor_offset(gate) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(carry) offset:ds4_gpu_tensor_offset(carry) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((keep * width + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 key pool carry");
    }
}

// layer: own: HY4-Flash norms its pooled key and rotates it at the group's first position
int ds4_gpu_hy4_pool_norm_rope_tensor(ds4_gpu_tensor *pool,
                                      const void *model_map, uint64_t model_size,
                                      uint64_t norm_offset, float eps, float freq_base,
                                      uint32_t width, uint32_t n_rot,
                                      uint32_t first_pool, uint32_t n_new, uint32_t ratio,
                                      const ds4_gpu_tensor *pos3, uint32_t n_h, uint32_t n_w) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!pool || !model_map || !width || !n_rot || n_rot >= width || !n_new) return 0;
    const uint64_t norm_bytes = (uint64_t)width * sizeof(float);
    if (norm_offset > model_size || norm_bytes > model_size - norm_offset) return 0;
    uint64_t norm_inner = 0;
    id<MTLBuffer> norm = ds4_gpu_wrap_model_range(model_map, model_size, norm_offset, norm_bytes, &norm_inner);
    if (!norm) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_pool_norm_rope");
        if (!pipeline) return 0;
        const struct {
            uint32_t first_pool, n_new, width, n_rot, ratio; float eps, freq_base, freq_scale; uint64_t norm_offset;
            uint32_t positioned, n_h, n_w;
        } args = {
            first_pool, n_new, width, n_rot, ratio, eps, freq_base, 1.0f, 0, pos3 ? 1u : 0u, n_h, n_w,
        };
        const ds4_gpu_tensor *at = pos3 ? pos3 : pool;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(pool) offset:ds4_gpu_tensor_offset(pool) atIndex:1];
        [enc setBuffer:norm offset:norm_inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(at) offset:ds4_gpu_tensor_offset(at) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_new, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 key pool norm");
    }
}

// layer: own: HY4-Flash compresses, carries, norms and rotates each batch session's key pool in one dispatch
int ds4_gpu_hy4_pool_step_batch_tensor(const ds4_gpu_hy4_pool_step_row *desc,
                                       const ds4_gpu_tensor *value,
                                       const ds4_gpu_tensor *gate,
                                       const void *model_map, uint64_t model_size,
                                       uint64_t ape_offset, uint64_t norm_offset,
                                       float eps, float freq_base,
                                       uint32_t width, uint32_t n_rot, uint32_t ratio,
                                       const ds4_gpu_tensor *pos3, uint32_t n_h, uint32_t n_w,
                                       uint32_t rows) {
    enum { CHUNK_MAX = 64u };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!desc || !value || !gate || !model_map || !rows || !width || !ratio || ratio > 64u ||
        !n_rot || n_rot >= width || (n_rot & 1u))
        return 0;
    const uint64_t row_bytes = (uint64_t)width * sizeof(float);
    if (ds4_gpu_tensor_bytes(value) < (uint64_t)rows * row_bytes ||
        ds4_gpu_tensor_bytes(gate) < (uint64_t)rows * row_bytes) return 0;
    const uint64_t ape_bytes = (uint64_t)ratio * row_bytes;
    const uint64_t norm_bytes = row_bytes;
    if (ape_offset > model_size || ape_bytes > model_size - ape_offset ||
        norm_offset > model_size || norm_bytes > model_size - norm_offset) return 0;
    uint64_t ape_inner = 0, norm_inner = 0;
    id<MTLBuffer> ape = ds4_gpu_wrap_model_range(model_map, model_size, ape_offset, ape_bytes, &ape_inner);
    id<MTLBuffer> norm = ds4_gpu_wrap_model_range(model_map, model_size, norm_offset, norm_bytes, &norm_inner);
    if (!ape || !norm) return 0;
    typedef struct {
        uint64_t pool, carry;
        uint32_t pos0, first_pool, n_new, positioned;
    } hy4_pool_step_metal;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_pool_step_batch");
        if (!pipeline) return 0;
        const uint64_t carry_min = (uint64_t)ratio * 2u * row_bytes;
        for (uint32_t r0 = 0; r0 < rows; r0 += CHUNK_MAX) {
            const uint32_t cn = rows - r0 < CHUNK_MAX ? rows - r0 : CHUNK_MAX;
            bool any_pos3 = false;
            for (uint32_t i = 0; i < cn; i++) {
                const ds4_gpu_hy4_pool_step_row *row = &desc[r0 + i];
                if (!row->pool || !row->carry || row->n_new > 1u) return 0;
                if (ds4_gpu_tensor_bytes(row->carry) < carry_min) return 0;
                if (row->n_new && ds4_gpu_tensor_bytes(row->pool) < ((uint64_t)row->first_pool + 1u) * row_bytes)
                    return 0;
                if (row->positioned && row->n_new) any_pos3 = true;
                const uint64_t pa = ds4_gpu_buffer_address(ds4_gpu_tensor_buffer(row->pool),
                                                           ds4_gpu_tensor_offset(row->pool));
                const uint64_t ca = ds4_gpu_buffer_address(ds4_gpu_tensor_buffer(row->carry),
                                                           ds4_gpu_tensor_offset(row->carry));
                if (!pa || !ca || (pa & 3u) != 0u || (ca & 3u) != 0u) return 0;
            }
            if (any_pos3 && (!pos3 || ds4_gpu_tensor_bytes(pos3) < (uint64_t)(r0 + cn) * 3u * sizeof(uint32_t)))
                return 0;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        for (uint32_t r0 = 0; r0 < rows; r0 += CHUNK_MAX) {
            const uint32_t cn = rows - r0 < CHUNK_MAX ? rows - r0 : CHUNK_MAX;
            hy4_pool_step_metal mdesc[CHUNK_MAX];
            id<MTLResource> res[2u * CHUNK_MAX];
            bool any_pos3 = false;
            for (uint32_t i = 0; i < cn; i++) {
                const ds4_gpu_hy4_pool_step_row *row = &desc[r0 + i];
                if (row->positioned && row->n_new) any_pos3 = true;
                id<MTLBuffer> pbuf = ds4_gpu_tensor_buffer(row->pool);
                id<MTLBuffer> cbuf = ds4_gpu_tensor_buffer(row->carry);
                const uint64_t pa = ds4_gpu_buffer_address(pbuf, ds4_gpu_tensor_offset(row->pool));
                const uint64_t ca = ds4_gpu_buffer_address(cbuf, ds4_gpu_tensor_offset(row->carry));
                mdesc[i] = (hy4_pool_step_metal){
                    pa, ca, row->pos0, row->first_pool, row->n_new, row->positioned ? 1u : 0u,
                };
                res[2u * i] = pbuf;
                res[2u * i + 1u] = cbuf;
            }
            const struct {
                uint32_t rows, width, n_rot, ratio, n_h, n_w;
                float eps, freq_base, freq_scale;
                uint32_t pad0;
            } args = { cn, width, n_rot, ratio, n_h, n_w, eps, freq_base, 1.0f, 0u };
            const NSUInteger v_off = ds4_gpu_tensor_offset(value) + (NSUInteger)((uint64_t)r0 * row_bytes);
            const NSUInteger g_off = ds4_gpu_tensor_offset(gate) + (NSUInteger)((uint64_t)r0 * row_bytes);
            const ds4_gpu_tensor *at = any_pos3 ? pos3 : value;
            const NSUInteger p_off = any_pos3
                ? ds4_gpu_tensor_offset(pos3) + (NSUInteger)((uint64_t)r0 * 3u * sizeof(uint32_t))
                : ds4_gpu_tensor_offset(value);
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBytes:mdesc length:(NSUInteger)cn * sizeof(mdesc[0]) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(value) offset:v_off atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:g_off atIndex:3];
            [enc setBuffer:ape offset:(NSUInteger)ape_inner atIndex:4];
            [enc setBuffer:norm offset:(NSUInteger)norm_inner atIndex:5];
            [enc setBuffer:ds4_gpu_tensor_buffer(at) offset:p_off atIndex:6];
            [enc useResources:res count:2u * cn usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc dispatchThreadgroups:MTLSizeMake(cn, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 batch key pool step");
    }
}

// layer: own: HY4-Flash rotates each head's tail pairs by time, height and width planes in turn
int ds4_gpu_hy4_mrope_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *pos3, uint32_t rows, uint32_t heads,
                             uint32_t head_dim, uint32_t n_rot, uint32_t n_h, uint32_t n_w, float freq_base) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || !pos3 || !rows || !heads || !n_rot || n_rot > head_dim || (n_rot & 1u)) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_mrope");
        if (!pipeline) return 0;
        const struct { uint32_t rows, heads, head_dim, n_rot, n_h, n_w; float freq_base; } args = {
            rows, heads, head_dim, n_rot, n_h, n_w, freq_base,
        };
        const uint64_t threads = (uint64_t)rows * heads * (n_rot / 2u);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(pos3) offset:ds4_gpu_tensor_offset(pos3) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((threads + 255u) / 256u), 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 interleaved MRoPE");
    }
}

// layer: own: HY4-Flash's key pool scores take the tensor units where the device has them
bool ds4_gpu_hy4_select_score_nax_available(void) {
    return (g_initialized || ds4_gpu_init()) && ds4_gpu_mpp_available() &&
           ds4_gpu_get_pipeline("kernel_hy4_select_score_nax") != nil;
}

// layer: own: HY4-Flash scores its key pool through sixteen heads and a per-head weight
int ds4_gpu_hy4_select_score_tensor(ds4_gpu_tensor *scores,
                                    const ds4_gpu_tensor *query,
                                    const ds4_gpu_tensor *pool,
                                    const ds4_gpu_tensor *weights,
                                    uint32_t n_head, uint32_t head_dim,
                                    uint32_t n_pool, uint32_t pos0, uint32_t rows,
                                    uint32_t ratio, bool tensor_units) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!scores || !query || !pool || !weights || !n_head || n_head > 32u || !head_dim || !n_pool) return 0;
    @autoreleasepool {
        const bool nax = tensor_units && n_head == 16u && head_dim % 16u == 0u &&
                         ds4_gpu_hy4_select_score_nax_available();
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline(nax ? "kernel_hy4_select_score_nax" : "kernel_hy4_select_score");
        if (!pipeline) return 0;
        static bool said;
        if (nax && !said) {
            said = true;
            fprintf(stderr, "ds4: HY4-Flash key pool scores run on the tensor units (%u heads x %u)\n", n_head,
                    head_dim);
        }
        const struct { uint32_t rows, n_pool, n_head, head_dim, pos0, ratio; float scale; } args = {
            rows, n_pool, n_head, head_dim, pos0, ratio, 1.0f / sqrtf((float)(head_dim * n_head)),
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(query) offset:ds4_gpu_tensor_offset(query) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(pool) offset:ds4_gpu_tensor_offset(pool) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:ds4_gpu_tensor_offset(weights) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(scores) offset:ds4_gpu_tensor_offset(scores) atIndex:4];
        if (nax)
            [enc dispatchThreadgroups:MTLSizeMake((n_pool + 127u) / 128u, rows, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        else
            [enc dispatchThreadgroups:MTLSizeMake((n_pool + 7u) / 8u, rows, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 key pool scores");
    }
}

// layer: own: HY4-Flash prefill key pool scores via direct 64x128 NAX matmul2d
int ds4_gpu_hy4_select_score_prefill_tensor(ds4_gpu_tensor *scores,
                                            const ds4_gpu_tensor *query,
                                            const ds4_gpu_tensor *pool,
                                            const ds4_gpu_tensor *weights,
                                            uint32_t n_head, uint32_t head_dim,
                                            uint32_t n_pool, uint32_t pos0, uint32_t rows,
                                            uint32_t ratio, bool tensor_units) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!scores || !query || !pool || !weights || !n_head || !head_dim || !n_pool || !rows || !ratio) return 0;
    if (tensor_units && !g_quality_mode && rows >= 32u && n_head == 16u && head_dim == 128u &&
        ds4_gpu_tensor_buffer(query) && ds4_gpu_tensor_buffer(pool) &&
        ds4_gpu_tensor_buffer(weights) && ds4_gpu_tensor_buffer(scores) &&
        ds4_gpu_tensor_bytes(query) >= (uint64_t)rows * n_head * head_dim * sizeof(float) &&
        ds4_gpu_tensor_bytes(pool) >= (uint64_t)n_pool * head_dim * sizeof(float) &&
        ds4_gpu_tensor_bytes(weights) >= (uint64_t)rows * n_head * sizeof(float) &&
        ds4_gpu_tensor_bytes(scores) >= (uint64_t)rows * n_pool * sizeof(float) &&
        ds4_gpu_mpp_available() && getenv("DS4_HY4_DISABLE_SELECT_NAX_PF") == NULL) {
        @autoreleasepool {
            id<MTLComputePipelineState> p_pack = ds4_gpu_get_pipeline("kernel_hy4_select_pack_half");
            id<MTLComputePipelineState> p_score = ds4_gpu_get_pipeline("kernel_hy4_select_score_nax_pf");
            if (p_pack && p_score) {
                const uint32_t rows_pad = (rows + 63u) & ~63u;
                const uint32_t pool_pad = (n_pool + 127u) & ~127u;
                const uint64_t qh_bytes = ((uint64_t)16u * rows_pad * 128u * sizeof(uint16_t) + 255ull) & ~255ull;
                const uint64_t ph_bytes = ((uint64_t)pool_pad * 128u * sizeof(uint16_t) + 255ull) & ~255ull;
                if (ds4_gpu_ensure_scratch_buffer(&g_hy4_sel_half_scratch, &g_hy4_sel_half_scratch_cap,
                                                  (NSUInteger)(qh_bytes + ph_bytes), "hy4 select half")) {
                    const struct {
                        uint32_t rows, n_pool, rows_pad, pool_pad, pos0, ratio;
                        float scale;
                        uint32_t pad0;
                    } args = {
                        rows, n_pool, rows_pad, pool_pad, pos0, ratio,
                        1.0f / sqrtf((float)(head_dim * n_head)), 0u,
                    };
                    int owned = 0;
                    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
                    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
                    if (!enc) return 0;
                    const uint32_t y_pack = 16u * rows_pad > pool_pad ? 16u * rows_pad : pool_pad;
                    [enc setComputePipelineState:p_pack];
                    [enc setBytes:&args length:sizeof(args) atIndex:0];
                    [enc setBuffer:ds4_gpu_tensor_buffer(query) offset:ds4_gpu_tensor_offset(query) atIndex:1];
                    [enc setBuffer:ds4_gpu_tensor_buffer(pool) offset:ds4_gpu_tensor_offset(pool) atIndex:2];
                    [enc setBuffer:g_hy4_sel_half_scratch offset:0 atIndex:3];
                    [enc setBuffer:g_hy4_sel_half_scratch offset:(NSUInteger)qh_bytes atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, (y_pack + 3u) / 4u, 2)
                         threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc setComputePipelineState:p_score];
                    [enc setBytes:&args length:sizeof(args) atIndex:0];
                    [enc setBuffer:g_hy4_sel_half_scratch offset:0 atIndex:1];
                    [enc setBuffer:g_hy4_sel_half_scratch offset:(NSUInteger)qh_bytes atIndex:2];
                    [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:ds4_gpu_tensor_offset(weights) atIndex:3];
                    [enc setBuffer:ds4_gpu_tensor_buffer(scores) offset:ds4_gpu_tensor_offset(scores) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((n_pool + 127u) / 128u, (rows + 63u) / 64u, 1)
                         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return ds4_gpu_finish_command_buffer(cb, owned, "HY4 prefill key pool scores");
                }
            }
        }
    }
    return ds4_gpu_hy4_select_score_tensor(scores, query, pool, weights, n_head, head_dim, n_pool, pos0, rows,
                                           ratio, tensor_units);
}

// layer: own: HY4-Flash scores heterogeneous batch sessions' key pools through sixteen heads on the tensor units in one dispatch
int ds4_gpu_hy4_select_score_batch_tensor(ds4_gpu_tensor *scores,
                                          uint32_t scores_stride,
                                          const ds4_gpu_tensor *query,
                                          const ds4_gpu_hy4_select_row *desc,
                                          const ds4_gpu_tensor *weights,
                                          uint32_t n_head, uint32_t head_dim,
                                          uint32_t ratio, uint32_t rows) {
    enum { CHUNK_MAX = 64u };
    if ((!g_initialized && !ds4_gpu_init()) || !ds4_gpu_hy4_select_score_nax_available()) return 0;
    if (!scores || !query || !desc || !weights || !rows || !scores_stride || n_head != 16u ||
        !head_dim || (head_dim % 16u) != 0u || !ratio)
        return 0;
    if (ds4_gpu_tensor_bytes(scores) < (uint64_t)rows * scores_stride * sizeof(float) ||
        ds4_gpu_tensor_bytes(query) < (uint64_t)rows * n_head * head_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(weights) < (uint64_t)rows * n_head * sizeof(float))
        return 0;
    typedef struct {
        uint64_t pool;
        uint32_t n_pool, pos0;
    } hy4_select_row_metal;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_select_score_nax_batch");
        if (!pipeline) return 0;
        const float scale = 1.0f / sqrtf((float)(head_dim * n_head));
        for (uint32_t r = 0; r < rows; r++) {
            const ds4_gpu_hy4_select_row *row = &desc[r];
            if (!row->pool || !row->n_pool || row->n_pool > scores_stride ||
                ds4_gpu_tensor_bytes(row->pool) < (uint64_t)row->n_pool * head_dim * sizeof(float))
                return 0;
            const uint64_t pa = ds4_gpu_buffer_address(ds4_gpu_tensor_buffer(row->pool),
                                                       ds4_gpu_tensor_offset(row->pool));
            if (!pa || (pa & 15u) != 0u) return 0;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        for (uint32_t r0 = 0; r0 < rows; r0 += CHUNK_MAX) {
            const uint32_t cn = rows - r0 < CHUNK_MAX ? rows - r0 : CHUNK_MAX;
            hy4_select_row_metal mdesc[CHUNK_MAX];
            id<MTLResource> res[CHUNK_MAX];
            uint32_t max_pool = 0u;
            for (uint32_t i = 0; i < cn; i++) {
                const ds4_gpu_hy4_select_row *row = &desc[r0 + i];
                id<MTLBuffer> pbuf = ds4_gpu_tensor_buffer(row->pool);
                const uint64_t pa = ds4_gpu_buffer_address(pbuf, ds4_gpu_tensor_offset(row->pool));
                mdesc[i] = (hy4_select_row_metal){ pa, row->n_pool, row->pos0 };
                if (row->n_pool > max_pool) max_pool = row->n_pool;
                res[i] = pbuf;
            }
            const struct { uint32_t rows, scores_stride, n_head, head_dim, ratio; float scale; } args = {
                cn, scores_stride, n_head, head_dim, ratio, scale,
            };
            const NSUInteger q_off = ds4_gpu_tensor_offset(query) + (NSUInteger)((uint64_t)r0 * n_head * head_dim * sizeof(float));
            const NSUInteger w_off = ds4_gpu_tensor_offset(weights) + (NSUInteger)((uint64_t)r0 * n_head * sizeof(float));
            const NSUInteger s_off = ds4_gpu_tensor_offset(scores) + (NSUInteger)((uint64_t)r0 * scores_stride * sizeof(float));
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBytes:mdesc length:(NSUInteger)cn * sizeof(mdesc[0]) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(query) offset:q_off atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:w_off atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(scores) offset:s_off atIndex:4];
            [enc useResources:res count:cn usage:MTLResourceUsageRead];
            [enc dispatchThreadgroups:MTLSizeMake((max_pool + 127u) / 128u, cn, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 batch key pool scores");
    }
}

// layer: own: HY4-Flash attends the members of the pools its indexer picked
int ds4_gpu_hy4_pool_expand_tensor(ds4_gpu_tensor *selected,
                                   const ds4_gpu_tensor *picked,
                                   uint32_t n_picked, uint32_t n_pool,
                                   uint32_t pos0, uint32_t rows, uint32_t ratio) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !picked || !n_picked || !ratio) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_pool_expand");
        if (!pipeline) return 0;
        const struct { uint32_t rows, n_pool, n_head, head_dim, pos0, ratio; float scale; } args = {
            rows, n_picked, 0, 0, pos0, ratio, 0.0f,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(picked) offset:ds4_gpu_tensor_offset(picked) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((rows * n_picked + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 key pool members");
    }
    (void)n_pool;
}

// layer: own: HY4-Flash picks its key pools by score then pool index in one threadgroup a row up to 512 pools of 65,536
bool ds4_gpu_hy4_topk_expand_takes(uint32_t n_top, uint32_t n_comp) {
    if (!g_initialized && !ds4_gpu_init()) return false;
    if (!n_top || n_top > 512u || n_top > n_comp || n_comp > HY4_TOPK_RADIX_POOLS) return false;
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_topk_expand");
    return pipeline && [pipeline maxTotalThreadsPerThreadgroup] >= 512u;
}

// layer: own: HY4-Flash picks its key pools by score then pool index and attends their members
int ds4_gpu_hy4_topk_expand_tensor(ds4_gpu_tensor *selected,
                                   const ds4_gpu_tensor *scores,
                                   uint32_t n_top, uint32_t n_comp,
                                   uint32_t pos0, uint32_t rows, uint32_t ratio) {
    if (!selected || !scores || !rows || !ratio || !ds4_gpu_hy4_topk_expand_takes(n_top, n_comp)) return 0;
    if (ds4_gpu_tensor_bytes(scores) < (uint64_t)rows * n_comp * sizeof(float) ||
        ds4_gpu_tensor_bytes(selected) < (uint64_t)rows * (n_top * ratio + ratio) * sizeof(uint32_t)) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_topk_expand");
        const struct { uint32_t rows, n_comp, n_top, pos0, ratio; } args = { rows, n_comp, n_top, pos0, ratio };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(scores) offset:ds4_gpu_tensor_offset(scores) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 key pool top-k and members");
    }
}

// layer: own: HY4-Flash selects and expands heterogeneous batch sessions' top key pools in one dispatch
int ds4_gpu_hy4_topk_expand_batch_tensor(ds4_gpu_tensor *selected,
                                         uint32_t sel_stride,
                                         const ds4_gpu_tensor *scores,
                                         uint32_t scores_stride,
                                         const ds4_gpu_hy4_topk_row *desc,
                                         uint32_t ratio, uint32_t rows) {
    enum { CHUNK_MAX = 64u };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !scores || !desc || !rows || !ratio || !scores_stride || !sel_stride) return 0;
    if (ds4_gpu_tensor_bytes(scores) < (uint64_t)rows * scores_stride * sizeof(float) ||
        ds4_gpu_tensor_bytes(selected) < (uint64_t)rows * sel_stride * sizeof(uint32_t)) return 0;
    typedef struct {
        uint32_t n_comp, n_top, pos0, pad0;
    } hy4_topk_row_metal;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_topk_expand_batch");
        if (!pipeline || [pipeline maxTotalThreadsPerThreadgroup] < 512u) return 0;
        for (uint32_t r = 0; r < rows; r++) {
            const ds4_gpu_hy4_topk_row *row = &desc[r];
            if (!ds4_gpu_hy4_topk_expand_takes(row->n_top, row->n_comp) ||
                row->n_comp > scores_stride ||
                (uint64_t)row->n_top * ratio + ratio > sel_stride)
                return 0;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        for (uint32_t r0 = 0; r0 < rows; r0 += CHUNK_MAX) {
            const uint32_t cn = rows - r0 < CHUNK_MAX ? rows - r0 : CHUNK_MAX;
            hy4_topk_row_metal mdesc[CHUNK_MAX];
            for (uint32_t i = 0; i < cn; i++) {
                const ds4_gpu_hy4_topk_row *row = &desc[r0 + i];
                mdesc[i] = (hy4_topk_row_metal){ row->n_comp, row->n_top, row->pos0, 0u };
            }
            const struct { uint32_t rows, scores_stride, sel_stride, ratio; } args = {
                cn, scores_stride, sel_stride, ratio,
            };
            const NSUInteger s_off = ds4_gpu_tensor_offset(scores) + (NSUInteger)((uint64_t)r0 * scores_stride * sizeof(float));
            const NSUInteger d_off = ds4_gpu_tensor_offset(selected) + (NSUInteger)((uint64_t)r0 * sel_stride * sizeof(uint32_t));
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBytes:mdesc length:(NSUInteger)cn * sizeof(mdesc[0]) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(scores) offset:s_off atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:d_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(cn, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 batch key pool top-k and members");
    }
}

// layer: own: HY4-Flash gathers its E4M3FN Engram rows from the resident table on the GPU
int ds4_gpu_hy4_engram_gather_tensor(ds4_gpu_tensor *out,
                                     ds4_gpu_tensor *bad,
                                     const ds4_gpu_tensor *ids,
                                     const void *table_map, uint64_t table_map_bytes,
                                     uint64_t table_offset, uint64_t table_rows,
                                     uint32_t cols, uint32_t head_dim, uint32_t rows,
                                     bool clear_bad) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !bad || !ids || !table_map || !table_map_bytes || !table_rows || !cols || !head_dim || !rows)
        return 0;
    if (table_rows > UINT64_MAX / (uint64_t)head_dim) return 0;
    const uint64_t table_bytes = table_rows * (uint64_t)head_dim;
    if (table_offset > table_map_bytes || table_bytes > table_map_bytes - table_offset) return 0;
    if ((uint64_t)cols > UINT64_MAX / (uint64_t)head_dim) return 0;
    const uint64_t row_elems = (uint64_t)cols * (uint64_t)head_dim;
    if (row_elems > UINT64_MAX / sizeof(float) || (uint64_t)rows > UINT64_MAX / (row_elems * sizeof(float)))
        return 0;
    const uint64_t ids_bytes = (uint64_t)rows * (uint64_t)cols * sizeof(uint32_t);
    const uint64_t out_bytes = (uint64_t)rows * row_elems * sizeof(float);
    if (ds4_gpu_tensor_bytes(ids) < ids_bytes ||
        ds4_gpu_tensor_bytes(out) < out_bytes ||
        ds4_gpu_tensor_bytes(bad) < sizeof(uint32_t) ||
        (ds4_gpu_tensor_offset(ids) & 3u) != 0 ||
        (ds4_gpu_tensor_offset(out) & 3u) != 0 ||
        (ds4_gpu_tensor_offset(bad) & 3u) != 0)
        return 0;
    uint64_t table_inner = 0;
    id<MTLBuffer> table_buf = ds4_gpu_wrap_model_range(table_map, table_map_bytes, table_offset,
                                                       table_bytes, &table_inner);
    if (!table_buf) return 0;
    const uint64_t base_inner = table_inner & ~15ull;
    const uint32_t byte_bias = (uint32_t)(table_inner - base_inner);
    @autoreleasepool {
        if (clear_bad && !ds4_gpu_zero_or_copy_tensor_ordered(bad, NULL, sizeof(uint32_t), "HY4 Engram flag clear"))
            return 0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_engram_gather");
        if (!pipeline) return 0;
        const struct { uint64_t table_rows; uint32_t cols, rows, head_dim, byte_bias; } args = {
            table_rows, cols, rows, head_dim, byte_bias,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(ids) offset:ds4_gpu_tensor_offset(ids) atIndex:1];
        [enc setBuffer:table_buf offset:(NSUInteger)base_inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(bad) offset:ds4_gpu_tensor_offset(bad) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cols, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 Engram gather");
    }
}

// layer: own: HY4-Flash norms each looked-up Engram row under its own head weight
int ds4_gpu_hy4_engram_lookup_tensor(ds4_gpu_tensor *out,
                                     const ds4_gpu_tensor *rows_in,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t lookup_norm_offset,
                                     const ds4_gpu_tensor *valid,
                                     uint32_t cols, uint32_t head_dim, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !rows_in || !valid || !model_map || !rows || !cols || !head_dim) return 0;
    const uint64_t norm_bytes = (uint64_t)cols * head_dim * sizeof(float);
    if (lookup_norm_offset > model_size || norm_bytes > model_size - lookup_norm_offset) return 0;
    uint64_t norm_inner = 0;
    id<MTLBuffer> lookup_norm = ds4_gpu_wrap_model_range(model_map, model_size, lookup_norm_offset,
                                                         norm_bytes, &norm_inner);
    if (!lookup_norm) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_engram_lookup");
        if (!pipeline) return 0;
        const struct { uint32_t rows, cols, head_dim; float eps; } args = { rows, cols, head_dim, FLT_EPSILON };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows_in) offset:ds4_gpu_tensor_offset(rows_in) atIndex:1];
        [enc setBuffer:lookup_norm offset:norm_inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(valid) offset:ds4_gpu_tensor_offset(valid) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cols, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 Engram lookup");
    }
}

// layer: own: HY4-Flash's Engram gate is sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
int ds4_gpu_hy4_engram_gate_tensor(ds4_gpu_tensor *gate,
                                   const ds4_gpu_tensor *x,
                                   const ds4_gpu_tensor *kv,
                                   const void *model_map, uint64_t model_size,
                                   uint64_t gate_w_offset,
                                   uint32_t n_embd, uint32_t n_hc, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!gate || !x || !kv || !model_map || !rows || !n_embd || !n_hc) return 0;
    const uint64_t w_bytes = (uint64_t)n_hc * n_embd * sizeof(float);
    if (gate_w_offset > model_size || w_bytes > model_size - gate_w_offset) return 0;
    uint64_t w_inner = 0;
    id<MTLBuffer> gate_w = ds4_gpu_wrap_model_range(model_map, model_size, gate_w_offset, w_bytes, &w_inner);
    if (!gate_w) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_engram_gate");
        if (!pipeline) return 0;
        const struct { uint32_t rows, n_embd, n_hc; float eps, inv_sqrt_embd; } args = {
            rows, n_embd, n_hc, FLT_EPSILON, 1.0f / sqrtf((float)n_embd),
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv) offset:ds4_gpu_tensor_offset(kv) atIndex:2];
        [enc setBuffer:gate_w offset:w_inner atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:ds4_gpu_tensor_offset(gate) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_hc, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 Engram gate");
    }
}

// layer: own: HY4-Flash scales its Engram value by a gate and a per-stream offset
int ds4_gpu_hy4_engram_delta_tensor(ds4_gpu_tensor *hc,
                                    const ds4_gpu_tensor *kv,
                                    const ds4_gpu_tensor *gate,
                                    const ds4_gpu_tensor *any_valid,
                                    const void *model_map, uint64_t model_size,
                                    uint64_t pre_gamma_offset, uint64_t hc_scale_offset,
                                    uint32_t n_embd, uint32_t n_hc, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!hc || !kv || !gate || !any_valid || !model_map || !rows || !n_embd || !n_hc) return 0;
    const uint64_t gamma_bytes = (uint64_t)n_embd * sizeof(float);
    const uint64_t scale_bytes = (uint64_t)n_hc * n_embd * sizeof(float);
    if (pre_gamma_offset > model_size || gamma_bytes > model_size - pre_gamma_offset ||
        hc_scale_offset > model_size || scale_bytes > model_size - hc_scale_offset)
        return 0;
    uint64_t gamma_inner = 0, scale_inner = 0;
    id<MTLBuffer> pre_gamma = ds4_gpu_wrap_model_range(model_map, model_size, pre_gamma_offset,
                                                       gamma_bytes, &gamma_inner);
    id<MTLBuffer> hc_scale = ds4_gpu_wrap_model_range(model_map, model_size, hc_scale_offset,
                                                      scale_bytes, &scale_inner);
    if (!pre_gamma || !hc_scale) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_engram_delta");
        if (!pipeline) return 0;
        const struct { uint32_t rows, n_embd, n_hc; float eps; } args = { rows, n_embd, n_hc, FLT_EPSILON };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv) offset:ds4_gpu_tensor_offset(kv) atIndex:1];
        [enc setBuffer:pre_gamma offset:gamma_inner atIndex:2];
        [enc setBuffer:hc_scale offset:scale_inner atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:ds4_gpu_tensor_offset(gate) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(any_valid) offset:ds4_gpu_tensor_offset(any_valid) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(hc) offset:ds4_gpu_tensor_offset(hc) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 Engram delta");
    }
}

// layer: own: HY4-Flash's KV row is a 512-wide latent plus 64 rotary values, the latent normed as it leaves
int ds4_gpu_hy4_kv_norm_tensor(ds4_gpu_tensor *latent, ds4_gpu_tensor *rot, const ds4_gpu_tensor *kv,
                               const void *model_map, uint64_t model_size, uint64_t weight_offset,
                               uint32_t latent_w, uint32_t rot_w, uint32_t rows, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!latent || !rot || !kv || !rows || !latent_w || (latent_w & 3u) || !rot_w) return 0;
    const uint64_t w_bytes = (uint64_t)latent_w * sizeof(float);
    if (weight_offset > model_size || w_bytes > model_size - weight_offset) return 0;
    uint64_t w_inner = 0;
    id<MTLBuffer> w = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, w_bytes, &w_inner);
    if (!w) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_kv_norm");
        if (!pipeline) return 0;
        const struct { uint32_t rows, latent, rot; int32_t n; float eps; } args = {
            rows, latent_w, rot_w, (int32_t)latent_w, eps,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv) offset:ds4_gpu_tensor_offset(kv) atIndex:1];
        [enc setBuffer:w offset:(NSUInteger)w_inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(latent) offset:ds4_gpu_tensor_offset(latent) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(rot) offset:ds4_gpu_tensor_offset(rot) atIndex:4];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(latent_w), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 KV norm");
    }
}

// layer: own: HY4-Flash norms its KV latent, ropes its rotary values and stores both rows in one pass
int ds4_gpu_hy4_kv_fold_tensor(ds4_gpu_tensor *ring_latent, ds4_gpu_tensor *ring_rot, ds4_gpu_tensor *latent,
                               ds4_gpu_tensor *rot, const ds4_gpu_tensor *kv, const void *model_map,
                               uint64_t model_size, uint64_t weight_offset, uint32_t latent_w, uint32_t rot_w,
                               uint32_t ring, uint32_t pos0, uint32_t rope_pos0, uint32_t n_ctx_orig,
                               float rope_base, uint32_t rows, float eps, bool ring_half) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ring_latent || !ring_rot || !latent || !rot || !kv || !rows || !ring || !latent_w || (latent_w & 3u) ||
        !rot_w || (rot_w & 1u)) return 0;
    if (ds4_gpu_tensor_bytes(ring_latent) < (uint64_t)ring * latent_w * (ring_half ? 2u : 4u) ||
        ds4_gpu_tensor_bytes(ring_rot) < (uint64_t)ring * rot_w * (ring_half ? 2u : 4u)) return 0;
    const uint64_t w_bytes = (uint64_t)latent_w * sizeof(float);
    if (weight_offset > model_size || w_bytes > model_size - weight_offset) return 0;
    uint64_t w_inner = 0;
    id<MTLBuffer> w = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, w_bytes, &w_inner);
    if (!w) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline(ring_half ? "kernel_hy4_kv_fold_h" : "kernel_hy4_kv_fold");
        if (!pipeline) return 0;
        const struct { uint32_t rows, latent, rot, ring, pos0; } args = { rows, latent_w, rot_w, ring, pos0 };
        const uint64_t row_bytes = (uint64_t)rot_w * sizeof(float);
        const ds4_gpu_rope_affine_pair_args rope = {
            .row_bytes = row_bytes,
            .token_bytes = row_bytes,
            .head_dim = (int32_t)rot_w,
            .n_dims = (int32_t)rot_w,
            .n_ctx_orig = (int32_t)n_ctx_orig,
            .inverse = 0,
            .pos0 = rope_pos0,
            .pos_step = 1u,
            .freq_base = rope_base,
            .freq_scale = 1.0f,
            .ext_factor = 0.0f,
            .attn_factor = 1.0f,
            .beta_fast = 0.0f,
            .beta_slow = 0.0f,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBytes:&rope length:sizeof(rope) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv) offset:ds4_gpu_tensor_offset(kv) atIndex:2];
        [enc setBuffer:w offset:(NSUInteger)w_inner atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(latent) offset:ds4_gpu_tensor_offset(latent) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(rot) offset:ds4_gpu_tensor_offset(rot) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(ring_latent) offset:ds4_gpu_tensor_offset(ring_latent) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(ring_rot) offset:ds4_gpu_tensor_offset(ring_rot) atIndex:7];
        [enc setBytes:&eps length:sizeof(eps) atIndex:8];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(latent_w), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 KV norm, rope and store");
    }
}

// layer: own: HY4-Flash norms, ropes and stores each batch session's KV row into its own ring in one dispatch
int ds4_gpu_hy4_kv_fold_batch_tensor(const ds4_gpu_hy4_kv_fold_row *desc, ds4_gpu_tensor *latent,
                                     ds4_gpu_tensor *rot, const ds4_gpu_tensor *kv, const void *model_map,
                                     uint64_t model_size, uint64_t weight_offset, uint32_t latent_w, uint32_t rot_w,
                                     uint32_t n_ctx_orig, float rope_base, uint32_t rows, float eps, bool ring_half) {
    enum { CHUNK_MAX = 64u };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!desc || !latent || !rot || !kv || !model_map || !rows || !latent_w || (latent_w & 3u) ||
        !rot_w || (rot_w & 1u) || (rows > 1u && (rot_w & 3u)))
        return 0;
    const uint64_t total_w = (uint64_t)latent_w + rot_w;
    if (ds4_gpu_tensor_bytes(kv) < (uint64_t)rows * total_w * sizeof(float) ||
        ds4_gpu_tensor_bytes(latent) < (uint64_t)rows * latent_w * sizeof(float) ||
        ds4_gpu_tensor_bytes(rot) < (uint64_t)rows * rot_w * sizeof(float)) return 0;
    const uint64_t w_bytes = (uint64_t)latent_w * sizeof(float);
    if (weight_offset > model_size || w_bytes > model_size - weight_offset) return 0;
    uint64_t w_inner = 0;
    id<MTLBuffer> w = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, w_bytes, &w_inner);
    if (!w) return 0;
    typedef struct {
        uint64_t ring_latent, ring_rot;
        uint32_t ring, pos0, rope_pos0, pad0;
    } hy4_kv_fold_metal;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline(ring_half ? "kernel_hy4_kv_fold_batch_h" : "kernel_hy4_kv_fold_batch");
        if (!pipeline) return 0;
        const uint64_t elem = ring_half ? sizeof(uint16_t) : sizeof(float);
        const uint64_t row_bytes = (uint64_t)rot_w * sizeof(float);
        const ds4_gpu_rope_affine_pair_args rope = {
            .row_bytes = row_bytes,
            .token_bytes = row_bytes,
            .head_dim = (int32_t)rot_w,
            .n_dims = (int32_t)rot_w,
            .n_ctx_orig = (int32_t)n_ctx_orig,
            .inverse = 0,
            .pos0 = 0u,
            .pos_step = 1u,
            .freq_base = rope_base,
            .freq_scale = 1.0f,
            .ext_factor = 0.0f,
            .attn_factor = 1.0f,
            .beta_fast = 0.0f,
            .beta_slow = 0.0f,
        };
        const NSUInteger nth = ds4_gpu_rms_norm_threads(latent_w);
        for (uint32_t r = 0; r < rows; r++) {
            const ds4_gpu_hy4_kv_fold_row *row = &desc[r];
            if (!row->ring || !row->ring_latent || !row->ring_rot) return 0;
            if (ds4_gpu_tensor_bytes(row->ring_latent) < (uint64_t)row->ring * latent_w * elem ||
                ds4_gpu_tensor_bytes(row->ring_rot) < (uint64_t)row->ring * rot_w * elem)
                return 0;
            const uint64_t la = ds4_gpu_buffer_address(ds4_gpu_tensor_buffer(row->ring_latent),
                                                       ds4_gpu_tensor_offset(row->ring_latent));
            const uint64_t ra = ds4_gpu_buffer_address(ds4_gpu_tensor_buffer(row->ring_rot),
                                                       ds4_gpu_tensor_offset(row->ring_rot));
            if (!la || !ra || (la & (elem - 1u)) != 0u || (ra & (elem - 1u)) != 0u) return 0;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        for (uint32_t r0 = 0; r0 < rows; r0 += CHUNK_MAX) {
            const uint32_t cn = rows - r0 < CHUNK_MAX ? rows - r0 : CHUNK_MAX;
            hy4_kv_fold_metal mdesc[CHUNK_MAX];
            id<MTLResource> res[2u * CHUNK_MAX];
            for (uint32_t i = 0; i < cn; i++) {
                const ds4_gpu_hy4_kv_fold_row *row = &desc[r0 + i];
                id<MTLBuffer> lbuf = ds4_gpu_tensor_buffer(row->ring_latent);
                id<MTLBuffer> rbuf = ds4_gpu_tensor_buffer(row->ring_rot);
                const uint64_t la = ds4_gpu_buffer_address(lbuf, ds4_gpu_tensor_offset(row->ring_latent));
                const uint64_t ra = ds4_gpu_buffer_address(rbuf, ds4_gpu_tensor_offset(row->ring_rot));
                mdesc[i] = (hy4_kv_fold_metal){ la, ra, row->ring, row->pos0, row->rope_pos0, 0u };
                res[2u * i] = lbuf;
                res[2u * i + 1u] = rbuf;
            }
            const struct { uint32_t rows, latent, rot, ring, pos0; } args = { cn, latent_w, rot_w, 0u, 0u };
            const NSUInteger kv_off = ds4_gpu_tensor_offset(kv) + (NSUInteger)((uint64_t)r0 * total_w * sizeof(float));
            const NSUInteger lat_off = ds4_gpu_tensor_offset(latent) + (NSUInteger)((uint64_t)r0 * latent_w * sizeof(float));
            const NSUInteger rot_off = ds4_gpu_tensor_offset(rot) + (NSUInteger)((uint64_t)r0 * rot_w * sizeof(float));
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBytes:&rope length:sizeof(rope) atIndex:1];
            [enc setBytes:mdesc length:(NSUInteger)cn * sizeof(mdesc[0]) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(kv) offset:kv_off atIndex:3];
            [enc setBuffer:w offset:(NSUInteger)w_inner atIndex:4];
            [enc setBuffer:ds4_gpu_tensor_buffer(latent) offset:lat_off atIndex:5];
            [enc setBuffer:ds4_gpu_tensor_buffer(rot) offset:rot_off atIndex:6];
            [enc setBytes:&eps length:sizeof(eps) atIndex:7];
            [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
            [enc useResources:res count:2u * cn usage:MTLResourceUsageWrite];
            [enc dispatchThreadgroups:MTLSizeMake(cn, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 batch KV norm, rope and store");
    }
}

static int16_t hy4_ride_nsg(uint32_t in_dim, uint32_t out_dim) {
    ds4_gpu_mv_dispatch dispatch = ds4_gpu_make_q8_0_mv_dispatch();
    if (out_dim > 65536u) dispatch.nsg = 8;
    return ds4_gpu_q8_0_mv_nsg_for_k(dispatch.nsg, in_dim);
}

// layer: own: HY4-Flash's q_b carries the KV fold only where the matvec's threadgroup is the fold's own thread count
int ds4_gpu_hy4_qb_kv_fold_available(uint32_t in_dim, uint32_t out_dim, uint32_t latent_w) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return !ds4_gpu_store_bf16_wanted() && latent_w &&
           (NSUInteger)hy4_ride_nsg(in_dim, out_dim) * 32u == ds4_gpu_rms_norm_threads(latent_w);
}

// layer: own: HY4-Flash's q_b matvec, or its q_b and indexer q_b join, carries the KV fold as one more threadgroup
int ds4_gpu_hy4_qb_kv_fold_tensor(ds4_gpu_tensor *q, uint64_t q_offset, uint32_t q_out, ds4_gpu_tensor *iq,
                                  uint64_t iq_offset, uint32_t iq_out, const ds4_gpu_tensor *x, uint32_t in_dim,
                                  ds4_gpu_tensor *ring_latent, ds4_gpu_tensor *ring_rot, ds4_gpu_tensor *latent,
                                  ds4_gpu_tensor *rot, const ds4_gpu_tensor *kv, const void *model_map,
                                  uint64_t model_size, uint64_t norm_offset, uint32_t latent_w, uint32_t rot_w,
                                  uint32_t ring, uint32_t pos0, uint32_t rope_pos0, uint32_t n_ctx_orig,
                                  float rope_base, float eps, bool ring_half) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!q || !x || !ring_latent || !ring_rot || !latent || !rot || !kv || !model_map || !q_out || !in_dim ||
        (in_dim & 31u) || q_out > 65536u || (iq && (!iq_out || iq_out > 65536u)) || !ring || !latent_w ||
        (latent_w & 3u) || !rot_w || (rot_w & 1u) ||
        !ds4_gpu_hy4_qb_kv_fold_available(in_dim, iq ? (q_out > iq_out ? q_out : iq_out) : q_out, latent_w) ||
        (iq && hy4_ride_nsg(in_dim, q_out) != ds4_gpu_matvec_join_nsg(in_dim)) ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(q) < (uint64_t)q_out * sizeof(float) ||
        (iq && ds4_gpu_tensor_bytes(iq) < (uint64_t)iq_out * sizeof(float)) ||
        ds4_gpu_tensor_bytes(kv) < (uint64_t)(latent_w + rot_w) * sizeof(float) ||
        ds4_gpu_tensor_bytes(latent) < (uint64_t)latent_w * sizeof(float) ||
        ds4_gpu_tensor_bytes(rot) < (uint64_t)rot_w * sizeof(float) ||
        ds4_gpu_tensor_bytes(ring_latent) < (uint64_t)ring * latent_w * (ring_half ? 2u : 4u) ||
        ds4_gpu_tensor_bytes(ring_rot) < (uint64_t)ring * rot_w * (ring_half ? 2u : 4u)) return 0;
    const uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 34u, w_bytes = (uint64_t)latent_w * sizeof(float);
    const uint32_t outs[2] = { q_out, iq_out };
    const uint64_t offs[2] = { q_offset, iq_offset };
    const int n = iq ? 2 : 1;
    uint64_t inner[2] = { 0, 0 }, w_inner = 0;
    id<MTLBuffer> wbuf[2] = { nil, nil };
    for (int i = 0; i < n; i++) {
        const uint64_t bytes = (uint64_t)outs[i] * row_bytes;
        if (offs[i] > model_size || bytes > model_size - offs[i]) return 0;
        wbuf[i] = ds4_gpu_wrap_model_range(model_map, model_size, offs[i], bytes, &inner[i]);
        if (!wbuf[i]) return 0;
    }
    if (norm_offset > model_size || w_bytes > model_size - norm_offset) return 0;
    id<MTLBuffer> w = ds4_gpu_wrap_model_range(model_map, model_size, norm_offset, w_bytes, &w_inner);
    if (!w) return 0;
    @autoreleasepool {
        ds4_gpu_mv_dispatch dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        dispatch.nsg = hy4_ride_nsg(in_dim, q_out);
        const char *name = iq ? (ring_half ? "kernel_hy4_qb_join_kv_fold_r2_h" : "kernel_hy4_qb_join_kv_fold_r2")
                              : (ring_half ? "kernel_hy4_qb_kv_fold_r2_h" : "kernel_hy4_qb_kv_fold_r2");
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(name, dispatch.nsg);
        if (!pipeline) return 0;
        ds4_gpu_q8_0_matvec_args args[2];
        struct { uint32_t end[4]; uint32_t q6_k[4]; } join = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
        uint64_t groups = 0;
        for (int i = 0; i < n; i++) {
            args[i] = ds4_gpu_make_q8_0_mv_args(in_dim, outs[i]);
            args[i].nb01 = row_bytes;
            args[i].nr0 = dispatch.nr0;
            groups += ((uint64_t)outs[i] + (uint64_t)dispatch.nr0 - 1u) / (uint64_t)dispatch.nr0;
            join.end[i] = (uint32_t)groups;
        }
        for (int i = n; i < 4; i++) join.end[i] = (uint32_t)groups;
        const struct { uint32_t rows, latent, rot, ring, pos0; } store = { 1u, latent_w, rot_w, ring, pos0 };
        const uint64_t rope_row = (uint64_t)rot_w * sizeof(float);
        const ds4_gpu_rope_affine_pair_args rope = {
            .row_bytes = rope_row,
            .token_bytes = rope_row,
            .head_dim = (int32_t)rot_w,
            .n_dims = (int32_t)rot_w,
            .n_ctx_orig = (int32_t)n_ctx_orig,
            .inverse = 0,
            .pos0 = rope_pos0,
            .pos_step = 1u,
            .freq_base = rope_base,
            .freq_scale = 1.0f,
            .ext_factor = 0.0f,
            .attn_factor = 1.0f,
            .beta_fast = 0.0f,
            .beta_slow = 0.0f,
        };
        ds4_gpu_tensor *const out[2] = { q, iq };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        NSUInteger at = 0;
        if (iq) {
            [enc setBytes:&join length:sizeof(join) atIndex:0];
            for (int slot = 0; slot < 4; slot++) {
                const int i = slot < n ? slot : n - 1;
                [enc setBytes:&args[i] length:sizeof(args[i]) atIndex:(NSUInteger)(1 + slot)];
                [enc setBuffer:wbuf[i] offset:(NSUInteger)inner[i] atIndex:(NSUInteger)(5 + slot)];
                [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:(NSUInteger)(9 + slot)];
                [enc setBuffer:ds4_gpu_tensor_buffer(out[i]) offset:ds4_gpu_tensor_offset(out[i])
                       atIndex:(NSUInteger)(13 + slot)];
            }
            at = 17;
        } else {
            [enc setBytes:&args[0] length:sizeof(args[0]) atIndex:0];
            [enc setBuffer:wbuf[0] offset:(NSUInteger)inner[0] atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:3];
            at = 4;
        }
        [enc setBytes:&store length:sizeof(store) atIndex:at];
        [enc setBytes:&rope length:sizeof(rope) atIndex:at + 1u];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv) offset:ds4_gpu_tensor_offset(kv) atIndex:at + 2u];
        [enc setBuffer:w offset:(NSUInteger)w_inner atIndex:at + 3u];
        [enc setBuffer:ds4_gpu_tensor_buffer(latent) offset:ds4_gpu_tensor_offset(latent) atIndex:at + 4u];
        [enc setBuffer:ds4_gpu_tensor_buffer(rot) offset:ds4_gpu_tensor_offset(rot) atIndex:at + 5u];
        [enc setBuffer:ds4_gpu_tensor_buffer(ring_latent) offset:ds4_gpu_tensor_offset(ring_latent) atIndex:at + 6u];
        [enc setBuffer:ds4_gpu_tensor_buffer(ring_rot) offset:ds4_gpu_tensor_offset(ring_rot) atIndex:at + 7u];
        [enc setBytes:&eps length:sizeof(eps) atIndex:at + 8u];
        [enc setThreadgroupMemoryLength:dispatch.smem > 32u * sizeof(float) ? dispatch.smem : 32u * sizeof(float)
                                atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)groups + 1u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, iq ? "HY4 q_b and indexer q_b join with the KV fold"
                                                           : "HY4 q_b matvec with the KV fold");
    }
}

// layer: own: HY4-Flash's v_b row dot gates each output by its own sigmoid as it writes it, so the gate needs no dispatch
int ds4_gpu_hy4_rowdot_gate_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *gate,
                                   const void *model_map, uint64_t model_size, uint64_t weight_offset,
                                   uint32_t n_head, uint32_t n_in, uint32_t x_stride, uint32_t n_out, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !gate || !model_map || !rows || !n_head || !n_out || !n_in || (n_in % 32u) || x_stride < n_in)
        return 0;
    const uint64_t row_bytes = (uint64_t)(n_in / 32u) * 34u, bytes = row_bytes * n_out * n_head;
    const uint64_t n = (uint64_t)rows * n_head * n_out;
    if (weight_offset > model_size || bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)rows * n_head * x_stride * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < n * sizeof(float) || ds4_gpu_tensor_bytes(gate) < n * sizeof(float)) return 0;
    uint64_t inner = 0;
    id<MTLBuffer> weight = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, bytes, &inner);
    if (!weight) return 0;
    @autoreleasepool {
        const struct {
            uint32_t n_head, kv_lora_dim, qk_nope, qk_dim, row_bytes, weight_type, q_row_floats, out_row_floats;
        } args = {
            n_head, n_out, n_in, x_stride, (uint32_t)row_bytes, DS4_METAL_TENSOR_Q8_0, n_head * x_stride,
            n_head * n_out,
        };
        const int reuse_env = ds4_gpu_env_bool("DS4_CORE_HEAD_ROWDOT_ROWS");
        const bool reuse_rows = rows >= 2u && (reuse_env < 0 || reuse_env != 0);
        const uint32_t full = reuse_rows ? rows / 8u : 0u;
        const uint32_t rem = reuse_rows ? rows % 8u : 0u;
        id<MTLComputePipelineState> p8 = nil, pr = nil, pipeline = nil;
        if (reuse_rows) {
            if (full) {
                p8 = ds4_gpu_get_pipeline("kernel_hy4_rowdot_gate_t8");
                if (!p8) return 0;
            }
            if (rem) {
                char fn[40];
                if (rem >= 2u) snprintf(fn, sizeof(fn), "kernel_hy4_rowdot_gate_t%u", rem);
                else snprintf(fn, sizeof(fn), "kernel_hy4_rowdot_gate");
                pr = ds4_gpu_get_pipeline(fn);
                if (!pr) return 0;
            }
        } else {
            pipeline = ds4_gpu_get_pipeline("kernel_hy4_rowdot_gate");
            if (!pipeline) return 0;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        if (reuse_rows) {
            if (full) {
                [enc setComputePipelineState:p8];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:weight offset:(NSUInteger)inner atIndex:1];
                [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
                [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
                [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:ds4_gpu_tensor_offset(gate) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_head, (n_out + 7u) / 8u, full)
                     threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            if (rem) {
                const uint64_t done = (uint64_t)full * 8u;
                const NSUInteger xoff = ds4_gpu_tensor_offset(x) + (NSUInteger)(done * args.q_row_floats * sizeof(float));
                const NSUInteger ooff = ds4_gpu_tensor_offset(out) + (NSUInteger)(done * args.out_row_floats * sizeof(float));
                const NSUInteger goff = ds4_gpu_tensor_offset(gate) + (NSUInteger)(done * args.out_row_floats * sizeof(float));
                [enc setComputePipelineState:pr];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:weight offset:(NSUInteger)inner atIndex:1];
                [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:xoff atIndex:2];
                [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ooff atIndex:3];
                [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:goff atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_head, (n_out + 7u) / 8u, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
        } else {
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:weight offset:(NSUInteger)inner atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:ds4_gpu_tensor_offset(gate) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_head, (n_out + 7u) / 8u, rows)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 v_b row dot with the attention gate");
    }
}

// layer: own: HY4-Flash's k_b row dot carries q's rope as one more threadgroup a head, every head of the row
int ds4_gpu_hy4_rowdot_q_rope_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *q, const void *model_map,
                                     uint64_t model_size, uint64_t weight_offset, uint32_t n_head, uint32_t n_in,
                                     uint32_t q_stride, uint32_t n_out, uint32_t rot_w, uint32_t rope_pos0,
                                     uint32_t n_ctx_orig, float rope_base) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !q || !model_map || !n_head || !n_out || !n_in || (n_in % 32u) || q_stride < n_in + rot_w ||
        !rot_w || (rot_w & 1u)) return 0;
    const uint64_t row_bytes = (uint64_t)(n_in / 32u) * 34u, bytes = row_bytes * n_out * n_head;
    if (weight_offset > model_size || bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(q) < (uint64_t)n_head * q_stride * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_head * n_out * sizeof(float)) return 0;
    uint64_t inner = 0;
    id<MTLBuffer> weight = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, bytes, &inner);
    if (!weight) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_rowdot_q_rope");
        if (!pipeline) return 0;
        const struct {
            uint32_t n_head, kv_lora_dim, qk_nope, qk_dim, row_bytes, weight_type, q_row_floats, out_row_floats;
        } args = {
            n_head, n_out, n_in, q_stride, (uint32_t)row_bytes, DS4_METAL_TENSOR_Q8_0, n_head * q_stride,
            n_head * n_out,
        };
        const uint64_t rope_row = (uint64_t)q_stride * sizeof(float);
        const ds4_gpu_rope_affine_pair_args rope = {
            .row_bytes = rope_row,
            .token_bytes = (uint64_t)n_head * rope_row,
            .head_dim = (int32_t)q_stride,
            .n_dims = (int32_t)rot_w,
            .n_ctx_orig = (int32_t)n_ctx_orig,
            .inverse = 0,
            .pos0 = rope_pos0,
            .pos_step = 1u,
            .freq_base = rope_base,
            .freq_scale = 1.0f,
            .ext_factor = 0.0f,
            .attn_factor = 1.0f,
            .beta_fast = 0.0f,
            .beta_slow = 0.0f,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weight offset:(NSUInteger)inner atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setBytes:&rope length:sizeof(rope) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_head, (n_out + 7u) / 8u + 1u, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 head row dot with q's rope");
    }
}

// layer: own: HY4-Flash keeps one latent ring and one rotary ring per layer
int ds4_gpu_hy4_kv_store_tensor(ds4_gpu_tensor *ring_latent, ds4_gpu_tensor *ring_rot,
                                const ds4_gpu_tensor *latent, const ds4_gpu_tensor *rot,
                                uint32_t latent_w, uint32_t rot_w, uint32_t ring,
                                uint32_t pos0, uint32_t rows, bool ring_half) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ring_latent || !ring_rot || !latent || !rot || !rows || !ring) return 0;
    if (ds4_gpu_tensor_bytes(ring_latent) < (uint64_t)ring * latent_w * (ring_half ? 2u : 4u) ||
        ds4_gpu_tensor_bytes(ring_rot) < (uint64_t)ring * rot_w * (ring_half ? 2u : 4u)) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline(ring_half ? "kernel_hy4_kv_store_h" : "kernel_hy4_kv_store");
        if (!pipeline) return 0;
        const struct {
            uint32_t rows, latent, rot, ring, pos0;
        } args = { rows, latent_w, rot_w, ring, pos0 };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(latent) offset:ds4_gpu_tensor_offset(latent) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(rot) offset:ds4_gpu_tensor_offset(rot) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(ring_latent) offset:ds4_gpu_tensor_offset(ring_latent) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(ring_rot) offset:ds4_gpu_tensor_offset(ring_rot) atIndex:4];
        const uint64_t total = (uint64_t)rows * (latent_w + rot_w);
        [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 KV store");
    }
}

// layer: own: HY4-Flash gates each attention output element by its own sigmoid
int ds4_gpu_hy4_gate_mul_tensor(ds4_gpu_tensor *heads, const ds4_gpu_tensor *gate,
                                uint32_t n_head, uint32_t width, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !gate || !rows || !n_head || !width) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_gate_mul");
        if (!pipeline) return 0;
        const uint64_t n = (uint64_t)rows * n_head * width;
        const bool vec4 = (n & 3u) == 0u &&
            ((ds4_gpu_tensor_offset(gate) | ds4_gpu_tensor_offset(heads)) & 15u) == 0u;
        const struct { uint32_t rows, n_head, width, vec4; } args = { rows, n_head, width, vec4 ? 1u : 0u };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:ds4_gpu_tensor_offset(gate) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:2];
        const uint64_t nw = vec4 ? (n >> 2) : n;
        [enc dispatchThreadgroups:MTLSizeMake((nw + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 attention gate");
    }
}

// layer: own: HY4-Flash's head cut projects a rank's heads through their columns of the attention output
int ds4_gpu_hy4_attn_out_kslice_tensor(ds4_gpu_tensor *out,
                                       const void *model_map, uint64_t model_size,
                                       uint64_t weight_offset,
                                       uint32_t n_head, uint32_t head_w,
                                       uint32_t head0, uint32_t n_head_run,
                                       uint32_t out_dim, const ds4_gpu_tensor *heads,
                                       uint32_t rows) {
    if (!out || !heads || !rows || !n_head_run || head0 + n_head_run > n_head) return 0;
    const uint64_t W = (uint64_t)n_head * head_w, k_off = (uint64_t)head0 * head_w;
    const uint64_t k_cnt = (uint64_t)n_head_run * head_w, E = out_dim;
    for (uint32_t r = 0; r < rows;) {
        const uint32_t n = rows - r < 8u ? rows - r : 8u;
        ds4_gpu_tensor *o = ds4_gpu_tensor_view(out, (uint64_t)r * E * sizeof(float), (uint64_t)n * E * sizeof(float));
        const int ok = o && (n == 1u
            ? ds4_gpu_matmul_q8_0_kslice_tensor(o, model_map, model_size, weight_offset, W, k_off, k_cnt, E,
                                                heads, (uint64_t)r * W + k_off)
            : ds4_gpu_matmul_q8_0_kslice_tok_strided_tensor(o, model_map, model_size, weight_offset, W, k_off,
                                                            k_cnt, E, heads, (uint64_t)r * W + k_off, W, E, n));
        if (o) ds4_gpu_tensor_free(o);
        if (!ok) return 0;
        r += n;
    }
    return 1;
}

// layer: own: HY4-Flash applies per-session tail RoPE across heterogeneous batch rows in one dispatch
int ds4_gpu_hy4_rope_tail_batch_tensor(ds4_gpu_tensor *x, const uint32_t *row_pos, uint32_t rows, uint32_t heads,
                                       uint32_t head_dim, uint32_t n_rot, uint32_t n_ctx_orig, float freq_base) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || !row_pos || !rows || rows > 1024u || !heads || !head_dim || n_rot > head_dim || (n_rot & 1u) ||
        !(freq_base > 0.0f) || !isfinite(freq_base))
        return 0;
    if (n_rot == 0u) return 1;
    if ((uint64_t)heads > UINT64_MAX / head_dim ||
        (uint64_t)rows > UINT64_MAX / ((uint64_t)heads * head_dim) / sizeof(float))
        return 0;
    const uint64_t bytes = (uint64_t)rows * heads * head_dim * sizeof(float);
    if (ds4_gpu_tensor_bytes(x) < bytes) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_rope_tail_batch");
        if (!pipeline) return 0;
        const uint64_t row_bytes = (uint64_t)head_dim * sizeof(float);
        const ds4_gpu_rope_affine_pair_args rope = {
            .row_bytes = row_bytes,
            .token_bytes = (uint64_t)heads * row_bytes,
            .head_dim = (int32_t)head_dim,
            .n_dims = (int32_t)n_rot,
            .n_ctx_orig = (int32_t)n_ctx_orig,
            .inverse = 0,
            .pos0 = 0u,
            .pos_step = 1u,
            .freq_base = freq_base,
            .freq_scale = 1.0f,
            .ext_factor = 0.0f,
            .attn_factor = 1.0f,
            .beta_fast = 0.0f,
            .beta_slow = 0.0f,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        const NSUInteger nth = n_rot < 256u ? (NSUInteger)n_rot : 256u;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&rope length:sizeof(rope) atIndex:0];
        [enc setBytes:row_pos length:(NSUInteger)rows * sizeof(uint32_t) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 batch tail RoPE");
    }
}

// layer: own: HY4-Flash projects its per-head Q8_0 v_b on the tensor units and fuses the attention sigmoid gate on store
int ds4_gpu_hy4_head_mm_gate_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *gate,
                                         const void *model_map, uint64_t model_size, uint64_t weight_offset,
                                         uint32_t n_head, uint32_t n_head_total, uint32_t head0,
                                         uint32_t n_in, uint32_t x_stride, uint32_t n_out, uint32_t rows) {
    if (!out || !x || !gate || !model_map || !rows || rows > INT32_MAX || !n_head || n_head > INT32_MAX ||
        head0 > n_head_total || n_head > n_head_total - head0 ||
        ds4_gpu_tensor_offset(x) % (4u * sizeof(float)) ||
        ds4_gpu_tensor_offset(out) % sizeof(float) ||
        ds4_gpu_tensor_offset(gate) % sizeof(float)) return 0;
    if (ds4_gpu_store_bf16_wanted()) return 0;
    uint64_t row_bytes = 0;
    if (ds4_core_head_mm_format(DS4_METAL_TENSOR_Q8_0, n_in, x_stride, n_out, &row_bytes) < 0) return 0;
    ds4_core_head_layout layout;
    if (!ds4_core_head_layout_make(&layout, out, x, model_size, weight_offset, row_bytes,
                                   n_head_total, x_stride, n_out, rows))
        return 0;
    if (layout.x_row > INT32_MAX || ds4_gpu_tensor_bytes(gate) < rows * layout.out_row * sizeof(float)) return 0;
    const uint64_t span = (rows - 1u) * layout.x_row + (uint64_t)(n_head - 1u) * x_stride + n_in;
    if (span > ((uint64_t)UINT32_MAX + 1u) * 4u ||
        (!g_initialized && !ds4_gpu_init()) || !ds4_gpu_mpp_available()) return 0;
    @autoreleasepool {
        uint64_t inner = 0;
        id<MTLBuffer> weight = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, layout.weight_bytes,
                                                        &inner);
        if (!weight || inner % sizeof(uint16_t)) return 0;
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        const NSUInteger xoff = ds4_gpu_tensor_offset(x) + (NSUInteger)head0 * x_stride * sizeof(float);
        const NSUInteger x_bytes = [xbuf length];
        if (!xbuf || xoff > x_bytes || span > (x_bytes - xoff) / sizeof(float)) return 0;
        if (!ds4_gpu_ensure_scratch_buffer(&g_core_mm_x_half, &g_core_mm_x_half_bytes,
                                           (NSUInteger)(span * sizeof(uint16_t)),
                                           "core matmul half activations"))
            return 0;
        ds4_gpu_mul_mm_args args = {
            .ne00 = (int32_t)n_in,
            .ne02 = (int32_t)n_head,
            .nb01 = row_bytes,
            .nb02 = layout.head_bytes,
            .nb03 = layout.head_bytes * n_head,
            .ne12 = (int32_t)n_head,
            .nb10 = sizeof(float),
            .nb11 = layout.x_row * sizeof(float),
            .nb12 = (uint64_t)x_stride * sizeof(float),
            .nb13 = (uint64_t)n_head * x_stride * sizeof(float),
            .ne0 = (int32_t)n_out,
            .ne1 = (int32_t)rows,
            .r2 = 1,
            .r3 = 1,
            .dst_nb1 = layout.out_row,
            .dst_nb2 = n_out,
        };
        if (!ds4_core_mm_staged_fits(&args, 0)) return 0;
        uint64_t staged_bm = 64u;
        NSUInteger threads = 128u;
        const char *kname = "kernel_hy4_head_mm_staged_q8_0_gate";
        if ((args.ne00 % 64) != 0 || args.ne1 <= 16) {
            staged_bm = 16u;
            threads = 64u;
            kname = "kernel_hy4_head_mm_staged_bm16_q8_0_gate";
        } else if (args.ne1 <= 32) {
            staged_bm = 32u;
            kname = "kernel_hy4_head_mm_staged_bm32_q8_0_gate";
        }
        id<MTLComputePipelineState> convert = ds4_gpu_get_pipeline("kernel_core_f32_to_f16");
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(kname);
        if (!convert || !pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        const BOOL saved_conc = ds4_core_mm_pause_conc();
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) {
            ds4_core_mm_resume_conc(saved_conc);
            return 0;
        }
        [enc setComputePipelineState:convert];
        [enc setBuffer:xbuf offset:xoff atIndex:0];
        [enc setBuffer:g_core_mm_x_half offset:0 atIndex:1];
        [enc setBytes:&span length:sizeof(span) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((span + 1023u) / 1024u), 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        memset(&g_core_mm_x_half_holds, 0, sizeof(g_core_mm_x_half_holds));

        args.nb10 = sizeof(uint16_t);
        args.nb11 /= 2u;
        args.nb12 /= 2u;
        args.nb13 /= 2u;

        const NSUInteger head_off = (NSUInteger)head0 * n_out * sizeof(float);
        enc = ds4_gpu_compute_encoder(cb);
        if (!enc) {
            ds4_core_mm_resume_conc(saved_conc);
            return 0;
        }
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weight offset:(NSUInteger)(inner + (uint64_t)head0 * layout.head_bytes) atIndex:1];
        [enc setBuffer:g_core_mm_x_half offset:0 atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) + head_off atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:ds4_gpu_tensor_offset(gate) + head_off atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(((uint64_t)args.ne1 + staged_bm - 1u) / staged_bm),
                                              (NSUInteger)(((uint64_t)args.ne0 + 63u) / 64u),
                                              n_head)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        ds4_core_mm_resume_conc(saved_conc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 head matmul with attention gate");
    }
}

static bool hy4_moe_fast_exact_enabled(void) {
    const char *e = getenv("DS4_HY4_MOE_FAST_EXACT");
    return !(e && !strcmp(e, "0"));
}

static uint32_t hy4_moe_fast_exact_min_tokens(void) {
    const char *e = getenv("DS4_HY4_MOE_FAST_EXACT_MIN_TOKENS");
    if (e && *e) {
        char *end = NULL;
        const unsigned long v = strtoul(e, &end, 10);
        if (end != e && v >= 2ul && v <= 8ul) return (uint32_t)v;
    }
    return ds4_gpu_device_name_contains("Ultra") ? 5u : 3u;
}

// layer: faster than core: HY4-Flash 1536-wide (nb=6) grouped exact MoE computes 2 rows per half-simdgroup bit-exact across DFly2 verify windows (T>=3 on <=48-core GPUs, T>=5 on Ultra)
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
                                      bool compact) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!hy4_moe_fast_exact_enabled() || g_ssd_streaming_mode || g_batch_encoder_concurrent || g_tape_rec)
        return 0;
    if (!out_exact || !mid || !model_map || !selected || !weights || !x) return 0;
    if (in_dim != 1536u || mid_dim != 1536u || out_dim != 1536u) return 0;
    if (gate_type != DS4_METAL_TENSOR_Q4_K || up_type != DS4_METAL_TENSOR_Q4_K ||
        (down_type != DS4_METAL_TENSOR_Q4_K && down_type != DS4_METAL_TENSOR_Q6_K))
        return 0;
    const uint32_t min_tokens = hy4_moe_fast_exact_min_tokens();
    if (n_tokens < min_tokens || n_tokens > 8u || n_expert < 1u || n_expert > 32u ||
        n_total_expert < n_expert || n_total_expert > 1024u || (uint64_t)n_tokens * n_expert > 256u)
        return 0;
    if (compact && (n_expert > DS4_MOE_EXACT_COMPACT_MAX_SLOTS || (ds4_gpu_tensor_offset(out_exact) & 7u)))
        return 0;
    if (mid_token_stride < n_expert * mid_dim) return 0;
    if (gate_expert_bytes != (uint64_t)mid_dim * gate_row_bytes ||
        up_expert_bytes != (uint64_t)mid_dim * up_row_bytes ||
        down_expert_bytes != (uint64_t)out_dim * down_row_bytes)
        return 0;
    const uint64_t full_gate = (uint64_t)n_total_expert * gate_expert_bytes;
    const uint64_t full_up = (uint64_t)n_total_expert * up_expert_bytes;
    const uint64_t full_down = (uint64_t)n_total_expert * down_expert_bytes;
    if (gate_offset > model_size || full_gate > model_size - gate_offset ||
        up_offset > model_size || full_up > model_size - up_offset ||
        down_offset > model_size || full_down > model_size - down_offset)
        return 0;
    const uint64_t exact_row_bytes = compact ? ds4_moe_exact_compact_row_bytes(out_dim) : 0u;
    const uint64_t out_row_bytes = compact ? exact_row_bytes : (uint64_t)out_dim * sizeof(int64_t);
    const uint64_t x_bytes = (uint64_t)n_tokens * in_dim * sizeof(float);
    const uint64_t mid_bytes = ((uint64_t)(n_tokens - 1u) * mid_token_stride + (uint64_t)n_expert * mid_dim) * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tokens * out_row_bytes;
    const uint64_t sel_bytes = (uint64_t)n_tokens * n_expert * sizeof(int32_t);
    const uint64_t wts_bytes = (uint64_t)n_tokens * n_expert * sizeof(float);
    if (ds4_gpu_tensor_bytes(x) < x_bytes || ds4_gpu_tensor_bytes(mid) < mid_bytes ||
        ds4_gpu_tensor_bytes(out_exact) < out_bytes || ds4_gpu_tensor_bytes(selected) < sel_bytes ||
        ds4_gpu_tensor_bytes(weights) < wts_bytes)
        return 0;
    if (out_f32 && (g_tp_split_world >= 2 || ds4_gpu_tensor_bytes(out_f32) < (uint64_t)n_tokens * out_dim * sizeof(float)))
        return 0;

    selected = ds4_gpu_tp_slot_mask(selected, n_tokens, n_expert, layer_index);
    if (!selected) return 0;

    uint32_t first_expert = 0, n_bind_expert = 0;
    ds4_gpu_tp_expert_range(n_total_expert, &first_expert, &n_bind_expert);
    @autoreleasepool {
        uint64_t gate_inner = 0, up_inner = 0, down_inner = 0;
        id<MTLBuffer> gatebuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                         gate_offset + (uint64_t)first_expert * gate_expert_bytes,
                                                         (uint64_t)n_bind_expert * gate_expert_bytes, &gate_inner);
        id<MTLBuffer> upbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                       up_offset + (uint64_t)first_expert * up_expert_bytes,
                                                       (uint64_t)n_bind_expert * up_expert_bytes, &up_inner);
        id<MTLBuffer> downbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                         down_offset + (uint64_t)first_expert * down_expert_bytes,
                                                         (uint64_t)n_bind_expert * down_expert_bytes, &down_inner);
        if (!gatebuf || !upbuf || !downbuf) return 0;

        ds4_gpu_core_moe_pair_args args = {
            .tp_rank = g_tp_split_rank,
            .tp_world = g_tp_split_world,
            .tp_expert_base = (int32_t)first_expert,
            .in_dim = in_dim,
            .mid_dim = mid_dim,
            .out_dim = out_dim,
            .n_total_expert = n_total_expert,
            .n_expert_used = n_expert,
            .n_tokens = n_tokens,
            .mid_token_stride = mid_token_stride,
            .down_type = down_type,
            .swiglu_clamp = swiglu_clamp,
            .gate_expert_bytes = gate_expert_bytes,
            .gate_row_bytes = gate_row_bytes,
            .up_expert_bytes = up_expert_bytes,
            .up_row_bytes = up_row_bytes,
            .down_expert_bytes = down_expert_bytes,
            .down_row_bytes = down_row_bytes,
            .exact_row_bytes = exact_row_bytes,
        };
        ds4_gpu_tp_own_fill(n_total_expert, &args.tp_own_first, &args.tp_own_count);

        const bool is_q4_down = down_type == DS4_METAL_TENSOR_Q4_K;
        id<MTLComputePipelineState> grp_pipe = g_core_moe_few_group_pipeline
            ? g_core_moe_few_group_pipeline : ds4_gpu_get_pipeline("kernel_core_moe_few_group");
        id<MTLComputePipelineState> pair_pipe = ds4_gpu_get_pipeline("kernel_hy4_moe_q4k_pair_grouped_nr2");
        id<MTLComputePipelineState> down_pipe = ds4_gpu_get_pipeline(
            is_q4_down ? "kernel_hy4_moe_q4k_down_grouped_nr2" : "kernel_hy4_moe_q6k_down_grouped_nr2");
        id<MTLComputePipelineState> sum_pipe = out_f32
            ? (g_core_moe_exact_slot_sum_f32_pipeline
                   ? g_core_moe_exact_slot_sum_f32_pipeline
                   : ds4_gpu_get_pipeline("kernel_core_moe_exact_slot_sum_f32"))
            : ds4_gpu_get_pipeline("kernel_core_moe_exact_slot_sum");
        if (!grp_pipe || !pair_pipe || !down_pipe || !sum_pipe) return 0;

        const NSUInteger grp_bytes = 32u + 256u * 24u;
        const uint64_t part_bytes = (uint64_t)n_tokens * n_expert * out_dim * sizeof(float);
        if (!ds4_gpu_ensure_scratch_buffer(&g_moe_few_group_buf, &g_moe_few_group_bytes, grp_bytes,
                                           "ds4_core_moe_few_group") ||
            !ds4_gpu_ensure_scratch_buffer(&g_moe_down_scratch_buffer, &g_moe_down_scratch_bytes,
                                           (NSUInteger)part_bytes, "ds4_core_moe_few_part"))
            return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;

        const uint32_t pair_x_groups = (mid_dim + 7u) / 8u;
        const uint32_t down_x_groups = is_q4_down ? (out_dim + 7u) / 8u : (out_dim + 3u) / 4u;
        const struct {
            uint32_t n_tokens, n_expert_used, n_total_expert, pair_x_groups, down_x_groups;
            int32_t tp_rank, tp_world, tp_expert_base, tp_own_first, tp_own_count;
        } gargs = {
            n_tokens, n_expert, n_total_expert, pair_x_groups, down_x_groups,
            args.tp_rank, args.tp_world, args.tp_expert_base, args.tp_own_first, args.tp_own_count,
        };
        [enc setComputePipelineState:grp_pipe];
        [enc setBytes:&gargs length:sizeof(gargs) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:1];
        [enc setBuffer:g_moe_few_group_buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pair_pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:gatebuf offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:upbuf offset:(NSUInteger)up_inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:g_moe_few_group_buf offset:0 atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:ds4_gpu_tensor_offset(weights) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(mid) offset:ds4_gpu_tensor_offset(mid) atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:g_moe_few_group_buf
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:down_pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:downbuf offset:(NSUInteger)down_inner atIndex:1];
        [enc setBuffer:g_moe_few_group_buf offset:0 atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(mid) offset:ds4_gpu_tensor_offset(mid) atIndex:3];
        [enc setBuffer:g_moe_down_scratch_buffer offset:0 atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:g_moe_few_group_buf
                               indirectBufferOffset:16
                              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        const ds4_gpu_moe_exact_slots_args sargs = {
            n_tokens, n_expert, out_dim, n_total_expert,
            args.tp_rank, args.tp_world, args.tp_own_first, args.tp_own_count, 0u, exact_row_bytes,
        };
        enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:sum_pipe];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:0];
        [enc setBuffer:g_moe_down_scratch_buffer offset:0 atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out_exact) offset:ds4_gpu_tensor_offset(out_exact) atIndex:3];
        [enc setBuffer:g_moe_down_scratch_buffer offset:0 atIndex:4];
        if (out_f32)
            [enc setBuffer:ds4_gpu_tensor_buffer(out_f32) offset:ds4_gpu_tensor_offset(out_f32) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((out_dim + 255u) / 256u, n_tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "HY4 exact grouped MoE");
    }
}
