int ds4_gpu_dsv41_indexer_topk_batch(ds4_gpu_tensor *selected, const ds4_gpu_tensor *scores,
                                    uint32_t width, uint32_t rows, uint32_t start, uint32_t ratio) {
    if ((ratio != 1u && ratio != 2u) || !rows || rows > UINT32_MAX - start ||
        width > INT32_MAX || rows > INT32_MAX || (start + rows) / ratio > width ||
        (start + 1u) / ratio < 1024u) return 0;
    return ds4_gpu_indexer_topk_tensor_impl(selected, scores, width, rows, 512u, start, ratio);
}

int ds4_gpu_dsv41_projection_rows(ds4_gpu_tensor *out,
                                 const void *model_map, uint64_t model_size,
                                 uint64_t weight_offset, uint32_t width,
                                 uint32_t outputs, uint32_t rows,
                                 const ds4_gpu_tensor *in) {
    if (!width || !outputs || !rows || rows > 8192u || !model_map) return 0;
    return ds4_gpu_matmul_f16_tensor_impl(out, model_map, model_size,
        weight_offset, width, outputs, in, rows, rows, true);
}

int ds4_gpu_dsv41_attention_output_batch(
        ds4_gpu_tensor *out, ds4_gpu_tensor *low,
        const void *model_map, uint64_t model_size,
        uint64_t out_a_offset, uint64_t out_b_offset,
        const ds4_gpu_tensor *heads, uint32_t n_tokens) {
    return ds4_gpu_attention_output_q8_batch_impl(out, low, low, low,
        model_map, model_size, out_a_offset, out_b_offset, 4096, 1024,
        8, 5120, heads, n_tokens, true, 0, 0);
}

int ds4_gpu_dsv41_attention_output_tp_batch(
        ds4_gpu_tensor *out, ds4_gpu_tensor *low,
        const void *model_map, uint64_t model_size,
        uint64_t out_a_offset, uint64_t out_b_offset,
        const ds4_gpu_tensor *heads, uint32_t n_tokens, uint32_t group0, uint32_t groups) {
    const uint64_t group_bytes = UINT64_C(1024) * (4096 / 32 * 34);
    if (!groups || group0 + groups > 8u || out_a_offset > model_size ||
        group_bytes * 8u > model_size - out_a_offset) return 0;
    return ds4_gpu_attention_output_q8_batch_impl(out, low, low, low,
        model_map, model_size, out_a_offset + group0 * group_bytes, out_b_offset,
        4096, 1024, groups, 5120, heads, n_tokens, true, 8192, group0 * 1024u);
}

int ds4_gpu_dsv41_tensor_ops_available(void) {
    return ds4_gpu_mpp_available() && !g_quality_mode;
}

static uint64_t ds4_gpu_dsv41_indexer_flags_bytes(uint32_t source_rows, uint32_t rows) {
    return (((uint64_t)rows + ((uint64_t)source_rows + 63u) / 64u) * 4u + 255u) & ~UINT64_C(255);
}

uint64_t ds4_gpu_dsv41_indexer_packed_bytes(uint32_t source_rows, uint32_t rows) {
    return ds4_gpu_dsv41_indexer_flags_bytes(source_rows, rows) +
        (uint64_t)rows * 32u * 128u * 2u + (((uint64_t)source_rows + 63u) / 64u) * 64u * 128u * 2u;
}

int ds4_gpu_dsv41_indexer_pack(ds4_gpu_tensor *packed,
                              const ds4_gpu_tensor *q, const ds4_gpu_tensor *keys,
                              uint32_t key_format, uint32_t source_rows, uint32_t rows) {
    const bool f32 = key_format == DS4_GPU_INDEX_KEYS_F32;
    if (!source_rows || source_rows > INT32_MAX || !rows || rows > INT32_MAX ||
        (!f32 && key_format != DS4_GPU_INDEX_KEYS_FP4_E8M0) ||
        !ds4_gpu_dsv41_tensor_ops_available()) return 0;
    const ds4_gpu_tensor *tensors[] = {q, keys, packed};
    const uint64_t bytes[] = {(uint64_t)rows * 32u * 128u * 4u,
        (uint64_t)source_rows * (f32 ? 128u * 4u : DS4_GPU_FP4_E8M0_ROW128_BYTES),
        ds4_gpu_dsv41_indexer_packed_bytes(source_rows, rows)};
    for (uint32_t i = 0; i < 3; i++)
        if (!tensors[i] || !ds4_gpu_tensor_buffer(tensors[i]) || ds4_gpu_tensor_bytes(tensors[i]) < bytes[i])
            return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(f32 ? "kernel_dsv41_indexer_pack_f32" : "kernel_dsv41_indexer_pack");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        const uint32_t args[] = {source_rows, rows, 0, 0};
        const uint64_t flags_bytes = ds4_gpu_dsv41_indexer_flags_bytes(source_rows, rows);
        const uint64_t offset = ds4_gpu_tensor_offset(packed);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(keys) offset:ds4_gpu_tensor_offset(keys) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(packed) offset:offset atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(packed) offset:offset + flags_bytes atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(packed) offset:offset + flags_bytes + (uint64_t)rows * 8192u atIndex:5];
        [enc setThreadgroupMemoryLength:16 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows + ((NSUInteger)source_rows + 63u) / 64u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 index input packing");
    }
}

int ds4_gpu_dsv41_indexer_scores_packed(ds4_gpu_tensor *scores,
                                      const ds4_gpu_tensor *q,
                                      const ds4_gpu_tensor *weights,
                                      const ds4_gpu_tensor *keys, uint32_t key_format,
                                      const ds4_gpu_tensor *packed,
                                      uint32_t source_rows, uint32_t rows,
                                      uint32_t start, uint32_t ratio,
                                      uint32_t packed_rows, uint32_t offset) {
    const bool f32 = key_format == DS4_GPU_INDEX_KEYS_F32;
    if ((ratio != 1u && ratio != 2u) || !source_rows || source_rows > INT32_MAX || !rows ||
        (!f32 && key_format != DS4_GPU_INDEX_KEYS_FP4_E8M0) ||
        !packed_rows || packed_rows > INT32_MAX ||
        rows > UINT32_MAX - start || (start + rows) / ratio > source_rows ||
        offset > packed_rows || rows > packed_rows - offset ||
        !ds4_gpu_dsv41_tensor_ops_available()) return 0;
    const ds4_gpu_tensor *tensors[] = {q, weights, keys, scores, packed};
    const uint64_t bytes[] = {(uint64_t)rows * 32u * 128u * 4u, (uint64_t)rows * 32u * 4u,
        (uint64_t)source_rows * (f32 ? 128u * 4u : DS4_GPU_FP4_E8M0_ROW128_BYTES),
        (uint64_t)rows * source_rows * 4u,
        ds4_gpu_dsv41_indexer_packed_bytes(source_rows, packed_rows)};
    for (uint32_t i = 0; i < 5; i++)
        if (!tensors[i] || !ds4_gpu_tensor_buffer(tensors[i]) || ds4_gpu_tensor_bytes(tensors[i]) < bytes[i])
            return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(f32 ? "kernel_dsv41_indexer_scores_packed_f32" :
                                                                          "kernel_dsv41_indexer_scores_packed");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        const uint32_t args[] = {source_rows, rows, start, ratio}, range[] = {packed_rows, offset};
        const uint64_t flags_bytes = ds4_gpu_dsv41_indexer_flags_bytes(source_rows, packed_rows);
        const uint64_t base = ds4_gpu_tensor_offset(packed);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:sizeof(args) atIndex:0];
        [enc setBytes:range length:sizeof(range) atIndex:1];
        for (NSUInteger i = 0; i < 5; i++)
            [enc setBuffer:ds4_gpu_tensor_buffer(tensors[i]) offset:ds4_gpu_tensor_offset(tensors[i]) atIndex:i + 2];
        [enc setBuffer:ds4_gpu_tensor_buffer(packed) offset:base + flags_bytes atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(packed) offset:base + flags_bytes + (uint64_t)packed_rows * 8192u atIndex:8];
        [enc setThreadgroupMemoryLength:32u * 64u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)source_rows + 63u) / 64u, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 packed index scores");
    }
}

int ds4_gpu_dsv41_indexer_scores_batch(ds4_gpu_tensor *scores,
                                     const ds4_gpu_tensor *q,
                                     const ds4_gpu_tensor *weights,
                                     const ds4_gpu_tensor *keys, uint32_t key_format,
                                     uint32_t source_rows, uint32_t rows,
                                     uint32_t start, uint32_t ratio) {
    if (ratio != 1u && ratio != 2u) return 0;
    return ds4_gpu_core_indexer_scores_batch_grouped_tensor(scores, q, weights,
        keys, source_rows, rows, start, ratio, 32, 128, 1.0f / 64.0f, key_format, true);
}

#pragma float_control(precise, on, push)
static const float *ds41_rope_frequencies(bool compressed) {
    static float frequencies[2][32];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        for (int kind = 0; kind < 2; kind++) {
            const float base = kind ? 160000.0f : 10000.0f;
            const float low = (float)floor(64.0 * log(65536.0 / (32.0 * 2.0 * M_PI)) / (2.0 * log(base)));
            const float high = (float)ceil(64.0 * log(65536.0 / (2.0 * M_PI)) / (2.0 * log(base)));
            for (int i = 0; i < 32; i++) {
                const float denominator = powf(base, (float)i / 32.0f);
                float f = 1.0f / denominator;
                if (kind) {
                    const float ramp = fminf(1.0f, fmaxf(0.0f, (i - low) / (high - low)));
                    const float smooth = 1.0f - ramp;
                    const float interpolate = (f / 16.0f) * (1.0f - smooth);
                    const float extrapolate = f * smooth;
                    f = interpolate + extrapolate;
                }
                frequencies[kind][i] = f;
            }
        }
    });
    return frequencies[compressed ? 1 : 0];
}

typedef struct {
    uint32_t width, heads, rows, start, inverse, stride;
    float frequencies[32];
} ds41_rope_args;

/* layer: own: V4.1's rotary (its frequency table) */
int ds4_gpu_dsv41_rope_stride(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                             uint32_t rows, uint32_t start, uint32_t stride,
                             bool compressed, bool inverse) {
    if (width < 64 || !heads || !rows || rows > 1048576 || !stride ||
        (uint64_t)start + (uint64_t)(rows - 1u) * stride >= 1048576u ||
        (uint64_t)heads * rows > UINT64_MAX / width ||
        !core_tensor_has_floats(x, (uint64_t)width * heads * rows)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_rope");
        if (!pipeline) return 0;
        ds41_rope_args args = {width, heads, rows, start, inverse, stride, {0}};
        memcpy(args.frequencies, ds41_rope_frequencies(compressed), sizeof(args.frequencies));
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 unit-magnitude RoPE");
    }
}

/* layer: own: V4.1's rotary and its KV cache's FP8 store */
int ds4_gpu_dsv41_rope_qkv_fp8_store(ds4_gpu_tensor *q, uint32_t heads, ds4_gpu_tensor *kv,
                                     ds4_gpu_tensor *window, uint64_t window_offset,
                                     uint32_t width, uint32_t pos, bool compressed) {
    if (width < 64 || (width % 32u) != 0 || !heads || pos >= 1048576u ||
        !core_tensor_has_floats(q, (uint64_t)width * heads) || !core_tensor_has_floats(kv, width) ||
        !window || ds4_gpu_tensor_bytes(window) < window_offset + (uint64_t)width * sizeof(float)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_rope_qkv_fp8_store");
        if (!pipeline) return 0;
        ds41_rope_args args = {width, heads, 1, pos, 0, 1, {0}};
        memcpy(args.frequencies, ds41_rope_frequencies(compressed), sizeof(args.frequencies));
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv) offset:ds4_gpu_tensor_offset(kv) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(window)
                offset:ds4_gpu_tensor_offset(window) + (NSUInteger)window_offset atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(heads + 1u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 rope + KV FP8 store") ? 1 : -1;
    }
}

/* layer: own: V4.1's rotary and its KV cache's FP8 store */
int ds4_gpu_dsv41_rope_qkv_fp8_rows(ds4_gpu_tensor *q, uint32_t heads, ds4_gpu_tensor *kv,
                                    ds4_gpu_tensor *store, uint32_t width, uint32_t pos, uint32_t rows,
                                    bool compressed) {
    if (!store) store = kv;
    if (width < 64 || (width % 32u) != 0 || !heads || !rows || pos >= 1048576u - rows ||
        !core_tensor_has_floats(q, (uint64_t)width * heads * rows) ||
        !core_tensor_has_floats(kv, (uint64_t)width * rows) ||
        !core_tensor_has_floats(store, (uint64_t)width * rows)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_rope_qkv_fp8_store_rows");
        if (!pipeline) return 0;
        ds41_rope_args args = {width, heads, rows, pos, 0, 1, {0}};
        memcpy(args.frequencies, ds41_rope_frequencies(compressed), sizeof(args.frequencies));
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv) offset:ds4_gpu_tensor_offset(kv) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(store) offset:ds4_gpu_tensor_offset(store) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(heads + 1u, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 rope + KV FP8, rows") ? 1 : -1;
    }
}

/* layer: own: V4.1's rotary and its KV cache's FP8 store, each row its own session's window */
int ds4_gpu_dsv41_rope_qkv_fp8_store_sessions(ds4_gpu_tensor *q, uint32_t heads, ds4_gpu_tensor *kv,
                                              ds4_gpu_tensor *const *windows, const uint32_t *pos,
                                              uint32_t width, uint32_t rows, bool compressed) {
    if (width < 64 || (width % 32u) != 0 || !heads || !rows || rows > DS4_GPU_BIND_ROWS_MAX || !windows || !pos ||
        !core_tensor_has_floats(q, (uint64_t)width * heads * rows) ||
        !core_tensor_has_floats(kv, (uint64_t)width * rows)) return 0;
    uint64_t offset[DS4_GPU_BIND_ROWS_MAX];
    ds41_rope_args args[DS4_GPU_BIND_ROWS_MAX];
    for (uint32_t r = 0; r < rows; r++) {
        if (pos[r] >= 1048576u) return 0;
        offset[r] = (uint64_t)(pos[r] % 128u) * width * sizeof(float);
        args[r] = (ds41_rope_args){width, heads, 1, pos[r], 0, 1, {0}};
        memcpy(args[r].frequencies, ds41_rope_frequencies(compressed), sizeof(args[r].frequencies));
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_rope_qkv_fp8_store_sessions");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:(NSUInteger)rows * sizeof(args[0]) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv) offset:ds4_gpu_tensor_offset(kv) atIndex:2];
        if (!ds4_core_bind_rows(enc, 3, windows, offset, (uint64_t)width * sizeof(float), rows,
                                MTLResourceUsageWrite)) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return 0;
        }
        [enc dispatchThreadgroups:MTLSizeMake(heads + 1u, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 rope + KV FP8 store, each row its session's window") ?
            1 : -1;
    }
}

/* layer: own: V4.1's rotary (its frequency table) */
int ds4_gpu_dsv41_heads_round_unrope(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                                     uint32_t pos, bool compressed) {
    if (width < 64 || !heads || pos >= 1048576u ||
        !core_tensor_has_floats(x, (uint64_t)width * heads)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_heads_round_unrope");
        if (!pipeline) return 0;
        ds41_rope_args args = {width, heads, 1, pos, 1, 1, {0}};
        memcpy(args.frequencies, ds41_rope_frequencies(compressed), sizeof(args.frequencies));
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 heads BF16 + inverse rope") ? 1 : -1;
    }
}
/* layer: own: V4.1's rotary (its frequency table) */
int ds4_gpu_dsv41_heads_round_unrope_rows(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                                          uint32_t pos, uint32_t rows, bool compressed) {
    if (width < 64 || !heads || !rows || rows > 8u || pos >= 1048576u - rows ||
        !core_tensor_has_floats(x, (uint64_t)width * heads * rows)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_heads_round_unrope_rows");
        if (!pipeline) return 0;
        ds41_rope_args args[8];
        for (uint32_t r = 0; r < rows; r++) {
            args[r] = (ds41_rope_args){width, heads, 1, pos + r, 1, 1, {0}};
            memcpy(args[r].frequencies, ds41_rope_frequencies(compressed), sizeof(args[r].frequencies));
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:(NSUInteger)rows * sizeof(args[0]) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 heads BF16 + inverse rope, rows") ? 1 : -1;
    }
}

/* layer: own: V4.1's rotary (its frequency table) */
int ds4_gpu_dsv41_reduce_heads_back(uint32_t width, uint32_t heads, uint32_t pos, bool compressed) {
    if (width < 64 || !heads || pos >= 1048576u) return 0;
    ds41_rope_args args = {width, heads, 1, pos, 1, 1, {0}};
    memcpy(args.frequencies, ds41_rope_frequencies(compressed), sizeof(args.frequencies));
    ds4_gpu_attention_decode_reduce_epilogue("kernel_dsv41_flash_reduce_round_unrope", &args, sizeof(args));
    return 1;
}

/* layer: own: V4.1's rotary (its frequency table) */
int ds4_gpu_dsv41_reduce_heads_back_rows(uint32_t width, uint32_t heads, uint32_t pos, uint32_t rows,
                                         bool compressed) {
    if (width < 64 || !heads || !rows || rows > 8u || pos >= 1048576u - rows) return 0;
    ds41_rope_args args[8];
    for (uint32_t r = 0; r < rows; r++) {
        args[r] = (ds41_rope_args){width, heads, 1, pos + r, 1, 1, {0}};
        memcpy(args[r].frequencies, ds41_rope_frequencies(compressed), sizeof(args[r].frequencies));
    }
    ds4_gpu_attention_decode_reduce_epilogue("kernel_dsv41_flash_reduce_round_unrope_rows", args,
                                             (uint64_t)rows * sizeof(args[0]));
    return 1;
}

/* layer: own: V4.1's rotary (its frequency table), each row its own session's position */
int ds4_gpu_dsv41_reduce_heads_back_sessions(uint32_t width, uint32_t heads, const uint32_t *pos, uint32_t rows,
                                             bool compressed) {
    if (width < 64 || !heads || !rows || rows > DS4_GPU_BIND_ROWS_MAX || !pos) return 0;
    ds41_rope_args args[DS4_GPU_BIND_ROWS_MAX];
    for (uint32_t r = 0; r < rows; r++) {
        if (pos[r] >= 1048576u) return 0;
        args[r] = (ds41_rope_args){width, heads, 1, pos[r], 1, 1, {0}};
        memcpy(args[r].frequencies, ds41_rope_frequencies(compressed), sizeof(args[r].frequencies));
    }
    ds4_gpu_attention_decode_reduce_epilogue("kernel_dsv41_flash_reduce_round_unrope_sessions", args,
                                             (uint64_t)rows * sizeof(args[0]));
    return 1;
}

/* layer: own: V4.1's rotary (its frequency table) */
int ds4_gpu_dsv41_rope_rows_at(ds4_gpu_tensor *x, uint32_t width, uint32_t heads, uint32_t rows,
                               const uint32_t *pos, bool compressed, bool inverse) {
    if (width < 64 || !heads || !rows || rows > DS4_GPU_BIND_ROWS_MAX || !pos ||
        !core_tensor_has_floats(x, (uint64_t)width * heads * rows)) return 0;
    for (uint32_t r = 0; r < rows; r++)
        if (pos[r] >= 1048576u) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_rope_rows_at");
        if (!pipeline) return 0;
        ds41_rope_args args[DS4_GPU_BIND_ROWS_MAX];
        for (uint32_t r = 0; r < rows; r++) {
            args[r] = (ds41_rope_args){width, heads, 1, pos[r], inverse, 1, {0}};
            memcpy(args[r].frequencies, ds41_rope_frequencies(compressed), sizeof(args[r].frequencies));
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:(NSUInteger)rows * sizeof(args[0]) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 unit-magnitude RoPE, rows at their positions");
    }
}
#pragma float_control(pop)

int ds4_gpu_dsv41_rope(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                      uint32_t rows, uint32_t start, bool compressed, bool inverse) {
    return ds4_gpu_dsv41_rope_stride(x, width, heads, rows, start, 1, compressed, inverse);
}

/* layer: own: V4.1 DFly2's gated causal block attention and inverse rotary in attentive correction */
int ds4_gpu_dsv41_dfly_block_attn_add_gated(ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
                                            const ds4_gpu_tensor *block_kv, const ds4_gpu_tensor *block_gate,
                                            const void *model_map, uint64_t model_size,
                                            uint64_t rel_bias_offset, uint64_t sink_offset,
                                            uint64_t gate_bias_offset, uint32_t width, uint32_t n_head,
                                            uint32_t slot, uint32_t max_slots, uint32_t pos, bool has_ctx,
                                            const ds4_gpu_tensor *stop_flag) {
    if (!heads || !q || !block_kv || !block_gate || !model_map || width < 64u || !n_head ||
        !max_slots || max_slots > 16u || slot >= max_slots || pos >= 1048576u ||
        !core_tensor_has_floats(heads, (uint64_t)n_head * width) ||
        !core_tensor_has_floats(q, (uint64_t)n_head * width) ||
        !core_tensor_has_floats(block_kv, (uint64_t)(slot + 1u) * width) ||
        !core_tensor_has_floats(block_gate, n_head) ||
        (stop_flag && (!ds4_gpu_tensor_buffer(stop_flag) || ds4_gpu_tensor_bytes(stop_flag) < sizeof(uint32_t))))
        return 0;
    const uint64_t bias_bytes = (uint64_t)n_head * max_slots * sizeof(float);
    const uint64_t sink_bytes = (uint64_t)n_head * sizeof(float);
    if (rel_bias_offset > model_size || bias_bytes > model_size - rel_bias_offset ||
        sink_offset > model_size || sink_bytes > model_size - sink_offset ||
        gate_bias_offset > model_size || bias_bytes > model_size - gate_bias_offset)
        return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t rel_inner = 0, sink_inner = 0, gb_inner = 0;
    id<MTLBuffer> rel_buf = ds4_gpu_wrap_model_range(model_map, model_size, rel_bias_offset, bias_bytes, &rel_inner);
    id<MTLBuffer> sink_buf = ds4_gpu_wrap_model_range(model_map, model_size, sink_offset, sink_bytes, &sink_inner);
    id<MTLBuffer> gb_buf = ds4_gpu_wrap_model_range(model_map, model_size, gate_bias_offset, bias_bytes, &gb_inner);
    if (!rel_buf || !sink_buf || !gb_buf) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            stop_flag ? "kernel_dsv41_dfly_block_attn_add_gated" : "kernel_dsv41_dfly_block_attn_add");
        if (!pipeline) return 0;
        struct {
            uint32_t width, heads, slot, max_slots, has_ctx;
            float scale;
            ds41_rope_args rope;
        } args = {
            width, n_head, slot, max_slots, has_ctx ? 1u : 0u, 1.0f / sqrtf((float)width),
            {width, n_head, 1u, pos, 1u, 1u, {0}},
        };
        memcpy(args.rope.frequencies, ds41_rope_frequencies(true), sizeof(args.rope.frequencies));
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(block_kv) offset:ds4_gpu_tensor_offset(block_kv) atIndex:2];
        [enc setBuffer:rel_buf offset:(NSUInteger)rel_inner atIndex:3];
        [enc setBuffer:sink_buf offset:(NSUInteger)sink_inner atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(block_gate) offset:ds4_gpu_tensor_offset(block_gate) atIndex:5];
        [enc setBuffer:gb_buf offset:(NSUInteger)gb_inner atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:7];
        if (stop_flag)
            [enc setBuffer:ds4_gpu_tensor_buffer(stop_flag) offset:ds4_gpu_tensor_offset(stop_flag) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_head, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 DFly2 gated block attention and inverse rope");
    }
}

/* layer: own: V4.1 DFly2's gated causal block attention and inverse rotary in attentive correction */
int ds4_gpu_dsv41_dfly_block_attn_add(ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
                                      const ds4_gpu_tensor *block_kv, const ds4_gpu_tensor *block_gate,
                                      const void *model_map, uint64_t model_size,
                                      uint64_t rel_bias_offset, uint64_t sink_offset,
                                      uint64_t gate_bias_offset, uint32_t width, uint32_t n_head,
                                      uint32_t slot, uint32_t max_slots, uint32_t pos, bool has_ctx) {
    return ds4_gpu_dsv41_dfly_block_attn_add_gated(heads, q, block_kv, block_gate, model_map, model_size,
                                                   rel_bias_offset, sink_offset, gate_bias_offset, width, n_head,
                                                   slot, max_slots, pos, has_ctx, NULL);
}

int ds4_gpu_dsv41_engram_add(ds4_gpu_tensor *residual,
                           const ds4_gpu_tensor *kv,
                           const ds4_gpu_tensor *q_weight,
                           const ds4_gpu_tensor *k_weight,
                           const ds4_gpu_tensor *mask,
                           const ds4_gpu_tensor *kv_rows, uint32_t kv_base, uint32_t kv_count,
                           uint32_t width, uint32_t rows, float eps) {
    const uint64_t count = (uint64_t)width * rows, kv_floats = (uint64_t)width * kv_count;
    if (!width || !rows || !kv_count || !isfinite(eps) || eps <= 0 || kv_floats > UINT64_MAX / 5u ||
        (!kv_rows && kv_count < rows) ||
        !core_tensor_has_floats(residual, count * 4u) ||
        !core_tensor_has_floats(kv, kv_floats * 5u) ||
        !core_tensor_has_floats(q_weight, (uint64_t)width * 4u) ||
        !core_tensor_has_floats(k_weight, (uint64_t)width * 4u) ||
        (kv_rows && ds4_gpu_tensor_bytes(kv_rows) < (uint64_t)rows * sizeof(uint32_t)) ||
        (mask && ds4_gpu_tensor_bytes(mask) < rows)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        const bool spread = width == 5120u && !getenv("DS4_METAL_DISABLE_V41_ENGRAM_SPREAD");
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            spread ? "kernel_dsv41_engram_add_spread" : "kernel_dsv41_engram_add");
        if (!pipeline || (spread && pipeline.maxTotalThreadsPerThreadgroup < 256u)) return 0;
        const struct { uint32_t width, rows; float eps; uint32_t masked, indexed, kv_base; } args =
            {width, rows, eps, mask != NULL, kv_rows != NULL, kv_base};
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        const ds4_gpu_tensor *inputs[] = {residual, kv, q_weight, k_weight, mask ? mask : residual,
                                          kv_rows ? kv_rows : residual};
        for (NSUInteger i = 0; i < 6; i++)
            [enc setBuffer:ds4_gpu_tensor_buffer(inputs[i])
                    offset:ds4_gpu_tensor_offset(inputs[i]) atIndex:i + 1];
        if (spread) [enc setThreadgroupMemoryLength:128u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 4, 1)
             threadsPerThreadgroup:MTLSizeMake(spread ? 256u : 32u, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 Engram gate");
    }
}

int ds4_gpu_dsv41_carry_copy(ds4_gpu_tensor *packed, uint32_t row_offset,
                            ds4_gpu_tensor *plain, uint32_t width, uint32_t cols, uint32_t rows,
                            uint32_t format, bool pack) {
    if (!width || !cols || cols > width || !rows || rows > UINT32_MAX - row_offset ||
        format > DS4_V41_CARRY_MASK || packed == plain ||
        (cols < width && (format != DS4_V41_CARRY_MASK || cols % 32u))) return 0;
    const uint32_t words = format == DS4_V41_CARRY_BF16 ?
        ((uint64_t)width + 1u) / 2u : ((uint64_t)width + 31u) / 32u;
    if (!core_tensor_has_floats(packed, (uint64_t)(row_offset + rows) * words) ||
        !core_tensor_has_floats(plain, (uint64_t)rows * width)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_carry_copy");
        if (!pipeline) return 0;
        const uint32_t args[] = {width, rows, words, format, pack, cols};
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(packed) offset:ds4_gpu_tensor_offset(packed) +
            (NSUInteger)row_offset * words * sizeof(uint32_t) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(plain) offset:ds4_gpu_tensor_offset(plain) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(((uint64_t)cols + 127u) / 128u, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 compact prefill carry");
    }
}

/* layer: own: V4.1's compressor pair pooling, each row its own session's pool state */
int ds4_gpu_dsv41_pool2_sessions(ds4_gpu_tensor *out, const ds4_gpu_tensor *kv, const ds4_gpu_tensor *scores,
                                 ds4_gpu_tensor *const *previous_kv, ds4_gpu_tensor *const *previous_scores,
                                 uint32_t width, const uint32_t *pos, uint32_t rows) {
    if (!width || (width % 4u) != 0 || !rows || rows > DS4_GPU_BIND_ROWS_MAX || !pos || !previous_kv ||
        !previous_scores || !core_tensor_has_floats(out, (uint64_t)width * rows) ||
        !core_tensor_has_floats(kv, (uint64_t)width * rows) ||
        !core_tensor_has_floats(scores, (uint64_t)width * rows)) return 0;
    uint32_t args[DS4_GPU_BIND_ROWS_MAX][3];
    const uint64_t offset[DS4_GPU_BIND_ROWS_MAX] = {0};
    for (uint32_t r = 0; r < rows; r++) {
        args[r][0] = width;
        args[r][1] = pos[r] & 1u;
        args[r][2] = pos[r] & 1u;
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_pool2_sessions");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:(NSUInteger)rows * sizeof(args[0]) atIndex:0];
        const ds4_gpu_tensor *inputs[] = {out, kv, scores};
        for (NSUInteger i = 0; i < 3; i++)
            [enc setBuffer:ds4_gpu_tensor_buffer(inputs[i]) offset:ds4_gpu_tensor_offset(inputs[i]) atIndex:i + 1];
        const MTLResourceUsage usage = MTLResourceUsageRead | MTLResourceUsageWrite;
        if (!ds4_core_bind_rows(enc, 4, previous_kv, offset, (uint64_t)width * sizeof(float), rows, usage) ||
            !ds4_core_bind_rows(enc, 5, previous_scores, offset, (uint64_t)width * sizeof(float), rows, usage)) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return 0;
        }
        [enc dispatchThreads:MTLSizeMake(width, rows, 1)
         threadsPerThreadgroup:MTLSizeMake(MIN(width, 256u), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 KV pair pooling, each row its session's state") ? 1 : -1;
    }
}

int ds4_gpu_dsv41_pool2(ds4_gpu_tensor *out,
                      const ds4_gpu_tensor *kv, const ds4_gpu_tensor *scores,
                      ds4_gpu_tensor *previous_kv, ds4_gpu_tensor *previous_scores,
                      uint32_t width, uint32_t rows, uint32_t start) {
    const uint64_t count = (uint64_t)width * rows;
    const uint32_t pairs = (uint32_t)(((uint64_t)rows + (start & 1u)) / 2u);
    if (!width || (width % 4u) != 0 || !rows || rows > UINT32_MAX - start ||
        !core_tensor_has_floats(kv, count) || !core_tensor_has_floats(scores, count) ||
        !core_tensor_has_floats(previous_kv, width) ||
        !core_tensor_has_floats(previous_scores, width) ||
        (pairs && !core_tensor_has_floats(out, (uint64_t)width * pairs))) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        if (pairs) {
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_pool2");
            if (!pipeline) return 0;
            const uint32_t args[] = {width, pairs, start & 1u};
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
            if (!enc) return 0;
            [enc setComputePipelineState:pipeline];
            [enc setBytes:args length:sizeof(args) atIndex:0];
            const ds4_gpu_tensor *inputs[] = {out, kv, scores, previous_kv, previous_scores};
            for (NSUInteger i = 0; i < 5; i++)
                [enc setBuffer:ds4_gpu_tensor_buffer(inputs[i])
                        offset:ds4_gpu_tensor_offset(inputs[i]) atIndex:i + 1];
            [enc dispatchThreads:MTLSizeMake(width, pairs, 1)
                 threadsPerThreadgroup:MTLSizeMake(MIN(width, 256u), 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_finish_command_buffer(cb, owned, "V4.1 KV pair pooling")) return 0;
        }
        const uint32_t last_even = (start + rows - 1u) & ~1u;
        if (last_even >= start) {
            const uint64_t bytes = (uint64_t)width * sizeof(float);
            const uint64_t offset = (last_even - start) * bytes;
            ds4_gpu_tensor *const dst[4] = {previous_kv, previous_scores};
            const ds4_gpu_tensor *const src[4] = {kv, scores};
            const uint64_t dst_off[4] = {0, 0}, src_off[4] = {offset, offset}, n_bytes[4] = {bytes, bytes};
            if (!ds4_gpu_tensor_copy4(dst, dst_off, src, src_off, n_bytes, 2)) return 0;
        }
    }
    return 1;
}

static int dsv41_candidates(ds4_gpu_tensor *out, const ds4_gpu_tensor *scores,
                            const ds4_gpu_tensor *mask, uint32_t width,
                            uint32_t rows, uint32_t start, uint32_t ratio,
                            uint32_t mask_stride) {
    if (!width || width > UINT32_MAX - 7u || !rows || !ratio ||
        rows > UINT32_MAX - start) return 0;
    const uint32_t blocks = (width + 7u) / 8u;
    const uint32_t output_width = mask ? width : blocks;
    if (mask_stride && mask_stride < blocks) return 0;
    const uint64_t mask_floats = mask_stride ? (uint64_t)mask_stride * (rows - 1u) + blocks :
                                               (uint64_t)blocks * rows;
    if (!core_tensor_has_floats(scores, (uint64_t)width * rows) ||
        !core_tensor_has_floats(out, (uint64_t)output_width * rows) ||
        (mask && !core_tensor_has_floats(mask, mask_floats))) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(mask ?
            "kernel_dsv41_candidate_filter" : "kernel_dsv41_candidate_blocks");
        if (!pipeline) return 0;
        const uint32_t args[] = {width, rows, start, ratio, mask_stride};
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:sizeof(args) atIndex:0];
        const ds4_gpu_tensor *inputs[] = {scores, out, mask ? mask : scores};
        for (NSUInteger i = 0; i < 3; i++)
            [enc setBuffer:ds4_gpu_tensor_buffer(inputs[i])
                    offset:ds4_gpu_tensor_offset(inputs[i]) atIndex:i + 1];
        [enc dispatchThreads:MTLSizeMake(output_width, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(MIN(output_width, 256u), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 candidate selection");
    }
}

int ds4_gpu_dsv41_candidate_blocks(ds4_gpu_tensor *blocks,
                                  const ds4_gpu_tensor *scores,
                                  uint32_t width, uint32_t rows,
                                  uint32_t start, uint32_t ratio) {
    return dsv41_candidates(blocks, scores, NULL, width, rows, start, ratio, 0);
}

int ds4_gpu_dsv41_candidate_filter(ds4_gpu_tensor *scores,
                                  const ds4_gpu_tensor *block_mask,
                                  uint32_t width, uint32_t rows,
                                  uint32_t start, uint32_t ratio) {
    if (!block_mask) return 0;
    return dsv41_candidates(scores, scores, block_mask, width, rows, start, ratio, 0);
}

/* layer: own: V4.1's candidate blocks (layer 20's choice for layers 24-36), many rows */
int ds4_gpu_dsv41_candidate_filter_rows(ds4_gpu_tensor *scores,
                                       const ds4_gpu_tensor *block_mask,
                                       uint32_t width, uint32_t rows,
                                       uint32_t start, uint32_t ratio,
                                       uint32_t mask_stride) {
    if (!block_mask || !mask_stride) return 0;
    return dsv41_candidates(scores, scores, block_mask, width, rows, start, ratio, mask_stride);
}

int ds4_gpu_dsv41_gather_kv(ds4_gpu_tensor *out, const ds4_gpu_tensor *source,
                           uint32_t source_format, const ds4_gpu_tensor *ids,
                           uint32_t source_rows, uint32_t selected_rows) {
    const bool packed = source_format == DS4_GPU_COMP_KV_FP4_E4M3;
    if (!source_rows || !selected_rows || selected_rows > 512 ||
        selected_rows > source_rows ||
        (!packed && source_format != DS4_GPU_COMP_KV_F32) ||
        (packed ? !source || !ds4_gpu_tensor_buffer(source) ||
                  ds4_gpu_tensor_bytes(source) < (uint64_t)source_rows * DS4_GPU_FP4_E4M3_ROW512_BYTES :
                  !core_tensor_has_floats(source, (uint64_t)source_rows * 512u)) ||
        !core_tensor_has_floats(out, (uint64_t)selected_rows * 512u) ||
        !core_tensor_has_floats(ids, selected_rows)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (packed) {
        @autoreleasepool {
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb || !ds4_gpu_encode_fp4_e4m3_rows(cb, ds4_gpu_tensor_buffer(source),
                    ds4_gpu_tensor_offset(source), ds4_gpu_tensor_buffer(ids), ds4_gpu_tensor_offset(ids),
                    ds4_gpu_tensor_buffer(out), ds4_gpu_tensor_offset(out), selected_rows, false)) return 0;
            return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 sparse KV gather");
        }
    }
    @autoreleasepool {
        const uint64_t row_bytes = 512u * sizeof(float);
        const ds4_gpu_get_rows_args args = {
            .ne00t = 512, .ne00 = 512, .nb01 = row_bytes,
            .nb02 = (uint64_t)source_rows * row_bytes,
            .nb03 = (uint64_t)source_rows * row_bytes,
            .ne10 = (int32_t)selected_rows, .nb10 = sizeof(int32_t),
            .nb11 = (uint64_t)selected_rows * sizeof(int32_t),
            .nb12 = (uint64_t)selected_rows * sizeof(int32_t),
            .nb1 = row_bytes, .nb2 = (uint64_t)selected_rows * row_bytes,
            .nb3 = (uint64_t)selected_rows * row_bytes,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:g_get_rows_f32_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        const ds4_gpu_tensor *inputs[] = {source, ids, out};
        for (NSUInteger i = 0; i < 3; i++)
            [enc setBuffer:ds4_gpu_tensor_buffer(inputs[i])
                    offset:ds4_gpu_tensor_offset(inputs[i]) atIndex:i + 1];
        [enc dispatchThreadgroups:MTLSizeMake(2u * selected_rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 sparse KV gather");
    }
}
