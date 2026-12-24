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

/* layer: faster than core: V4.1's prefill compressor and indexer F16 projections run MPP NAX GEMM at 32+ rows (12.3x over exact rows) */
int ds4_gpu_dsv41_projection_prefill_rows(ds4_gpu_tensor *out,
                                         const void *model_map, uint64_t model_size,
                                         uint64_t weight_offset, uint32_t width,
                                         uint32_t outputs, uint32_t rows,
                                         const ds4_gpu_tensor *in) {
    if (!width || !outputs || !rows || rows > 8192u || !model_map) return 0;
    const bool exact_rows = rows < 32u || g_quality_mode != 0 || getenv("DS4_V41_F16_EXACT_ROWS") != NULL;
    return ds4_gpu_matmul_f16_tensor_impl(out, model_map, model_size,
        weight_offset, width, outputs, in, rows, rows, exact_rows);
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
        [enc dispatchThreadgroups:MTLSizeMake(heads + width / 32u, 1, 1)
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
        [enc dispatchThreadgroups:MTLSizeMake(heads + width / 32u, rows, 1)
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
        [enc dispatchThreadgroups:MTLSizeMake(heads + width / 32u, rows, 1)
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
    if (width < 64 || !heads || !rows || !pos ||
        !core_tensor_has_floats(x, (uint64_t)width * heads * rows)) return 0;
    for (uint32_t r = 0; r < rows; r++)
        if (pos[r] >= 1048576u) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_rope_rows_at");
        if (!pipeline) return 0;
        _Static_assert(DS4_GPU_BIND_ROWS_MAX * sizeof(ds41_rope_args) <= 4096,
                       "ds41_rope_args chunk must fit Metal setBytes 4 KiB limit");
        const float *freqs = ds41_rope_frequencies(compressed);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        id<MTLBuffer> buf = ds4_gpu_tensor_buffer(x);
        const NSUInteger base_off = ds4_gpu_tensor_offset(x);
        const uint64_t row_bytes = (uint64_t)width * heads * sizeof(float);
        for (uint32_t off = 0; off < rows; off += DS4_GPU_BIND_ROWS_MAX) {
            const uint32_t chunk = rows - off > DS4_GPU_BIND_ROWS_MAX ? DS4_GPU_BIND_ROWS_MAX : rows - off;
            ds41_rope_args args[DS4_GPU_BIND_ROWS_MAX];
            for (uint32_t r = 0; r < chunk; r++) {
                args[r] = (ds41_rope_args){width, heads, 1, pos[off + r], inverse, 1, {0}};
                memcpy(args[r].frequencies, freqs, sizeof(args[r].frequencies));
            }
            [enc setBytes:args length:(NSUInteger)chunk * sizeof(args[0]) atIndex:0];
            [enc setBuffer:buf offset:base_off + (NSUInteger)((uint64_t)off * row_bytes) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(heads, chunk, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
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

/* layer: own: V4.1's Engram e4m3_e8m0_32_row264 rows gathered and decoded on the GPU */
int ds4_gpu_dsv41_engram_gather(
        ds4_gpu_tensor *out, ds4_gpu_tensor *bad, const ds4_gpu_tensor *ids,
        const void *table_map, uint64_t table_map_bytes, uint64_t table_offset,
        uint64_t table_rows, uint32_t n_cols, uint32_t n_rows) {
    enum { ROW_BYTES = 264u, DIM = 256u, MAX_COLS = 64u };
    struct { uint64_t table_offset, table_rows; uint32_t n_cols, n_rows; } args;
    ds4_core_bind b[4];
    if (!table_map || !n_rows || !n_cols || n_cols > MAX_COLS || !table_rows ||
        table_rows > UINT64_MAX / ROW_BYTES ||
        table_offset > table_map_bytes ||
        table_rows * ROW_BYTES > table_map_bytes - table_offset ||
        (uint64_t)n_rows > UINT64_MAX / ((uint64_t)n_cols * DIM * sizeof(float))) {
        return 0;
    }
    const uint64_t ids_bytes = (uint64_t)n_rows * n_cols * sizeof(uint32_t);
    const uint64_t table_span = table_offset + table_rows * ROW_BYTES;
    const uint64_t out_bytes = (uint64_t)n_rows * n_cols * DIM * sizeof(float);
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_core_bind_tensor(&b[0], ids, ids_bytes, "dsv41 engram ids") ||
        !ds4_core_bind_weight(&b[1], table_map, table_map_bytes, 0, table_span, "dsv41 engram table") ||
        !ds4_core_bind_tensor(&b[2], out, out_bytes, "dsv41 engram rows") ||
        !ds4_core_bind_tensor(&b[3], bad, sizeof(uint32_t), "dsv41 engram bad flag")) {
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_dsv41_engram_gather");
        if (!pipeline) return 0;
        args.table_offset = table_offset;
        args.table_rows = table_rows;
        args.n_cols = n_cols;
        args.n_rows = n_rows;
        return ds4_core_dispatch_pipe(pipeline, "V4.1 Engram gather", &args, sizeof(args), b, 4,
                                      MTLSizeMake(n_cols, n_rows, 1), MTLSizeMake(32, 1, 1));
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
        const NSUInteger packed_off = ds4_gpu_tensor_offset(packed) +
            (NSUInteger)row_offset * words * sizeof(uint32_t);
        const NSUInteger plain_off = ds4_gpu_tensor_offset(plain);
        const bool vec4_bf = format == DS4_V41_CARRY_BF16 && (cols & 3u) == 0u &&
            (width & 3u) == 0u && (words & 1u) == 0u &&
            (plain_off & 15u) == 0u && (packed_off & 7u) == 0u;
        const bool vec4_mk = format == DS4_V41_CARRY_MASK && (cols & 31u) == 0u &&
            (width & 3u) == 0u && (plain_off & 15u) == 0u && (packed_off & 3u) == 0u;
        const uint32_t kfmt = vec4_bf ? 2u : vec4_mk ? 3u : format;
        const uint32_t args[] = {width, rows, words, kfmt, pack, cols};
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(packed) offset:packed_off atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(plain) offset:plain_off atIndex:2];
        const uint64_t n_threads_x = (vec4_bf || vec4_mk) ? (uint64_t)cols / 4u : (uint64_t)cols;
        [enc dispatchThreadgroups:MTLSizeMake((n_threads_x + 127u) / 128u, rows, 1)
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

static id<MTLDevice> g_dsv41_moe_dev;
static id<MTLBuffer> g_dsv41_moe_pairs;
static id<MTLBuffer> g_dsv41_moe_tiles;
static id<MTLBuffer> g_dsv41_moe_indirect;

static bool dsv41_moe_scratch_ready(void) {
    if (!g_initialized && !ds4_gpu_init()) return false;
    if (g_dsv41_moe_dev != g_device) {
        g_dsv41_moe_dev = g_device;
        g_dsv41_moe_pairs = nil;
        g_dsv41_moe_tiles = nil;
        g_dsv41_moe_indirect = nil;
    }
    if (!g_dsv41_moe_pairs) {
        g_dsv41_moe_pairs = [g_device newBufferWithLength:256u * sizeof(uint32_t)
                                                  options:MTLResourceStorageModePrivate];
        if (!g_dsv41_moe_pairs) return false;
    }
    if (!g_dsv41_moe_tiles) {
        g_dsv41_moe_tiles = [g_device newBufferWithLength:512u * 4u * sizeof(uint32_t)
                                                  options:MTLResourceStorageModePrivate];
        if (!g_dsv41_moe_tiles) return false;
    }
    if (!g_dsv41_moe_indirect) {
        g_dsv41_moe_indirect = [g_device newBufferWithLength:12u * sizeof(uint32_t)
                                                     options:MTLResourceStorageModePrivate];
        if (!g_dsv41_moe_indirect) return false;
    }
    return true;
}

typedef struct {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t n_total_expert;
    uint32_t own_first;
    uint32_t own_count;
    uint32_t mid1_x_groups;
    uint32_t midn_x_groups;
    uint32_t down1_x_groups;
    uint32_t downn_x_groups;
    uint32_t max_tile_pairs;
} ds4_metal_args_dsv41_moe_tiles;

typedef struct {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t row_bytes;
    uint32_t expert_first;
    uint32_t own_first;
    uint32_t own_count;
    uint64_t expert_bytes;
    float    swiglu_clamp;
    uint32_t expand_hc;
    uint32_t shared_row_bytes;
} ds4_metal_args_dsv41_moe;

static bool ds4_dsv41_w10_metal_on(void) {
    const char *v = getenv("DS4_DSV41_W10");
    return !(v && v[0] && strcmp(v, "0") == 0);
}

static void dsv41_moe_concurrent_barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

/* layer: own: V4.1's fused tiled IQ2_XXS+Q2_K routed MoE with Q8_0 shared down and HC expand */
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
        const ds4_gpu_tensor *split, ds4_gpu_tensor *residual) {
    if (!dsv41_moe_scratch_ready()) return 0;
    if (g_quality_mode || g_ssd_streaming_mode || !out || !mid || !part || !model_map ||
        !selected || !weights || !x || n_tokens < 2u || n_tokens > 16u ||
        n_slots == 0u || n_slots > 8u || n_total_expert == 0u || n_total_expert > 512u ||
        (in_dim % 256u) != 0u || (mid_dim % 256u) != 0u || out_dim == 0u ||
        (gate_offset % 2u) != 0u || (up_offset % 2u) != 0u || (down_offset % 2u) != 0u) {
        return 0;
    }
    const bool has_shared_down = shared_down_offset != UINT64_MAX && shared_mid != NULL && shared != NULL;
    if (has_shared_down && (shared_down_offset % 2u) != 0u) return 0;
    const bool expand_hc = shared != NULL && after_attn != NULL && split != NULL && residual != NULL;
    if (expand_hc && (ds4_gpu_tensor_is_stream_bf16(after_attn) || ds4_gpu_tensor_is_stream_bf16(residual)))
        return 0;
    selected = ds4_gpu_tp_slot_mask(selected, n_tokens, n_slots, layer_index);
    if (!selected) return 0;
    const uint64_t pairs = (uint64_t)n_tokens * n_slots;
    if (pairs > 255u ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n_tokens * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(mid) < pairs * mid_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(part) < pairs * out_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_tokens * out_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(selected) < pairs * sizeof(int32_t) ||
        ds4_gpu_tensor_bytes(weights) < pairs * sizeof(float)) {
        return 0;
    }
    if (has_shared_down && (
        ds4_gpu_tensor_bytes(shared_mid) < (uint64_t)n_tokens * mid_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(shared) < (uint64_t)n_tokens * out_dim * sizeof(float))) {
        return 0;
    }
    if (expand_hc && (
        ds4_gpu_tensor_bytes(shared) < (uint64_t)n_tokens * out_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(after_attn) < (uint64_t)n_tokens * 4u * out_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(split) < (uint64_t)n_tokens * 24u * sizeof(float) ||
        ds4_gpu_tensor_bytes(residual) < (uint64_t)n_tokens * 4u * out_dim * sizeof(float))) {
        return 0;
    }
    const bool tp = g_tp_split_world > 1;
    int32_t own_first_i = 0, own_count_i = 0;
    ds4_gpu_tp_own_fill(n_total_expert, &own_first_i, &own_count_i);
    uint32_t win_first = 0u, win_count = n_total_expert;
    ds4_gpu_tp_expert_range(n_total_expert, &win_first, &win_count);
    uint32_t mask_first = 0u, mask_count = n_total_expert;
    if (tp) {
        const uint32_t per = n_total_expert / (uint32_t)g_tp_split_world;
        mask_first = own_count_i > 0 ? (uint32_t)own_first_i : (uint32_t)g_tp_split_rank * per;
        mask_count = own_count_i > 0 ? (uint32_t)own_count_i
                     : g_tp_split_rank + 1 == g_tp_split_world ? n_total_expert - mask_first : per;
        if (mask_first < win_first || mask_first + mask_count > win_first + win_count) return 0;
    }
    const uint32_t gate_row_bytes = (in_dim / 256u) * 66u;
    const uint64_t gate_exp_bytes = (uint64_t)gate_row_bytes * mid_dim;
    const uint32_t down_row_bytes = (mid_dim / 256u) * 84u;
    const uint64_t down_exp_bytes = (uint64_t)down_row_bytes * out_dim;
    const uint64_t gate_win_bytes = (uint64_t)win_count * gate_exp_bytes;
    const uint64_t down_win_bytes = (uint64_t)win_count * down_exp_bytes;
    const uint64_t gate_win_off = gate_offset + (uint64_t)win_first * gate_exp_bytes;
    const uint64_t up_win_off = up_offset + (uint64_t)win_first * gate_exp_bytes;
    const uint64_t down_win_off = down_offset + (uint64_t)win_first * down_exp_bytes;
    const uint32_t shared_row_bytes = (mid_dim / 32u) * 34u;
    const uint64_t shared_bytes = (uint64_t)shared_row_bytes * out_dim;
    if (gate_win_off > model_size || gate_win_bytes > model_size - gate_win_off ||
        up_win_off > model_size || gate_win_bytes > model_size - up_win_off ||
        down_win_off > model_size || down_win_bytes > model_size - down_win_off ||
        (has_shared_down && (shared_down_offset > model_size || shared_bytes > model_size - shared_down_offset))) {
        return 0;
    }
    @autoreleasepool {
        uint64_t gate_inner = 0, up_inner = 0, down_inner = 0, sdown_inner = 0;
        id<MTLBuffer> gate_buf = ds4_gpu_wrap_model_range(model_map, model_size, gate_win_off, gate_win_bytes, &gate_inner);
        id<MTLBuffer> up_buf = ds4_gpu_wrap_model_range(model_map, model_size, up_win_off, gate_win_bytes, &up_inner);
        id<MTLBuffer> down_buf = ds4_gpu_wrap_model_range(model_map, model_size, down_win_off, down_win_bytes, &down_inner);
        id<MTLBuffer> sdown_buf = has_shared_down
            ? ds4_gpu_wrap_model_range(model_map, model_size, shared_down_offset, shared_bytes, &sdown_inner)
            : down_buf;
        if (!gate_buf || !up_buf || !down_buf || !sdown_buf) return 0;

        id<MTLComputePipelineState> p_plan = ds4_gpu_get_pipeline("kernel_dsv41_moe_tiles_plan");
        id<MTLComputePipelineState> p_mid1 = ds4_gpu_get_pipeline("kernel_dsv41_moe_mid_iq2xxs_c1");
        id<MTLComputePipelineState> p_midn = ds4_gpu_get_pipeline("kernel_dsv41_moe_mid_iq2xxs_cn");
        id<MTLComputePipelineState> p_down1 = ds4_gpu_get_pipeline("kernel_dsv41_moe_down_q2k_c1");
        id<MTLComputePipelineState> p_downn = ds4_gpu_get_pipeline("kernel_dsv41_moe_down_q2k_cn");
        id<MTLComputePipelineState> p_sdown = has_shared_down
            ? ds4_gpu_get_pipeline("kernel_dsv41_moe_shared_down_q8") : p_down1;
        id<MTLComputePipelineState> p_red = ds4_gpu_get_pipeline("kernel_dsv41_moe_reduce_expand_rows");
        if (!p_plan || !p_mid1 || !p_midn || !p_down1 || !p_downn || !p_sdown || !p_red) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;

        const ds4_metal_args_dsv41_moe_tiles plan_args = {
            n_tokens, n_slots, n_total_expert, mask_first, mask_count,
            (mid_dim + 31u) / 32u, (mid_dim + 15u) / 16u,
            (out_dim + 15u) / 16u, (out_dim + 7u) / 8u, 4u,
        };
        [enc setComputePipelineState:p_plan];
        [enc setBytes:&plan_args length:sizeof(plan_args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:1];
        [enc setBuffer:g_dsv41_moe_pairs offset:0 atIndex:2];
        [enc setBuffer:g_dsv41_moe_tiles offset:0 atIndex:3];
        [enc setBuffer:g_dsv41_moe_indirect offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        dsv41_moe_concurrent_barrier(enc);

        const ds4_metal_args_dsv41_moe mid_args = {
            n_tokens, n_slots, in_dim, mid_dim, gate_row_bytes, win_first, mask_first, mask_count,
            gate_exp_bytes, swiglu_clamp, 0u, 0u,
        };
        const int cg_mid = ds4_gpu_concurrent_group_begin();
        [enc setComputePipelineState:p_mid1];
        [enc setBytes:&mid_args length:sizeof(mid_args) atIndex:0];
        [enc setBuffer:gate_buf offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:up_buf offset:(NSUInteger)up_inner atIndex:2];
        [enc setBuffer:g_dsv41_moe_pairs offset:0 atIndex:3];
        [enc setBuffer:g_dsv41_moe_tiles offset:0 atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(mid) offset:ds4_gpu_tensor_offset(mid) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:ds4_gpu_tensor_offset(weights) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:g_dsv41_moe_indirect
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:p_midn];
        [enc dispatchThreadgroupsWithIndirectBuffer:g_dsv41_moe_indirect
                               indirectBufferOffset:3u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_concurrent_group_end(cg_mid);
        dsv41_moe_concurrent_barrier(enc);

        const ds4_metal_args_dsv41_moe down_args = {
            n_tokens, n_slots, mid_dim, out_dim, down_row_bytes, win_first, mask_first, mask_count,
            down_exp_bytes, 0.0f, 0u, shared_row_bytes,
        };
        const int cg_down = ds4_gpu_concurrent_group_begin();
        [enc setComputePipelineState:p_down1];
        [enc setBytes:&down_args length:sizeof(down_args) atIndex:0];
        [enc setBuffer:down_buf offset:(NSUInteger)down_inner atIndex:1];
        [enc setBuffer:g_dsv41_moe_pairs offset:0 atIndex:2];
        [enc setBuffer:g_dsv41_moe_tiles offset:0 atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(mid) offset:ds4_gpu_tensor_offset(mid) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(part) offset:ds4_gpu_tensor_offset(part) atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:g_dsv41_moe_indirect
                               indirectBufferOffset:6u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_downn];
        [enc dispatchThreadgroupsWithIndirectBuffer:g_dsv41_moe_indirect
                               indirectBufferOffset:9u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (has_shared_down) {
            [enc setComputePipelineState:p_sdown];
            [enc setBytes:&down_args length:sizeof(down_args) atIndex:0];
            [enc setBuffer:sdown_buf offset:(NSUInteger)sdown_inner atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(shared_mid) offset:ds4_gpu_tensor_offset(shared_mid) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(shared) offset:ds4_gpu_tensor_offset(shared) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((out_dim + 15u) / 16u, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        ds4_gpu_concurrent_group_end(cg_down);
        dsv41_moe_concurrent_barrier(enc);

        const ds4_metal_args_dsv41_moe red_args = {
            n_tokens, n_slots, mid_dim, out_dim, down_row_bytes, win_first, mask_first, mask_count,
            down_exp_bytes, 0.0f, expand_hc ? 1u : 0u, 0u,
        };
        const ds4_gpu_tensor *sh_t = expand_hc ? shared : out;
        const ds4_gpu_tensor *aa_t = expand_hc ? after_attn : out;
        const ds4_gpu_tensor *sp_t = expand_hc ? split : out;
        ds4_gpu_tensor *rs_t = expand_hc ? residual : out;
        [enc setComputePipelineState:p_red];
        [enc setBytes:&red_args length:sizeof(red_args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(part) offset:ds4_gpu_tensor_offset(part) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(sh_t) offset:ds4_gpu_tensor_offset(sh_t) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(aa_t) offset:ds4_gpu_tensor_offset(aa_t) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(sp_t) offset:ds4_gpu_tensor_offset(sp_t) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(rs_t) offset:ds4_gpu_tensor_offset(rs_t) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((out_dim + 255u) / 256u, n_tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 tiled IQ2_XXS+Q2_K MoE");
    }
}

typedef struct {
    uint32_t n_raw;
    uint32_t raw_start;
    uint32_t n_comp;
    uint32_t comp_rows;
    uint32_t batch_row;
    uint32_t pos;
    uint32_t n_tiles;
    uint32_t n_raw_tiles;
    uint32_t new_kv_count;
} ds4_metal_args_dsv41_attn_nax_row;

typedef struct {
    uint32_t rows;
    uint32_t n_head;
    uint32_t raw_cap;
    uint32_t comp_format;
    uint32_t max_tiles;
    uint32_t do_back;
    uint32_t inverse;
    uint32_t pad0;
    uint64_t comp_row_stride;
    float    scale;
    float    frequencies[32];
} ds4_metal_args_dsv41_attn_nax;

static uint64_t dsv41_attn_nax_comp_row_bytes(uint32_t format) {
    if (format == DS4_GPU_COMP_KV_F32) return 512u * sizeof(float);
    if (format == DS4_GPU_COMP_KV_F16) return 512u * sizeof(uint16_t);
    if (format == DS4_GPU_COMP_KV_FP4_E4M3 || format == DS4_GPU_COMP_KV_FP4_E4M3_SPLIT)
        return DS4_GPU_FP4_E4M3_ROW512_BYTES;
    return 0;
}

/* layer: faster than core: V4.1's 64-head MLA shares one 512-wide KV cache across all heads on Metal 4 tensor units */
int ds4_gpu_dsv41_attention_nax_sessions(
        ds4_gpu_tensor *heads, const void *model_map, uint64_t model_size, uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        ds4_gpu_tensor *const *raw_kv, const uint32_t *n_raw, uint32_t raw_cap, const uint32_t *raw_start,
        ds4_gpu_tensor *const *comp_kv, uint32_t comp_format, const uint32_t *comp_rows,
        ds4_gpu_tensor *const *comp_ids, const uint32_t *n_comp,
        const ds4_gpu_tensor *new_kv, const uint32_t *new_kv_count,
        const uint32_t *batch_row, const uint32_t *pos,
        uint32_t n_head, uint32_t rows, bool compressed, bool do_back) {
    enum { R = DS4_GPU_BIND_ROWS_MAX, HEAD_DIM = 512u, KT = 128u, MAX_TILES = 64u };
    if (!ds4_gpu_dsv41_tensor_ops_available()) return 0;
    if (!heads || !model_map || !q || !raw_kv || !n_raw || !raw_start || !batch_row || !pos ||
        !n_head || n_head > 64u || !rows || rows > R || !raw_cap) return 0;
    const uint64_t comp_row_stride = dsv41_attn_nax_comp_row_bytes(comp_format);
    if (!comp_row_stride) return 0;
    uint32_t max_tiles32 = 0u, max_tiles64 = 0u;
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t nr = n_raw[r], nc = n_comp ? n_comp[r] : 0u;
        const uint32_t t32 = (nr + 31u) / 32u + (nc ? (nc + 31u) / 32u : 0u);
        const uint32_t t64 = (nr + 63u) / 64u + (nc ? (nc + 63u) / 64u : 0u);
        if (t32 > max_tiles32) max_tiles32 = t32;
        if (t64 > max_tiles64) max_tiles64 = t64;
    }
    uint32_t kt = KT;
    const uint64_t kt_env = ds4_gpu_env_u64("DS4_DSV41_ATTN_NAX_KT", 0u, 0u, 128u);
    if (kt_env == 32u && max_tiles32 <= MAX_TILES) kt = 32u;
    else if (kt_env == 64u && max_tiles64 <= MAX_TILES) kt = 64u;
    else if (kt_env == 0u) {
        if (max_tiles32 <= MAX_TILES) kt = 32u;
        else if (max_tiles64 <= MAX_TILES) kt = 64u;
    }
    const uint64_t sink_bytes = (uint64_t)n_head * sizeof(float);
    if (sinks_offset > model_size || sink_bytes > model_size - sinks_offset) return 0;
    const uint64_t row_bytes = (uint64_t)HEAD_DIM * sizeof(float);
    const uint64_t raw_bytes = (uint64_t)raw_cap * row_bytes;
    const uint64_t q_row_bytes = (uint64_t)n_head * row_bytes;
    ds4_metal_args_dsv41_attn_nax_row row_args[R];
    ds4_gpu_tensor *ckv[R], *cids[R];
    uint64_t zero_off[R] = {0};
    uint32_t max_tiles = 0u, max_new_kv = 0u;
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t nr = n_raw[r];
        const uint32_t nc = n_comp ? n_comp[r] : 0u;
        const uint32_t cr = comp_rows ? comp_rows[r] : 0u;
        const uint32_t nkc = new_kv_count ? new_kv_count[r] : 0u;
        if (!raw_kv[r] || nr == 0u || nr > raw_cap || raw_start[r] >= raw_cap || nkc > nr ||
            pos[r] >= 1048576u ||
            ds4_gpu_tensor_bytes(raw_kv[r]) < raw_bytes ||
            ds4_gpu_tensor_bytes(q) < ((uint64_t)batch_row[r] + 1u) * q_row_bytes ||
            ds4_gpu_tensor_bytes(heads) < ((uint64_t)batch_row[r] + 1u) * q_row_bytes) return 0;
        if (nkc > max_new_kv) max_new_kv = nkc;
        if (nc > 0u) {
            if (!comp_kv || !comp_kv[r] || !comp_ids || !comp_ids[r] || nc > cr ||
                ds4_gpu_tensor_bytes(comp_kv[r]) < (uint64_t)cr * comp_row_stride ||
                ds4_gpu_tensor_bytes(comp_ids[r]) < (uint64_t)nc * sizeof(int32_t)) return 0;
            ckv[r] = comp_kv[r];
            cids[r] = comp_ids[r];
        } else {
            ckv[r] = raw_kv[r];
            cids[r] = raw_kv[r];
        }
        const uint32_t n_raw_tiles = (nr + kt - 1u) / kt;
        const uint32_t n_comp_tiles = nc ? (nc + kt - 1u) / kt : 0u;
        const uint32_t n_tiles = n_raw_tiles + n_comp_tiles;
        if (n_tiles == 0u || n_tiles > MAX_TILES) return 0;
        if (n_tiles > max_tiles) max_tiles = n_tiles;
        row_args[r] = (ds4_metal_args_dsv41_attn_nax_row){
            .n_raw = nr, .raw_start = raw_start[r], .n_comp = nc, .comp_rows = cr,
            .batch_row = batch_row[r], .pos = pos[r], .n_tiles = n_tiles,
            .n_raw_tiles = n_raw_tiles, .new_kv_count = nkc,
        };
    }
    if (max_new_kv > 0u && (!new_kv || ds4_gpu_tensor_bytes(new_kv) < (uint64_t)max_new_kv * row_bytes)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        const char *dec_fn = kt == 32u ? "kernel_dsv41_attention_nax_dec_kt32"
                           : kt == 64u ? "kernel_dsv41_attention_nax_dec_kt64"
                                       : "kernel_dsv41_attention_nax_dec";
        id<MTLComputePipelineState> dec_pso = ds4_gpu_get_pipeline(dec_fn);
        id<MTLComputePipelineState> merge_pso = ds4_gpu_get_pipeline("kernel_dsv41_attention_nax_merge");
        if (!dec_pso || !merge_pso || dec_pso.maxTotalThreadsPerThreadgroup < 256u ||
            merge_pso.maxTotalThreadsPerThreadgroup < 128u) return 0;
        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, sink_bytes,
                                                           &sinks_inner);
        if (!sinks_buf) return 0;
        static id<MTLBuffer> g_dsv41_attn_nax_part;
        static NSUInteger g_dsv41_attn_nax_part_bytes;
        if (!g_tape_rec && g_dsv41_attn_nax_part && g_dsv41_attn_nax_part.device != g_device) {
            g_dsv41_attn_nax_part = nil;
            g_dsv41_attn_nax_part_bytes = 0;
        }
        const uint64_t part_bytes = (uint64_t)rows * n_head * max_tiles * 260u * sizeof(float);
        if (!ds4_gpu_ensure_scratch_buffer(&g_dsv41_attn_nax_part, &g_dsv41_attn_nax_part_bytes,
                                           (NSUInteger)part_bytes, "dsv41 NAX MLA partials")) return 0;
        ds4_metal_args_dsv41_attn_nax args = {
            .rows = rows, .n_head = n_head, .raw_cap = raw_cap, .comp_format = comp_format,
            .max_tiles = max_tiles, .do_back = do_back ? 1u : 0u, .inverse = 1u, .pad0 = 0u,
            .comp_row_stride = comp_row_stride, .scale = 1.0f / sqrtf((float)HEAD_DIM), .frequencies = {0},
        };
        memcpy(args.frequencies, ds41_rope_frequencies(compressed), sizeof(args.frequencies));
        const ds4_gpu_tensor *nkv = max_new_kv > 0u ? new_kv : q;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (g_kv_task.pending) {
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_kv_norm_task_flush()) return -1;
            enc = ds4_gpu_compute_encoder(cb);
        }
        [enc setComputePipelineState:dec_pso];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBytes:row_args length:(NSUInteger)rows * sizeof(row_args[0]) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:2];
        if (!ds4_core_bind_rows(enc, 3, raw_kv, zero_off, raw_bytes, rows, MTLResourceUsageRead) ||
            !ds4_core_bind_rows(enc, 4, ckv, zero_off, 0, rows, MTLResourceUsageRead) ||
            !ds4_core_bind_rows(enc, 5, cids, zero_off, 0, rows, MTLResourceUsageRead)) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return -1;
        }
        [enc setBuffer:ds4_gpu_tensor_buffer(nkv) offset:ds4_gpu_tensor_offset(nkv) atIndex:6];
        [enc setBuffer:g_dsv41_attn_nax_part offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(max_tiles, (n_head + 15u) / 16u, rows)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        dsv41_moe_concurrent_barrier(enc);
        [enc setComputePipelineState:merge_pso];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBytes:row_args length:(NSUInteger)rows * sizeof(row_args[0]) atIndex:1];
        [enc setBuffer:sinks_buf offset:(NSUInteger)sinks_inner atIndex:2];
        [enc setBuffer:g_dsv41_attn_nax_part offset:0 atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_head, 1, rows)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 NAX MLA decode attention") ? 1 : -1;
    }
}

typedef struct {
    uint32_t n_embd;
    uint32_t n4c;
    float    norm_eps;
    uint32_t pad0;
} ds4_metal_args_dsv41_hc_collapse;

/* layer: faster than core: V4.1's folded HC seam collapse and RMSNorm binds 5 buffers and keeps c in registers */
int ds4_gpu_dsv41_hc_prev_pre_collapse_rbf16(
        ds4_gpu_tensor *out, ds4_gpu_tensor *norm_out,
        const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *pre_prev,
        const void *model_map, uint64_t model_size, uint64_t norm_weight_offset,
        uint32_t n_embd, uint32_t n_hc, float norm_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (getenv("DS4_METAL_DISABLE_V41_FAST_HC_COLLAPSE") != NULL) return 0;
    if (!out || !norm_out || !residual_hc || !pre_prev || !model_map ||
        n_hc != 4u || n_embd < 1024u || n_embd > 8192u || (n_embd % 4u) != 0u ||
        ds4_gpu_tensor_is_stream_bf16(residual_hc) || ds4_gpu_tensor_is_stream_bf16(out) ||
        ds4_gpu_tensor_is_stream_bf16(norm_out) || ds4_gpu_tensor_is_stream_bf16(pre_prev)) {
        return 0;
    }
    if ((ds4_gpu_tensor_offset(residual_hc) & 15u) != 0u ||
        (ds4_gpu_tensor_offset(pre_prev) & 15u) != 0u ||
        (ds4_gpu_tensor_offset(out) & 15u) != 0u ||
        (ds4_gpu_tensor_offset(norm_out) & 15u) != 0u ||
        (norm_weight_offset & 15u) != 0u) {
        return 0;
    }
    const uint64_t out_bytes = (uint64_t)n_embd * sizeof(float);
    const uint64_t res_bytes = (uint64_t)n_embd * n_hc * sizeof(float);
    if (norm_weight_offset > model_size || out_bytes > model_size - norm_weight_offset ||
        ds4_gpu_tensor_bytes(residual_hc) < res_bytes ||
        ds4_gpu_tensor_bytes(pre_prev) < 4u * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < out_bytes ||
        ds4_gpu_tensor_bytes(norm_out) < out_bytes) {
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pso = ds4_gpu_get_pipeline("kernel_dsv41_hc_prev_pre_collapse_rbf16");
        if (!pso || pso.maxTotalThreadsPerThreadgroup < 512u) return 0;
        uint64_t nw_inner = 0;
        id<MTLBuffer> nw_buf = ds4_gpu_wrap_model_range(model_map, model_size, norm_weight_offset, out_bytes, &nw_inner);
        id<MTLBuffer> x_buf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> pre_buf = ds4_gpu_tensor_buffer(pre_prev);
        id<MTLBuffer> out_buf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> norm_buf = ds4_gpu_tensor_buffer(norm_out);
        if (!nw_buf || !x_buf || !pre_buf || !out_buf || !norm_buf || (nw_inner & 15u) != 0u) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        const ds4_metal_args_dsv41_hc_collapse args = {
            .n_embd = n_embd, .n4c = n_embd >> 2u, .norm_eps = norm_eps, .pad0 = 0u,
        };
        [enc setComputePipelineState:pso];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:x_buf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:1];
        [enc setBuffer:pre_buf offset:ds4_gpu_tensor_offset(pre_prev) atIndex:2];
        [enc setBuffer:out_buf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setBuffer:nw_buf offset:(NSUInteger)nw_inner atIndex:4];
        [enc setBuffer:norm_buf offset:ds4_gpu_tensor_offset(norm_out) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 fast HC collapse + RMSNorm") ? 1 : -1;
    }
}

typedef struct {
    uint32_t n_expert;
    uint32_t has_bias;
    float    scale;
    uint32_t n_used;
} ds4_metal_args_dsv41_router_select;

/* layer: faster than core: V4.1 W10 1-warp zero-barrier register top-6 router select */
int ds4_gpu_dsv41_router_select_rows(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        const void *model_map, uint64_t model_size, uint64_t bias_offset,
        bool has_bias, uint32_t n_expert, uint32_t n_used, float scale,
        const ds4_gpu_tensor *logits, uint32_t n_rows) {
    if (!ds4_dsv41_w10_metal_on()) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !weights || !probs || !logits || (has_bias && !model_map) ||
        n_used != 6u || n_expert < 6u || n_expert > 512u || n_rows == 0u) {
        return 0;
    }
    const uint64_t logits_bytes = (uint64_t)n_rows * n_expert * sizeof(float);
    const uint64_t sel_bytes = (uint64_t)n_rows * 6u * sizeof(int32_t);
    const uint64_t wts_bytes = (uint64_t)n_rows * 6u * sizeof(float);
    const uint64_t bias_bytes = (uint64_t)n_expert * sizeof(float);
    if (ds4_gpu_tensor_bytes(logits) < logits_bytes ||
        ds4_gpu_tensor_bytes(probs) < logits_bytes ||
        ds4_gpu_tensor_bytes(selected) < sel_bytes ||
        ds4_gpu_tensor_bytes(weights) < wts_bytes ||
        ((n_expert & 3u) == 0u && ((ds4_gpu_tensor_offset(logits) & 15u) != 0u ||
                                   (ds4_gpu_tensor_offset(probs) & 15u) != 0u ||
                                   (has_bias && (bias_offset & 15u) != 0u))) ||
        (has_bias && (bias_offset > model_size || bias_bytes > model_size - bias_offset))) {
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pso = ds4_gpu_get_pipeline("kernel_dsv41_router_select_top6_rows");
        if (!pso || pso.maxTotalThreadsPerThreadgroup < 32u) return 0;
        uint64_t bias_inner = 0;
        id<MTLBuffer> bias_buf = has_bias
            ? ds4_gpu_wrap_model_range(model_map, model_size, bias_offset, bias_bytes, &bias_inner)
            : ds4_gpu_tensor_buffer(logits);
        if (!bias_buf || (has_bias && (n_expert & 3u) == 0u && (bias_inner & 15u) != 0u)) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        const ds4_metal_args_dsv41_router_select args = {
            .n_expert = n_expert, .has_bias = has_bias ? 1u : 0u, .scale = scale, .n_used = n_used,
        };
        [enc setComputePipelineState:pso];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(logits) offset:ds4_gpu_tensor_offset(logits) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(probs) offset:ds4_gpu_tensor_offset(probs) atIndex:2];
        [enc setBuffer:bias_buf offset:has_bias ? (NSUInteger)bias_inner : ds4_gpu_tensor_offset(logits) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:ds4_gpu_tensor_offset(weights) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 W10 router top-6 select rows");
    }
}
