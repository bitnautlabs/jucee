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
        uint32_t              qk_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!lora_out || !qk_low || !kv_lora_cache ||
        n_q == 0 || n_kv == 0 || n_kv > cache_cap ||
        q_row0 >= n_kv || n_q > n_kv - q_row0 ||
        n_head == 0 || kv_lora_dim != 512u || qk_dim == 0) {
        return 0;
    }

    @autoreleasepool {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_flash_attention_prefill_raw_heads_nonvec(
                &cb,
                lora_out,
                nil,
                0,
                qk_low,
                kv_lora_cache,
                q_row0,
                n_q,
                n_kv,
                0,
                n_head,
                kv_lora_dim,
                cache_f16,
                false,
                1.0f / sqrtf((float)qk_dim))) {
            return 0;
        }
        if (!ds4_gpu_finish_command_buffer(
                cb, owned, "GLM dense compact prefill attention")) {
            return 0;
        }
    }
    return 1;
}

static uint32_t ds4_gpu_glm_flash_attention_max_cache_len(void) {
    return 8192u;
}

typedef struct {
    uint32_t n_tokens;
    uint32_t kv_raw_dim;
    uint32_t kv_lora_dim;
    float    eps;
} ds4_gpu_glm_kv_lora_rms_norm_args;

typedef struct {
    uint32_t n_tokens;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t n_head;
    uint32_t row_bytes;
    uint32_t weight_type;
    uint32_t pad1;
    uint32_t pad2;
} ds4_gpu_glm_k_b_project_args;

typedef struct {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_cap;
    uint32_t kv_raw_dim;
    uint32_t kv_lora_dim;
    uint32_t qk_rope;
    uint32_t cache_f16;
    uint32_t pad1;
} ds4_gpu_glm_store_compact_kv_args;

typedef struct {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_cap;
    uint32_t q_n;
    uint32_t q_n4;
    uint32_t kv_raw_dim;
    uint32_t kv_lora_dim;
    uint32_t kv_lora_n4;
    uint32_t qk_rope;
    uint32_t cache_f16;
    float    eps;
    uint32_t pad0;
} ds4_gpu_glm_qkv_norm_store_compact_kv_args;

typedef struct {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_cap;
    uint32_t head_dim;
    uint32_t pool_size;
    uint32_t cache_f16;
    float    eps;
    uint32_t pad0;
} ds4_gpu_glm53_indexer_pool_update_args;

typedef struct {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_cap;
    uint32_t n_head;
    uint32_t kv_raw_dim;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t value_dim;
    uint32_t n_ctx_orig;
    uint32_t cache_f16;
    uint32_t pad0;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
} ds4_gpu_glm_build_kv_cache_args;

typedef struct {
    uint32_t first;
    uint32_t n_selected;
} ds4_gpu_glm_fill_selected_range_args;

typedef struct {
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_dim;
    uint32_t row_bytes;
    uint32_t weight_type;
    uint32_t q_row_floats;
    uint32_t out_row_floats;
} ds4_gpu_glm_qk_lowrank_args;

typedef struct {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_dim;
    uint32_t row_bytes;
    uint32_t weight_type;
    uint32_t head_base;
} ds4_gpu_glm_qk_lowrank_batch_args;

typedef struct {
    uint32_t n_selected;
    uint32_t cache_cap;
    uint32_t cache_f16;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t value_dim;
    uint32_t n_ctx_orig;
    uint32_t value_row_bytes;
    float    scale;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    uint32_t value_type;
    uint32_t row_selected_step;
    uint32_t q_row_floats;
    uint32_t low_row_floats;
    uint32_t heads_row_floats;
} ds4_gpu_glm_attention_indexed_decode_args;

typedef struct {
    uint32_t n_selected;
    uint32_t cache_cap;
    uint32_t cache_f16;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t value_dim;
    uint32_t n_ctx_orig;
    uint32_t value_row_bytes;
    uint32_t block_rows;
    uint32_t n_blocks;
    float    scale;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    uint32_t value_type;
    uint32_t n_tokens;
    uint32_t sel_stride;
    uint32_t row_selected_step;
    uint32_t head_base;
} ds4_gpu_glm_attention_indexed_decode_split_args;

typedef struct {
    uint32_t n_tokens;
    uint32_t n_selected;
    uint32_t cache_cap;
    uint32_t cache_f16;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t value_dim;
    uint32_t n_ctx_orig;
    uint32_t value_row_bytes;
    uint32_t value_type;
    uint32_t pos0;
    float    scale;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    uint32_t head_base;
} ds4_gpu_glm_attention_indexed_batch_args;

static void ds4_gpu_fill_glm_prefill_mask(
        uint16_t *mask,
        uint32_t  pos0,
        uint32_t  n_tokens,
        uint32_t  cache_len) {
    const uint16_t neg_inf_half = 0xfc00u;
    for (uint32_t q = 0; q < n_tokens; q++) {
        const uint32_t qpos = pos0 + q;
        uint16_t *row = mask + (uint64_t)q * cache_len;
        for (uint32_t k = 0; k < cache_len; k++) {
            row[k] = k <= qpos ? 0u : neg_inf_half;
        }
    }
}

static id<MTLBuffer> ds4_gpu_glm_prefill_mask_buffer(
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_len,
        NSUInteger mask_bytes) {
    const int same_shape =
        g_glm_flash_attn_mask_valid &&
        g_glm_flash_attn_mask_buffer &&
        g_glm_flash_attn_mask_bytes >= mask_bytes &&
        g_glm_flash_attn_mask_pos0 == pos0 &&
        g_glm_flash_attn_mask_tokens == n_tokens &&
        g_glm_flash_attn_mask_cache_len == cache_len;
    if (same_shape) return g_glm_flash_attn_mask_buffer;

    if (g_glm_flash_attn_mask_buffer) {
        [g_transient_buffers addObject:g_glm_flash_attn_mask_buffer];
        g_glm_flash_attn_mask_buffer = nil;
    }
    g_glm_flash_attn_mask_bytes = 0;
    g_glm_flash_attn_mask_valid = 0;
    if (!ds4_gpu_ensure_scratch_buffer(&g_glm_flash_attn_mask_buffer,
                                        &g_glm_flash_attn_mask_bytes,
                                        mask_bytes,
                                        "ds4_glm_flash_attn_mask")) {
        return nil;
    }

    ds4_gpu_fill_glm_prefill_mask((uint16_t *)[g_glm_flash_attn_mask_buffer contents],
                                  pos0,
                                  n_tokens,
                                  cache_len);
    g_glm_flash_attn_mask_pos0 = pos0;
    g_glm_flash_attn_mask_tokens = n_tokens;
    g_glm_flash_attn_mask_cache_len = cache_len;
    g_glm_flash_attn_mask_valid = 1;
    return g_glm_flash_attn_mask_buffer;
}

int ds4_gpu_glm_kv_lora_rms_norm_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *kv_raw,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              kv_raw_dim,
        uint32_t              kv_lora_dim,
        float                 eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !kv_raw || !model_map ||
        n_tokens == 0 || kv_raw_dim == 0 || kv_lora_dim == 0 ||
        kv_lora_dim > kv_raw_dim || (kv_lora_dim & 3u) != 0 ||
        !isfinite(eps) || eps < 0.0f) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(kv_raw);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t raw_bytes = (uint64_t)n_tokens * kv_raw_dim * sizeof(float);
        const uint64_t out_bytes = (uint64_t)n_tokens * kv_lora_dim * sizeof(float);
        const uint64_t weight_bytes = (uint64_t)kv_lora_dim * sizeof(float);
        if (!rawbuf || !outbuf ||
            ds4_gpu_tensor_bytes(kv_raw) < raw_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal GLM KV RMS norm received undersized buffers\n");
            return 0;
        }
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal GLM KV RMS norm weight range is outside the mapped model\n");
            return 0;
        }

        const bool exact_decode_weight_view =
            n_tokens == 1u &&
            weight_bytes <= (1ull << 20) &&
            getenv("DS4_METAL_DISABLE_DECODE_NORM_EXACT_VIEWS") == NULL;
        uint64_t weight_inner = 0;
        id<MTLBuffer> weightbuf = exact_decode_weight_view ?
            ds4_gpu_wrap_model_exact_range(model_map,
                                           model_size,
                                           weight_offset,
                                           weight_bytes,
                                           &weight_inner) :
            ds4_gpu_wrap_model_range(model_map,
                                     model_size,
                                     weight_offset,
                                     weight_bytes,
                                     &weight_inner);
        if (!weightbuf) return 0;

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_hot_pipeline(g_glm_kv_lora_rms_norm_pipeline,
                                 "kernel_glm_kv_lora_rms_norm");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glm_kv_lora_rms_norm_args args = {
            .n_tokens = n_tokens,
            .kv_raw_dim = kv_raw_dim,
            .kv_lora_dim = kv_lora_dim,
            .eps = eps,
        };
        const NSUInteger nth = ds4_gpu_rms_norm_threads(kv_lora_dim);

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:rawbuf offset:ds4_gpu_tensor_offset(kv_raw) atIndex:1];
        [enc setBuffer:weightbuf offset:(NSUInteger)weight_inner atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setThreadgroupMemoryLength:nth * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM KV RMS norm")) return 0;
    }

    return 1;
}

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
        uint32_t              n_head) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !kv_norm || !model_map ||
        n_tokens == 0 || kv_lora_dim == 0 ||
        qk_nope == 0 || n_head == 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> kvbuf = ds4_gpu_tensor_buffer(kv_norm);
        uint64_t row_bytes = 0;
        if (!ds4_gpu_quant_row_bytes(weight_type, qk_nope, &row_bytes)) {
            fprintf(stderr, "ds4: Metal GLM k_b projection received unsupported weight type\n");
            return 0;
        }
        const uint64_t weight_rows = (uint64_t)n_head * kv_lora_dim;
        const uint64_t weight_bytes = weight_rows * row_bytes;
        const uint64_t kv_bytes = (uint64_t)n_tokens * kv_lora_dim * sizeof(float);
        const uint64_t out_bytes = (uint64_t)n_tokens * n_head * qk_nope * sizeof(float);
        if (!outbuf || !kvbuf ||
            ds4_gpu_tensor_bytes(kv_norm) < kv_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal GLM k_b projection received undersized buffers\n");
            return 0;
        }
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal GLM k_b projection range is outside the mapped model\n");
            return 0;
        }
        const NSUInteger q_blocks = ((NSUInteger)qk_nope + 31u) / 32u;
        if (q_blocks > 8u) {
            fprintf(stderr, "ds4: Metal GLM k_b projection q width is too large for the tiled kernel\n");
            return 0;
        }

        uint64_t weight_inner = 0;
        id<MTLBuffer> weightbuf =
            ds4_gpu_wrap_model_range(model_map,
                                      model_size,
                                      weight_offset,
                                      weight_bytes,
                                      &weight_inner);
        if (!weightbuf) return 0;

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_hot_pipeline(g_glm_k_b_project_pipeline,
                                 "kernel_glm_k_b_project_q8_0");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glm_k_b_project_args args = {
            .n_tokens = n_tokens,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = qk_nope,
            .n_head = n_head,
            .row_bytes = (uint32_t)row_bytes,
            .weight_type = weight_type,
            .pad1 = 0,
            .pad2 = 0,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weightbuf offset:(NSUInteger)weight_inner atIndex:1];
        [enc setBuffer:kvbuf offset:ds4_gpu_tensor_offset(kv_norm) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setThreadgroupMemoryLength:(NSUInteger)kv_lora_dim * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens, (NSUInteger)n_head, 1)
             threadsPerThreadgroup:MTLSizeMake(32, q_blocks, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM k_b projection")) return 0;
    }

    return 1;
}

int ds4_gpu_glm_k_b_project_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *kv_norm,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              n_head) {
    return ds4_gpu_glm_k_b_project_typed_tensor(out,
                                                kv_norm,
                                                model_map,
                                                model_size,
                                                weight_offset,
                                                DS4_METAL_TENSOR_Q8_0,
                                                n_tokens,
                                                kv_lora_dim,
                                                qk_nope,
                                                n_head);
}

/* layer: own: GLM's compact latent KV cache format */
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
        bool                  cache_f16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!kv_lora_cache || !k_rope_cache || !kv_norm || !kv_raw ||
        n_tokens == 0 || cache_cap == 0 ||
        kv_raw_dim == 0 || kv_lora_dim == 0 ||
        kv_lora_dim > kv_raw_dim ||
        qk_rope > kv_raw_dim - kv_lora_dim ||
        pos0 > cache_cap || n_tokens > cache_cap - pos0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> kvcachebuf = ds4_gpu_tensor_buffer(kv_lora_cache);
        id<MTLBuffer> ropecachebuf = ds4_gpu_tensor_buffer(k_rope_cache);
        id<MTLBuffer> kvnormbuf = ds4_gpu_tensor_buffer(kv_norm);
        id<MTLBuffer> kvrawbuf = ds4_gpu_tensor_buffer(kv_raw);
        const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t kv_cache_bytes =
            (uint64_t)cache_cap * kv_lora_dim * cache_elem_bytes;
        const uint64_t rope_cache_bytes =
            (uint64_t)cache_cap * qk_rope * cache_elem_bytes;
        const uint64_t kv_norm_bytes =
            (uint64_t)n_tokens * kv_lora_dim * sizeof(float);
        const uint64_t kv_raw_bytes =
            (uint64_t)n_tokens * kv_raw_dim * sizeof(float);
        if (!kvcachebuf || !ropecachebuf || !kvnormbuf || !kvrawbuf ||
            ds4_gpu_tensor_bytes(kv_lora_cache) < kv_cache_bytes ||
            ds4_gpu_tensor_bytes(k_rope_cache) < rope_cache_bytes ||
            ds4_gpu_tensor_bytes(kv_norm) < kv_norm_bytes ||
            ds4_gpu_tensor_bytes(kv_raw) < kv_raw_bytes) {
            fprintf(stderr, "ds4: Metal GLM compact KV store received undersized buffers\n");
            return 0;
        }

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_hot_pipeline(g_glm_store_compact_kv_pipeline,
                                 "kernel_glm_store_compact_kv");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glm_store_compact_kv_args args = {
            .pos0 = pos0,
            .n_tokens = n_tokens,
            .cache_cap = cache_cap,
            .kv_raw_dim = kv_raw_dim,
            .kv_lora_dim = kv_lora_dim,
            .qk_rope = qk_rope,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .pad1 = 0,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:kvnormbuf offset:ds4_gpu_tensor_offset(kv_norm) atIndex:1];
        [enc setBuffer:kvrawbuf offset:ds4_gpu_tensor_offset(kv_raw) atIndex:2];
        [enc setBuffer:kvcachebuf offset:ds4_gpu_tensor_offset(kv_lora_cache) atIndex:3];
        [enc setBuffer:ropecachebuf offset:ds4_gpu_tensor_offset(k_rope_cache) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens, 2, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM compact KV store")) return 0;
    }

    return 1;
}

/* layer: own: GLM's compact latent KV cache format */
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
        float                 eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!q_out || !q || !kv_lora_cache || !k_rope_cache || !kv_raw ||
        !model_map || n_tokens == 0 || cache_cap == 0 ||
        q_n == 0 || kv_raw_dim == 0 || kv_lora_dim == 0 ||
        (q_n & 3u) != 0 || (kv_lora_dim & 3u) != 0 ||
        kv_lora_dim > kv_raw_dim ||
        qk_rope > kv_raw_dim - kv_lora_dim ||
        pos0 > cache_cap || n_tokens > cache_cap - pos0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> qoutbuf = ds4_gpu_tensor_buffer(q_out);
        id<MTLBuffer> kvcachebuf = ds4_gpu_tensor_buffer(kv_lora_cache);
        id<MTLBuffer> ropecachebuf = ds4_gpu_tensor_buffer(k_rope_cache);
        id<MTLBuffer> kvrawbuf = ds4_gpu_tensor_buffer(kv_raw);
        const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t q_row_bytes = (uint64_t)q_n * sizeof(float);
        const uint64_t kv_weight_bytes = (uint64_t)kv_lora_dim * sizeof(float);
        const uint64_t kv_cache_bytes =
            (uint64_t)cache_cap * kv_lora_dim * cache_elem_bytes;
        const uint64_t rope_cache_bytes =
            (uint64_t)cache_cap * qk_rope * cache_elem_bytes;
        const uint64_t kv_raw_bytes =
            (uint64_t)n_tokens * kv_raw_dim * sizeof(float);
        if (!qbuf || !qoutbuf || !kvcachebuf || !ropecachebuf || !kvrawbuf ||
            ds4_gpu_tensor_bytes(q) < q_row_bytes * n_tokens ||
            ds4_gpu_tensor_bytes(q_out) < q_row_bytes * n_tokens ||
            ds4_gpu_tensor_bytes(kv_lora_cache) < kv_cache_bytes ||
            ds4_gpu_tensor_bytes(k_rope_cache) < rope_cache_bytes ||
            ds4_gpu_tensor_bytes(kv_raw) < kv_raw_bytes) {
            fprintf(stderr, "ds4: Metal GLM fused q/kv norm compact store received undersized buffers\n");
            return 0;
        }
        if (q_weight_offset > model_size || q_row_bytes > model_size - q_weight_offset ||
            kv_weight_offset > model_size || kv_weight_bytes > model_size - kv_weight_offset) {
            fprintf(stderr, "ds4: Metal GLM fused q/kv norm compact store weight range is outside the mapped model\n");
            return 0;
        }

        uint64_t q_weight_inner = 0;
        id<MTLBuffer> q_weightbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                              q_weight_offset, q_row_bytes,
                                                              &q_weight_inner);
        if (!q_weightbuf) return 0;
        uint64_t kv_weight_inner = 0;
        id<MTLBuffer> kv_weightbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                               kv_weight_offset, kv_weight_bytes,
                                                               &kv_weight_inner);
        if (!kv_weightbuf) return 0;

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_hot_pipeline(g_glm_qkv_norm_store_compact_kv_pipeline,
                                 "kernel_glm_qkv_norm_store_compact_kv");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glm_qkv_norm_store_compact_kv_args args = {
            .pos0 = pos0,
            .n_tokens = n_tokens,
            .cache_cap = cache_cap,
            .q_n = q_n,
            .q_n4 = q_n / 4u,
            .kv_raw_dim = kv_raw_dim,
            .kv_lora_dim = kv_lora_dim,
            .kv_lora_n4 = kv_lora_dim / 4u,
            .qk_rope = qk_rope,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .eps = eps,
            .pad0 = 0,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:q_weightbuf offset:(NSUInteger)q_weight_inner atIndex:2];
        [enc setBuffer:qoutbuf offset:ds4_gpu_tensor_offset(q_out) atIndex:3];
        [enc setBuffer:kvrawbuf offset:ds4_gpu_tensor_offset(kv_raw) atIndex:4];
        [enc setBuffer:kv_weightbuf offset:(NSUInteger)kv_weight_inner atIndex:5];
        [enc setBuffer:kvcachebuf offset:ds4_gpu_tensor_offset(kv_lora_cache) atIndex:6];
        [enc setBuffer:ropecachebuf offset:ds4_gpu_tensor_offset(k_rope_cache) atIndex:7];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens, 3, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(q_n), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM fused q/kv norm compact store")) return 0;
    }

    return 1;
}

/* layer: own: GLM's compact latent KV cache format, each row its own session's caches at its own position */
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
        float                  eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!q_out || !q || !kv_lora_cache || !k_rope_cache || !kv_raw || !pos || !cache_cap || !model_map ||
        n_rows == 0 || n_rows > DS4_GPU_BIND_ROWS_MAX || q_n == 0 || kv_lora_dim == 0 ||
        (q_n & 3u) != 0 || (kv_lora_dim & 3u) != 0 || kv_raw_dim > kv_raw_stride ||
        kv_lora_dim > kv_raw_dim || qk_rope > kv_raw_dim - kv_lora_dim) {
        return 0;
    }
    const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
    const uint64_t q_row_bytes = (uint64_t)q_n * sizeof(float);
    const uint64_t kv_weight_bytes = (uint64_t)kv_lora_dim * sizeof(float);
    if (!core_gpu_tensor_has(q, (uint64_t)n_rows * q_n, sizeof(float)) ||
        !core_gpu_tensor_has(q_out, (uint64_t)n_rows * q_n, sizeof(float)) ||
        !core_gpu_tensor_has(kv_raw, (uint64_t)n_rows * kv_raw_stride, sizeof(float))) {
        return 0;
    }
    ds4_gpu_glm_qkv_norm_store_compact_kv_args args[DS4_GPU_BIND_ROWS_MAX];
    const uint64_t offset[DS4_GPU_BIND_ROWS_MAX] = {0};
    for (uint32_t r = 0; r < n_rows; r++) {
        if (cache_cap[r] == 0 || pos[r] >= cache_cap[r]) return 0;
        if (!kv_lora_cache[r] || !k_rope_cache[r] ||
            ds4_gpu_tensor_bytes(kv_lora_cache[r]) < (uint64_t)cache_cap[r] * kv_lora_dim * cache_elem_bytes ||
            ds4_gpu_tensor_bytes(k_rope_cache[r]) < (uint64_t)cache_cap[r] * qk_rope * cache_elem_bytes) {
            fprintf(stderr, "ds4: Metal GLM fused q/kv norm compact store received undersized buffers\n");
            return 0;
        }
        args[r] = (ds4_gpu_glm_qkv_norm_store_compact_kv_args){
            .pos0 = pos[r],
            .n_tokens = 1,
            .cache_cap = cache_cap[r],
            .q_n = q_n,
            .q_n4 = q_n / 4u,
            .kv_raw_dim = kv_raw_stride,
            .kv_lora_dim = kv_lora_dim,
            .kv_lora_n4 = kv_lora_dim / 4u,
            .qk_rope = qk_rope,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .eps = eps,
            .pad0 = 0,
        };
    }

    @autoreleasepool {
        uint64_t q_weight_inner = 0, kv_weight_inner = 0;
        id<MTLBuffer> q_weightbuf = core_gpu_weight_buffer(model_map, model_size, q_weight_offset, q_row_bytes,
                                                           &q_weight_inner, "DSA q_a norm");
        id<MTLBuffer> kv_weightbuf = core_gpu_weight_buffer(model_map, model_size, kv_weight_offset,
                                                            kv_weight_bytes, &kv_weight_inner, "DSA kv_a norm");
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_glm_qkv_norm_store_compact_kv_sessions");
        if (!q_weightbuf || !kv_weightbuf || !pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:(NSUInteger)n_rows * sizeof(args[0]) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:q_weightbuf offset:(NSUInteger)q_weight_inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(q_out) offset:ds4_gpu_tensor_offset(q_out) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv_raw) offset:ds4_gpu_tensor_offset(kv_raw) atIndex:4];
        [enc setBuffer:kv_weightbuf offset:(NSUInteger)kv_weight_inner atIndex:5];
        const MTLResourceUsage usage = MTLResourceUsageRead | MTLResourceUsageWrite;
        if (!ds4_core_bind_rows(enc, 6, kv_lora_cache, offset, 0, n_rows, usage) ||
            !ds4_core_bind_rows(enc, 7, k_rope_cache, offset, 0, n_rows, usage)) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return 0;
        }
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows, 3, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(q_n), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM fused q/kv norm compact store, each row its session's caches");
    }
}

/* layer: own: GLM-5.3's pooled indexer keys, at its compressor's positions */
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
        bool                  cache_f16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!pool_cache || !tail_k || !tail_gate || !raw_k || !gate || !model_map ||
        n_tokens == 0 || cache_cap == 0 || head_dim == 0 || pool_size != 4u ||
        head_dim > 1024u || !isfinite(eps) || eps <= 0.0f ||
        pos0 > cache_cap || n_tokens > cache_cap - pos0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> poolbuf = ds4_gpu_tensor_buffer(pool_cache);
        id<MTLBuffer> tailkbuf = ds4_gpu_tensor_buffer(tail_k);
        id<MTLBuffer> tailgatebuf = ds4_gpu_tensor_buffer(tail_gate);
        id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_k);
        id<MTLBuffer> gatebuf = ds4_gpu_tensor_buffer(gate);
        const uint64_t pool_cap =
            ((uint64_t)cache_cap + pool_size - 1u) / pool_size;
        const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t pool_bytes = pool_cap * head_dim * cache_elem_bytes;
        const uint64_t tail_bytes = (uint64_t)pool_size * head_dim * sizeof(float);
        const uint64_t input_bytes = (uint64_t)n_tokens * head_dim * sizeof(float);
        const uint64_t norm_bytes = (uint64_t)head_dim * sizeof(float);
        const uint64_t ape_bytes =
            (uint64_t)pool_size * head_dim * sizeof(uint16_t);
        if (!poolbuf || !tailkbuf || !tailgatebuf || !rawbuf || !gatebuf ||
            ds4_gpu_tensor_bytes(pool_cache) < pool_bytes ||
            ds4_gpu_tensor_bytes(tail_k) < tail_bytes ||
            ds4_gpu_tensor_bytes(tail_gate) < tail_bytes ||
            ds4_gpu_tensor_bytes(raw_k) < input_bytes ||
            ds4_gpu_tensor_bytes(gate) < input_bytes) {
            fprintf(stderr, "ds4: Metal GLM-5.3 indexer pool received undersized buffers\n");
            return 0;
        }
        if (norm_weight_offset > model_size ||
            norm_bytes > model_size - norm_weight_offset ||
            norm_bias_offset > model_size ||
            norm_bytes > model_size - norm_bias_offset ||
            ape_offset > model_size || ape_bytes > model_size - ape_offset) {
            fprintf(stderr, "ds4: Metal GLM-5.3 indexer pool model range is invalid\n");
            return 0;
        }

        uint64_t norm_weight_inner = 0;
        uint64_t norm_bias_inner = 0;
        uint64_t ape_inner = 0;
        id<MTLBuffer> norm_weightbuf = ds4_gpu_wrap_model_range(
            model_map, model_size, norm_weight_offset, norm_bytes, &norm_weight_inner);
        id<MTLBuffer> norm_biasbuf = ds4_gpu_wrap_model_range(
            model_map, model_size, norm_bias_offset, norm_bytes, &norm_bias_inner);
        id<MTLBuffer> apebuf = ds4_gpu_wrap_model_range(
            model_map, model_size, ape_offset, ape_bytes, &ape_inner);
        if (!norm_weightbuf || !norm_biasbuf || !apebuf) return 0;

        id<MTLComputePipelineState> pipeline = ds4_gpu_hot_pipeline(
            g_glm53_indexer_pool_update_pipeline,
            "kernel_glm53_indexer_pool_update");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:norm_weightbuf offset:(NSUInteger)norm_weight_inner atIndex:3];
        [enc setBuffer:norm_biasbuf offset:(NSUInteger)norm_bias_inner atIndex:4];
        [enc setBuffer:apebuf offset:(NSUInteger)ape_inner atIndex:5];
        [enc setBuffer:poolbuf offset:ds4_gpu_tensor_offset(pool_cache) atIndex:6];
        [enc setBuffer:tailkbuf offset:ds4_gpu_tensor_offset(tail_k) atIndex:7];
        [enc setBuffer:tailgatebuf offset:ds4_gpu_tensor_offset(tail_gate) atIndex:8];
        [enc setThreadgroupMemoryLength:
            ((NSUInteger)pool_size * head_dim + 2u * pool_size) * sizeof(float)
                                  atIndex:0];

        uint32_t done = 0;
        const uint32_t leading = pos0 % pool_size;
        if (leading != 0u) {
            uint32_t chunk = pool_size - leading;
            if (chunk > n_tokens) chunk = n_tokens;
            ds4_gpu_glm53_indexer_pool_update_args args = {
                .pos0 = pos0,
                .n_tokens = chunk,
                .cache_cap = cache_cap,
                .head_dim = head_dim,
                .pool_size = pool_size,
                .cache_f16 = cache_f16 ? 1u : 0u,
                .eps = eps,
                .pad0 = 0,
            };
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:rawbuf offset:ds4_gpu_tensor_offset(raw_k) atIndex:1];
            [enc setBuffer:gatebuf offset:ds4_gpu_tensor_offset(gate) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
            done = chunk;
        }
        if (done < n_tokens) {
            const uint32_t chunk = n_tokens - done;
            ds4_gpu_glm53_indexer_pool_update_args args = {
                .pos0 = pos0 + done,
                .n_tokens = chunk,
                .cache_cap = cache_cap,
                .head_dim = head_dim,
                .pool_size = pool_size,
                .cache_f16 = cache_f16 ? 1u : 0u,
                .eps = eps,
                .pad0 = 0,
            };
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:rawbuf
                    offset:ds4_gpu_tensor_offset(raw_k) +
                           (NSUInteger)((uint64_t)done * head_dim * sizeof(float))
                  atIndex:1];
            [enc setBuffer:gatebuf
                    offset:ds4_gpu_tensor_offset(gate) +
                           (NSUInteger)((uint64_t)done * head_dim * sizeof(float))
                  atIndex:2];
            const uint32_t groups = (chunk + pool_size - 1u) / pool_size;
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 indexer pool update")) {
            return 0;
        }
    }
    return 1;
}

/* layer: own: GLM-5.3's pooled indexer keys, each row its own session's pool cache and tail at its own position */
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
        bool                   cache_f16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!pool_cache || !tail_k || !tail_gate || !raw_k || !gate || !pos || !cache_cap || !model_map ||
        n_rows == 0 || n_rows > DS4_GPU_BIND_ROWS_MAX || head_dim == 0 || pool_size != 4u ||
        head_dim > 1024u || !isfinite(eps) || eps <= 0.0f ||
        !core_gpu_tensor_has(raw_k, (uint64_t)n_rows * head_dim, sizeof(float)) ||
        !core_gpu_tensor_has(gate, (uint64_t)n_rows * head_dim, sizeof(float))) {
        return 0;
    }
    const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
    const uint64_t tail_bytes = (uint64_t)pool_size * head_dim * sizeof(float);
    const uint64_t norm_bytes = (uint64_t)head_dim * sizeof(float);
    const uint64_t ape_bytes = (uint64_t)pool_size * head_dim * sizeof(uint16_t);
    ds4_gpu_glm53_indexer_pool_update_args args[DS4_GPU_BIND_ROWS_MAX];
    const uint64_t offset[DS4_GPU_BIND_ROWS_MAX] = {0};
    for (uint32_t r = 0; r < n_rows; r++) {
        const uint64_t pool_bytes = ((uint64_t)cache_cap[r] + pool_size - 1u) / pool_size * head_dim * cache_elem_bytes;
        if (cache_cap[r] == 0 || pos[r] >= cache_cap[r]) return 0;
        if (!pool_cache[r] || !tail_k[r] || !tail_gate[r] || ds4_gpu_tensor_bytes(pool_cache[r]) < pool_bytes ||
            ds4_gpu_tensor_bytes(tail_k[r]) < tail_bytes || ds4_gpu_tensor_bytes(tail_gate[r]) < tail_bytes) {
            fprintf(stderr, "ds4: Metal GLM-5.3 indexer pool received undersized buffers\n");
            return 0;
        }
        args[r] = (ds4_gpu_glm53_indexer_pool_update_args){
            .pos0 = pos[r],
            .n_tokens = 1,
            .cache_cap = cache_cap[r],
            .head_dim = head_dim,
            .pool_size = pool_size,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .eps = eps,
            .pad0 = 0,
        };
    }

    @autoreleasepool {
        uint64_t norm_weight_inner = 0, norm_bias_inner = 0, ape_inner = 0;
        id<MTLBuffer> norm_weightbuf = core_gpu_weight_buffer(model_map, model_size, norm_weight_offset, norm_bytes,
                                                              &norm_weight_inner, "indexer key norm");
        id<MTLBuffer> norm_biasbuf = core_gpu_weight_buffer(model_map, model_size, norm_bias_offset, norm_bytes,
                                                            &norm_bias_inner, "indexer key norm bias");
        id<MTLBuffer> apebuf = core_gpu_weight_buffer(model_map, model_size, ape_offset, ape_bytes, &ape_inner,
                                                      "indexer compressor ape");
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_glm53_indexer_pool_update_sessions");
        if (!norm_weightbuf || !norm_biasbuf || !apebuf || !pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:(NSUInteger)n_rows * sizeof(args[0]) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_k) offset:ds4_gpu_tensor_offset(raw_k) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:ds4_gpu_tensor_offset(gate) atIndex:2];
        [enc setBuffer:norm_weightbuf offset:(NSUInteger)norm_weight_inner atIndex:3];
        [enc setBuffer:norm_biasbuf offset:(NSUInteger)norm_bias_inner atIndex:4];
        [enc setBuffer:apebuf offset:(NSUInteger)ape_inner atIndex:5];
        const MTLResourceUsage usage = MTLResourceUsageRead | MTLResourceUsageWrite;
        if (!ds4_core_bind_rows(enc, 6, pool_cache, offset, 0, n_rows, usage) ||
            !ds4_core_bind_rows(enc, 7, tail_k, offset, 0, n_rows, usage) ||
            !ds4_core_bind_rows(enc, 8, tail_gate, offset, 0, n_rows, usage)) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return 0;
        }
        [enc setThreadgroupMemoryLength:((NSUInteger)pool_size * head_dim + 2u * pool_size) * sizeof(float)
                                atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, n_rows, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 indexer pool update, each row its session's pool");
    }
}

/* layer: own: GLM's dense cache built from its compact latent cache */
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
        bool                  cache_f16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t qk_dim = qk_nope + qk_rope;
    if (!key_cache || !value_cache || !kv_raw || !k_nope || !value ||
        n_tokens == 0 || cache_cap == 0 || n_head == 0 ||
        kv_raw_dim == 0 || kv_lora_dim == 0 ||
        qk_nope == 0 || value_dim == 0 ||
        kv_lora_dim + qk_rope > kv_raw_dim ||
        qk_dim < qk_nope || (qk_rope & 1u) != 0 ||
        pos0 > cache_cap || n_tokens > cache_cap - pos0 ||
        (qk_rope != 0 && (!isfinite(freq_base) || freq_base <= 0.0f)) ||
        (qk_rope != 0 && (!isfinite(freq_scale) || freq_scale <= 0.0f)) ||
        !isfinite(ext_factor) || !isfinite(attn_factor) ||
        !isfinite(beta_fast) || !isfinite(beta_slow)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> keybuf = ds4_gpu_tensor_buffer(key_cache);
        id<MTLBuffer> valbuf = ds4_gpu_tensor_buffer(value_cache);
        id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(kv_raw);
        id<MTLBuffer> knbuf = ds4_gpu_tensor_buffer(k_nope);
        id<MTLBuffer> vbuf = ds4_gpu_tensor_buffer(value);
        const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t key_bytes = (uint64_t)cache_cap * n_head * qk_dim * cache_elem_bytes;
        const uint64_t cache_value_bytes = (uint64_t)cache_cap * n_head * value_dim * cache_elem_bytes;
        const uint64_t raw_bytes = (uint64_t)n_tokens * kv_raw_dim * sizeof(float);
        const uint64_t kn_bytes = (uint64_t)n_tokens * n_head * qk_nope * sizeof(float);
        const uint64_t value_bytes = (uint64_t)n_tokens * n_head * value_dim * sizeof(float);
        if (!keybuf || !valbuf || !rawbuf || !knbuf || !vbuf ||
            ds4_gpu_tensor_bytes(key_cache) < key_bytes ||
            ds4_gpu_tensor_bytes(value_cache) < cache_value_bytes ||
            ds4_gpu_tensor_bytes(kv_raw) < raw_bytes ||
            ds4_gpu_tensor_bytes(k_nope) < kn_bytes ||
            ds4_gpu_tensor_bytes(value) < value_bytes) {
            fprintf(stderr, "ds4: Metal GLM KV cache builder received undersized buffers\n");
            return 0;
        }

        const bool decode_group4 =
            n_tokens == 1u &&
            n_head >= 4u &&
            ds4_gpu_env_bool("DS4_METAL_DISABLE_GLM_DECODE_KV_GROUP4") <= 0;
        id<MTLComputePipelineState> pipeline =
            decode_group4 ?
            ds4_gpu_hot_pipeline(g_glm_build_kv_cache_decode_group4_pipeline,
                                 "kernel_glm_build_kv_cache_decode_group4") :
            ds4_gpu_hot_pipeline(g_glm_build_kv_cache_pipeline,
                                 "kernel_glm_build_kv_cache");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glm_build_kv_cache_args args = {
            .pos0 = pos0,
            .n_tokens = n_tokens,
            .cache_cap = cache_cap,
            .n_head = n_head,
            .kv_raw_dim = kv_raw_dim,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = qk_nope,
            .qk_rope = qk_rope,
            .value_dim = value_dim,
            .n_ctx_orig = n_ctx_orig,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .pad0 = 0u,
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:rawbuf offset:ds4_gpu_tensor_offset(kv_raw) atIndex:1];
        [enc setBuffer:knbuf offset:ds4_gpu_tensor_offset(k_nope) atIndex:2];
        [enc setBuffer:vbuf offset:ds4_gpu_tensor_offset(value) atIndex:3];
        [enc setBuffer:keybuf offset:ds4_gpu_tensor_offset(key_cache) atIndex:4];
        [enc setBuffer:valbuf offset:ds4_gpu_tensor_offset(value_cache) atIndex:5];
        const NSUInteger group_y = decode_group4 ?
            ((NSUInteger)n_head + 3u) / 4u :
            (NSUInteger)n_head;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens, group_y, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM KV cache build")) return 0;
    }

    return 1;
}

/* layer: own: GLM's dense cache built from its compact latent cache */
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
        bool                  cache_f16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t qk_dim = qk_nope + qk_rope;
    if (!key_cache || !value_cache || !kv_raw || !k_nope || !value ||
        pos0 != 0 || n_tokens == 0 || cache_cap == 0 || n_head == 0 ||
        kv_raw_dim == 0 || kv_lora_dim == 0 ||
        qk_nope == 0 || value_dim == 0 ||
        kv_lora_dim + qk_rope > kv_raw_dim ||
        qk_dim < qk_nope || (qk_rope & 1u) != 0 ||
        n_tokens > cache_cap ||
        (qk_rope != 0 && (!isfinite(freq_base) || freq_base <= 0.0f)) ||
        (qk_rope != 0 && (!isfinite(freq_scale) || freq_scale <= 0.0f)) ||
        !isfinite(ext_factor) || !isfinite(attn_factor) ||
        !isfinite(beta_fast) || !isfinite(beta_slow)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> keybuf = ds4_gpu_tensor_buffer(key_cache);
        id<MTLBuffer> valbuf = ds4_gpu_tensor_buffer(value_cache);
        id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(kv_raw);
        id<MTLBuffer> knbuf = ds4_gpu_tensor_buffer(k_nope);
        id<MTLBuffer> vbuf = ds4_gpu_tensor_buffer(value);
        const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t key_bytes = (uint64_t)cache_cap * n_head * qk_dim * cache_elem_bytes;
        const uint64_t cache_value_bytes = (uint64_t)cache_cap * n_head * value_dim * cache_elem_bytes;
        const uint64_t raw_bytes = (uint64_t)n_tokens * kv_raw_dim * sizeof(float);
        const uint64_t kn_bytes = (uint64_t)n_tokens * n_head * qk_nope * sizeof(float);
        const uint64_t value_bytes = (uint64_t)n_tokens * n_head * value_dim * sizeof(float);
        if (!keybuf || !valbuf || !rawbuf || !knbuf || !vbuf ||
            ds4_gpu_tensor_bytes(key_cache) < key_bytes ||
            ds4_gpu_tensor_bytes(value_cache) < cache_value_bytes ||
            ds4_gpu_tensor_bytes(kv_raw) < raw_bytes ||
            ds4_gpu_tensor_bytes(k_nope) < kn_bytes ||
            ds4_gpu_tensor_bytes(value) < value_bytes) {
            fprintf(stderr, "ds4: Metal GLM staged KV cache builder received undersized buffers\n");
            return 0;
        }

        const NSUInteger q_row_bytes_f16 = (NSUInteger)qk_dim * sizeof(uint16_t);
        const NSUInteger v_row_bytes_f16 = (NSUInteger)value_dim * sizeof(uint16_t);
        const NSUInteger key_f16_offset = 0;
        const NSUInteger key_f16_bytes =
            (NSUInteger)n_tokens * (NSUInteger)n_head * q_row_bytes_f16;
        const NSUInteger value_f16_offset = key_f16_bytes;
        const NSUInteger value_f16_bytes =
            (NSUInteger)n_tokens * (NSUInteger)n_head * v_row_bytes_f16;
        const NSUInteger kv_f16_bytes = key_f16_bytes + value_f16_bytes;
        if (!ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer,
                                           &g_flash_attn_kv_bytes,
                                           kv_f16_bytes,
                                           "ds4_glm_flash_attn_kv_f16")) {
            return 0;
        }

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_hot_pipeline(g_glm_build_kv_cache_flash_pipeline,
                                 "kernel_glm_build_kv_cache_flash");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glm_build_kv_cache_args args = {
            .pos0 = pos0,
            .n_tokens = n_tokens,
            .cache_cap = cache_cap,
            .n_head = n_head,
            .kv_raw_dim = kv_raw_dim,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = qk_nope,
            .qk_rope = qk_rope,
            .value_dim = value_dim,
            .n_ctx_orig = n_ctx_orig,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .pad0 = 0u,
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:rawbuf offset:ds4_gpu_tensor_offset(kv_raw) atIndex:1];
        [enc setBuffer:knbuf offset:ds4_gpu_tensor_offset(k_nope) atIndex:2];
        [enc setBuffer:vbuf offset:ds4_gpu_tensor_offset(value) atIndex:3];
        [enc setBuffer:keybuf offset:ds4_gpu_tensor_offset(key_cache) atIndex:4];
        [enc setBuffer:valbuf offset:ds4_gpu_tensor_offset(value_cache) atIndex:5];
        [enc setBuffer:g_flash_attn_kv_buffer offset:key_f16_offset atIndex:6];
        [enc setBuffer:g_flash_attn_kv_buffer offset:value_f16_offset atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens, (NSUInteger)n_head, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM staged KV cache build")) return 0;
    }

    return 1;
}

static int ds4_gpu_glm_attention_flash_tensor_impl(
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
        bool                  cache_f16,
        int                   kv_pre_staged) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !key_cache || !value_cache ||
        n_tokens == 0 || cache_len == 0 || cache_cap == 0 ||
        n_head == 0 || qk_dim != 256u || value_dim != 256u ||
        cache_len > cache_cap ||
        pos0 > cache_len || n_tokens > cache_len - pos0 ||
        cache_len > ds4_gpu_glm_flash_attention_max_cache_len()) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> keybuf = ds4_gpu_tensor_buffer(key_cache);
        id<MTLBuffer> valbuf = ds4_gpu_tensor_buffer(value_cache);
        const uint64_t heads_bytes = (uint64_t)n_tokens * n_head * value_dim * sizeof(float);
        const uint64_t q_bytes = (uint64_t)n_tokens * n_head * qk_dim * sizeof(float);
        const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t key_bytes = (uint64_t)cache_cap * n_head * qk_dim * cache_elem_bytes;
        const uint64_t value_bytes = (uint64_t)cache_cap * n_head * value_dim * cache_elem_bytes;
        if (!headsbuf || !qbuf || !keybuf || !valbuf ||
            ds4_gpu_tensor_bytes(heads) < heads_bytes ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(key_cache) < key_bytes ||
            ds4_gpu_tensor_bytes(value_cache) < value_bytes) {
            fprintf(stderr, "ds4: Metal GLM FlashAttention received undersized buffers\n");
            return 0;
        }
        const uint64_t key_elems = (uint64_t)cache_len * n_head * qk_dim;
        const uint64_t value_elems = (uint64_t)cache_len * n_head * value_dim;
        if (key_elems > UINT32_MAX || value_elems > UINT32_MAX) {
            return 0;
        }

        const uint32_t nqptg = 8;
        const uint32_t ncpsg = 64;
        const uint32_t nsg = 4;
        const bool has_kvpad = (cache_len % ncpsg) != 0;
        const bool bc_mask = (n_tokens % nqptg) != 0;
        const NSUInteger q_row_bytes = (NSUInteger)qk_dim * sizeof(float);
        const NSUInteger q_row_bytes_f16 = (NSUInteger)qk_dim * sizeof(uint16_t);
        const NSUInteger v_row_bytes = (NSUInteger)value_dim * sizeof(float);
        const NSUInteger v_row_bytes_f16 = (NSUInteger)value_dim * sizeof(uint16_t);
        const NSUInteger mask_bytes = (NSUInteger)n_tokens * (NSUInteger)cache_len * sizeof(uint16_t);
        const NSUInteger key_f16_offset = 0;
        const NSUInteger key_f16_bytes =
            (NSUInteger)cache_len * (NSUInteger)n_head * q_row_bytes_f16;
        const NSUInteger value_f16_offset = key_f16_bytes;
        const NSUInteger value_f16_bytes =
            (NSUInteger)cache_len * (NSUInteger)n_head * v_row_bytes_f16;
        const NSUInteger kv_f16_bytes = key_f16_bytes + value_f16_bytes;
        const NSUInteger pad_bytes = has_kvpad
            ? (NSUInteger)ncpsg * ((NSUInteger)n_head * (q_row_bytes_f16 + v_row_bytes_f16) +
                                   (NSUInteger)n_tokens * sizeof(uint16_t))
            : 1u;
        const NSUInteger nblk0 = ((NSUInteger)cache_len + ncpsg - 1u) / ncpsg;
        const NSUInteger nblk1 = ((NSUInteger)n_tokens + nqptg - 1u) / nqptg;
        const NSUInteger blk_bytes = ds4_gpu_align_up_ns(nblk0 * nblk1, 32u);

        id<MTLBuffer> mask_buffer =
            ds4_gpu_glm_prefill_mask_buffer(pos0, n_tokens, cache_len, mask_bytes);
        if (!mask_buffer) return 0;
        if (kv_pre_staged) {
            if (!g_flash_attn_kv_buffer || g_flash_attn_kv_bytes < kv_f16_bytes) {
                fprintf(stderr, "ds4: GLM staged FlashAttention KV scratch is missing\n");
                return 0;
            }
        } else if (!ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer,
                                                  &g_flash_attn_kv_bytes,
                                                  kv_f16_bytes,
                                                  "ds4_glm_flash_attn_kv_f16")) {
            return 0;
        }
        if (!ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer,
                                             &g_flash_attn_pad_bytes,
                                             pad_bytes,
                                             "ds4_glm_flash_attn_pad") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_blk_buffer,
                                             &g_flash_attn_blk_bytes,
                                             blk_bytes,
                                             "ds4_glm_flash_attn_blk")) {
            return 0;
        }

        id<MTLComputePipelineState> pad_pipeline = nil;
        if (has_kvpad) {
            pad_pipeline = ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)ncpsg);
            if (!pad_pipeline) return 0;
        }
        id<MTLComputePipelineState> blk_pipeline =
            ds4_gpu_get_flash_attn_blk_pipeline((int32_t)nqptg, (int32_t)ncpsg);
        id<MTLComputePipelineState> attn_pipeline =
            ds4_gpu_get_flash_attn_pipeline("kernel_flash_attn_ext_f16_dk256_dv256",
                                              true, false, false, false, has_kvpad, bc_mask, false, false,
                                              (int32_t)qk_dim,
                                              (int32_t)value_dim,
                                              (int32_t)nsg,
                                              1);
        if (!blk_pipeline || !attn_pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!kv_pre_staged) {
            const bool copied = cache_f16 ?
                (ds4_gpu_encode_cpy_f16_f16_3d(cb,
                                               keybuf,
                                               ds4_gpu_tensor_offset(key_cache),
                                               g_flash_attn_kv_buffer,
                                               key_f16_offset,
                                               qk_dim,
                                               cache_len,
                                               n_head,
                                               (uint64_t)n_head * q_row_bytes_f16,
                                               q_row_bytes_f16,
                                               q_row_bytes_f16,
                                               (uint64_t)cache_len * q_row_bytes_f16) &&
                 ds4_gpu_encode_cpy_f16_f16_3d(cb,
                                               valbuf,
                                               ds4_gpu_tensor_offset(value_cache),
                                               g_flash_attn_kv_buffer,
                                               value_f16_offset,
                                               value_dim,
                                               cache_len,
                                               n_head,
                                               (uint64_t)n_head * v_row_bytes_f16,
                                               v_row_bytes_f16,
                                               v_row_bytes_f16,
                                               (uint64_t)cache_len * v_row_bytes_f16)) :
                (ds4_gpu_encode_cpy_f32_f16_3d(cb,
                                               keybuf,
                                               ds4_gpu_tensor_offset(key_cache),
                                               g_flash_attn_kv_buffer,
                                               key_f16_offset,
                                               qk_dim,
                                               cache_len,
                                               n_head,
                                               (uint64_t)n_head * q_row_bytes,
                                               q_row_bytes,
                                               q_row_bytes_f16,
                                               (uint64_t)cache_len * q_row_bytes_f16) &&
                 ds4_gpu_encode_cpy_f32_f16_3d(cb,
                                               valbuf,
                                               ds4_gpu_tensor_offset(value_cache),
                                               g_flash_attn_kv_buffer,
                                               value_f16_offset,
                                               value_dim,
                                               cache_len,
                                               n_head,
                                               (uint64_t)n_head * v_row_bytes,
                                               v_row_bytes,
                                               v_row_bytes_f16,
                                               (uint64_t)cache_len * v_row_bytes_f16));
            if (!copied) {
                return 0;
            }
        }

        if (has_kvpad) {
            ds4_gpu_flash_attn_pad_args pad_args = {
                .ne11 = (int32_t)cache_len,
                .ne_12_2 = (int32_t)n_head,
                .ne_12_3 = 1,
                .nb11 = q_row_bytes_f16,
                .nb12 = (uint64_t)cache_len * q_row_bytes_f16,
                .nb13 = (uint64_t)cache_len * (uint64_t)n_head * q_row_bytes_f16,
                .nb21 = v_row_bytes_f16,
                .nb22 = (uint64_t)cache_len * v_row_bytes_f16,
                .nb23 = (uint64_t)cache_len * (uint64_t)n_head * v_row_bytes_f16,
                .ne31 = (int32_t)n_tokens,
                .ne32 = 1,
                .ne33 = 1,
                .nb31 = (uint64_t)cache_len * sizeof(uint16_t),
                .nb32 = mask_bytes,
                .nb33 = mask_bytes,
            };

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pad_pipeline];
            [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
            [enc setBuffer:g_flash_attn_kv_buffer offset:key_f16_offset atIndex:1];
            [enc setBuffer:g_flash_attn_kv_buffer offset:value_f16_offset atIndex:2];
            [enc setBuffer:mask_buffer offset:0 atIndex:3];
            [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ncpsg, n_head, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }

        ds4_gpu_flash_attn_blk_args blk_args = {
            .ne01 = (int32_t)n_tokens,
            .ne30 = (int32_t)cache_len,
            .ne31 = (int32_t)n_tokens,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = (uint64_t)cache_len * sizeof(uint16_t),
            .nb32 = mask_bytes,
            .nb33 = mask_bytes,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:blk_pipeline];
        [enc setBytes:&blk_args length:sizeof(blk_args) atIndex:0];
        [enc setBuffer:mask_buffer offset:0 atIndex:1];
        [enc setBuffer:g_flash_attn_blk_buffer offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(nblk0, nblk1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        ds4_gpu_flash_attn_vec_args args = {
            .ne01 = (int32_t)n_tokens,
            .ne02 = (int32_t)n_head,
            .ne03 = 1,
            .nb01 = (uint64_t)n_head * q_row_bytes,
            .nb02 = q_row_bytes,
            .nb03 = (uint64_t)n_tokens * n_head * q_row_bytes,
            .ne11 = (int32_t)cache_len,
            .ne_12_2 = (int32_t)n_head,
            .ne_12_3 = 1,
            .ns10 = (int32_t)qk_dim,
            .nb11 = q_row_bytes_f16,
            .nb12 = (uint64_t)cache_len * q_row_bytes_f16,
            .nb13 = (uint64_t)cache_len * (uint64_t)n_head * q_row_bytes_f16,
            .ns20 = (int32_t)value_dim,
            .nb21 = v_row_bytes_f16,
            .nb22 = (uint64_t)cache_len * v_row_bytes_f16,
            .nb23 = (uint64_t)cache_len * (uint64_t)n_head * v_row_bytes_f16,
            .ne31 = (int32_t)n_tokens,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = (uint64_t)cache_len * sizeof(uint16_t),
            .nb32 = mask_bytes,
            .nb33 = mask_bytes,
            .ne1 = (int32_t)n_head,
            .ne2 = (int32_t)n_tokens,
            .ne3 = 1,
            .scale = 1.0f / sqrtf((float)qk_dim),
            .max_bias = 0.0f,
            .m0 = 0.0f,
            .m1 = 0.0f,
            .n_head_log2 = 0,
            .logit_softcap = 0.0f,
        };

        const NSUInteger padded_v = ds4_gpu_align_up_ns(value_dim, 64u);
        const NSUInteger shared_elems = (NSUInteger)nqptg *
            ((NSUInteger)qk_dim + 2u * padded_v + 2u * (2u * (NSUInteger)ncpsg));
        const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);

        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:attn_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:key_f16_offset atIndex:2];
        [enc setBuffer:g_flash_attn_kv_buffer offset:value_f16_offset atIndex:3];
        [enc setBuffer:mask_buffer offset:0 atIndex:4];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:5];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
        [enc setBuffer:g_flash_attn_blk_buffer offset:0 atIndex:7];
        [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:8];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:9];
        [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nblk1, n_head, 1)
             threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM FlashAttention")) return 0;
    }

    return 1;
}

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
        bool                  cache_f16) {
    return ds4_gpu_glm_attention_flash_tensor_impl(heads,
                                                   q,
                                                   key_cache,
                                                   value_cache,
                                                   pos0,
                                                   n_tokens,
                                                   cache_len,
                                                   cache_cap,
                                                   n_head,
                                                   qk_dim,
                                                   value_dim,
                                                   cache_f16,
                                                   0);
}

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
        bool                  cache_f16) {
    if (pos0 != 0 || n_tokens != cache_len) return 0;
    return ds4_gpu_glm_attention_flash_tensor_impl(heads,
                                                   q,
                                                   key_cache,
                                                   value_cache,
                                                   pos0,
                                                   n_tokens,
                                                   cache_len,
                                                   cache_cap,
                                                   n_head,
                                                   qk_dim,
                                                   value_dim,
                                                   cache_f16,
                                                   1);
}

int ds4_gpu_glm_fill_selected_range_tensor(
        ds4_gpu_tensor *selected,
        uint32_t        first,
        uint32_t        n_selected) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || n_selected == 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        const uint64_t selected_bytes = (uint64_t)n_selected * sizeof(uint32_t);
        if (!selectedbuf || ds4_gpu_tensor_bytes(selected) < selected_bytes) {
            fprintf(stderr, "ds4: Metal GLM selected range received undersized buffer\n");
            return 0;
        }

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_hot_pipeline(g_glm_fill_selected_range_pipeline,
                                 "kernel_glm_fill_selected_range");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glm_fill_selected_range_args args = {
            .first = first,
            .n_selected = n_selected,
        };
        const NSUInteger nth = 256u;
        const NSUInteger n_groups = ((NSUInteger)n_selected + nth - 1u) / nth;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM selected range")) return 0;
    }

    return 1;
}

/* layer: own: GLM's selected latent rows when attention reads every visible row, each row its own session's list */
int ds4_gpu_glm_fill_selected_range_sessions(
        ds4_gpu_tensor *const *selected,
        const uint32_t        *n_selected,
        uint32_t               n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !n_selected || n_rows == 0 || n_rows > DS4_GPU_BIND_ROWS_MAX) return 0;
    ds4_gpu_glm_fill_selected_range_args args[DS4_GPU_BIND_ROWS_MAX];
    const uint64_t offset[DS4_GPU_BIND_ROWS_MAX] = {0};
    uint32_t widest = 0;
    for (uint32_t r = 0; r < n_rows; r++) {
        if (n_selected[r] == 0 || !selected[r] ||
            ds4_gpu_tensor_bytes(selected[r]) < (uint64_t)n_selected[r] * sizeof(uint32_t)) {
            fprintf(stderr, "ds4: Metal GLM selected range received undersized buffer\n");
            return 0;
        }
        args[r] = (ds4_gpu_glm_fill_selected_range_args){.first = 0, .n_selected = n_selected[r]};
        if (n_selected[r] > widest) widest = n_selected[r];
    }

    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_glm_fill_selected_range_sessions");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        const NSUInteger nth = 256u;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:(NSUInteger)n_rows * sizeof(args[0]) atIndex:0];
        if (!ds4_core_bind_rows(enc, 1, selected, offset, 0, n_rows, MTLResourceUsageWrite)) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return 0;
        }
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)widest + nth - 1u) / nth, n_rows, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM selected range, each row its session's list");
    }
}

static bool glm53_attn_weight_once_enabled(void) {
    const char *v = getenv("DS4_GLM53_ATTN_WEIGHT_ONCE");
    return !(v && v[0] && strcmp(v, "0") == 0);
}

static id<MTLComputePipelineState> glm53_attention_value_tile_pipeline(uint32_t tile) {
    if (tile < 1u || tile > 8u) return nil;
    if (!g_glm_attention_value_tile_pipelines[tile]) {
        char name[64];
        snprintf(name, sizeof(name), "kernel_glm_attention_value_rows_t%u", tile);
        g_glm_attention_value_tile_pipelines[tile] = ds4_gpu_get_pipeline(name);
    }
    return g_glm_attention_value_tile_pipelines[tile];
}

static int glm_qk_lowrank_dispatch(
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
        uint32_t              n_rows,
        bool                  session_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!qk_low || !q || !model_map ||
        n_head == 0 || kv_lora_dim == 0 ||
        qk_nope == 0 || qk_nope > qk_dim || n_rows == 0 || n_rows > 64u) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(qk_low);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        uint64_t row_bytes = 0;
        if (!ds4_gpu_quant_row_bytes(weight_type, qk_nope, &row_bytes)) {
            fprintf(stderr, "ds4: Metal GLM qk lowrank received unsupported weight type\n");
            return 0;
        }
        const uint64_t weight_rows = (uint64_t)n_head * kv_lora_dim;
        const uint64_t weight_bytes = weight_rows * row_bytes;
        const uint64_t out_bytes = (uint64_t)n_rows * n_head * kv_lora_dim * sizeof(float);
        const uint64_t q_bytes = (uint64_t)n_rows * n_head * qk_dim * sizeof(float);
        if (!outbuf || !qbuf ||
            ds4_gpu_tensor_bytes(qk_low) < out_bytes ||
            ds4_gpu_tensor_bytes(q) < q_bytes) {
            fprintf(stderr, "ds4: Metal GLM qk lowrank received undersized buffers\n");
            return 0;
        }
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal GLM qk lowrank range is outside the mapped model\n");
            return 0;
        }

        uint64_t weight_inner = 0;
        id<MTLBuffer> weightbuf =
            ds4_gpu_wrap_model_range(model_map,
                                      model_size,
                                      weight_offset,
                                      weight_bytes,
                                      &weight_inner);
        if (!weightbuf) return 0;

        const int use_glm52 =
            n_head == 64u &&
            kv_lora_dim == 512u &&
            qk_nope == 192u &&
            qk_dim == 256u &&
            row_bytes == 204u &&
            weight_type == DS4_METAL_TENSOR_Q8_0;
        const int use_glm52_sg =
            (n_head == 32u || n_head == 64u) &&
            kv_lora_dim == 512u &&
            qk_nope == 192u &&
            qk_dim == 256u &&
            ((weight_type == DS4_METAL_TENSOR_Q8_0 && row_bytes == 204u) ||
             (weight_type == DS4_METAL_TENSOR_Q4_0 && row_bytes == 108u)) &&
            getenv("DS4_METAL_DISABLE_GLM_QKLOW_SG") == NULL &&
            ds4_gpu_hot_pipeline(g_glm_qk_lowrank_glm52_sg_pipeline,
                                 "kernel_glm_qk_lowrank_q8_0_glm52_sg") != nil;
        const bool use_core_sg =
            weight_type == DS4_METAL_TENSOR_Q8_0 &&
            (qk_nope % 32u) == 0u &&
            (n_rows == 1u || session_rows || use_glm52_sg) &&
            (ds4_gpu_tensor_offset(q) % sizeof(float)) == 0u &&
            (ds4_gpu_tensor_offset(qk_low) % sizeof(float)) == 0u &&
            (weight_offset % sizeof(uint16_t)) == 0u &&
            getenv("DS4_METAL_DISABLE_GLM_QKLOW_SG") == NULL &&
            glm53_attn_weight_once_enabled();
        if (getenv("DS4_METAL_GLM_QKLOW_DEBUG")) {
            static int printed = 0;
            if (!printed) {
                printed = 1;
                fprintf(stderr, "ds4: qk_lowrank decode path: use_glm52=%d sg=%d core_sg=%d n_head=%u kv=%u nope=%u dim=%u rb=%llu type=%u\n",
                        use_glm52, use_glm52_sg, use_core_sg ? 1 : 0, n_head, kv_lora_dim, qk_nope, qk_dim,
                        (unsigned long long)row_bytes, weight_type);
            }
        }
        if (use_core_sg) {
            return ds4_gpu_core_head_rowdot_rows_tensor(
                qk_low, q, model_map, model_size, weight_offset, weight_type,
                n_head, n_head, 0u, qk_nope, qk_dim, kv_lora_dim, n_rows);
        }
        const bool generic_rows = session_rows && n_rows > 1u && !use_glm52_sg && !use_glm52;
        if (n_rows > 1u && !use_glm52_sg && !generic_rows) return 0;
        id<MTLComputePipelineState> pipeline =
            use_glm52_sg ?
                ds4_gpu_hot_pipeline(g_glm_qk_lowrank_glm52_sg_pipeline,
                                     "kernel_glm_qk_lowrank_q8_0_glm52_sg") :
            use_glm52 ?
                ds4_gpu_hot_pipeline(g_glm_qk_lowrank_glm52_pipeline,
                                     "kernel_glm_qk_lowrank_q8_0_glm52") :
            generic_rows ?
                ds4_gpu_hot_pipeline(g_glm_qk_lowrank_rows_pipeline,
                                     "kernel_core_head_rowdot_rows") :
                ds4_gpu_hot_pipeline(g_glm_qk_lowrank_pipeline,
                                     "kernel_glm_qk_lowrank_q8_0");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        ds4_gpu_glm_qk_lowrank_args args = {
            .n_head = n_head,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = qk_nope,
            .qk_dim = qk_dim,
            .row_bytes = (uint32_t)row_bytes,
            .weight_type = weight_type,
            .q_row_floats = n_rows > 1u ? n_head * qk_dim : 0u,
            .out_row_floats = n_rows > 1u ? n_head * kv_lora_dim : 0u,
        };
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weightbuf offset:(NSUInteger)weight_inner atIndex:1];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(qk_low) atIndex:3];
        if (use_glm52_sg) {
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_head,
                                                  (NSUInteger)(kv_lora_dim / 16u),
                                                  (NSUInteger)n_rows)
                 threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        } else if (generic_rows) {
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows, (NSUInteger)n_head, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            if (use_glm52) {
                [enc setThreadgroupMemoryLength:192u * sizeof(float) atIndex:0];
            }
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_head, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM qk lowrank")) return 0;
    }

    return 1;
}

/* layer: own: GLM's absorbed MLA query against its latent cache */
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
        uint32_t              qk_dim) {
    return glm_qk_lowrank_dispatch(qk_low, q, model_map, model_size, weight_offset, weight_type,
                                   n_head, kv_lora_dim, qk_nope, qk_dim, 1u, false);
}

/* layer: own: GLM's absorbed MLA query against its latent cache */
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
        uint32_t              n_rows) {
    return glm_qk_lowrank_dispatch(qk_low, q, model_map, model_size, weight_offset, weight_type,
                                   n_head, kv_lora_dim, qk_nope, qk_dim, n_rows, false);
}

/* layer: own: GLM's absorbed MLA query against its latent cache, a session batch's rows */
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
        uint32_t              n_rows) {
    return glm_qk_lowrank_dispatch(qk_low, q, model_map, model_size, weight_offset, weight_type,
                                   n_head, kv_lora_dim, qk_nope, qk_dim, n_rows, true);
}

int ds4_gpu_glm_qk_lowrank_q8_0_tensor(
        ds4_gpu_tensor       *qk_low,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_dim) {
    return ds4_gpu_glm_qk_lowrank_typed_tensor(qk_low,
                                               q,
                                               model_map,
                                               model_size,
                                               weight_offset,
                                               DS4_METAL_TENSOR_Q8_0,
                                               n_head,
                                               kv_lora_dim,
                                               qk_nope,
                                               qk_dim);
}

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
        uint32_t              qk_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!qk_low || !q || !model_map ||
        n_tokens == 0 || n_head == 0 || kv_lora_dim == 0 ||
        qk_nope == 0 || qk_nope > qk_dim) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(qk_low);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        uint64_t row_bytes = 0;
        if (!ds4_gpu_quant_row_bytes(weight_type, qk_nope, &row_bytes)) {
            fprintf(stderr, "ds4: Metal GLM batch qk lowrank received unsupported weight type\n");
            return 0;
        }
        const uint64_t weight_rows = (uint64_t)n_head * kv_lora_dim;
        const uint64_t weight_bytes = weight_rows * row_bytes;
        const uint64_t out_bytes =
            (uint64_t)n_tokens * n_head * kv_lora_dim * sizeof(float);
        const uint64_t q_bytes =
            (uint64_t)n_tokens * n_head * qk_dim * sizeof(float);
        if (!outbuf || !qbuf ||
            ds4_gpu_tensor_bytes(qk_low) < out_bytes ||
            ds4_gpu_tensor_bytes(q) < q_bytes) {
            fprintf(stderr, "ds4: Metal GLM batch qk lowrank received undersized buffers\n");
            return 0;
        }
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal GLM batch qk lowrank range is outside the mapped model\n");
            return 0;
        }

        if (n_tokens < 32u &&
            weight_type == DS4_METAL_TENSOR_Q8_0 &&
            (qk_nope % 32u) == 0u &&
            (ds4_gpu_tensor_offset(q) % sizeof(float)) == 0u &&
            (ds4_gpu_tensor_offset(qk_low) % sizeof(float)) == 0u &&
            (weight_offset % sizeof(uint16_t)) == 0u &&
            getenv("DS4_METAL_DISABLE_GLM_QKLOW_SG") == NULL &&
            glm53_attn_weight_once_enabled()) {
            uint32_t head_base = 0;
            uint32_t head_count = n_head;
            ds4_gpu_tp_attn_head_range(n_head, 8u, &head_base, &head_count);
            return ds4_gpu_core_head_rowdot_rows_tensor(
                qk_low, q, model_map, model_size, weight_offset, weight_type,
                head_count, n_head, head_base, qk_nope, qk_dim, kv_lora_dim, n_tokens);
        }

        uint64_t weight_inner = 0;
        id<MTLBuffer> weightbuf =
            ds4_gpu_wrap_model_range(model_map,
                                      model_size,
                                      weight_offset,
                                      weight_bytes,
                                      &weight_inner);
        if (!weightbuf) return 0;

        const int use_glm52_t4 =
            n_tokens >= 4u &&
            n_head == 64u &&
            kv_lora_dim == 512u &&
            qk_nope == 192u &&
            qk_dim == 256u &&
            row_bytes == 204u &&
            weight_type == DS4_METAL_TENSOR_Q8_0;
        id<MTLComputePipelineState> pipeline =
            use_glm52_t4 ?
                ds4_gpu_hot_pipeline(g_glm_qk_lowrank_batch_glm52_t4_pipeline,
                                     "kernel_glm_qk_lowrank_q8_0_batch_glm52_t4") :
                ds4_gpu_hot_pipeline(g_glm_qk_lowrank_batch_pipeline,
                                     "kernel_glm_qk_lowrank_q8_0_batch");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        uint32_t head_base = 0;
        uint32_t head_count = n_head;
        ds4_gpu_tp_attn_head_range(n_head, 8u, &head_base, &head_count);

        uint32_t nax_tokens = 0;
        if (weight_type == DS4_METAL_TENSOR_Q8_0 && ds4_gpu_mpp_available() &&
            n_tokens >= 32u && (qk_nope % 64u) == 0u && (kv_lora_dim % 64u) == 0u &&
            getenv("DS4_METAL_DISABLE_GLM_QK_LOWRANK_NAX") == NULL) {
            nax_tokens = n_tokens - (n_tokens % 32u);
            ds4_gpu_mul_mm_args mm = {
                .ne00 = (int32_t)qk_nope,
                .ne02 = 1,
                .nb01 = row_bytes,
                .nb02 = (uint64_t)kv_lora_dim * row_bytes,
                .nb03 = (uint64_t)kv_lora_dim * row_bytes,
                .ne12 = (int32_t)head_count,
                .nb10 = sizeof(float),
                .nb11 = (uint64_t)n_head * qk_dim * sizeof(float),
                .nb12 = (uint64_t)qk_dim * sizeof(float),
                .nb13 = (uint64_t)qk_dim * sizeof(float) * head_count,
                .ne0 = (int32_t)kv_lora_dim,
                .ne1 = (int32_t)nax_tokens,
                .r2 = 1,
                .r3 = 1,
                .dst_nb1 = (uint64_t)n_head * kv_lora_dim,
                .dst_nb2 = kv_lora_dim,
            };
            if (!ds4_core_mm_encode(cb, DS4_CORE_MM_Q8_0, mm, head_count,
                                    weightbuf,
                                    (NSUInteger)(weight_inner + (uint64_t)head_base * kv_lora_dim * row_bytes),
                                    qbuf,
                                    ds4_gpu_tensor_offset(q) + (NSUInteger)head_base * qk_dim * sizeof(float),
                                    outbuf,
                                    ds4_gpu_tensor_offset(qk_low) + (NSUInteger)head_base * kv_lora_dim * sizeof(float), NULL)) {
                nax_tokens = 0;
            } else if (nax_tokens == n_tokens) {
                return ds4_gpu_finish_command_buffer(cb, owned, "GLM batch qk lowrank NAX") ? 1 : 0;
            }
        }
        const uint32_t rest_tokens = n_tokens - nax_tokens;
        const NSUInteger rest_q_off = (NSUInteger)nax_tokens * n_head * qk_dim * sizeof(float);
        const NSUInteger rest_out_off = (NSUInteger)nax_tokens * n_head * kv_lora_dim * sizeof(float);
        ds4_gpu_glm_qk_lowrank_batch_args args = {
            .n_tokens = rest_tokens,
            .n_head = n_head,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = qk_nope,
            .qk_dim = qk_dim,
            .row_bytes = (uint32_t)row_bytes,
            .weight_type = weight_type,
            .head_base = head_base,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weightbuf offset:(NSUInteger)weight_inner atIndex:1];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) + rest_q_off atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(qk_low) + rest_out_off atIndex:3];
        if (use_glm52_t4) {
            [enc setThreadgroupMemoryLength:4u * 192u * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)head_count,
                                                  ((NSUInteger)rest_tokens + 3u) / 4u,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)head_count,
                                                  (NSUInteger)rest_tokens,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM batch qk lowrank")) return 0;
    }

    return 1;
}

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
        uint32_t              qk_dim) {
    return ds4_gpu_glm_qk_lowrank_typed_batch_tensor(qk_low,
                                                     q,
                                                     model_map,
                                                     model_size,
                                                     weight_offset,
                                                     DS4_METAL_TENSOR_Q8_0,
                                                     n_tokens,
                                                     n_head,
                                                     kv_lora_dim,
                                                     qk_nope,
                                                     qk_dim);
}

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
        uint32_t              value_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !lora || !model_map ||
        n_tokens == 0 || n_head == 0 ||
        kv_lora_dim == 0 || value_dim == 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
        id<MTLBuffer> lorabuf = ds4_gpu_tensor_buffer(lora);
        uint64_t row_bytes = 0;
        if (!ds4_gpu_quant_row_bytes(weight_type, kv_lora_dim, &row_bytes)) {
            fprintf(stderr, "ds4: Metal GLM batch value project received unsupported weight type\n");
            return 0;
        }
        const uint64_t weight_rows = (uint64_t)n_head * value_dim;
        const uint64_t weight_bytes = weight_rows * row_bytes;
        const uint64_t heads_bytes =
            (uint64_t)n_tokens * n_head * value_dim * sizeof(float);
        const uint64_t lora_bytes =
            (uint64_t)n_tokens * n_head * kv_lora_dim * sizeof(float);
        if (!headsbuf || !lorabuf ||
            ds4_gpu_tensor_bytes(heads) < heads_bytes ||
            ds4_gpu_tensor_bytes(lora) < lora_bytes ||
            (heads_half && (!ds4_gpu_tensor_buffer(heads_half) ||
                            ds4_gpu_tensor_bytes(heads_half) < heads_bytes / 2u))) {
            fprintf(stderr, "ds4: Metal GLM batch value project received undersized buffers\n");
            return 0;
        }
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal GLM batch value project range is outside the mapped model\n");
            return 0;
        }

        uint64_t weight_inner = 0;
        id<MTLBuffer> weightbuf =
            ds4_gpu_wrap_model_range(model_map,
                                      model_size,
                                      weight_offset,
                                      weight_bytes,
                                      &weight_inner);
        if (!weightbuf) return 0;

        const int use_mma =
            n_head == 64u &&
            kv_lora_dim == 512u &&
            value_dim == 256u &&
            row_bytes == 544u &&
            weight_type == DS4_METAL_TENSOR_Q8_0 &&
            (n_tokens >= 32u || heads_half != NULL);
        if (heads_half && !use_mma) {
            fprintf(stderr, "ds4: Metal GLM batch value project writes half rows only in its tile kernel\n");
            return 0;
        }
        const bool use_nax =
            use_mma &&
            n_tokens >= 32u &&
            !g_quality_mode &&
            ds4_gpu_mpp_available() &&
            getenv("DS4_METAL_DISABLE_GLM_VALUE_PROJECT_NAX") == NULL;
        const uint32_t nax_bm = n_tokens >= 64u ? 64u : 32u;
        id<MTLComputePipelineState> pipeline = nil;
        bool nax_dispatched = false;
        if (use_nax) {
            if (nax_bm == 64u) {
                if (heads_half) {
                    if (!g_glm_value_project_q8_0_batch_heads_nax_bm64_half_pipeline)
                        g_glm_value_project_q8_0_batch_heads_nax_bm64_half_pipeline =
                            ds4_gpu_get_pipeline("kernel_glm_value_project_q8_0_batch_heads_nax_bm64_half");
                    pipeline = ds4_gpu_hot_pipeline(g_glm_value_project_q8_0_batch_heads_nax_bm64_half_pipeline,
                                                    "kernel_glm_value_project_q8_0_batch_heads_nax_bm64_half");
                } else {
                    if (!g_glm_value_project_q8_0_batch_heads_nax_bm64_pipeline)
                        g_glm_value_project_q8_0_batch_heads_nax_bm64_pipeline =
                            ds4_gpu_get_pipeline("kernel_glm_value_project_q8_0_batch_heads_nax_bm64");
                    pipeline = ds4_gpu_hot_pipeline(g_glm_value_project_q8_0_batch_heads_nax_bm64_pipeline,
                                                    "kernel_glm_value_project_q8_0_batch_heads_nax_bm64");
                }
            } else {
                if (heads_half) {
                    if (!g_glm_value_project_q8_0_batch_heads_nax_bm32_half_pipeline)
                        g_glm_value_project_q8_0_batch_heads_nax_bm32_half_pipeline =
                            ds4_gpu_get_pipeline("kernel_glm_value_project_q8_0_batch_heads_nax_bm32_half");
                    pipeline = ds4_gpu_hot_pipeline(g_glm_value_project_q8_0_batch_heads_nax_bm32_half_pipeline,
                                                    "kernel_glm_value_project_q8_0_batch_heads_nax_bm32_half");
                } else {
                    if (!g_glm_value_project_q8_0_batch_heads_nax_bm32_pipeline)
                        g_glm_value_project_q8_0_batch_heads_nax_bm32_pipeline =
                            ds4_gpu_get_pipeline("kernel_glm_value_project_q8_0_batch_heads_nax_bm32");
                    pipeline = ds4_gpu_hot_pipeline(g_glm_value_project_q8_0_batch_heads_nax_bm32_pipeline,
                                                    "kernel_glm_value_project_q8_0_batch_heads_nax_bm32");
                }
            }
            nax_dispatched = pipeline != nil;
        }
        if (!pipeline) {
            pipeline =
                heads_half ?
                    ds4_gpu_hot_pipeline(g_glm_value_project_q8_0_batch_heads_mma_half_pipeline,
                                         "kernel_glm_value_project_q8_0_batch_heads_mma_half") :
                use_mma ?
                    ds4_gpu_hot_pipeline(g_glm_value_project_q8_0_batch_heads_mma_pipeline,
                                         "kernel_glm_value_project_q8_0_batch_heads_mma") :
                    ds4_gpu_hot_pipeline(g_glm_value_project_q8_0_batch_heads_pipeline,
                                         "kernel_glm_value_project_q8_0_batch_heads");
        }
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        uint32_t head_base = 0;
        uint32_t head_count = n_head;
        ds4_gpu_tp_attn_head_range(n_head, 8u, &head_base, &head_count);
        ds4_gpu_glm_qk_lowrank_batch_args args = {
            .n_tokens = n_tokens,
            .n_head = n_head,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = 0,
            .qk_dim = value_dim,
            .row_bytes = (uint32_t)row_bytes,
            .weight_type = weight_type,
            .head_base = head_base,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weightbuf offset:(NSUInteger)weight_inner atIndex:1];
        [enc setBuffer:lorabuf offset:ds4_gpu_tensor_offset(lora) atIndex:2];
        [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:3];
        if (nax_dispatched) {
            [enc setBuffer:heads_half ? ds4_gpu_tensor_buffer(heads_half) : headsbuf
                    offset:heads_half ? ds4_gpu_tensor_offset(heads_half) : ds4_gpu_tensor_offset(heads)
                   atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_tokens + nax_bm - 1u) / nax_bm,
                                                  ((NSUInteger)value_dim + 63u) / 64u,
                                                  (NSUInteger)head_count)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (use_mma) {
            [enc setBuffer:heads_half ? ds4_gpu_tensor_buffer(heads_half) : headsbuf
                    offset:heads_half ? ds4_gpu_tensor_offset(heads_half) : ds4_gpu_tensor_offset(heads)
                   atIndex:4];
            [enc setThreadgroupMemoryLength:16u * 1024u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_tokens + 31u) / 32u,
                                                  ((NSUInteger)value_dim + 63u) / 64u,
                                                  (NSUInteger)head_count)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setThreadgroupMemoryLength:(NSUInteger)kv_lora_dim * sizeof(float)
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)head_count,
                                                  (NSUInteger)n_tokens,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM batch value project")) return 0;
    }

    return 1;
}

int ds4_gpu_glm_value_project_q8_0_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *lora,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              value_dim) {
    return ds4_gpu_glm_value_project_typed_batch_heads_tensor(heads, NULL,
                                                              lora,
                                                              model_map,
                                                              model_size,
                                                              weight_offset,
                                                              DS4_METAL_TENSOR_Q8_0,
                                                              n_tokens,
                                                              n_head,
                                                              kv_lora_dim,
                                                              value_dim);
}

static int glm_attention_indexed_decode_dispatch(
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
        float                 beta_slow,
        uint32_t              n_rows,
        uint32_t              row_selected_step,
        bool                  lora_out) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t qk_dim = qk_nope + qk_rope;
    if (n_rows == 0 || n_rows > 64u) return 0;
    const uint32_t last_selected = n_selected + (n_rows - 1u) * row_selected_step;
    if (!heads || !q || !qk_low || !kv_lora_cache || !k_rope_cache ||
        !model_map || !selected ||
        n_selected == 0 || cache_cap == 0 || last_selected > cache_cap ||
        n_head == 0 || kv_lora_dim == 0 ||
        qk_nope == 0 || (qk_rope & 1u) != 0 ||
        value_dim == 0 || qk_dim < qk_nope ||
        (qk_rope != 0 && (!isfinite(freq_base) || freq_base <= 0.0f)) ||
        (qk_rope != 0 && (!isfinite(freq_scale) || freq_scale <= 0.0f)) ||
        !isfinite(ext_factor) || !isfinite(attn_factor) ||
        !isfinite(beta_fast) || !isfinite(beta_slow)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> lowbuf = ds4_gpu_tensor_buffer(qk_low);
        id<MTLBuffer> kvcachebuf = ds4_gpu_tensor_buffer(kv_lora_cache);
        id<MTLBuffer> ropecachebuf = ds4_gpu_tensor_buffer(k_rope_cache);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
        uint64_t value_row_bytes = 0;
        if (!ds4_gpu_quant_row_bytes(value_weight_type, kv_lora_dim, &value_row_bytes)) {
            fprintf(stderr, "ds4: Metal GLM indexed attention received unsupported value type\n");
            return 0;
        }
        const uint64_t value_weight_rows = (uint64_t)n_head * value_dim;
        const uint64_t value_weight_bytes = value_weight_rows * value_row_bytes;
        const uint64_t heads_bytes =
            (uint64_t)n_rows * n_head * (lora_out ? kv_lora_dim : value_dim) * sizeof(float);
        const uint64_t q_bytes = (uint64_t)n_rows * n_head * qk_dim * sizeof(float);
        const uint64_t low_bytes = (uint64_t)n_rows * n_head * kv_lora_dim * sizeof(float);
        const uint64_t kv_cache_bytes = (uint64_t)cache_cap * kv_lora_dim * cache_elem_bytes;
        const uint64_t rope_cache_bytes = (uint64_t)cache_cap * qk_rope * cache_elem_bytes;
        const uint64_t selected_bytes = (uint64_t)last_selected * sizeof(uint32_t);
        if (!headsbuf || !qbuf || !lowbuf || !kvcachebuf || !ropecachebuf || !selectedbuf ||
            ds4_gpu_tensor_bytes(heads) < heads_bytes ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(qk_low) < low_bytes ||
            ds4_gpu_tensor_bytes(kv_lora_cache) < kv_cache_bytes ||
            ds4_gpu_tensor_bytes(k_rope_cache) < rope_cache_bytes ||
            ds4_gpu_tensor_bytes(selected) < selected_bytes) {
            fprintf(stderr, "ds4: Metal GLM indexed attention received undersized buffers\n");
            return 0;
        }
        if (value_weight_offset > model_size ||
            value_weight_bytes > model_size - value_weight_offset) {
            fprintf(stderr, "ds4: Metal GLM indexed attention value range is outside the mapped model\n");
            return 0;
        }

        uint64_t value_inner = 0;
        id<MTLBuffer> valuebuf =
            ds4_gpu_wrap_model_range(model_map,
                                      model_size,
                                      value_weight_offset,
                                      value_weight_bytes,
                                      &value_inner);
        if (!valuebuf) return 0;

        id<MTLComputePipelineState> pipeline = lora_out ?
            ds4_gpu_hot_pipeline(g_glm_attention_indexed_decode_lora_pipeline,
                                 "kernel_glm_attention_indexed_decode_lora") :
            ds4_gpu_hot_pipeline(g_glm_attention_indexed_decode_pipeline,
                                 "kernel_glm_attention_indexed_decode");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        ds4_gpu_glm_attention_indexed_decode_args args = {
            .n_selected = n_selected,
            .cache_cap = cache_cap,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .n_head = n_head,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = qk_nope,
            .qk_rope = qk_rope,
            .value_dim = value_dim,
            .n_ctx_orig = n_ctx_orig,
            .value_row_bytes = (uint32_t)value_row_bytes,
            .scale = 1.0f / sqrtf((float)qk_dim),
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
            .value_type = value_weight_type,
            .row_selected_step = n_rows > 1u ? row_selected_step : 0u,
            .q_row_floats = n_rows > 1u ? n_head * qk_dim : 0u,
            .low_row_floats = n_rows > 1u ? n_head * kv_lora_dim : 0u,
            .heads_row_floats = n_rows > 1u ? n_head * value_dim : 0u,
        };
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:lowbuf offset:ds4_gpu_tensor_offset(qk_low) atIndex:2];
        [enc setBuffer:kvcachebuf offset:ds4_gpu_tensor_offset(kv_lora_cache) atIndex:3];
        [enc setBuffer:ropecachebuf offset:ds4_gpu_tensor_offset(k_rope_cache) atIndex:4];
        [enc setBuffer:valuebuf offset:(NSUInteger)value_inner atIndex:5];
        [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:6];
        [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:7];
        const NSUInteger scratch_floats =
            256u + (NSUInteger)last_selected + (NSUInteger)kv_lora_dim;
        [enc setThreadgroupMemoryLength:ds4_gpu_align_up_ns(
                scratch_floats * sizeof(float), 16u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_head, (NSUInteger)n_rows, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM indexed attention decode")) return 0;
    }

    return 1;
}

/* layer: own: low-rank attention over GLM's compact latent cache */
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
        float                 beta_slow) {
    return glm_attention_indexed_decode_dispatch(heads, q, qk_low, kv_lora_cache, k_rope_cache,
            model_map, model_size, value_weight_offset, value_weight_type, selected, n_selected,
            cache_cap, cache_f16, n_head, kv_lora_dim, qk_nope, qk_rope, value_dim, n_ctx_orig,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, 1u, 0u, false);
}

/* layer: own: low-rank attention over GLM's compact latent cache */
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
        float                 beta_slow) {
    return glm_attention_indexed_decode_dispatch(lora, q, qk_low, kv_lora_cache, k_rope_cache,
            model_map, model_size, value_weight_offset, value_weight_type, selected, n_selected,
            cache_cap, cache_f16, n_head, kv_lora_dim, qk_nope, qk_rope, value_dim, n_ctx_orig,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, 1u, 0u, true);
}

/* layer: own: low-rank attention over GLM's compact latent cache */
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
        float                 beta_slow) {
    return glm_attention_indexed_decode_dispatch(heads, q, qk_low, kv_lora_cache, k_rope_cache,
            model_map, model_size, value_weight_offset, value_weight_type, selected, n_selected,
            cache_cap, cache_f16, n_head, kv_lora_dim, qk_nope, qk_rope, value_dim, n_ctx_orig,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, n_rows,
            row_selected_step, false);
}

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
        float                 beta_slow) {
    return ds4_gpu_glm_attention_indexed_decode_typed_tensor(heads,
                                                             q,
                                                             qk_low,
                                                             kv_lora_cache,
                                                             k_rope_cache,
                                                             model_map,
                                                             model_size,
                                                             value_weight_offset,
                                                             DS4_METAL_TENSOR_Q8_0,
                                                             selected,
                                                             n_selected,
                                                             cache_cap,
                                                             cache_f16,
                                                             n_head,
                                                             kv_lora_dim,
                                                             qk_nope,
                                                             qk_rope,
                                                             value_dim,
                                                             n_ctx_orig,
                                                             freq_base,
                                                             freq_scale,
                                                             ext_factor,
                                                             attn_factor,
                                                             beta_fast,
                                                             beta_slow);
}

static int glm_attention_indexed_split_rows(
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
        uint32_t              sel_stride,
        uint32_t              row_selected_step,
        bool                  lora_out) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t qk_dim = qk_nope + qk_rope;
    const uint32_t n_last = n_tokens ? n_selected + (n_tokens - 1u) * row_selected_step : n_selected;
    const uint32_t needed_blocks =
        block_rows != 0u ? (n_last + block_rows - 1u) / block_rows : 0u;
    if (n_tokens == 0u || (n_tokens > 1u && row_selected_step == 0u && sel_stride < n_selected) ||
        !heads || !partial_lora || !partial_ms || !q || !qk_low ||
        !kv_lora_cache || !k_rope_cache || !model_map || !selected ||
        n_selected == 0 || cache_cap == 0 || n_last > cache_cap ||
        n_head == 0 || (n_head % 8u) != 0 ||
        kv_lora_dim != 512u ||
        qk_nope == 0 || (qk_rope != 64u && qk_rope != 0u) ||
        value_dim == 0 || qk_dim < qk_nope ||
        block_rows == 0u || needed_blocks == 0u ||
        n_blocks < needed_blocks || n_blocks > 64u ||
        !cache_f16 ||
        (qk_rope != 0 && (!isfinite(freq_base) || freq_base <= 0.0f)) ||
        (qk_rope != 0 && (!isfinite(freq_scale) || freq_scale <= 0.0f)) ||
        !isfinite(ext_factor) || !isfinite(attn_factor) ||
        !isfinite(beta_fast) || !isfinite(beta_slow)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
        id<MTLBuffer> partial_lorabuf = ds4_gpu_tensor_buffer(partial_lora);
        id<MTLBuffer> partial_msbuf = ds4_gpu_tensor_buffer(partial_ms);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> lowbuf = ds4_gpu_tensor_buffer(qk_low);
        id<MTLBuffer> kvcachebuf = ds4_gpu_tensor_buffer(kv_lora_cache);
        id<MTLBuffer> ropecachebuf = ds4_gpu_tensor_buffer(k_rope_cache);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        const uint64_t cache_elem_bytes = sizeof(uint16_t);
        uint64_t value_row_bytes = 0;
        if (!ds4_gpu_quant_row_bytes(value_weight_type, kv_lora_dim, &value_row_bytes)) {
            fprintf(stderr, "ds4: Metal GLM split grouped indexed attention received unsupported value type\n");
            return 0;
        }
        const uint64_t value_weight_rows = (uint64_t)n_head * value_dim;
        const uint64_t value_weight_bytes = value_weight_rows * value_row_bytes;
        const uint64_t heads_bytes =
            (uint64_t)n_tokens * n_head * (lora_out ? kv_lora_dim : value_dim) * sizeof(float);
        const uint64_t partial_lora_bytes =
            (uint64_t)n_tokens * n_blocks * n_head * kv_lora_dim * sizeof(float);
        const uint64_t partial_ms_bytes =
            (uint64_t)n_tokens * n_blocks * n_head * 2u * sizeof(float);
        const uint64_t q_bytes = (uint64_t)n_tokens * n_head * qk_dim * sizeof(float);
        const uint64_t low_bytes = (uint64_t)n_tokens * n_head * kv_lora_dim * sizeof(float);
        const uint64_t kv_cache_bytes = (uint64_t)cache_cap * kv_lora_dim * cache_elem_bytes;
        const uint64_t rope_cache_bytes = (uint64_t)cache_cap * qk_rope * cache_elem_bytes;
        const uint64_t selected_bytes = ((uint64_t)(n_tokens - 1u) * sel_stride + n_last) * sizeof(uint32_t);
        if (!headsbuf || !partial_lorabuf || !partial_msbuf ||
            !qbuf || !lowbuf || !kvcachebuf || !ropecachebuf || !selectedbuf ||
            ds4_gpu_tensor_bytes(heads) < heads_bytes ||
            ds4_gpu_tensor_bytes(partial_lora) < partial_lora_bytes ||
            ds4_gpu_tensor_bytes(partial_ms) < partial_ms_bytes ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(qk_low) < low_bytes ||
            ds4_gpu_tensor_bytes(kv_lora_cache) < kv_cache_bytes ||
            ds4_gpu_tensor_bytes(k_rope_cache) < rope_cache_bytes ||
            ds4_gpu_tensor_bytes(selected) < selected_bytes) {
            fprintf(stderr, "ds4: Metal GLM split grouped indexed attention received undersized buffers\n");
            return 0;
        }
        if (value_weight_offset > model_size ||
            value_weight_bytes > model_size - value_weight_offset) {
            fprintf(stderr, "ds4: Metal GLM split grouped indexed attention value range is outside the mapped model\n");
            return 0;
        }

        uint64_t value_inner = 0;
        id<MTLBuffer> valuebuf =
            ds4_gpu_wrap_model_range(model_map,
                                      model_size,
                                      value_weight_offset,
                                      value_weight_bytes,
                                      &value_inner);
        if (!valuebuf) return 0;

        const bool use_valid_fullheads =
            selected_rows_valid && (n_head % 8u) == 0u;
        id<MTLComputePipelineState> partial_pipeline =
            ds4_gpu_hot_pipeline(use_valid_fullheads ?
                                     g_glm_attention_indexed_decode_split_group8_partial_valid_fullheads_pipeline :
                                     g_glm_attention_indexed_decode_split_group8_partial_pipeline,
                                 use_valid_fullheads ?
                                     "kernel_glm_attention_indexed_decode_split_group8_partial_valid_fullheads" :
                                     "kernel_glm_attention_indexed_decode_split_group8_partial");
        const bool use_reduce16 =
            row_selected_step == 0u &&
            n_blocks == 16u && block_rows == 128u &&
            n_selected == 2048u && value_dim == 256u;
        const bool use_reduce_mtok =
            !lora_out &&
            n_tokens >= 2u && n_tokens <= 8u &&
            (value_weight_type == DS4_METAL_TENSOR_Q8_0 ||
             value_weight_type == DS4_METAL_TENSOR_Q4_K) &&
            ds4_gpu_env_bool("DS4_METAL_DISABLE_GLM_SPLIT_REDUCE_MTOK") <= 0;
        id<MTLComputePipelineState> reduce_pipeline = lora_out ?
            ds4_gpu_hot_pipeline(use_reduce16 ?
                                     g_glm_attention_indexed_decode_split_group8_reduce16_lora_pipeline :
                                     g_glm_attention_indexed_decode_split_group8_reduce_lora_pipeline,
                                 use_reduce16 ?
                                     "kernel_glm_attention_indexed_decode_split_group8_reduce16_lora" :
                                     "kernel_glm_attention_indexed_decode_split_group8_reduce_lora") :
            use_reduce_mtok ?
            ds4_gpu_hot_pipeline(use_reduce16 ?
                                     g_glm_attention_indexed_decode_split_group8_reduce16_mtok_pipeline :
                                     g_glm_attention_indexed_decode_split_group8_reduce_mtok_pipeline,
                                 use_reduce16 ?
                                     "kernel_glm_attention_indexed_decode_split_group8_reduce16_mtok" :
                                     "kernel_glm_attention_indexed_decode_split_group8_reduce_mtok") :
            ds4_gpu_hot_pipeline(use_reduce16 ?
                                     g_glm_attention_indexed_decode_split_group8_reduce16_pipeline :
                                     g_glm_attention_indexed_decode_split_group8_reduce_pipeline,
                                 use_reduce16 ?
                                     "kernel_glm_attention_indexed_decode_split_group8_reduce16" :
                                     "kernel_glm_attention_indexed_decode_split_group8_reduce");
        if (!partial_pipeline || !reduce_pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glm_attention_indexed_decode_split_args args = {
            .n_selected = n_selected,
            .cache_cap = cache_cap,
            .cache_f16 = 1u,
            .n_head = n_head,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = qk_nope,
            .qk_rope = qk_rope,
            .value_dim = value_dim,
            .n_ctx_orig = n_ctx_orig,
            .value_row_bytes = (uint32_t)value_row_bytes,
            .block_rows = block_rows,
            .n_blocks = n_blocks,
            .scale = 1.0f / sqrtf((float)qk_dim),
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
            .value_type = value_weight_type,
            .n_tokens = n_tokens,
            .sel_stride = sel_stride,
            .row_selected_step = row_selected_step,
        };
        uint32_t head_count = n_head;
        ds4_gpu_tp_attn_head_range(n_head, 8u, &args.head_base, &head_count);
        const int nax_ov = ds4_gpu_env_bool("DS4_METAL_ENABLE_GLM_SPLIT_NAX");
        const bool use_nax_partial =
            !g_quality_mode && ds4_gpu_mpp_available() &&
            use_valid_fullheads && cache_f16 && kv_lora_dim == 512u &&
            (qk_nope & 3u) == 0u &&
            (qk_rope == 64u || qk_rope == 0u) &&
            (head_count % 8u) == 0u &&
            getenv("DS4_METAL_DISABLE_GLM_SPLIT_NAX") == NULL &&
            nax_ov != 0;
        id<MTLComputePipelineState> nax_partial_pipe = nil;
        const int g8_ov = ds4_gpu_env_bool("DS4_GLM_SPLIT_NAX_G8");
        const bool prefer_g8 = g8_ov >= 0 ? g8_ov != 0 : ds4_gpu_device_name_contains("M5 Ultra");
        const bool nax_group16 = use_nax_partial && !prefer_g8 && (head_count % 16u) == 0u;
        if (use_nax_partial) {
            if (nax_group16) {
                if (!g_glm_attention_indexed_decode_split_group16_partial_nax_pipeline)
                    g_glm_attention_indexed_decode_split_group16_partial_nax_pipeline =
                        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_split_group16_partial_nax");
                nax_partial_pipe = g_glm_attention_indexed_decode_split_group16_partial_nax_pipeline;
            } else {
                if (!g_glm_attention_indexed_decode_split_group8_partial_nax_pipeline)
                    g_glm_attention_indexed_decode_split_group8_partial_nax_pipeline =
                        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_split_group8_partial_nax");
                nax_partial_pipe = g_glm_attention_indexed_decode_split_group8_partial_nax_pipeline;
            }
        }
        const NSUInteger stage_rows = 16u;
        const NSUInteger kv_vecs = (NSUInteger)kv_lora_dim / 4u;
        const NSUInteger rope_vecs = (NSUInteger)qk_rope / 4u;
        const NSUInteger partial_scratch_bytes =
            stage_rows * kv_vecs * sizeof(uint16_t) * 4u +
            stage_rows * rope_vecs * sizeof(float) * 4u;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:nax_partial_pipe ? nax_partial_pipe : partial_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:lowbuf offset:ds4_gpu_tensor_offset(qk_low) atIndex:2];
        [enc setBuffer:kvcachebuf offset:ds4_gpu_tensor_offset(kv_lora_cache) atIndex:3];
        [enc setBuffer:ropecachebuf offset:ds4_gpu_tensor_offset(k_rope_cache) atIndex:4];
        [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:5];
        [enc setBuffer:partial_lorabuf offset:ds4_gpu_tensor_offset(partial_lora) atIndex:6];
        [enc setBuffer:partial_msbuf offset:ds4_gpu_tensor_offset(partial_ms) atIndex:7];
        if (nax_partial_pipe) {
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(nax_group16 ? head_count / 16u : head_count / 8u),
                                                  (NSUInteger)n_blocks, (NSUInteger)n_tokens)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setThreadgroupMemoryLength:partial_scratch_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)head_count / 8u, (NSUInteger)n_blocks, (NSUInteger)n_tokens)
                 threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);

        const NSUInteger reduce_scratch_floats = use_reduce_mtok ?
            (16u + (NSUInteger)n_tokens * (64u + (NSUInteger)kv_lora_dim)) :
            (256u + 64u + (NSUInteger)kv_lora_dim);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:reduce_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:partial_lorabuf offset:ds4_gpu_tensor_offset(partial_lora) atIndex:1];
        [enc setBuffer:partial_msbuf offset:ds4_gpu_tensor_offset(partial_ms) atIndex:2];
        [enc setBuffer:valuebuf offset:(NSUInteger)value_inner atIndex:3];
        [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:4];
        [enc setThreadgroupMemoryLength:reduce_scratch_floats * sizeof(float) atIndex:0];
        const uint32_t d_tiles_def = (!lora_out && value_dim >= 128u && head_count <= 64u &&
            (value_weight_type == DS4_METAL_TENSOR_Q8_0 || value_weight_type == DS4_METAL_TENSOR_Q4_K))
            ? 2u : 1u;
        const uint32_t d_tiles = lora_out ? 1u
            : (uint32_t)ds4_gpu_env_u64("DS4_GLM_REDUCE_DTILES", d_tiles_def, 1u, 8u);
        const NSUInteger red_ntg_raw = (NSUInteger)ds4_gpu_env_u64(
            "DS4_GLM_REDUCE_NTG", 256u, 64u, 256u) & ~(NSUInteger)31u;
        const NSUInteger red_ntg = red_ntg_raw >= 64u ? red_ntg_raw : 64u;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)head_count,
                                              use_reduce_mtok ? 1u : (NSUInteger)n_tokens,
                                              (NSUInteger)d_tiles)
             threadsPerThreadgroup:MTLSizeMake(red_ntg, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM split grouped indexed attention decode")) return 0;
    }

    return 1;
}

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
        float                 beta_slow) {
    return glm_attention_indexed_split_rows(
            heads,
            partial_lora,
            partial_ms,
            q,
            qk_low,
            kv_lora_cache,
            k_rope_cache,
            model_map,
            model_size,
            value_weight_offset,
            value_weight_type,
            selected,
            n_selected,
            selected_rows_valid,
            cache_cap,
            cache_f16,
            n_head,
            kv_lora_dim,
            qk_nope,
            qk_rope,
            value_dim,
            n_ctx_orig,
            block_rows,
            n_blocks,
            freq_base,
            freq_scale,
            ext_factor,
            attn_factor,
            beta_fast,
            beta_slow,
            1u, 0u, 0u, false);
}

/* layer: own: GLM's absorbed MLA attention over its latent cache */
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
        float                 beta_slow) {
    return glm_attention_indexed_split_rows(
            lora, partial_lora, partial_ms, q, qk_low, kv_lora_cache, k_rope_cache,
            model_map, model_size, value_weight_offset, value_weight_type,
            selected, n_selected, selected_rows_valid, cache_cap, cache_f16,
            n_head, kv_lora_dim, qk_nope, qk_rope, value_dim, n_ctx_orig,
            block_rows, n_blocks, freq_base, freq_scale, ext_factor, attn_factor,
            beta_fast, beta_slow, 1u, 0u, 0u, true);
}

typedef struct {
    uint32_t        n;
    uint32_t        widest;
    ds4_gpu_tensor *q[DS4_GPU_BIND_ROWS_MAX], *low[DS4_GPU_BIND_ROWS_MAX], *out[DS4_GPU_BIND_ROWS_MAX];
    ds4_gpu_tensor *kv[DS4_GPU_BIND_ROWS_MAX], *rope[DS4_GPU_BIND_ROWS_MAX], *selected[DS4_GPU_BIND_ROWS_MAX];
    ds4_gpu_tensor *partial_lora[DS4_GPU_BIND_ROWS_MAX], *partial_ms[DS4_GPU_BIND_ROWS_MAX];
    uint64_t        q_off[DS4_GPU_BIND_ROWS_MAX], low_off[DS4_GPU_BIND_ROWS_MAX], zero[DS4_GPU_BIND_ROWS_MAX];
    ds4_gpu_glm_attention_indexed_decode_args       one[DS4_GPU_BIND_ROWS_MAX];
    ds4_gpu_glm_attention_indexed_decode_split_args split[DS4_GPU_BIND_ROWS_MAX];
} glm_attention_session_group;

static void glm_attention_session_group_add(
        glm_attention_session_group             *g,
        const ds4_gpu_glm_attention_session_row *r,
        ds4_gpu_tensor                          *lora,
        ds4_gpu_tensor                          *q,
        ds4_gpu_tensor                          *qk_low,
        uint64_t                                 q_row_bytes,
        uint64_t                                 low_row_bytes) {
    const uint32_t k = g->n++;
    g->q[k] = q;
    g->low[k] = qk_low;
    g->out[k] = lora;
    g->kv[k] = r->kv_lora_cache;
    g->rope[k] = r->k_rope_cache;
    g->selected[k] = r->selected;
    g->partial_lora[k] = r->partial_lora;
    g->partial_ms[k] = r->partial_ms;
    g->q_off[k] = (uint64_t)r->row * q_row_bytes;
    g->low_off[k] = (uint64_t)r->row * low_row_bytes;
    g->zero[k] = 0;
    const uint32_t width = r->split ? r->n_blocks : r->n_selected;
    if (width > g->widest) g->widest = width;
}

static bool glm_attention_session_bind(
        id<MTLComputeCommandEncoder>  enc,
        const glm_attention_session_group *g,
        const NSUInteger             *index,
        uint64_t                      q_row_bytes,
        uint64_t                      low_row_bytes) {
    const MTLResourceUsage rw = MTLResourceUsageRead | MTLResourceUsageWrite;
    return (index[0] == NSNotFound || ds4_core_bind_rows(enc, index[0], g->q, g->q_off, q_row_bytes, g->n,
                                                         MTLResourceUsageRead)) &&
           (index[1] == NSNotFound || ds4_core_bind_rows(enc, index[1], g->low, g->low_off, low_row_bytes, g->n,
                                                         MTLResourceUsageRead)) &&
           (index[2] == NSNotFound || ds4_core_bind_rows(enc, index[2], g->kv, g->zero, 0, g->n,
                                                         MTLResourceUsageRead)) &&
           (index[3] == NSNotFound || ds4_core_bind_rows(enc, index[3], g->rope, g->zero, 0, g->n,
                                                         MTLResourceUsageRead)) &&
           (index[4] == NSNotFound || ds4_core_bind_rows(enc, index[4], g->selected, g->zero, 0, g->n,
                                                         MTLResourceUsageRead)) &&
           (index[5] == NSNotFound || ds4_core_bind_rows(enc, index[5], g->partial_lora, g->zero, 0, g->n, rw)) &&
           (index[6] == NSNotFound || ds4_core_bind_rows(enc, index[6], g->partial_ms, g->zero, 0, g->n, rw)) &&
           (index[7] == NSNotFound || ds4_core_bind_rows(enc, index[7], g->out, g->low_off, low_row_bytes, g->n,
                                                         MTLResourceUsageWrite));
}

/* layer: own: GLM's absorbed MLA attention over its latent cache, each row its own session's cache, selection and partial sums */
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
        float                                    beta_slow) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t qk_dim = qk_nope + qk_rope;
    uint64_t value_row_bytes = 0;
    if (!lora || !q || !qk_low || !rows || !model_map || n_rows == 0 || n_rows > DS4_GPU_BIND_ROWS_MAX ||
        cache_cap == 0 || n_head == 0 || kv_lora_dim == 0 || qk_nope == 0 || (qk_rope & 1u) != 0 ||
        value_dim == 0 || qk_dim < qk_nope ||
        (qk_rope != 0 && (!isfinite(freq_base) || freq_base <= 0.0f)) ||
        (qk_rope != 0 && (!isfinite(freq_scale) || freq_scale <= 0.0f)) ||
        !isfinite(ext_factor) || !isfinite(attn_factor) || !isfinite(beta_fast) || !isfinite(beta_slow) ||
        !ds4_gpu_quant_row_bytes(value_weight_type, kv_lora_dim, &value_row_bytes)) {
        return 0;
    }
    const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
    const uint64_t q_row_bytes = (uint64_t)n_head * qk_dim * sizeof(float);
    const uint64_t low_row_bytes = (uint64_t)n_head * kv_lora_dim * sizeof(float);
    const uint64_t value_weight_bytes = (uint64_t)n_head * value_dim * value_row_bytes;
    uint32_t head_base = 0, head_count = n_head;
    ds4_gpu_tp_attn_head_range(n_head, 8u, &head_base, &head_count);
    glm_attention_session_group *one = calloc(1, sizeof(*one)), *partial = calloc(2, sizeof(*partial)),
                                *reduce = calloc(2, sizeof(*reduce));
    int ok = one && partial && reduce;
    for (uint32_t i = 0; ok && i < n_rows; i++) {
        const ds4_gpu_glm_attention_session_row *r = &rows[i];
        const uint32_t needed = r->block_rows ? (r->n_selected + r->block_rows - 1u) / r->block_rows : 0u;
        ok = r->kv_lora_cache && r->k_rope_cache && r->selected && r->n_selected != 0 &&
             r->n_selected <= cache_cap &&
             ds4_gpu_tensor_bytes(r->kv_lora_cache) >= (uint64_t)cache_cap * kv_lora_dim * cache_elem_bytes &&
             ds4_gpu_tensor_bytes(r->k_rope_cache) >= (uint64_t)cache_cap * qk_rope * cache_elem_bytes &&
             ds4_gpu_tensor_bytes(r->selected) >= (uint64_t)r->n_selected * sizeof(uint32_t);
        if (ok && r->split) {
            ok = r->partial_lora && r->partial_ms && (n_head % 8u) == 0 && kv_lora_dim == 512u &&
                 (qk_rope == 64u || qk_rope == 0u) && cache_f16 && needed != 0 && r->n_blocks >= needed &&
                 r->n_blocks <= 64u &&
                 ds4_gpu_tensor_bytes(r->partial_lora) >=
                     (uint64_t)r->n_blocks * n_head * kv_lora_dim * sizeof(float) &&
                 ds4_gpu_tensor_bytes(r->partial_ms) >= (uint64_t)r->n_blocks * n_head * 2u * sizeof(float);
        }
        if (!ok) break;
        if (!r->split) {
            one->one[one->n] = (ds4_gpu_glm_attention_indexed_decode_args){
                .n_selected = r->n_selected,
                .cache_cap = cache_cap,
                .cache_f16 = cache_f16 ? 1u : 0u,
                .n_head = n_head,
                .kv_lora_dim = kv_lora_dim,
                .qk_nope = qk_nope,
                .qk_rope = qk_rope,
                .value_dim = value_dim,
                .n_ctx_orig = n_ctx_orig,
                .value_row_bytes = (uint32_t)value_row_bytes,
                .scale = 1.0f / sqrtf((float)qk_dim),
                .freq_base = freq_base,
                .freq_scale = freq_scale,
                .ext_factor = ext_factor,
                .attn_factor = attn_factor,
                .beta_fast = beta_fast,
                .beta_slow = beta_slow,
                .value_type = value_weight_type,
            };
            glm_attention_session_group_add(one, r, lora, q, qk_low, q_row_bytes, low_row_bytes);
            continue;
        }
        const ds4_gpu_glm_attention_indexed_decode_split_args args = {
            .n_selected = r->n_selected,
            .cache_cap = cache_cap,
            .cache_f16 = 1u,
            .n_head = n_head,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = qk_nope,
            .qk_rope = qk_rope,
            .value_dim = value_dim,
            .n_ctx_orig = n_ctx_orig,
            .value_row_bytes = (uint32_t)value_row_bytes,
            .block_rows = r->block_rows,
            .n_blocks = r->n_blocks,
            .scale = 1.0f / sqrtf((float)qk_dim),
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
            .value_type = value_weight_type,
            .n_tokens = 1u,
            .sel_stride = 0u,
            .row_selected_step = 0u,
            .head_base = head_base,
        };
        const bool valid_fullheads = r->rows_valid && (n_head % 8u) == 0u;
        const bool reduce16 = r->n_blocks == 16u && r->block_rows == 128u && r->n_selected == 2048u &&
                              value_dim == 256u;
        glm_attention_session_group *pg = &partial[valid_fullheads], *rg = &reduce[reduce16];
        pg->split[pg->n] = args;
        rg->split[rg->n] = args;
        glm_attention_session_group_add(pg, r, lora, q, qk_low, q_row_bytes, low_row_bytes);
        glm_attention_session_group_add(rg, r, lora, q, qk_low, q_row_bytes, low_row_bytes);
    }

    @autoreleasepool {
        uint64_t value_inner = 0;
        id<MTLBuffer> valuebuf = ok ? core_gpu_weight_buffer(model_map, model_size, value_weight_offset,
                                                             value_weight_bytes, &value_inner,
                                                             "attention value weight") : nil;
        static const char *const partial_name[2] = {
            "kernel_glm_attention_indexed_decode_split_group8_partial_sessions",
            "kernel_glm_attention_indexed_decode_split_group8_partial_valid_fullheads_sessions",
        };
        static const char *const reduce_name[2] = {
            "kernel_glm_attention_indexed_decode_split_group8_reduce_lora_sessions",
            "kernel_glm_attention_indexed_decode_split_group8_reduce16_lora_sessions",
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ok && valuebuf ? ds4_gpu_command_buffer(&owned) : nil;
        ok = cb != nil;
        if (ok && one->n) {
            static const NSUInteger index[8] = {1, 2, 3, 4, 6, NSNotFound, NSNotFound, 7};
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_lora_sessions");
            id<MTLComputeCommandEncoder> enc = pipeline ? ds4_gpu_compute_encoder(cb) : nil;
            ok = enc != nil;
            if (ok) {
                [enc setComputePipelineState:pipeline];
                [enc setBytes:one->one length:(NSUInteger)one->n * sizeof(one->one[0]) atIndex:0];
                [enc setBuffer:valuebuf offset:(NSUInteger)value_inner atIndex:5];
                ok = glm_attention_session_bind(enc, one, index, q_row_bytes, low_row_bytes);
                if (ok) {
                    const NSUInteger scratch_floats = 256u + (NSUInteger)one->widest + (NSUInteger)kv_lora_dim;
                    [enc setThreadgroupMemoryLength:ds4_gpu_align_up_ns(scratch_floats * sizeof(float), 16u)
                                            atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_head, one->n, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                ds4_gpu_end_compute_encoder(cb, enc);
            }
        }
        for (uint32_t v = 0; ok && v < 2u; v++) {
            const glm_attention_session_group *pg = &partial[v];
            if (!pg->n) continue;
            static const NSUInteger index[8] = {1, 2, 3, 4, 5, 6, 7, NSNotFound};
            const int nax_ov = ds4_gpu_env_bool("DS4_METAL_ENABLE_GLM_SPLIT_NAX");
            const bool use_nax =
                v == 1u && !g_quality_mode && ds4_gpu_mpp_available() &&
                kv_lora_dim == 512u && (qk_nope & 3u) == 0u &&
                (qk_rope == 64u || qk_rope == 0u) && (head_count % 8u) == 0u &&
                getenv("DS4_METAL_DISABLE_GLM_SPLIT_NAX") == NULL && nax_ov != 0;
            const int g8_ov = ds4_gpu_env_bool("DS4_GLM_SPLIT_NAX_G8");
            const bool prefer_g8 = g8_ov >= 0 ? g8_ov != 0 : ds4_gpu_device_name_contains("M5 Ultra");
            const bool nax_group16 = use_nax && !prefer_g8 && (head_count % 16u) == 0u;
            id<MTLComputePipelineState> pipeline = use_nax
                ? ds4_gpu_get_pipeline(nax_group16
                    ? "kernel_glm_attention_indexed_decode_split_group16_partial_nax_sessions"
                    : "kernel_glm_attention_indexed_decode_split_group8_partial_nax_sessions")
                : nil;
            const bool did_nax = pipeline != nil;
            if (!pipeline) pipeline = ds4_gpu_get_pipeline(partial_name[v]);
            id<MTLComputeCommandEncoder> enc = pipeline ? ds4_gpu_compute_encoder(cb) : nil;
            ok = enc != nil;
            if (!ok) break;
            [enc setComputePipelineState:pipeline];
            [enc setBytes:pg->split length:(NSUInteger)pg->n * sizeof(pg->split[0]) atIndex:0];
            ok = glm_attention_session_bind(enc, pg, index, q_row_bytes, low_row_bytes);
            if (ok) {
                if (did_nax) {
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(nax_group16 ? head_count / 16u : head_count / 8u),
                                                          pg->widest, pg->n)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    const NSUInteger stage_rows = 16u;
                    const NSUInteger partial_scratch_bytes =
                        stage_rows * ((NSUInteger)kv_lora_dim / 4u) * sizeof(uint16_t) * 4u +
                        stage_rows * ((NSUInteger)qk_rope / 4u) * sizeof(float) * 4u;
                    [enc setThreadgroupMemoryLength:partial_scratch_bytes atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)head_count / 8u, pg->widest, pg->n)
                         threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }
            }
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        for (uint32_t v = 0; ok && v < 2u; v++) {
            const glm_attention_session_group *rg = &reduce[v];
            if (!rg->n) continue;
            static const NSUInteger index[8] = {NSNotFound, NSNotFound, NSNotFound, NSNotFound, NSNotFound, 1, 2, 4};
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(reduce_name[v]);
            id<MTLComputeCommandEncoder> enc = pipeline ? ds4_gpu_compute_encoder(cb) : nil;
            ok = enc != nil;
            if (!ok) break;
            [enc setComputePipelineState:pipeline];
            [enc setBytes:rg->split length:(NSUInteger)rg->n * sizeof(rg->split[0]) atIndex:0];
            [enc setBuffer:valuebuf offset:(NSUInteger)value_inner atIndex:3];
            ok = glm_attention_session_bind(enc, rg, index, q_row_bytes, low_row_bytes);
            if (ok) {
                [enc setThreadgroupMemoryLength:(256u + 64u + (NSUInteger)kv_lora_dim) * sizeof(float) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)head_count, rg->n, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        if (cb) ok = ds4_gpu_finish_command_buffer(cb, owned, "GLM indexed attention, each row its session's cache") && ok;
    }
    free(reduce);
    free(partial);
    free(one);
    return ok;
}

typedef struct {
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t value_dim;
    uint32_t value_row_bytes;
    uint32_t value_type;
    uint32_t mode;
    uint32_t d_per_tg;
    uint32_t pad0;
    uint32_t row_map[8];
} ds4_gpu_glm_attention_value_tile_args;

typedef struct {
    uint32_t n_rows;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t value_dim;
    uint32_t value_row_bytes;
    uint32_t value_type;
    uint32_t lane_rows_lo;
    uint32_t lane_rows_hi;
} ds4_gpu_glm_attention_value_rows_args;

/* layer: own: low-rank attention over GLM's compact latent cache */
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
        bool                  cache_f16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !lora || !model_map || !row_split ||
        n_rows == 0 || n_rows > 64u ||
        n_head == 0 || kv_lora_dim == 0 || value_dim == 0) {
        return 0;
    }

    @autoreleasepool {
        uint64_t value_row_bytes = 0;
        if (!ds4_gpu_quant_row_bytes(value_weight_type, kv_lora_dim, &value_row_bytes)) {
            fprintf(stderr, "ds4: Metal GLM value rows received unsupported value type\n");
            return 0;
        }
        const uint64_t value_weight_bytes = (uint64_t)n_head * value_dim * value_row_bytes;
        const uint64_t heads_bytes = (uint64_t)n_rows * n_head * value_dim * sizeof(float);
        const uint64_t lora_bytes = (uint64_t)n_rows * n_head * kv_lora_dim * sizeof(float);
        id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
        id<MTLBuffer> lorabuf = ds4_gpu_tensor_buffer(lora);
        if (!headsbuf || !lorabuf ||
            ds4_gpu_tensor_bytes(heads) < heads_bytes ||
            ds4_gpu_tensor_bytes(lora) < lora_bytes) {
            fprintf(stderr, "ds4: Metal GLM value rows received undersized buffers\n");
            return 0;
        }
        if (value_weight_offset > model_size ||
            value_weight_bytes > model_size - value_weight_offset) {
            fprintf(stderr, "ds4: Metal GLM value rows range is outside the mapped model\n");
            return 0;
        }
        uint64_t value_inner = 0;
        id<MTLBuffer> valuebuf =
            ds4_gpu_wrap_model_range(model_map,
                                      model_size,
                                      value_weight_offset,
                                      value_weight_bytes,
                                      &value_inner);
        if (!valuebuf) return 0;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_hot_pipeline(g_glm_attention_value_rows_pipeline,
                                 "kernel_glm_attention_value_rows");
        if (!pipeline) return 0;

        const bool lane_q4k = value_weight_type == DS4_METAL_TENSOR_Q4_K &&
                              (kv_lora_dim & 255u) == 0u;
        const bool lane_q8_0 = value_weight_type == DS4_METAL_TENSOR_Q8_0 &&
                               (kv_lora_dim & 31u) == 0u;
        uint64_t lane_rows = 0;
        uint32_t lane_idx[64], tg_idx[64];
        uint32_t n_lane = 0, n_tg = 0;
        for (uint32_t r = 0; r < n_rows; r++) {
            if ((lane_q4k && (row_split[r] || !cache_f16)) ||
                (lane_q8_0 && row_split[r])) {
                lane_rows |= 1ull << r;
                lane_idx[n_lane++] = r;
            } else {
                tg_idx[n_tg++] = r;
            }
        }
        bool use_tile = n_rows >= 2u && kv_lora_dim <= 512u && glm53_attn_weight_once_enabled() &&
                        (n_lane >= 2u || n_tg >= 2u);
        for (int g = 0; use_tile && g < 2; g++) {
            const uint32_t cnt = g == 0 ? n_lane : n_tg;
            for (uint32_t off = 0; off < cnt; ) {
                const uint32_t rem = cnt - off;
                const uint32_t chunk = rem <= 8u ? rem : (rem <= 16u ? (rem + 1u) / 2u : 8u);
                if (glm53_attention_value_tile_pipeline(chunk) == nil) use_tile = false;
                off += chunk;
            }
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (use_tile) {
            for (int g = 0; g < 2; g++) {
                const uint32_t *idx = g == 0 ? lane_idx : tg_idx;
                const uint32_t cnt = g == 0 ? n_lane : n_tg;
                if (cnt == 0u) continue;
                const uint32_t mode = g == 0 ? (lane_q8_0 ? 1u : 2u) : 0u;
                const uint32_t d_per_tg = 64u;
                const NSUInteger nth = mode == 0u ? 64u : 256u;
                const NSUInteger d_tiles = (NSUInteger)((value_dim + d_per_tg - 1u) / d_per_tg);
                for (uint32_t off = 0; off < cnt; ) {
                    const uint32_t rem = cnt - off;
                    const uint32_t chunk = rem <= 8u ? rem : (rem <= 16u ? (rem + 1u) / 2u : 8u);
                    id<MTLComputePipelineState> tpipe = glm53_attention_value_tile_pipeline(chunk);
                    ds4_gpu_glm_attention_value_tile_args targs = {
                        .n_head = n_head,
                        .kv_lora_dim = kv_lora_dim,
                        .value_dim = value_dim,
                        .value_row_bytes = (uint32_t)value_row_bytes,
                        .value_type = value_weight_type,
                        .mode = mode,
                        .d_per_tg = d_per_tg,
                        .pad0 = 0u,
                        .row_map = {0},
                    };
                    for (uint32_t t = 0; t < chunk; t++) targs.row_map[t] = idx[off + t];
                    [enc setComputePipelineState:tpipe];
                    [enc setBytes:&targs length:sizeof(targs) atIndex:0];
                    [enc setBuffer:lorabuf offset:ds4_gpu_tensor_offset(lora) atIndex:1];
                    [enc setBuffer:valuebuf offset:(NSUInteger)value_inner atIndex:2];
                    [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:3];
                    [enc setThreadgroupMemoryLength:ds4_gpu_align_up_ns(
                            (NSUInteger)chunk * kv_lora_dim * sizeof(float), 16u) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(d_tiles, (NSUInteger)n_head, 1)
                         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
                    off += chunk;
                }
            }
        } else {
            ds4_gpu_glm_attention_value_rows_args args = {
                .n_rows = n_rows,
                .n_head = n_head,
                .kv_lora_dim = kv_lora_dim,
                .value_dim = value_dim,
                .value_row_bytes = (uint32_t)value_row_bytes,
                .value_type = value_weight_type,
                .lane_rows_lo = (uint32_t)lane_rows,
                .lane_rows_hi = (uint32_t)(lane_rows >> 32),
            };
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:lorabuf offset:ds4_gpu_tensor_offset(lora) atIndex:1];
            [enc setBuffer:valuebuf offset:(NSUInteger)value_inner atIndex:2];
            [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:3];
            [enc setThreadgroupMemoryLength:ds4_gpu_align_up_ns(
                    (NSUInteger)kv_lora_dim * sizeof(float), 16u) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows, (NSUInteger)n_head, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM attention value rows")) return 0;
    }
    return 1;
}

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
        uint32_t              sel_stride) {
    return glm_attention_indexed_split_rows(
            heads,
            partial_lora,
            partial_ms,
            q,
            qk_low,
            kv_lora_cache,
            k_rope_cache,
            model_map,
            model_size,
            value_weight_offset,
            value_weight_type,
            selected,
            n_selected,
            selected_rows_valid,
            cache_cap,
            cache_f16,
            n_head,
            kv_lora_dim,
            qk_nope,
            qk_rope,
            value_dim,
            n_ctx_orig,
            block_rows,
            n_blocks,
            freq_base,
            freq_scale,
            ext_factor,
            attn_factor,
            beta_fast,
            beta_slow,
            n_tokens, sel_stride, 0u, false);
}

/* layer: own: GLM's absorbed MLA attention over its latent cache */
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
        float                 beta_slow) {
    if (row_selected_step == 0u) return 0;
    return glm_attention_indexed_split_rows(
            heads, partial_lora, partial_ms, q, qk_low, kv_lora_cache, k_rope_cache,
            model_map, model_size, value_weight_offset, value_weight_type,
            selected, n_selected, selected_rows_valid, cache_cap, cache_f16,
            n_head, kv_lora_dim, qk_nope, qk_rope, value_dim, n_ctx_orig,
            block_rows, n_blocks, freq_base, freq_scale, ext_factor, attn_factor,
            beta_fast, beta_slow, n_rows, 0u, row_selected_step, false);
}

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
        float                 beta_slow) {
    return ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(heads,
                                                                          partial_lora,
                                                                          partial_ms,
                                                                          q,
                                                                          qk_low,
                                                                          kv_lora_cache,
                                                                          k_rope_cache,
                                                                          model_map,
                                                                          model_size,
                                                                          value_weight_offset,
                                                                          DS4_METAL_TENSOR_Q8_0,
                                                                          selected,
                                                                          n_selected,
                                                                          selected_rows_valid,
                                                                          cache_cap,
                                                                          cache_f16,
                                                                          n_head,
                                                                          kv_lora_dim,
                                                                          qk_nope,
                                                                          qk_rope,
                                                                          value_dim,
                                                                          n_ctx_orig,
                                                                          block_rows,
                                                                          n_blocks,
                                                                          freq_base,
                                                                          freq_scale,
                                                                          ext_factor,
                                                                          attn_factor,
                                                                          beta_fast,
                                                                          beta_slow);
}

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
        float                 beta_slow) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t qk_dim = qk_nope + qk_rope;
    if (!heads || !q || !qk_low || !kv_lora_cache || !k_rope_cache ||
        !model_map || !selected ||
        n_tokens == 0 || n_selected == 0 || cache_cap == 0 || n_selected > cache_cap ||
        n_head == 0 || kv_lora_dim == 0 ||
        qk_nope == 0 || (qk_rope & 1u) != 0 ||
        value_dim == 0 || qk_dim < qk_nope ||
        (qk_rope != 0 && (!isfinite(freq_base) || freq_base <= 0.0f)) ||
        (qk_rope != 0 && (!isfinite(freq_scale) || freq_scale <= 0.0f)) ||
        !isfinite(ext_factor) || !isfinite(attn_factor) ||
        !isfinite(beta_fast) || !isfinite(beta_slow)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> lowbuf = ds4_gpu_tensor_buffer(qk_low);
        id<MTLBuffer> kvcachebuf = ds4_gpu_tensor_buffer(kv_lora_cache);
        id<MTLBuffer> ropecachebuf = ds4_gpu_tensor_buffer(k_rope_cache);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
        uint64_t value_row_bytes = 0;
        if (!ds4_gpu_quant_row_bytes(value_weight_type, kv_lora_dim, &value_row_bytes)) {
            fprintf(stderr, "ds4: Metal GLM indexed batch attention received unsupported value type\n");
            return 0;
        }
        const uint64_t value_weight_rows = (uint64_t)n_head * value_dim;
        const uint64_t value_weight_bytes = value_weight_rows * value_row_bytes;
        const uint64_t heads_bytes =
            (uint64_t)n_tokens * n_head * value_dim * sizeof(float);
        const uint64_t q_bytes =
            (uint64_t)n_tokens * n_head * qk_dim * sizeof(float);
        const uint64_t low_bytes =
            (uint64_t)n_tokens * n_head * kv_lora_dim * sizeof(float);
        const uint64_t kv_cache_bytes = (uint64_t)cache_cap * kv_lora_dim * cache_elem_bytes;
        const uint64_t rope_cache_bytes = (uint64_t)cache_cap * qk_rope * cache_elem_bytes;
        const uint64_t selected_bytes =
            (uint64_t)n_tokens * n_selected * sizeof(uint32_t);
        if (!headsbuf || !qbuf || !lowbuf || !kvcachebuf || !ropecachebuf || !selectedbuf ||
            ds4_gpu_tensor_bytes(heads) < heads_bytes ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(qk_low) < low_bytes ||
            ds4_gpu_tensor_bytes(kv_lora_cache) < kv_cache_bytes ||
            ds4_gpu_tensor_bytes(k_rope_cache) < rope_cache_bytes ||
            ds4_gpu_tensor_bytes(selected) < selected_bytes) {
            fprintf(stderr, "ds4: Metal GLM indexed batch attention received undersized buffers\n");
            return 0;
        }
        if (value_weight_offset > model_size ||
            value_weight_bytes > model_size - value_weight_offset) {
            fprintf(stderr, "ds4: Metal GLM indexed batch attention value range is outside the mapped model\n");
            return 0;
        }

        uint64_t value_inner = 0;
        id<MTLBuffer> valuebuf =
            ds4_gpu_wrap_model_range(model_map, model_size,
                                      value_weight_offset,
                                      value_weight_bytes,
                                      &value_inner);
        if (!valuebuf) return 0;

        const uint64_t grouped_attn = (n_tokens >= 128u) ? 8u : 2u;
        const NSUInteger q2_bit_words = ((NSUInteger)cache_cap + 31u) / 32u;
        const NSUInteger q2_scratch_bytes =
            q2_bit_words * sizeof(uint32_t) +
            4u * ((NSUInteger)kv_lora_dim + (NSUInteger)qk_rope) * sizeof(uint16_t) +
            8u * (NSUInteger)kv_lora_dim * sizeof(float);
        const NSUInteger max_tg_mem = [g_device maxThreadgroupMemoryLength];
        const bool q2_fits = max_tg_mem == 0 || q2_scratch_bytes <= max_tg_mem;
        const bool use_q2_group4 = grouped_attn == 4u && n_tokens >= 2u && q2_fits;
        const bool use_group8 =
            grouped_attn == 8u ||
            (grouped_attn == 4u && !use_q2_group4);
        const bool use_group2 = grouped_attn == 1u || grouped_attn == 2u;
        id<MTLComputePipelineState> pipeline = use_q2_group4 ?
            ds4_gpu_hot_pipeline(g_glm_attention_indexed_batch_q2_group4_pipeline,
                                 "kernel_glm_attention_indexed_batch_q2_group4") :
            (use_group8 ?
            ds4_gpu_hot_pipeline(g_glm_attention_indexed_batch_group8_pipeline,
                                 "kernel_glm_attention_indexed_batch_group8") :
            (use_group2 ?
            ds4_gpu_hot_pipeline(g_glm_attention_indexed_batch_group2_pipeline,
                                 "kernel_glm_attention_indexed_batch_group2") :
            ds4_gpu_hot_pipeline(g_glm_attention_indexed_batch_pipeline,
                                 "kernel_glm_attention_indexed_batch")));
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glm_attention_indexed_batch_args args = {
            .n_tokens = n_tokens,
            .n_selected = n_selected,
            .cache_cap = cache_cap,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .n_head = n_head,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = qk_nope,
            .qk_rope = qk_rope,
            .value_dim = value_dim,
            .n_ctx_orig = n_ctx_orig,
            .value_row_bytes = (uint32_t)value_row_bytes,
            .value_type = value_weight_type,
            .scale = 1.0f / sqrtf((float)qk_dim),
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
            .head_base = 0,
        };
        const NSUInteger scratch_bytes = use_q2_group4 ?
            q2_scratch_bytes :
            (use_group8 ?
             (8u * ((NSUInteger)kv_lora_dim + (NSUInteger)qk_rope) * sizeof(uint16_t) +
              8u * (NSUInteger)kv_lora_dim * sizeof(float)) :
            ((use_group2 ?
             (512u + 2u * (NSUInteger)n_selected + 2u * (NSUInteger)kv_lora_dim) :
             (256u + (NSUInteger)n_selected + (NSUInteger)kv_lora_dim)) * sizeof(float)));

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:lowbuf offset:ds4_gpu_tensor_offset(qk_low) atIndex:2];
        [enc setBuffer:kvcachebuf offset:ds4_gpu_tensor_offset(kv_lora_cache) atIndex:3];
        [enc setBuffer:ropecachebuf offset:ds4_gpu_tensor_offset(k_rope_cache) atIndex:4];
        [enc setBuffer:valuebuf offset:(NSUInteger)value_inner atIndex:5];
        [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:6];
        [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:7];
        [enc setThreadgroupMemoryLength:scratch_bytes atIndex:0];
        if (use_q2_group4) {
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_head + 3u) / 4u,
                                                  ((NSUInteger)n_tokens + 1u) / 2u,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (use_group8) {
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_head + 7u) / 8u,
                                                  (NSUInteger)n_tokens,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        } else if (use_group2) {
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_head + 1u) / 2u,
                                                  (NSUInteger)n_tokens,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_head, (NSUInteger)n_tokens, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM indexed batch attention")) return 0;
    }

    return 1;
}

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
        float                 beta_slow) {
    return ds4_gpu_glm_attention_indexed_batch_typed_tensor(heads,
                                                            q,
                                                            qk_low,
                                                            kv_lora_cache,
                                                            k_rope_cache,
                                                            model_map,
                                                            model_size,
                                                            value_weight_offset,
                                                            DS4_METAL_TENSOR_Q8_0,
                                                            selected,
                                                            n_tokens,
                                                            n_selected,
                                                            cache_cap,
                                                            cache_f16,
                                                            n_head,
                                                            kv_lora_dim,
                                                            qk_nope,
                                                            qk_rope,
                                                            value_dim,
                                                            n_ctx_orig,
                                                            freq_base,
                                                            freq_scale,
                                                            ext_factor,
                                                            attn_factor,
                                                            beta_fast,
                                                            beta_slow);
}

static int ds4_gpu_glm_attention_indexed_batch_lora_layout_tensor(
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
        float                 beta_slow,
        bool                  selected_rows_valid) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t qk_dim = qk_nope + qk_rope;
    if (!lora_out || !q || !qk_low || !kv_lora_cache || !k_rope_cache || !selected ||
        n_tokens == 0 || n_selected == 0 || cache_cap == 0 || n_selected > cache_cap ||
        n_head == 0 || kv_lora_dim == 0 ||
        qk_nope == 0 || (qk_rope & 1u) != 0 ||
        qk_dim < qk_nope ||
        (qk_rope != 0 && (!isfinite(freq_base) || freq_base <= 0.0f)) ||
        (qk_rope != 0 && (!isfinite(freq_scale) || freq_scale <= 0.0f)) ||
        !isfinite(ext_factor) || !isfinite(attn_factor) ||
        !isfinite(beta_fast) || !isfinite(beta_slow)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> lorabuf = ds4_gpu_tensor_buffer(lora_out);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> lowbuf = ds4_gpu_tensor_buffer(qk_low);
        id<MTLBuffer> kvcachebuf = ds4_gpu_tensor_buffer(kv_lora_cache);
        id<MTLBuffer> ropecachebuf = ds4_gpu_tensor_buffer(k_rope_cache);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t lora_bytes =
            (uint64_t)n_tokens * n_head * kv_lora_dim * sizeof(float);
        const uint64_t q_bytes =
            (uint64_t)n_tokens * n_head * qk_dim * sizeof(float);
        const uint64_t low_bytes =
            (uint64_t)n_tokens * n_head * kv_lora_dim * sizeof(float);
        const uint64_t kv_cache_bytes =
            (uint64_t)cache_cap * kv_lora_dim * cache_elem_bytes;
        const uint64_t rope_cache_bytes =
            (uint64_t)cache_cap * qk_rope * cache_elem_bytes;
        const uint64_t selected_bytes =
            (uint64_t)n_tokens * n_selected * sizeof(uint32_t);
        if (!lorabuf || !qbuf || !lowbuf || !kvcachebuf || !ropecachebuf || !selectedbuf ||
            ds4_gpu_tensor_bytes(lora_out) < lora_bytes ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(qk_low) < low_bytes ||
            ds4_gpu_tensor_bytes(kv_lora_cache) < kv_cache_bytes ||
            ds4_gpu_tensor_bytes(k_rope_cache) < rope_cache_bytes ||
            ds4_gpu_tensor_bytes(selected) < selected_bytes) {
            fprintf(stderr, "ds4: Metal GLM indexed batch attention-lora received undersized buffers\n");
            return 0;
        }

        const bool use_vec_lora =
            cache_f16 && kv_lora_dim == 512u &&
            (qk_rope == 0u || qk_rope == 64u);
        const bool full_head_groups = (n_head % 8u) == 0u;
        id<MTLComputePipelineState> pipeline = nil;
        if (use_vec_lora && selected_rows_valid && full_head_groups) {
            pipeline = ds4_gpu_hot_pipeline(
                    g_glm_attention_indexed_batch_lora_group8_vec_valid_fullheads_pipeline,
                    "kernel_glm_attention_indexed_batch_lora_group8_vec_valid_fullheads");
        } else if (use_vec_lora && selected_rows_valid) {
            pipeline = ds4_gpu_hot_pipeline(
                    g_glm_attention_indexed_batch_lora_group8_vec_valid_pipeline,
                    "kernel_glm_attention_indexed_batch_lora_group8_vec_valid");
        } else if (use_vec_lora) {
            pipeline = ds4_gpu_hot_pipeline(
                    g_glm_attention_indexed_batch_lora_group8_vec_pipeline,
                    "kernel_glm_attention_indexed_batch_lora_group8_vec");
        } else {
            pipeline = ds4_gpu_hot_pipeline(g_glm_attention_indexed_batch_group8_pipeline,
                                            "kernel_glm_attention_indexed_batch_group8");
        }
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glm_attention_indexed_batch_args args = {
            .n_tokens = n_tokens,
            .n_selected = n_selected,
            .cache_cap = cache_cap,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .n_head = n_head,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = qk_nope,
            .qk_rope = qk_rope,
            .value_dim = kv_lora_dim,
            .n_ctx_orig = n_ctx_orig,
            .value_row_bytes = 0,
            .value_type = 1u,
            .scale = 1.0f / sqrtf((float)qk_dim),
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
            .head_base = 0,
        };
        uint32_t head_count = n_head;
        ds4_gpu_tp_attn_head_range(n_head, 8u, &args.head_base, &head_count);
        if (use_vec_lora && qk_rope == 0u &&
            (head_count % 16u) == 0u && ds4_gpu_mpp_available() &&
            getenv("DS4_METAL_DISABLE_GLM_ATTN_NAX") == NULL) {
            id<MTLComputePipelineState> nax_pipeline =
                ds4_gpu_get_pipeline(n_tokens > 32u ? "kernel_glm_attention_indexed_batch_lora_nax_half"
                                                    : "kernel_glm_attention_indexed_batch_lora_nax");
            if (nax_pipeline) {
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                [enc setComputePipelineState:nax_pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
                [enc setBuffer:lowbuf offset:ds4_gpu_tensor_offset(qk_low) atIndex:2];
                [enc setBuffer:kvcachebuf offset:ds4_gpu_tensor_offset(kv_lora_cache) atIndex:3];
                [enc setBuffer:ropecachebuf offset:ds4_gpu_tensor_offset(k_rope_cache) atIndex:4];
                [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:5];
                [enc setBuffer:lorabuf offset:ds4_gpu_tensor_offset(lora_out) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)head_count / 16u,
                                                      (NSUInteger)n_tokens, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);
                if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM indexed batch attention-lora tensor")) return 0;
                return 1;
            }
        }
        const NSUInteger scratch_bytes = use_vec_lora ?
            (16u * ((NSUInteger)kv_lora_dim / 4u) * sizeof(uint16_t) * 4u +
             16u * ((NSUInteger)qk_rope / 4u) * sizeof(float) * 4u) :
            (8u * ((NSUInteger)kv_lora_dim + (NSUInteger)qk_rope) * sizeof(uint16_t) +
             8u * (NSUInteger)kv_lora_dim * sizeof(float));

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:lowbuf offset:ds4_gpu_tensor_offset(qk_low) atIndex:2];
        [enc setBuffer:kvcachebuf offset:ds4_gpu_tensor_offset(kv_lora_cache) atIndex:3];
        [enc setBuffer:ropecachebuf offset:ds4_gpu_tensor_offset(k_rope_cache) atIndex:4];
        if (use_vec_lora) {
            [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:5];
            [enc setBuffer:lorabuf offset:ds4_gpu_tensor_offset(lora_out) atIndex:6];
        } else {
            [enc setBuffer:lorabuf offset:ds4_gpu_tensor_offset(lora_out) atIndex:5];
            [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:6];
            [enc setBuffer:lorabuf offset:ds4_gpu_tensor_offset(lora_out) atIndex:7];
        }
        [enc setThreadgroupMemoryLength:scratch_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)head_count + 7u) / 8u,
                                              (NSUInteger)n_tokens,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM indexed batch attention-lora")) return 0;
    }

    return 1;
}

int ds4_gpu_glm_attention_causal_on_tensor_units(uint32_t n_head, uint32_t kv_lora_dim,
                                                 uint32_t qk_rope, bool cache_f16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint32_t head_base = 0, head_count = n_head;
    ds4_gpu_tp_attn_head_range(n_head, 8u, &head_base, &head_count);
    return cache_f16 && kv_lora_dim == 512u && qk_rope == 0u &&
           (head_count % 16u) == 0u && ds4_gpu_mpp_available() &&
           getenv("DS4_METAL_DISABLE_GLM_ATTN_NAX") == NULL;
}

/* layer: own: low-rank attention over GLM's compact latent cache */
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
        float                 beta_slow) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t qk_dim = qk_nope + qk_rope;
    if (!lora_out || !q || !qk_low || !kv_lora_cache || !k_rope_cache ||
        n_tokens == 0 || n_selected == 0 || cache_cap == 0 || n_selected > cache_cap ||
        pos0 > n_selected || n_tokens > n_selected - pos0 ||
        n_head == 0 || kv_lora_dim != 512u ||
        qk_nope == 0 || (qk_rope != 0u && qk_rope != 64u) ||
        qk_dim < qk_nope ||
        (qk_rope != 0u && (!isfinite(freq_base) || freq_base <= 0.0f)) ||
        (qk_rope != 0u && (!isfinite(freq_scale) || freq_scale <= 0.0f)) ||
        !isfinite(ext_factor) || !isfinite(attn_factor) ||
        !isfinite(beta_fast) || !isfinite(beta_slow)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> lorabuf = ds4_gpu_tensor_buffer(lora_out);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> lowbuf = ds4_gpu_tensor_buffer(qk_low);
        id<MTLBuffer> kvcachebuf = ds4_gpu_tensor_buffer(kv_lora_cache);
        id<MTLBuffer> ropecachebuf = ds4_gpu_tensor_buffer(k_rope_cache);
        const uint64_t cache_elem_bytes =
            cache_f16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t lora_bytes =
            (uint64_t)n_tokens * n_head * kv_lora_dim * sizeof(float);
        const uint64_t q_bytes =
            (uint64_t)n_tokens * n_head * qk_dim * sizeof(float);
        const uint64_t low_bytes =
            (uint64_t)n_tokens * n_head * kv_lora_dim * sizeof(float);
        const uint64_t kv_cache_bytes =
            (uint64_t)cache_cap * kv_lora_dim * cache_elem_bytes;
        const uint64_t rope_cache_bytes =
            (uint64_t)cache_cap * qk_rope * cache_elem_bytes;
        if (!lorabuf || !qbuf || !lowbuf || !kvcachebuf || !ropecachebuf ||
            ds4_gpu_tensor_bytes(lora_out) < lora_bytes ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(qk_low) < low_bytes ||
            ds4_gpu_tensor_bytes(kv_lora_cache) < kv_cache_bytes ||
            ds4_gpu_tensor_bytes(k_rope_cache) < rope_cache_bytes) {
            fprintf(stderr, "ds4: Metal GLM causal batch attention-lora received undersized buffers\n");
            return 0;
        }

        const bool full_head_groups = (n_head % 8u) == 0u;
        id<MTLComputePipelineState> pipeline = full_head_groups ?
            ds4_gpu_hot_pipeline(
                    g_glm_attention_indexed_batch_lora_group8_vec_causal_fullheads_pipeline,
                    "kernel_glm_attention_indexed_batch_lora_group8_vec_causal_fullheads") :
            ds4_gpu_hot_pipeline(
                    g_glm_attention_indexed_batch_lora_group8_vec_causal_pipeline,
                    "kernel_glm_attention_indexed_batch_lora_group8_vec_causal");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glm_attention_indexed_batch_args args = {
            .n_tokens = n_tokens,
            .n_selected = n_selected,
            .cache_cap = cache_cap,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .n_head = n_head,
            .kv_lora_dim = kv_lora_dim,
            .qk_nope = qk_nope,
            .qk_rope = qk_rope,
            .value_dim = kv_lora_dim,
            .n_ctx_orig = n_ctx_orig,
            .value_row_bytes = 0,
            .value_type = 1u,
            .pos0 = pos0,
            .scale = 1.0f / sqrtf((float)qk_dim),
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
            .head_base = 0,
        };
        uint32_t head_count = n_head;
        ds4_gpu_tp_attn_head_range(n_head, 8u, &args.head_base, &head_count);
        if (cache_f16 && kv_lora_dim == 512u && qk_rope == 0u &&
            (head_count % 16u) == 0u && ds4_gpu_mpp_available() &&
            getenv("DS4_METAL_DISABLE_GLM_ATTN_NAX") == NULL) {
            id<MTLComputePipelineState> nax_pipeline =
                ds4_gpu_get_pipeline(n_tokens > 32u ? "kernel_glm_attention_indexed_batch_lora_causal_nax_half"
                                                    : "kernel_glm_attention_indexed_batch_lora_causal_nax");
            if (nax_pipeline) {
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                [enc setComputePipelineState:nax_pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
                [enc setBuffer:lowbuf offset:ds4_gpu_tensor_offset(qk_low) atIndex:2];
                [enc setBuffer:kvcachebuf offset:ds4_gpu_tensor_offset(kv_lora_cache) atIndex:3];
                [enc setBuffer:ropecachebuf offset:ds4_gpu_tensor_offset(k_rope_cache) atIndex:4];
                [enc setBuffer:lorabuf offset:ds4_gpu_tensor_offset(lora_out) atIndex:5];
                [enc setBuffer:lorabuf offset:ds4_gpu_tensor_offset(lora_out) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)head_count / 16u,
                                                      (NSUInteger)n_tokens, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);
                if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM causal batch attention-lora tensor")) return 0;
                return 1;
            }
        }
        const NSUInteger scratch_bytes =
            16u * ((NSUInteger)kv_lora_dim / 4u) * sizeof(uint16_t) * 4u +
            16u * ((NSUInteger)qk_rope / 4u) * sizeof(float) * 4u;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:lowbuf offset:ds4_gpu_tensor_offset(qk_low) atIndex:2];
        [enc setBuffer:kvcachebuf offset:ds4_gpu_tensor_offset(kv_lora_cache) atIndex:3];
        [enc setBuffer:ropecachebuf offset:ds4_gpu_tensor_offset(k_rope_cache) atIndex:4];
        [enc setBuffer:lorabuf offset:ds4_gpu_tensor_offset(lora_out) atIndex:5];
        [enc setThreadgroupMemoryLength:scratch_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)head_count + 7u) / 8u,
                                              (NSUInteger)n_tokens,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM causal indexed batch attention-lora")) return 0;
    }

    return 1;
}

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
        float                 beta_slow) {
    return ds4_gpu_glm_attention_indexed_batch_lora_layout_tensor(lora_out,
                                                                 q,
                                                                 qk_low,
                                                                 kv_lora_cache,
                                                                 k_rope_cache,
                                                                 selected,
                                                                 n_tokens,
                                                                 n_selected,
                                                                 cache_cap,
                                                                 cache_f16,
                                                                 n_head,
                                                                 kv_lora_dim,
                                                                 qk_nope,
                                                                 qk_rope,
                                                                 n_ctx_orig,
                                                                 freq_base,
                                                                 freq_scale,
                                                                 ext_factor,
                                                                 attn_factor,
                                                                 beta_fast,
                                                                 beta_slow,
                                                                 false);
}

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
        float                 beta_slow) {
    return ds4_gpu_glm_attention_indexed_batch_lora_layout_tensor(lora_out,
                                                                 q,
                                                                 qk_low,
                                                                 kv_lora_cache,
                                                                 k_rope_cache,
                                                                 selected,
                                                                 n_tokens,
                                                                 n_selected,
                                                                 cache_cap,
                                                                 cache_f16,
                                                                 n_head,
                                                                 kv_lora_dim,
                                                                 qk_nope,
                                                                 qk_rope,
                                                                 n_ctx_orig,
                                                                 freq_base,
                                                                 freq_scale,
                                                                 ext_factor,
                                                                 attn_factor,
                                                                 beta_fast,
                                                                 beta_slow,
                                                                 true);
}

int ds4_gpu_glm53_embedding_bf16(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        const ds4_gpu_tensor *token_ids,
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_vocab) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t weights = 0, output = 0;
    if (n_tokens == 0 || n_embd == 0 || n_vocab == 0 ||
        !core_gpu_mul_u64(n_embd, n_vocab, &weights) ||
        !core_gpu_mul_u64(n_embd, n_tokens, &output) ||
        !core_gpu_tensor_has(token_ids, n_tokens, sizeof(int32_t)) ||
        !core_gpu_tensor_has(out, output, sizeof(float))) {
        fprintf(stderr, "ds4: GLM-5.3 BF16 embedding received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        uint64_t inner = 0;
        id<MTLBuffer> weightbuf = core_gpu_weight_buffer(
            model_map, model_size, weight_offset, weights * sizeof(uint16_t),
            &inner, "BF16 embedding");
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_glm53_embedding_bf16");
        if (!weightbuf || !pipeline) return 0;
        core_gpu_bf16_matmul_args args = {
            .in_dim = n_embd,
            .out_dim = n_vocab,
            .n_rows = n_tokens,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weightbuf offset:(NSUInteger)inner atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(token_ids)
                offset:ds4_gpu_tensor_offset(token_ids) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n_embd, n_tokens, 1)
            threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)n_embd, 256u), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 BF16 embedding");
    }
}

#define DS4_GLM53_ROUTER_BF16_SLOTS 64u
static uint32_t glm53_router_rows_padded(uint32_t out_dim) {
    return core_gpu_bf16_narrow_core_enabled() ? (out_dim + 63u) & ~63u : out_dim;
}
static id<MTLBuffer>   g_glm53_router_wide;
static NSUInteger      g_glm53_router_wide_bytes;
static id<MTLBuffer>   g_glm53_router_bf16_weights;
static const void     *g_glm53_router_bf16_map;
static uint64_t        g_glm53_router_bf16_slot_bytes;
static uint64_t        g_glm53_router_bf16_prepared;
static uint64_t        g_glm53_router_bf16_exact;
static bool            g_glm53_router_bf16_said;

static bool ds4_gpu_glm53_router_bf16_enabled(void) {
    return getenv("DS4_METAL_DISABLE_GLM53_PREFILL_ROUTER_TENSOR") == NULL;
}

int ds4_gpu_glm53_router_weights_bf16_prepare(
        uint32_t        slot,
        const void     *model_map,
        uint64_t        model_size,
        uint64_t        weight_offset,
        uint32_t        in_dim,
        uint32_t        out_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t elems = (uint64_t)in_dim * out_dim;
    const uint64_t padded = (uint64_t)in_dim * glm53_router_rows_padded(out_dim);
    if (!ds4_gpu_glm53_router_bf16_enabled() ||
        slot >= DS4_GLM53_ROUTER_BF16_SLOTS || elems == 0 ||
        padded > (uint64_t)UINT32_MAX) return 0;
    uint64_t slot_bytes = 0;
    if (!core_gpu_mul_u64(padded, sizeof(uint16_t), &slot_bytes)) return 0;
    if (!model_map || weight_offset > model_size ||
        elems * sizeof(float) > model_size - weight_offset) return 0;
    if (g_glm53_router_bf16_map != model_map) {
        g_glm53_router_bf16_map = model_map;
        g_glm53_router_bf16_prepared = 0;
        g_glm53_router_bf16_exact = 0;
        g_glm53_router_bf16_said = false;
    }
    if ((g_glm53_router_bf16_prepared >> slot) & 1ull) return 1;
    if (g_glm53_router_bf16_slot_bytes &&
        g_glm53_router_bf16_slot_bytes != slot_bytes) return 0;
    @autoreleasepool {
        if (!g_glm53_router_bf16_weights) {
            g_glm53_router_bf16_weights = [g_device newBufferWithLength:
                    (NSUInteger)(DS4_GLM53_ROUTER_BF16_SLOTS * slot_bytes)
                    options:MTLResourceStorageModeShared];
            if (!g_glm53_router_bf16_weights) return 0;
            g_glm53_router_bf16_slot_bytes = slot_bytes;
        }
        uint64_t inner = 0;
        id<MTLBuffer> src = ds4_gpu_wrap_model_range(
                model_map, model_size, weight_offset,
                elems * sizeof(float), &inner);
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline(padded == elems ? "kernel_glm53_cvt_f32_bf16" : "kernel_glm53_cvt_f32_bf16_pad");
        if (!src || !pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        const uint count = (uint)elems, count_padded = (uint)padded;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:src offset:(NSUInteger)inner atIndex:0];
        [enc setBuffer:g_glm53_router_bf16_weights
                offset:(NSUInteger)(slot * slot_bytes) atIndex:1];
        [enc setBytes:&count length:sizeof(count) atIndex:2];
        if (padded != elems) [enc setBytes:&count_padded length:sizeof(count_padded) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((count_padded + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(
                cb, owned, "glm53 router bf16 prepare")) return 0;
    }
    g_glm53_router_bf16_prepared |= (uint64_t)1u << slot;
    {
        const uint32_t *w = (const uint32_t *)((const uint8_t *)model_map + weight_offset);
        bool exact = getenv("DS4_METAL_DISABLE_NARROW_WEIGHTS") == NULL;
        for (uint64_t i = 0; exact && i < elems; i++) exact = (w[i] & 0xffffu) == 0;
        if (exact) g_glm53_router_bf16_exact |= (uint64_t)1u << slot;
    }
    return 1;
}

/* layer: own: GLM-5.3 Flash's prefill router slots, read by the core's kernel */
int ds4_gpu_glm53_router_matvec_bf16_prepared(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint32_t              slot,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x) {
    if (model_map != g_glm53_router_bf16_map) return 0;
    if (!g_glm53_router_bf16_said && g_glm53_router_bf16_prepared) {
        g_glm53_router_bf16_said = true;
        fprintf(stderr, "ds4: decode reads %d of %d weights the file widened from GLM-5.3's prefill BF16 slots\n",
                __builtin_popcountll(g_glm53_router_bf16_exact & g_glm53_router_bf16_prepared),
                __builtin_popcountll(g_glm53_router_bf16_prepared));
    }
    if (slot >= DS4_GLM53_ROUTER_BF16_SLOTS || !g_glm53_router_bf16_weights ||
        !((g_glm53_router_bf16_prepared >> slot) & 1ull) ||
        !((g_glm53_router_bf16_exact >> slot) & 1ull) ||
        (uint64_t)in_dim * glm53_router_rows_padded(out_dim) * sizeof(uint16_t) > g_glm53_router_bf16_slot_bytes)
        return 0;
    return ds4_gpu_matmul_bf16w_buffer(out, g_glm53_router_bf16_weights,
                                       (NSUInteger)(slot * g_glm53_router_bf16_slot_bytes), in_dim, out_dim, x);
}

static ds4_gpu_tensor *g_glm53_router_bf16_views[DS4_GLM53_ROUTER_BF16_SLOTS];
static ds4_gpu_tensor *glm53_router_bf16_view(uint32_t slot, uint64_t bytes) {
    if (g_glm53_router_bf16_views[slot]) {
        return ds4_gpu_tensor_bytes(g_glm53_router_bf16_views[slot]) == bytes ? g_glm53_router_bf16_views[slot] : NULL;
    }
    @autoreleasepool {
        DS4MetalTensor *view = [DS4MetalTensor new];
        view.buffer = g_glm53_router_bf16_weights;
        view.offset = (uint64_t)slot * g_glm53_router_bf16_slot_bytes;
        view.bytes = bytes;
        view.owner = 0;
        view.stream_bf16 = 0;
        pthread_mutex_lock(&g_tensor_mu);
        const int tracked = ds4_gpu_tensor_track_view_locked((__bridge const void *)view);
        pthread_mutex_unlock(&g_tensor_mu);
        if (!tracked) {
            view.buffer = nil;
            return NULL;
        }
        g_glm53_router_bf16_views[slot] = (__bridge_retained ds4_gpu_tensor *)view;
    }
    return g_glm53_router_bf16_views[slot];
}

/* layer: own: GLM-5.3's prepared router slots (the core's 16-bit rows form over one of them) */
int ds4_gpu_glm53_router_matvec_bf16_rows_prepared(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint32_t              slot,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              rows) {
    if (model_map != g_glm53_router_bf16_map || rows < 2u) return 0;
    if (slot >= DS4_GLM53_ROUTER_BF16_SLOTS || !g_glm53_router_bf16_weights ||
        !((g_glm53_router_bf16_prepared >> slot) & 1ull) ||
        !((g_glm53_router_bf16_exact >> slot) & 1ull) ||
        (uint64_t)in_dim * glm53_router_rows_padded(out_dim) * sizeof(uint16_t) > g_glm53_router_bf16_slot_bytes)
        return 0;
    ds4_gpu_tensor *w16 = glm53_router_bf16_view(slot, (uint64_t)in_dim * out_dim * sizeof(uint16_t));
    return w16 && ds4_gpu_matmul_bf16w_rows_tensor(out, w16, in_dim, out_dim, x, rows) != 0;
}

static int glm53_router_shared_mid_select_slot(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        ds4_gpu_tensor       *logits,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint32_t              slot,
        uint64_t              bias_offset,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint32_t              in_dim,
        uint32_t              n_expert,
        uint32_t              n_used,
        uint32_t              shared_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        float                 expert_weight_scale,
        uint32_t              n_rows) {
    if (model_map != g_glm53_router_bf16_map) return 0;
    if (slot >= DS4_GLM53_ROUTER_BF16_SLOTS || !g_glm53_router_bf16_weights ||
        !((g_glm53_router_bf16_prepared >> slot) & 1ull) ||
        !((g_glm53_router_bf16_exact >> slot) & 1ull) ||
        (uint64_t)in_dim * glm53_router_rows_padded(n_expert) * sizeof(uint16_t) > g_glm53_router_bf16_slot_bytes)
        return 0;
    ds4_gpu_tensor *w16 = glm53_router_bf16_view(slot, (uint64_t)in_dim * n_expert * sizeof(uint16_t));
    if (!w16) return 0;
    if (!g_glm53_router_bf16_said) {
        g_glm53_router_bf16_said = true;
        fprintf(stderr, "ds4: decode reads %d of %d weights the file widened from GLM-5.3's prefill BF16 slots\n",
                __builtin_popcountll(g_glm53_router_bf16_exact & g_glm53_router_bf16_prepared),
                __builtin_popcountll(g_glm53_router_bf16_prepared));
    }
    if (n_rows > 1u)
        return ds4_gpu_router_bf16w_shared_mid_sigmoid_select_rows_tensor(w16, selected, weights, probs, logits, mid,
            model_map, model_size, bias_offset, gate_offset, up_offset, in_dim, n_expert, n_used, shared_dim, x,
            clamp, expert_weight_scale, n_rows);
    return ds4_gpu_router_bf16w_shared_mid_sigmoid_select_tensor(w16, selected, weights, probs, logits, mid,
        model_map, model_size, bias_offset, gate_offset, up_offset, in_dim, n_expert, n_used, shared_dim, x, clamp,
        expert_weight_scale);
}

/* layer: own: GLM-5.3's prepared router slots (the core's fused router over one of them) */
int ds4_gpu_glm53_router_shared_mid_select_prepared(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        ds4_gpu_tensor       *logits,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint32_t              slot,
        uint64_t              bias_offset,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint32_t              in_dim,
        uint32_t              n_expert,
        uint32_t              n_used,
        uint32_t              shared_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        float                 expert_weight_scale) {
    return glm53_router_shared_mid_select_slot(selected, weights, probs, logits, mid, model_map, model_size, slot,
        bias_offset, gate_offset, up_offset, in_dim, n_expert, n_used, shared_dim, x, clamp, expert_weight_scale, 1u);
}

/* layer: own: GLM-5.3's prepared router slots (the core's fused router rows form over one of them) */
int ds4_gpu_glm53_router_shared_mid_select_rows_prepared(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        ds4_gpu_tensor       *logits,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint32_t              slot,
        uint64_t              bias_offset,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint32_t              in_dim,
        uint32_t              n_expert,
        uint32_t              n_used,
        uint32_t              shared_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        float                 expert_weight_scale,
        uint32_t              n_rows) {
    if (n_rows < 2u) return 0;
    return glm53_router_shared_mid_select_slot(selected, weights, probs, logits, mid, model_map, model_size, slot,
        bias_offset, gate_offset, up_offset, in_dim, n_expert, n_used, shared_dim, x, clamp, expert_weight_scale,
        n_rows);
}

int ds4_gpu_glm53_router_matmul_bf16_prepared(
        ds4_gpu_tensor       *out,
        uint32_t              slot,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    if (!ds4_gpu_glm53_router_bf16_enabled() ||
        slot >= DS4_GLM53_ROUTER_BF16_SLOTS || n_rows == 0 ||
        !g_glm53_router_bf16_weights ||
        !((g_glm53_router_bf16_prepared >> slot) & 1ull)) return 0;
    const uint32_t out_pad = glm53_router_rows_padded(out_dim);
    uint64_t weights = 0, input = 0, output = 0;
    if (!core_gpu_mul_u64(in_dim, out_pad, &weights) ||
        !core_gpu_mul_u64(in_dim, n_rows, &input) ||
        !core_gpu_mul_u64(out_dim, n_rows, &output) ||
        weights * sizeof(uint16_t) != g_glm53_router_bf16_slot_bytes ||
        (uint64_t)(slot + 1u) * g_glm53_router_bf16_slot_bytes >
            (uint64_t)[g_glm53_router_bf16_weights length] ||
        !core_gpu_tensor_has(x, input, sizeof(float)) ||
        !core_gpu_tensor_has(out, output, sizeof(float))) return 0;
    @autoreleasepool {
        if (out_pad == out_dim || n_rows < 32u || !core_gpu_bf16_mpp_enabled() || (in_dim % 32u) != 0u) {
            return core_gpu_run_bf16_matmul(g_glm53_router_bf16_weights,
                    (uint64_t)slot * g_glm53_router_bf16_slot_bytes,
                    in_dim, out_dim, x, out, n_rows);
        }
        const uint32_t aligned = n_rows & ~31u;
        if (aligned != n_rows && !ds4_core_mm_tail_enabled()) {
            return core_gpu_run_bf16_matmul(g_glm53_router_bf16_weights,
                    (uint64_t)slot * g_glm53_router_bf16_slot_bytes,
                    in_dim, out_dim, x, out, n_rows);
        }
        const uint64_t wide_bytes = (uint64_t)n_rows * out_pad * sizeof(float);
        id<MTLComputePipelineState> compact = ds4_gpu_get_pipeline("kernel_glm53_cols_compact");
        if (!compact ||
            !ds4_gpu_ensure_scratch_buffer(&g_glm53_router_wide, &g_glm53_router_wide_bytes,
                                           (NSUInteger)wide_bytes, "GLM-5.3 router logits")) return 0;
        const NSUInteger woff = (NSUInteger)((uint64_t)slot * g_glm53_router_bf16_slot_bytes);
        const uint64_t row_bytes = (uint64_t)in_dim * sizeof(uint16_t);
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        const NSUInteger xoff = ds4_gpu_tensor_offset(x);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        const bool whole = aligned != n_rows &&
            ds4_core_mm_encode_rows(cb, DS4_CORE_MM_BF16, in_dim, out_pad, n_rows, row_bytes, 32u,
                                    g_glm53_router_bf16_weights, woff, xbuf, xoff, g_glm53_router_wide, 0, NULL);
        if (!whole &&
            (!ds4_core_mm_encode(cb, DS4_CORE_MM_BF16, ds4_gpu_make_mm_args(in_dim, out_pad, aligned, row_bytes), 1u,
                                 g_glm53_router_bf16_weights, woff, xbuf, xoff, g_glm53_router_wide, 0, NULL) ||
             (aligned != n_rows &&
              !ds4_core_mm_encode_tail(cb, DS4_CORE_MM_BF16, in_dim, out_pad, n_rows - aligned, row_bytes,
                                       g_glm53_router_bf16_weights, woff, xbuf,
                                       xoff + (NSUInteger)((uint64_t)aligned * in_dim * sizeof(float)),
                                       g_glm53_router_wide,
                                       (NSUInteger)((uint64_t)aligned * out_pad * sizeof(float)), NULL)))) {
            (void)ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 router logits");
            return 0;
        }
        const uint32_t src_cols = out_pad, dst_cols = out_dim, n = n_rows * out_dim;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:compact];
        [enc setBuffer:g_glm53_router_wide offset:0 atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:1];
        [enc setBytes:&src_cols length:sizeof(src_cols) atIndex:2];
        [enc setBytes:&dst_cols length:sizeof(dst_cols) atIndex:3];
        [enc setBytes:&n length:sizeof(n) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 router logits");
    }
}

static int glm53_vision_dispatch_qkv(
        ds4_gpu_tensor       *q,
        ds4_gpu_tensor       *k,
        ds4_gpu_tensor       *v,
        const ds4_gpu_tensor *qkv,
        const void           *model_map,
        uint64_t              model_size,
        const ds4_glm53_vision_layer_weights *w,
        uint32_t              rows,
        uint32_t              grid_h,
        uint32_t              grid_w) {
    uint64_t bias_inner = 0, q_inner = 0, k_inner = 0;
    id<MTLBuffer> bias = core_gpu_weight_buffer(
            model_map, model_size, w->qkv_bias, 3072u * sizeof(uint16_t),
            &bias_inner, "vision QKV bias");
    id<MTLBuffer> qw = core_gpu_weight_buffer(
            model_map, model_size, w->q_norm, 64u * sizeof(uint16_t),
            &q_inner, "vision Q norm");
    id<MTLBuffer> kw = core_gpu_weight_buffer(
            model_map, model_size, w->k_norm, 64u * sizeof(uint16_t),
            &k_inner, "vision K norm");
    id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_glm53_vision_qkv_rope");
    if (!bias || !qw || !kw || !pipeline) return 0;
    glm53_vision_qkv_args args = { rows, grid_h, grid_w, 1.0e-5f };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(qkv)
            offset:ds4_gpu_tensor_offset(qkv) atIndex:1];
    [enc setBuffer:bias offset:(NSUInteger)bias_inner atIndex:2];
    [enc setBuffer:qw offset:(NSUInteger)q_inner atIndex:3];
    [enc setBuffer:kw offset:(NSUInteger)k_inner atIndex:4];
    [enc setBuffer:ds4_gpu_tensor_buffer(q)
            offset:ds4_gpu_tensor_offset(q) atIndex:5];
    [enc setBuffer:ds4_gpu_tensor_buffer(k)
            offset:ds4_gpu_tensor_offset(k) atIndex:6];
    [enc setBuffer:ds4_gpu_tensor_buffer(v)
            offset:ds4_gpu_tensor_offset(v) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 16u, 1)
         threadsPerThreadgroup:MTLSizeMake(32u, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 vision QKV");
}

static int glm53_vision_dispatch_swiglu_bias(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_bias_offset,
        uint64_t              up_bias_offset,
        uint32_t              width,
        uint32_t              rows) {
    uint64_t gate_inner = 0, up_inner = 0;
    id<MTLBuffer> gate_bias = core_gpu_weight_buffer(
            model_map, model_size, gate_bias_offset,
            (uint64_t)width * sizeof(uint16_t), &gate_inner,
            "vision gate bias");
    id<MTLBuffer> up_bias = core_gpu_weight_buffer(
            model_map, model_size, up_bias_offset,
            (uint64_t)width * sizeof(uint16_t), &up_inner,
            "vision up bias");
    id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_glm53_vision_swiglu_bias");
    if (!gate_bias || !up_bias || !pipeline) return 0;
    core_vision_rows_args args = { width, rows, 0.0f };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(gate)
            offset:ds4_gpu_tensor_offset(gate) atIndex:1];
    [enc setBuffer:gate_bias offset:(NSUInteger)gate_inner atIndex:2];
    [enc setBuffer:ds4_gpu_tensor_buffer(up)
            offset:ds4_gpu_tensor_offset(up) atIndex:3];
    [enc setBuffer:up_bias offset:(NSUInteger)up_inner atIndex:4];
    [enc setBuffer:ds4_gpu_tensor_buffer(out)
            offset:ds4_gpu_tensor_offset(out) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(width, rows, 1)
         threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)width, 256u), 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 vision SwiGLU");
}

static int glm53_vision_dispatch_reorder(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t              rows) {
    id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_glm53_vision_downsample_reorder");
    if (!pipeline) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:ds4_gpu_tensor_buffer(x)
            offset:ds4_gpu_tensor_offset(x) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(out)
            offset:ds4_gpu_tensor_offset(out) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(4096u, rows, 1)
         threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 vision downsample reorder");
}

static int glm53_vision_dispatch_layernorm_gelu(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              bias_offset,
        uint32_t              rows) {
    uint64_t weight_inner = 0, bias_inner = 0;
    id<MTLBuffer> weight = core_gpu_weight_buffer(
            model_map, model_size, weight_offset, 4096u * sizeof(uint16_t),
            &weight_inner, "vision merger norm");
    id<MTLBuffer> bias = core_gpu_weight_buffer(
            model_map, model_size, bias_offset, 4096u * sizeof(uint16_t),
            &bias_inner, "vision merger norm bias");
    id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_glm53_vision_layernorm_gelu");
    if (!weight || !bias || !pipeline) return 0;
    core_vision_rows_args args = { 4096u, rows, 1.0e-5f };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(x)
            offset:ds4_gpu_tensor_offset(x) atIndex:1];
    [enc setBuffer:weight offset:(NSUInteger)weight_inner atIndex:2];
    [enc setBuffer:bias offset:(NSUInteger)bias_inner atIndex:3];
    [enc setBuffer:ds4_gpu_tensor_buffer(out)
            offset:ds4_gpu_tensor_offset(out) atIndex:4];
    [enc setThreadgroupMemoryLength:8u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 vision merger norm");
}

static int glm53_vision_encode_body(
        float                          *out,
        const float                    *patches,
        uint32_t                        grid_h,
        uint32_t                        grid_w,
        const void                     *model_map,
        uint64_t                        model_size,
        const ds4_glm53_vision_weights *weights);

int ds4_gpu_glm53_vision_encode(
        float                          *out,
        const float                    *patches,
        uint32_t                        grid_h,
        uint32_t                        grid_w,
        const void                     *model_map,
        uint64_t                        model_size,
        const ds4_glm53_vision_weights *weights) {
    g_core_gpu_vision_scope++;
    const int ok = glm53_vision_encode_body(out, patches, grid_h, grid_w, model_map, model_size, weights);
    g_core_gpu_vision_scope--;
    return ok;
}

static int glm53_vision_encode_body(
        float                          *out,
        const float                    *patches,
        uint32_t                        grid_h,
        uint32_t                        grid_w,
        const void                     *model_map,
        uint64_t                        model_size,
        const ds4_glm53_vision_weights *weights) {
    if (ds4_gpu_commands_active()) return 0;
    if (!out || !patches || !model_map || !weights || grid_h == 0 || grid_w == 0 ||
        (grid_h & 1u) != 0 || (grid_w & 1u) != 0 ||
        grid_h > UINT32_MAX / grid_w) {
        fprintf(stderr, "ds4: invalid GLM-5.3 vision encoder input\n");
        return 0;
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t rows = grid_h * grid_w;
    const uint32_t merged_rows = rows / 4u;
    const uint64_t row1024 = (uint64_t)rows * 1024u;
    const uint64_t row3072 = (uint64_t)rows * 3072u;
    const uint64_t row4096 = (uint64_t)rows * 4096u;
    const uint64_t merged10240 = (uint64_t)merged_rows * 10240u;
    if (row4096 > SIZE_MAX / sizeof(float) ||
        merged10240 > SIZE_MAX / sizeof(float)) return 0;

    ds4_gpu_tensor *patch = NULL, *a = NULL, *b = NULL, *qkv = NULL;
    ds4_gpu_tensor *q = NULL, *k = NULL, *v = NULL, *attn = NULL;
    ds4_gpu_tensor *gate = NULL, *up = NULL, *mid = NULL;
    int ok = 0;
#define VISION_ALLOC(name_, count_) do { \
        name_ = ds4_gpu_tensor_alloc((count_) * sizeof(float)); \
        if (!(name_)) goto cleanup; \
    } while (0)
    VISION_ALLOC(patch, (uint64_t)rows * 1176u);
    VISION_ALLOC(a, row1024);
    VISION_ALLOC(b, row1024);
    VISION_ALLOC(qkv, row3072);
    VISION_ALLOC(q, row1024);
    VISION_ALLOC(k, row1024);
    VISION_ALLOC(v, row1024);
    VISION_ALLOC(attn, row1024);
    VISION_ALLOC(gate, row4096);
    VISION_ALLOC(up, row4096);
    VISION_ALLOC(mid, row4096);
#undef VISION_ALLOC
    if (!ds4_gpu_tensor_write(patch, 0, patches,
                              (uint64_t)rows * 1176u * sizeof(float))) goto cleanup;
    if (!ds4_gpu_begin_commands()) goto cleanup;
    ok = ds4_gpu_core_matmul_bf16(a, model_map, model_size,
                                   weights->patch_weight,
                                   1176u, 1024u, patch, rows);
    if (ok) ok = core_vision_dispatch_bias(
            "kernel_core_vision_add_bias", a, NULL, model_map, model_size,
            weights->patch_bias, 1024u, rows, "vision patch bias");

    ds4_gpu_tensor *cur = a;
    ds4_gpu_tensor *tmp = b;
    for (uint32_t il = 0; ok && il < DS4_GLM53_VISION_LAYERS; il++) {
        const ds4_glm53_vision_layer_weights *w = &weights->layer[il];
        ok = core_vision_dispatch_rows(
                "kernel_core_vision_rms_bf16", tmp, cur,
                model_map, model_size, w->norm1, 1024u, rows, 1.0e-5f,
                "vision norm1");
        if (ok) ok = ds4_gpu_core_matmul_bf16(
                qkv, model_map, model_size, w->qkv_weight,
                1024u, 3072u, tmp, rows);
        if (ok) ok = glm53_vision_dispatch_qkv(
                q, k, v, qkv, model_map, model_size, w, rows, grid_h, grid_w);
        if (ok) ok = core_vision_dispatch_attention(attn, q, k, v, rows);
        if (ok) ok = ds4_gpu_core_matmul_bf16(
                tmp, model_map, model_size, w->attn_proj_weight,
                1024u, 1024u, attn, rows);
        if (ok) ok = core_vision_dispatch_bias(
                "kernel_core_vision_bias_residual", tmp, cur,
                model_map, model_size, w->attn_proj_bias,
                1024u, rows, "vision attention bias");
        ds4_gpu_tensor *swap = cur; cur = tmp; tmp = swap;

        if (ok) ok = core_vision_dispatch_rows(
                "kernel_core_vision_rms_bf16", tmp, cur,
                model_map, model_size, w->norm2, 1024u, rows, 1.0e-5f,
                "vision norm2");
        if (ok) ok = ds4_gpu_core_matmul_bf16(
                gate, model_map, model_size, w->gate_weight,
                1024u, 4096u, tmp, rows);
        if (ok) ok = ds4_gpu_core_matmul_bf16(
                up, model_map, model_size, w->up_weight,
                1024u, 4096u, tmp, rows);
        if (ok) ok = glm53_vision_dispatch_swiglu_bias(
                mid, gate, up, model_map, model_size,
                w->gate_bias, w->up_bias, 4096u, rows);
        if (ok) ok = ds4_gpu_core_matmul_bf16(
                tmp, model_map, model_size, w->down_weight,
                4096u, 1024u, mid, rows);
        if (ok) ok = core_vision_dispatch_bias(
                "kernel_core_vision_bias_residual", tmp, cur,
                model_map, model_size, w->down_bias,
                1024u, rows, "vision down bias");
        swap = cur; cur = tmp; tmp = swap;
    }
    if (ok) ok = core_vision_dispatch_rows(
            "kernel_core_vision_rms_bf16", tmp, cur,
            model_map, model_size, weights->post_norm,
            1024u, rows, 1.0e-5f, "vision post norm");
    if (ok) ok = glm53_vision_dispatch_reorder(cur, tmp, merged_rows);
    if (ok) ok = ds4_gpu_core_matmul_bf16(
            tmp, model_map, model_size, weights->downsample_weight,
            4096u, 4096u, cur, merged_rows);
    if (ok) ok = core_vision_dispatch_bias(
            "kernel_core_vision_add_bias", tmp, NULL,
            model_map, model_size, weights->downsample_bias,
            4096u, merged_rows, "vision downsample bias");
    if (ok) ok = ds4_gpu_core_matmul_bf16(
            cur, model_map, model_size, weights->merger_proj,
            4096u, 4096u, tmp, merged_rows);
    if (ok) ok = glm53_vision_dispatch_layernorm_gelu(
            tmp, cur, model_map, model_size,
            weights->merger_norm, weights->merger_norm_bias, merged_rows);
    if (ok) ok = ds4_gpu_core_matmul_bf16(
            gate, model_map, model_size, weights->merger_gate,
            4096u, 10240u, tmp, merged_rows);
    if (ok) ok = ds4_gpu_core_matmul_bf16(
            up, model_map, model_size, weights->merger_up,
            4096u, 10240u, tmp, merged_rows);
    if (ok) ok = ds4_gpu_swiglu_tensor(
            mid, gate, up, merged_rows * 10240u, 10.0f, 1.0f);
    if (ok) ok = ds4_gpu_core_matmul_bf16(
            cur, model_map, model_size, weights->merger_down,
            10240u, 4096u, mid, merged_rows);
    if (ok) ok = ds4_gpu_end_commands();
    else (void)ds4_gpu_end_commands();
    if (ok) ok = ds4_gpu_tensor_read(
            cur, 0, out, (uint64_t)merged_rows * 4096u * sizeof(float));

cleanup:
    ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(up);
    ds4_gpu_tensor_free(gate);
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

int ds4_gpu_glm53_scatter_image_hc(
        ds4_gpu_tensor       *hc,
        const ds4_gpu_tensor *image,
        uint32_t              dst_row,
        uint32_t              image_row,
        uint32_t              rows,
        uint32_t              total_rows,
        uint32_t              n_embd,
        uint32_t              n_hc) {
    if (!hc || !image || rows == 0 || n_embd == 0 || n_hc == 0 ||
        dst_row > total_rows || rows > total_rows - dst_row ||
        !ds4_gpu_commands_active()) return 0;
    id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_glm53_vision_scatter_hc");
    if (!pipeline) return 0;
    glm53_vision_scatter_args args = {
        dst_row, image_row, rows, total_rows, n_embd, n_hc
    };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(hc)
            offset:ds4_gpu_tensor_offset(hc) atIndex:1];
    [enc setBuffer:ds4_gpu_tensor_buffer(image)
            offset:ds4_gpu_tensor_offset(image) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n_embd, rows * n_hc, 1)
         threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)n_embd, 256u), 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 vision scatter");
}

typedef struct {
    uint32_t n_heads;
    uint32_t n_rows;
    float lower_bound;
    float norm_eps;
} glm53_gpu_kda_args;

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
        float                 norm_eps) {
    enum { GLM53_KDA_DIM = 128, GLM53_KDA_HISTORY = 3 };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t projection = 0, activation_elements = 0;
    uint64_t conv_elements = 0, state_elements = 0;
    if (n_heads == 0 || n_rows == 0 || gate_lower_bound >= 0.0f ||
        !core_gpu_mul_u64(n_heads, GLM53_KDA_DIM, &projection) ||
        !core_gpu_mul_u64(projection, n_rows, &activation_elements) ||
        !core_gpu_mul_u64(activation_elements,
                        3u * GLM53_KDA_HISTORY, &conv_elements) ||
        !core_gpu_mul_u64(activation_elements, GLM53_KDA_DIM, &state_elements) ||
        !core_gpu_tensor_has(q, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(k, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(v, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(raw_gate, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(output_gate, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(raw_beta,
                           (uint64_t)n_rows * n_heads, sizeof(float)) ||
        !core_gpu_tensor_has(out, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(conv_state, conv_elements, sizeof(float)) ||
        !core_gpu_tensor_has(recurrent_state, state_elements, sizeof(float))) {
        fprintf(stderr, "ds4: GLM-5.3 KDA decode received invalid buffers\n");
        return 0;
    }

    uint64_t conv_bytes = 0, dt_bytes = 0;
    if (!core_gpu_mul_u64(projection, 4u * sizeof(float), &conv_bytes) ||
        !core_gpu_mul_u64(projection, sizeof(float), &dt_bytes)) {
        return 0;
    }
    const uint64_t a_log_bytes = (uint64_t)n_heads * sizeof(float);
    const uint64_t norm_bytes = GLM53_KDA_DIM * sizeof(float);

    @autoreleasepool {
        uint64_t qw_inner = 0, kw_inner = 0, vw_inner = 0;
        uint64_t a_inner = 0, dt_inner = 0, norm_inner = 0;
        id<MTLBuffer> qw = core_gpu_weight_buffer(
            model_map, model_size, q_conv_offset, conv_bytes,
            &qw_inner, "KDA Q convolution");
        id<MTLBuffer> kw = core_gpu_weight_buffer(
            model_map, model_size, k_conv_offset, conv_bytes,
            &kw_inner, "KDA K convolution");
        id<MTLBuffer> vw = core_gpu_weight_buffer(
            model_map, model_size, v_conv_offset, conv_bytes,
            &vw_inner, "KDA V convolution");
        id<MTLBuffer> a_log = core_gpu_weight_buffer(
            model_map, model_size, a_log_offset, a_log_bytes,
            &a_inner, "KDA A_log");
        id<MTLBuffer> dt_bias = core_gpu_weight_buffer(
            model_map, model_size, dt_bias_offset, dt_bytes,
            &dt_inner, "KDA dt bias");
        id<MTLBuffer> output_norm = core_gpu_weight_buffer(
            model_map, model_size, output_norm_offset, norm_bytes,
            &norm_inner, "KDA output norm");
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_glm53_kda_decode");
        if (!qw || !kw || !vw || !a_log || !dt_bias || !output_norm ||
            !pipeline) {
            return 0;
        }

        glm53_gpu_kda_args args = {
            .n_heads = n_heads,
            .n_rows = n_rows,
            .lower_bound = gate_lower_bound,
            .norm_eps = norm_eps,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q)
                offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(k)
                offset:ds4_gpu_tensor_offset(k) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(v)
                offset:ds4_gpu_tensor_offset(v) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_gate)
                offset:ds4_gpu_tensor_offset(raw_gate) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_beta)
                offset:ds4_gpu_tensor_offset(raw_beta) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(output_gate)
                offset:ds4_gpu_tensor_offset(output_gate) atIndex:6];
        [enc setBuffer:qw offset:(NSUInteger)qw_inner atIndex:7];
        [enc setBuffer:kw offset:(NSUInteger)kw_inner atIndex:8];
        [enc setBuffer:vw offset:(NSUInteger)vw_inner atIndex:9];
        [enc setBuffer:a_log offset:(NSUInteger)a_inner atIndex:10];
        [enc setBuffer:dt_bias offset:(NSUInteger)dt_inner atIndex:11];
        [enc setBuffer:output_norm offset:(NSUInteger)norm_inner atIndex:12];
        [enc setBuffer:ds4_gpu_tensor_buffer(conv_state)
                offset:ds4_gpu_tensor_offset(conv_state) atIndex:13];
        [enc setBuffer:ds4_gpu_tensor_buffer(recurrent_state)
                offset:ds4_gpu_tensor_offset(recurrent_state) atIndex:14];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:15];
        [enc setThreadgroupMemoryLength:656u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, n_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(
            cb, owned, "GLM-5.3 fused KDA decode");
    }
}

/* layer: own: GLM-5.3's KDA recurrence, each row its own session's conv and recurrent state */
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
        float                 norm_eps) {
    enum { GLM53_KDA_DIM = 128, GLM53_KDA_HISTORY = 3 };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t projection = 0, activation_elements = 0;
    if (n_heads == 0 || n_rows == 0 || n_rows > DS4_GPU_BIND_ROWS_MAX || gate_lower_bound >= 0.0f ||
        !conv_state || !recurrent_state ||
        !core_gpu_mul_u64(n_heads, GLM53_KDA_DIM, &projection) ||
        !core_gpu_mul_u64(projection, n_rows, &activation_elements) ||
        !core_gpu_tensor_has(q, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(k, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(v, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(raw_gate, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(output_gate, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(raw_beta, (uint64_t)n_rows * n_heads, sizeof(float)) ||
        !core_gpu_tensor_has(out, activation_elements, sizeof(float))) {
        return 0;
    }
    const uint64_t conv_row_bytes = 3ull * GLM53_KDA_HISTORY * projection * sizeof(float);
    const uint64_t state_row_bytes = projection * GLM53_KDA_DIM * sizeof(float);
    const uint64_t conv_bytes = projection * 4u * sizeof(float);
    const uint64_t dt_bytes = projection * sizeof(float);
    const uint64_t a_log_bytes = (uint64_t)n_heads * sizeof(float);
    const uint64_t norm_bytes = GLM53_KDA_DIM * sizeof(float);
    const uint64_t offset[DS4_GPU_BIND_ROWS_MAX] = {0};

    @autoreleasepool {
        uint64_t qw_inner = 0, kw_inner = 0, vw_inner = 0;
        uint64_t a_inner = 0, dt_inner = 0, norm_inner = 0;
        id<MTLBuffer> qw = core_gpu_weight_buffer(model_map, model_size, q_conv_offset, conv_bytes,
                                                  &qw_inner, "KDA Q convolution");
        id<MTLBuffer> kw = core_gpu_weight_buffer(model_map, model_size, k_conv_offset, conv_bytes,
                                                  &kw_inner, "KDA K convolution");
        id<MTLBuffer> vw = core_gpu_weight_buffer(model_map, model_size, v_conv_offset, conv_bytes,
                                                  &vw_inner, "KDA V convolution");
        id<MTLBuffer> a_log = core_gpu_weight_buffer(model_map, model_size, a_log_offset, a_log_bytes,
                                                     &a_inner, "KDA A_log");
        id<MTLBuffer> dt_bias = core_gpu_weight_buffer(model_map, model_size, dt_bias_offset, dt_bytes,
                                                       &dt_inner, "KDA dt bias");
        id<MTLBuffer> output_norm = core_gpu_weight_buffer(model_map, model_size, output_norm_offset, norm_bytes,
                                                           &norm_inner, "KDA output norm");
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_glm53_kda_decode_sessions");
        if (!qw || !kw || !vw || !a_log || !dt_bias || !output_norm || !pipeline) return 0;
        glm53_gpu_kda_args args = {
            .n_heads = n_heads,
            .n_rows = n_rows,
            .lower_bound = gate_lower_bound,
            .norm_eps = norm_eps,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        const ds4_gpu_tensor *inputs[] = {q, k, v, raw_gate, raw_beta, output_gate};
        for (NSUInteger i = 0; i < 6; i++)
            [enc setBuffer:ds4_gpu_tensor_buffer(inputs[i]) offset:ds4_gpu_tensor_offset(inputs[i]) atIndex:i + 1];
        [enc setBuffer:qw offset:(NSUInteger)qw_inner atIndex:7];
        [enc setBuffer:kw offset:(NSUInteger)kw_inner atIndex:8];
        [enc setBuffer:vw offset:(NSUInteger)vw_inner atIndex:9];
        [enc setBuffer:a_log offset:(NSUInteger)a_inner atIndex:10];
        [enc setBuffer:dt_bias offset:(NSUInteger)dt_inner atIndex:11];
        [enc setBuffer:output_norm offset:(NSUInteger)norm_inner atIndex:12];
        const MTLResourceUsage usage = MTLResourceUsageRead | MTLResourceUsageWrite;
        if (!ds4_core_bind_rows(enc, 13, conv_state, offset, conv_row_bytes, n_rows, usage) ||
            !ds4_core_bind_rows(enc, 14, recurrent_state, offset, state_row_bytes, n_rows, usage)) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return 0;
        }
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:15];
        [enc setThreadgroupMemoryLength:656u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, n_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 KDA decode, each row its session's state");
    }
}

static ds4_gpu_tensor *g_glm53_kda_qo, *g_glm53_kda_ko, *g_glm53_kda_vo;

static uint64_t g_glm53_kda_scratch_bytes;
static id<MTLBuffer> g_glm53_kda_wy_scratch;
static NSUInteger g_glm53_kda_wy_scratch_cap;
static id<MTLBuffer> g_glm53_hc_partials_buf;
static NSUInteger g_glm53_hc_partials_bytes;
static id<MTLBuffer> g_glm53_moe_group_buf;
static NSUInteger g_glm53_moe_group_bytes;
static id<MTLBuffer> g_glm53_moe_part_buf;
static NSUInteger g_glm53_moe_part_bytes;

static void glm53_metal_release_scratch(void) {
    g_glm53_kda_wy_scratch = nil;
    g_glm53_kda_wy_scratch_cap = 0;
    g_glm53_hc_partials_buf = nil;
    g_glm53_hc_partials_bytes = 0;
    g_glm53_moe_group_buf = nil;
    g_glm53_moe_group_bytes = 0;
    g_glm53_moe_part_buf = nil;
    g_glm53_moe_part_bytes = 0;
}

static bool glm53_kda_prefill_fast(void) {
    const char *env = getenv("DS4_GLM53_KDA_PREFILL_FAST");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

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
        float                 norm_eps) {
    enum { GLM53_KDA_DIM = 128, GLM53_KDA_HISTORY = 3 };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t projection = 0, activation_elements = 0;
    uint64_t conv_elements = 0, state_elements = 0;
    if (n_heads == 0 || n_tokens == 0 || gate_lower_bound >= 0.0f ||
        !core_gpu_mul_u64(n_heads, GLM53_KDA_DIM, &projection) ||
        !core_gpu_mul_u64(projection, n_tokens, &activation_elements) ||
        !core_gpu_mul_u64(projection,
                        3u * GLM53_KDA_HISTORY, &conv_elements) ||
        !core_gpu_mul_u64(projection, GLM53_KDA_DIM, &state_elements) ||
        !core_gpu_tensor_has(q, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(k, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(v, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(raw_gate, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(output_gate, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(raw_beta,
                           (uint64_t)n_tokens * n_heads, sizeof(float)) ||
        !core_gpu_tensor_has(out, activation_elements, sizeof(float)) ||
        (out_half && !core_gpu_tensor_has(out_half, activation_elements, sizeof(uint16_t))) ||
        !core_gpu_tensor_has(conv_state, conv_elements, sizeof(float)) ||
        !core_gpu_tensor_has(recurrent_state, state_elements, sizeof(float))) {
        fprintf(stderr, "ds4: GLM-5.3 KDA prefill received invalid buffers\n");
        return 0;
    }

    uint64_t conv_bytes = 0, dt_bytes = 0;
    if (!core_gpu_mul_u64(projection, 4u * sizeof(float), &conv_bytes) ||
        !core_gpu_mul_u64(projection, sizeof(float), &dt_bytes)) {
        return 0;
    }
    const uint64_t a_log_bytes = (uint64_t)n_heads * sizeof(float);
    const uint64_t norm_bytes = GLM53_KDA_DIM * sizeof(float);

    @autoreleasepool {
        uint64_t qw_inner = 0, kw_inner = 0, vw_inner = 0;
        uint64_t a_inner = 0, dt_inner = 0, norm_inner = 0;
        id<MTLBuffer> qw = core_gpu_weight_buffer(
            model_map, model_size, q_conv_offset, conv_bytes,
            &qw_inner, "KDA Q convolution");
        id<MTLBuffer> kw = core_gpu_weight_buffer(
            model_map, model_size, k_conv_offset, conv_bytes,
            &kw_inner, "KDA K convolution");
        id<MTLBuffer> vw = core_gpu_weight_buffer(
            model_map, model_size, v_conv_offset, conv_bytes,
            &vw_inner, "KDA V convolution");
        id<MTLBuffer> a_log = core_gpu_weight_buffer(
            model_map, model_size, a_log_offset, a_log_bytes,
            &a_inner, "KDA A_log");
        id<MTLBuffer> dt_bias = core_gpu_weight_buffer(
            model_map, model_size, dt_bias_offset, dt_bytes,
            &dt_inner, "KDA dt bias");
        id<MTLBuffer> output_norm = core_gpu_weight_buffer(
            model_map, model_size, output_norm_offset, norm_bytes,
            &norm_inner, "KDA output norm");
        const bool fast = n_tokens > 8u && glm53_kda_prefill_fast();
        static int fast_said;
        if (fast && !fast_said) {
            fast_said = 1;
            fprintf(stderr, "ds4: GLM-5.3 KDA prefill: every token prepared at once, "
                            "a head's operands staged once a threadgroup (%u rows)\n", n_tokens);
        }
        const bool fast_prep = fast;
        id<MTLComputePipelineState> prep_pipeline = ds4_gpu_get_pipeline(
            fast_prep ? "kernel_glm53_kda_prefill_conv" : "kernel_glm53_kda_prefill_prepare");
        id<MTLComputePipelineState> state_pipeline = fast_prep ?
            ds4_gpu_get_pipeline("kernel_glm53_kda_prefill_conv_state") : nil;
        id<MTLComputePipelineState> recurrence_pipeline = ds4_gpu_get_pipeline(
            fast ? "kernel_glm53_kda_prefill_recurrence_rows"
                 : "kernel_glm53_kda_prefill_recurrence");
        id<MTLComputePipelineState> output_pipeline = ds4_gpu_get_pipeline(
            out_half ? "kernel_glm53_kda_prefill_output_half" : "kernel_glm53_kda_prefill_output");
        if (!qw || !kw || !vw || !a_log || !dt_bias || !output_norm ||
            !prep_pipeline || !recurrence_pipeline || !output_pipeline ||
            (fast_prep && !state_pipeline)) {
            return 0;
        }
        const uint64_t activation_bytes = activation_elements * sizeof(float);
        if (fast_prep && g_glm53_kda_scratch_bytes < activation_bytes) {
            ds4_gpu_tensor_free(g_glm53_kda_qo);
            ds4_gpu_tensor_free(g_glm53_kda_ko);
            ds4_gpu_tensor_free(g_glm53_kda_vo);
            g_glm53_kda_qo = ds4_gpu_tensor_alloc(activation_bytes);
            g_glm53_kda_ko = ds4_gpu_tensor_alloc(activation_bytes);
            g_glm53_kda_vo = ds4_gpu_tensor_alloc(activation_bytes);
            g_glm53_kda_scratch_bytes = g_glm53_kda_qo && g_glm53_kda_ko && g_glm53_kda_vo
                ? activation_bytes : 0;
            if (!g_glm53_kda_scratch_bytes) {
                fprintf(stderr, "ds4: GLM-5.3 KDA prefill scratch could not be allocated\n");
                return 0;
            }
        }
        ds4_gpu_tensor *rq = fast_prep ? g_glm53_kda_qo : q;
        ds4_gpu_tensor *rk = fast_prep ? g_glm53_kda_ko : k;
        ds4_gpu_tensor *rv = fast_prep ? g_glm53_kda_vo : v;

        glm53_gpu_kda_args args = {
            .n_heads = n_heads,
            .n_rows = n_tokens,
            .lower_bound = gate_lower_bound,
            .norm_eps = norm_eps,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);

        [enc setComputePipelineState:prep_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q)
                offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(k)
                offset:ds4_gpu_tensor_offset(k) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(v)
                offset:ds4_gpu_tensor_offset(v) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_gate)
                offset:ds4_gpu_tensor_offset(raw_gate) atIndex:4];
        [enc setBuffer:qw offset:(NSUInteger)qw_inner atIndex:5];
        [enc setBuffer:kw offset:(NSUInteger)kw_inner atIndex:6];
        [enc setBuffer:vw offset:(NSUInteger)vw_inner atIndex:7];
        [enc setBuffer:a_log offset:(NSUInteger)a_inner atIndex:8];
        [enc setBuffer:dt_bias offset:(NSUInteger)dt_inner atIndex:9];
        [enc setBuffer:ds4_gpu_tensor_buffer(conv_state)
                offset:ds4_gpu_tensor_offset(conv_state) atIndex:10];
        if (fast_prep) {
            [enc setBuffer:ds4_gpu_tensor_buffer(g_glm53_kda_qo)
                    offset:ds4_gpu_tensor_offset(g_glm53_kda_qo) atIndex:11];
            [enc setBuffer:ds4_gpu_tensor_buffer(g_glm53_kda_ko)
                    offset:ds4_gpu_tensor_offset(g_glm53_kda_ko) atIndex:12];
            [enc setBuffer:ds4_gpu_tensor_buffer(g_glm53_kda_vo)
                    offset:ds4_gpu_tensor_offset(g_glm53_kda_vo) atIndex:13];
            [enc setThreadgroupMemoryLength:8u * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 7u) / 8u, n_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:state_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(q)
                    offset:ds4_gpu_tensor_offset(q) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(k)
                    offset:ds4_gpu_tensor_offset(k) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(v)
                    offset:ds4_gpu_tensor_offset(v) atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(conv_state)
                    offset:ds4_gpu_tensor_offset(conv_state) atIndex:4];
            const NSUInteger state_threads = (NSUInteger)(3u * projection);
            [enc dispatchThreadgroups:MTLSizeMake((state_threads + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setThreadgroupMemoryLength:264u * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        bool did_wy = false;
        if (!g_batch_encoder_concurrent && fast && n_tokens >= 256u && !g_quality_mode && ds4_gpu_mpp_available() &&
            getenv("DS4_GLM53_DISABLE_KDA_WY") == NULL) {
            id<MTLComputePipelineState> wy_prep = ds4_gpu_get_pipeline("kernel_glm53_kda_wy_prep");
            id<MTLComputePipelineState> wy_scan = ds4_gpu_get_pipeline("kernel_glm53_kda_wy_scan");
            if (wy_prep && wy_scan) {
                const uint32_t total_chunks = (n_tokens + 15u) / 16u;
                const uint32_t max_wave = total_chunks < 64u ? total_chunks : 64u;
                const uint64_t nch = (uint64_t)n_heads * max_wave;
                const uint64_t off_w = 0ull;
                const uint64_t sz_w = (nch * 16u * 128u * sizeof(uint16_t) + 255ull) & ~255ull;
                const uint64_t off_k = off_w + sz_w;
                const uint64_t off_u = off_k + sz_w;
                const uint64_t off_q = off_u + sz_w;
                const uint64_t off_qkt = off_q + sz_w;
                const uint64_t sz_qkt = (nch * 16u * 16u * sizeof(uint16_t) + 255ull) & ~255ull;
                const uint64_t off_dec = off_qkt + sz_qkt;
                const uint64_t sz_dec = (nch * 128u * sizeof(uint16_t) + 255ull) & ~255ull;
                const uint64_t total_wy = off_dec + sz_dec;
                if (ds4_gpu_ensure_scratch_buffer(&g_glm53_kda_wy_scratch, &g_glm53_kda_wy_scratch_cap,
                                                  (NSUInteger)total_wy, "glm53 kda wy scratch")) {
                    for (uint32_t c0 = 0u; c0 < total_chunks; c0 += max_wave) {
                        const uint32_t wc = total_chunks - c0 < max_wave ? total_chunks - c0 : max_wave;
                        const struct { uint32_t n_tokens, tok0, n_chunks, n_heads; } wy = {
                            n_tokens, c0 * 16u, wc, n_heads
                        };
                        ds4_gpu_end_compute_encoder(cb, enc);
                        enc = ds4_gpu_compute_encoder(cb);
                        if (!enc) return 0;
                        [enc setComputePipelineState:wy_prep];
                        [enc setBytes:&wy length:sizeof(wy) atIndex:0];
                        [enc setBuffer:ds4_gpu_tensor_buffer(rq) offset:ds4_gpu_tensor_offset(rq) atIndex:1];
                        [enc setBuffer:ds4_gpu_tensor_buffer(rk) offset:ds4_gpu_tensor_offset(rk) atIndex:2];
                        [enc setBuffer:ds4_gpu_tensor_buffer(rv) offset:ds4_gpu_tensor_offset(rv) atIndex:3];
                        [enc setBuffer:ds4_gpu_tensor_buffer(raw_gate) offset:ds4_gpu_tensor_offset(raw_gate) atIndex:4];
                        [enc setBuffer:ds4_gpu_tensor_buffer(raw_beta) offset:ds4_gpu_tensor_offset(raw_beta) atIndex:5];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_w atIndex:6];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_k atIndex:7];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_u atIndex:8];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_q atIndex:9];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_qkt atIndex:10];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_dec atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(wc, n_heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        ds4_gpu_end_compute_encoder(cb, enc);
                        enc = ds4_gpu_compute_encoder(cb);
                        if (!enc) return 0;
                        [enc setComputePipelineState:wy_scan];
                        [enc setBytes:&wy length:sizeof(wy) atIndex:0];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_w atIndex:1];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_k atIndex:2];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_u atIndex:3];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_q atIndex:4];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_qkt atIndex:5];
                        [enc setBuffer:g_glm53_kda_wy_scratch offset:(NSUInteger)off_dec atIndex:6];
                        [enc setBuffer:ds4_gpu_tensor_buffer(recurrent_state)
                                offset:ds4_gpu_tensor_offset(recurrent_state) atIndex:7];
                        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(4, n_heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    ds4_gpu_end_compute_encoder(cb, enc);
                    enc = ds4_gpu_compute_encoder(cb);
                    if (!enc) return 0;
                    did_wy = true;
                }
            }
        }
        if (!did_wy) {
            [enc setComputePipelineState:recurrence_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(rq)
                    offset:ds4_gpu_tensor_offset(rq) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(rk)
                    offset:ds4_gpu_tensor_offset(rk) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(rv)
                    offset:ds4_gpu_tensor_offset(rv) atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(raw_gate)
                    offset:ds4_gpu_tensor_offset(raw_gate) atIndex:4];
            [enc setBuffer:ds4_gpu_tensor_buffer(raw_beta)
                    offset:ds4_gpu_tensor_offset(raw_beta) atIndex:5];
            [enc setBuffer:ds4_gpu_tensor_buffer(recurrent_state)
                    offset:ds4_gpu_tensor_offset(recurrent_state) atIndex:6];
            [enc setBuffer:ds4_gpu_tensor_buffer(out)
                    offset:ds4_gpu_tensor_offset(out) atIndex:7];
            if (fast) {
                [enc setThreadgroupMemoryLength:(3u * 8u * 32u * 4u + 8u * 16u + 8u) * sizeof(float)
                                        atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, 8, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, 32, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }

        [enc setComputePipelineState:output_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(output_gate)
                offset:ds4_gpu_tensor_offset(output_gate) atIndex:2];
        [enc setBuffer:output_norm offset:(NSUInteger)norm_inner atIndex:3];
        if (out_half) {
            [enc setBuffer:ds4_gpu_tensor_buffer(out_half)
                    offset:ds4_gpu_tensor_offset(out_half) atIndex:4];
        }
        [enc setThreadgroupMemoryLength:4u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, n_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(
            cb, owned, "GLM-5.3 KDA layer-major prefill");
    }
}

static int glm53_kda_window_run(
        ds4_gpu_tensor               *out,
        ds4_gpu_tensor               *out_half,
        const ds4_gpu_tensor         *output_gate,
        const ds4_gpu_tensor         *conv_state,
        ds4_gpu_tensor               *conv_next,
        const ds4_gpu_tensor         *recurrent_state,
        ds4_gpu_tensor               *recurrent_next,
        ds4_gpu_tensor               *q,
        ds4_gpu_tensor               *k,
        ds4_gpu_tensor               *v,
        ds4_gpu_tensor               *raw_gate,
        const ds4_gpu_tensor         *raw_beta,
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
        float                         norm_eps,
        const char                   *label) {
    enum { GLM53_KDA_DIM = 128, GLM53_KDA_HISTORY = 3 };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t projection = (uint64_t)n_heads * GLM53_KDA_DIM;
    const uint64_t rows = projection * n_tokens;
    const uint64_t betas = (uint64_t)n_heads * n_tokens;
    const uint64_t conv_elements = projection * 3u * GLM53_KDA_HISTORY;
    const uint64_t state_elements = projection * GLM53_KDA_DIM;
    if (n_heads == 0 || n_tokens == 0 || n_tokens > DS4_GPU_GLM53_KDA_WINDOW_ROWS ||
        gate_lower_bound >= 0.0f ||
        !core_gpu_tensor_has(q, rows, sizeof(float)) ||
        !core_gpu_tensor_has(k, rows, sizeof(float)) ||
        !core_gpu_tensor_has(v, rows, sizeof(float)) ||
        !core_gpu_tensor_has(raw_gate, rows, sizeof(float)) ||
        !core_gpu_tensor_has(raw_beta, betas, sizeof(float)) ||
        !core_gpu_tensor_has(out, rows, sizeof(float)) ||
        (output_gate && !core_gpu_tensor_has(output_gate, rows, sizeof(float))) ||
        (out_half && (!output_gate || !core_gpu_tensor_has(out_half, rows, sizeof(uint16_t)))) ||
        !core_gpu_tensor_has(conv_state, conv_elements, sizeof(float)) ||
        !core_gpu_tensor_has(conv_next, conv_elements, sizeof(float)) ||
        !core_gpu_tensor_has(recurrent_state, state_elements, sizeof(float)) ||
        !core_gpu_tensor_has(recurrent_next, state_elements, sizeof(float)) ||
        (kept && (!core_gpu_tensor_has(kept->q, rows, sizeof(float)) ||
                  !core_gpu_tensor_has(kept->k, rows, sizeof(float)) ||
                  !core_gpu_tensor_has(kept->v, rows, sizeof(float)) ||
                  !core_gpu_tensor_has(kept->raw_gate, rows, sizeof(float)) ||
                  !core_gpu_tensor_has(kept->raw_beta, betas, sizeof(float))))) {
        fprintf(stderr, "ds4: GLM-5.3 KDA window received invalid buffers\n");
        return 0;
    }
    const uint64_t conv_bytes = projection * 4u * sizeof(float);
    const uint64_t dt_bytes = projection * sizeof(float);
    const uint64_t a_log_bytes = (uint64_t)n_heads * sizeof(float);
    const uint64_t norm_bytes = GLM53_KDA_DIM * sizeof(float);

    @autoreleasepool {
        uint64_t qw_inner = 0, kw_inner = 0, vw_inner = 0;
        uint64_t a_inner = 0, dt_inner = 0, norm_inner = 0;
        id<MTLBuffer> qw = core_gpu_weight_buffer(
            model_map, model_size, q_conv_offset, conv_bytes, &qw_inner, "KDA Q convolution");
        id<MTLBuffer> kw = core_gpu_weight_buffer(
            model_map, model_size, k_conv_offset, conv_bytes, &kw_inner, "KDA K convolution");
        id<MTLBuffer> vw = core_gpu_weight_buffer(
            model_map, model_size, v_conv_offset, conv_bytes, &vw_inner, "KDA V convolution");
        id<MTLBuffer> a_log = core_gpu_weight_buffer(
            model_map, model_size, a_log_offset, a_log_bytes, &a_inner, "KDA A_log");
        id<MTLBuffer> dt_bias = core_gpu_weight_buffer(
            model_map, model_size, dt_bias_offset, dt_bytes, &dt_inner, "KDA dt bias");
        id<MTLBuffer> output_norm = output_gate ? core_gpu_weight_buffer(
            model_map, model_size, output_norm_offset, norm_bytes, &norm_inner, "KDA output norm") : nil;
        id<MTLComputePipelineState> prepare = ds4_gpu_get_pipeline("kernel_glm53_kda_window_prepare");
        id<MTLComputePipelineState> recurrence = ds4_gpu_get_pipeline("kernel_glm53_kda_window_recurrence");
        id<MTLComputePipelineState> output = !output_gate ? nil : ds4_gpu_get_pipeline(
            out_half ? "kernel_glm53_kda_prefill_output_half" : "kernel_glm53_kda_prefill_output");
        if (!qw || !kw || !vw || !a_log || !dt_bias || !prepare || !recurrence ||
            (output_gate && (!output_norm || !output))) {
            return 0;
        }

        glm53_gpu_kda_args args = {
            .n_heads = n_heads,
            .n_rows = n_tokens,
            .lower_bound = gate_lower_bound,
            .norm_eps = norm_eps,
        };
        const uint32_t keep_raw = kept != NULL;
        const ds4_gpu_tensor *keep_to[5] = {
            kept ? kept->q : q, kept ? kept->k : k, kept ? kept->v : v,
            kept ? kept->raw_gate : raw_gate, kept ? kept->raw_beta : raw_beta,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);

        [enc setComputePipelineState:prepare];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(k) offset:ds4_gpu_tensor_offset(k) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(v) offset:ds4_gpu_tensor_offset(v) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_gate) offset:ds4_gpu_tensor_offset(raw_gate) atIndex:4];
        [enc setBuffer:qw offset:(NSUInteger)qw_inner atIndex:5];
        [enc setBuffer:kw offset:(NSUInteger)kw_inner atIndex:6];
        [enc setBuffer:vw offset:(NSUInteger)vw_inner atIndex:7];
        [enc setBuffer:a_log offset:(NSUInteger)a_inner atIndex:8];
        [enc setBuffer:dt_bias offset:(NSUInteger)dt_inner atIndex:9];
        [enc setBuffer:ds4_gpu_tensor_buffer(conv_state) offset:ds4_gpu_tensor_offset(conv_state) atIndex:10];
        [enc setBuffer:ds4_gpu_tensor_buffer(conv_next) offset:ds4_gpu_tensor_offset(conv_next) atIndex:11];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_beta) offset:ds4_gpu_tensor_offset(raw_beta) atIndex:12];
        [enc setBytes:&keep_raw length:sizeof(keep_raw) atIndex:13];
        for (NSUInteger i = 0; i < 5; i++) {
            [enc setBuffer:ds4_gpu_tensor_buffer(keep_to[i]) offset:ds4_gpu_tensor_offset(keep_to[i]) atIndex:14 + i];
        }
        [enc setThreadgroupMemoryLength:264u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:recurrence];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(k) offset:ds4_gpu_tensor_offset(k) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(v) offset:ds4_gpu_tensor_offset(v) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_gate) offset:ds4_gpu_tensor_offset(raw_gate) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_beta) offset:ds4_gpu_tensor_offset(raw_beta) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(recurrent_state)
                offset:ds4_gpu_tensor_offset(recurrent_state) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(recurrent_next)
                offset:ds4_gpu_tensor_offset(recurrent_next) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (output_gate) {
            [enc setComputePipelineState:output];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(output_gate) offset:ds4_gpu_tensor_offset(output_gate) atIndex:2];
            [enc setBuffer:output_norm offset:(NSUInteger)norm_inner atIndex:3];
            if (out_half) {
                [enc setBuffer:ds4_gpu_tensor_buffer(out_half) offset:ds4_gpu_tensor_offset(out_half) atIndex:4];
            }
            [enc setThreadgroupMemoryLength:4u * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(n_tokens, n_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, label);
    }
}

/* layer: own: GLM-5.3's KDA layer over a verify window: the entry states left in their slots, the states after the rows written to the other slots, the rows' raw inputs kept */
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
        float                         norm_eps) {
    if (!output_gate || !kept) return 0;
    return glm53_kda_window_run(out, out_half, output_gate, conv_state, conv_next, recurrent_state, recurrent_next,
                                q, k, v, raw_gate, raw_beta, kept, model_map, model_size,
                                q_conv_offset, k_conv_offset, v_conv_offset, a_log_offset, dt_bias_offset,
                                output_norm_offset, n_heads, n_tokens, gate_lower_bound, norm_eps,
                                "GLM-5.3 KDA verify window");
}

/* layer: own: GLM-5.3's KDA keep: a window's first rows again from the entry states into the other slots, from the raw inputs it kept */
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
        float                         gate_lower_bound) {
    if (!kept) return 0;
    return glm53_kda_window_run(scratch, NULL, NULL, conv_state, conv_next, recurrent_state, recurrent_next,
                                kept->q, kept->k, kept->v, kept->raw_gate, kept->raw_beta, NULL,
                                model_map, model_size, q_conv_offset, k_conv_offset, v_conv_offset,
                                a_log_offset, dt_bias_offset, 0, n_heads, n_keep, gate_lower_bound, 0.0f,
                                "GLM-5.3 KDA verify window keep");
}

typedef struct {
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t slot;
    uint32_t bias_stride;
    float    scale;
} ds4_gpu_glm53_dfly_acorr_block_args;

/* layer: own: GLM-5.3 DFly2 attentive hidden correction gated intra-block latent read */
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
        float                 scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ctx_read || !q_abs || !block_latents || !gate_logits || !model_map ||
        n_head == 0 || kv_lora_dim == 0 || slot >= 16u || bias_stride <= slot ||
        !isfinite(scale) || scale <= 0.0f) {
        return 0;
    }
    const uint64_t n_keys = (uint64_t)slot + 1u;
    const uint64_t hd_bytes = (uint64_t)n_head * kv_lora_dim * sizeof(float);
    const uint64_t blk_bytes = n_keys * kv_lora_dim * sizeof(float);
    const uint64_t h_bytes = (uint64_t)n_head * sizeof(float);
    const uint64_t bias_bytes = (uint64_t)n_head * bias_stride * sizeof(float);
    if (gate_bias_offset > model_size || bias_bytes > model_size - gate_bias_offset ||
        rel_bias_offset > model_size || bias_bytes > model_size - rel_bias_offset ||
        sink_offset > model_size || h_bytes > model_size - sink_offset) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(ctx_read);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q_abs);
        id<MTLBuffer> blkbuf = ds4_gpu_tensor_buffer(block_latents);
        id<MTLBuffer> gbuf = ds4_gpu_tensor_buffer(gate_logits);
        if (!outbuf || !qbuf || !blkbuf || !gbuf ||
            ds4_gpu_tensor_bytes(ctx_read) < hd_bytes ||
            ds4_gpu_tensor_bytes(q_abs) < hd_bytes ||
            ds4_gpu_tensor_bytes(block_latents) < blk_bytes ||
            ds4_gpu_tensor_bytes(gate_logits) < h_bytes) {
            return 0;
        }
        uint64_t gb_inner = 0, rb_inner = 0, sk_inner = 0;
        id<MTLBuffer> gbbuf = ds4_gpu_wrap_model_exact_range(model_map, model_size, gate_bias_offset, bias_bytes, &gb_inner);
        id<MTLBuffer> rbbuf = ds4_gpu_wrap_model_exact_range(model_map, model_size, rel_bias_offset, bias_bytes, &rb_inner);
        id<MTLBuffer> skbuf = ds4_gpu_wrap_model_exact_range(model_map, model_size, sink_offset, h_bytes, &sk_inner);
        if (!gbbuf || !rbbuf || !skbuf) return 0;

        id<MTLComputePipelineState> pipeline = ds4_gpu_hot_pipeline(
                g_glm53_dfly_acorr_block_add_pipeline,
                "kernel_glm53_dfly_acorr_block_add");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const ds4_gpu_glm53_dfly_acorr_block_args args = {
            .n_head = n_head,
            .kv_lora_dim = kv_lora_dim,
            .slot = slot,
            .bias_stride = bias_stride,
            .scale = scale,
        };
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(ctx_read) atIndex:1];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q_abs) atIndex:2];
        [enc setBuffer:blkbuf offset:ds4_gpu_tensor_offset(block_latents) atIndex:3];
        [enc setBuffer:gbuf offset:ds4_gpu_tensor_offset(gate_logits) atIndex:4];
        [enc setBuffer:gbbuf offset:(NSUInteger)gb_inner atIndex:5];
        [enc setBuffer:rbbuf offset:(NSUInteger)rb_inner atIndex:6];
        [enc setBuffer:skbuf offset:(NSUInteger)sk_inner atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_head, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 DFly2 acorr block add");
    }
}

typedef struct {
    uint32_t count;
    float    limit;
    float    alpha;
    uint32_t pad0;
} ds4_gpu_glm53_swiglu_f16_args;

/* layer: faster than core: GLM-5.3 prefill FFN fuses SwiGLU with FP16 output rows so ffn_down NAX GEMM skips repack */
int ds4_gpu_glm53_swiglu_f16_tensor(
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *mid_half,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up,
        uint32_t              count,
        float                 limit,
        float                 alpha) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!mid || !mid_half || !gate || !up || count == 0u || !isfinite(limit) || !isfinite(alpha)) return 0;
    const uint64_t f32_bytes = (uint64_t)count * sizeof(float);
    const uint64_t f16_bytes = (uint64_t)count * sizeof(uint16_t);
    @autoreleasepool {
        id<MTLBuffer> mbuf = ds4_gpu_tensor_buffer(mid);
        id<MTLBuffer> hbuf = ds4_gpu_tensor_buffer(mid_half);
        id<MTLBuffer> gbuf = ds4_gpu_tensor_buffer(gate);
        id<MTLBuffer> ubuf = ds4_gpu_tensor_buffer(up);
        if (!mbuf || !hbuf || !gbuf || !ubuf ||
            ds4_gpu_tensor_bytes(mid) < f32_bytes ||
            ds4_gpu_tensor_bytes(mid_half) < f16_bytes ||
            ds4_gpu_tensor_bytes(gate) < f32_bytes ||
            ds4_gpu_tensor_bytes(up) < f32_bytes) {
            return 0;
        }
        const NSUInteger moff = ds4_gpu_tensor_offset(mid);
        const NSUInteger hoff = ds4_gpu_tensor_offset(mid_half);
        const NSUInteger goff = ds4_gpu_tensor_offset(gate);
        const NSUInteger uoff = ds4_gpu_tensor_offset(up);
        if ((hbuf == gbuf && hoff < goff + f32_bytes && goff < hoff + f16_bytes) ||
            (hbuf == ubuf && hoff < uoff + f32_bytes && uoff < hoff + f16_bytes) ||
            (hbuf == mbuf && hoff < moff + f32_bytes && moff < hoff + f16_bytes)) {
            return 0;
        }
        id<MTLComputePipelineState> pipeline = ds4_gpu_hot_pipeline(
                g_glm53_swiglu_f32_f16_pipeline,
                "kernel_glm53_swiglu_f32_f16");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const ds4_gpu_glm53_swiglu_f16_args args = {
            .count = count,
            .limit = limit,
            .alpha = alpha,
            .pad0 = 0u,
        };
        const NSUInteger n_vec = ((NSUInteger)count + 3u) / 4u;
        const NSUInteger nth = 256u;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:gbuf offset:goff atIndex:1];
        [enc setBuffer:ubuf offset:uoff atIndex:2];
        [enc setBuffer:mbuf offset:moff atIndex:3];
        [enc setBuffer:hbuf offset:hoff atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n_vec + nth - 1u) / nth, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 SwiGLU F32+F16");
    }
}

/* layer: faster than core: GLM-5.3 prefill folds routed + shared FFN add into bfloat/float HC expand4 in one pass */
int ds4_gpu_glm53_hc_expand_add_split_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t              n_embd,
        uint32_t              n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_hc || !block_out || !block_add || !residual_hc || !split || n_embd == 0u || n_hc != 4u) return 0;
    const bool sbf16 = ds4_gpu_tensor_is_stream_bf16(out_hc) != 0;
    if (sbf16 != (ds4_gpu_tensor_is_stream_bf16(residual_hc) != 0)) return 0;
    if (ds4_gpu_tensor_is_stream_bf16(block_out) || ds4_gpu_tensor_is_stream_bf16(block_add) ||
        ds4_gpu_tensor_is_stream_bf16(split)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> blockbuf = ds4_gpu_tensor_buffer(block_out);
        id<MTLBuffer> addbuf = ds4_gpu_tensor_buffer(block_add);
        id<MTLBuffer> resbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> splitbuf = ds4_gpu_tensor_buffer(split);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out_hc);
        const uint64_t ss = sbf16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t hc_row_bytes = (uint64_t)n_hc * n_embd * ss;
        const uint64_t out_tensor_bytes = ds4_gpu_tensor_bytes(out_hc);
        if (hc_row_bytes == 0u || out_tensor_bytes < hc_row_bytes || (out_tensor_bytes % hc_row_bytes) != 0u) {
            return 0;
        }
        const uint64_t n_tokens64 = out_tensor_bytes / hc_row_bytes;
        if (n_tokens64 == 0u || n_tokens64 > UINT32_MAX) return 0;

        const uint64_t block_values = (uint64_t)n_embd;
        const uint64_t hc_values = (uint64_t)n_hc * n_embd;
        const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
        if (n_tokens64 > UINT64_MAX / (block_values * sizeof(float)) ||
            n_tokens64 > UINT64_MAX / (hc_values * ss) ||
            n_tokens64 > UINT64_MAX / (mix_hc * sizeof(float))) {
            return 0;
        }
        const uint64_t block_bytes = n_tokens64 * block_values * sizeof(float);
        const uint64_t hc_bytes = n_tokens64 * hc_values * ss;
        const uint64_t split_bytes = n_tokens64 * mix_hc * sizeof(float);
        if (!blockbuf || !addbuf || !resbuf || !splitbuf || !outbuf ||
            ds4_gpu_tensor_bytes(block_out) < block_bytes ||
            ds4_gpu_tensor_bytes(block_add) < block_bytes ||
            ds4_gpu_tensor_bytes(residual_hc) < hc_bytes ||
            ds4_gpu_tensor_bytes(split) < split_bytes) {
            return 0;
        }

        ds4_gpu_hc_expand_args args = {
            .n_embd = n_embd,
            .n_hc = n_hc,
            .n_tokens = (int64_t)n_tokens64,
            .nb_block0 = sizeof(float),
            .nb_block1 = (uint64_t)n_embd * sizeof(float),
            .nb_add0 = sizeof(float),
            .nb_add1 = (uint64_t)n_embd * sizeof(float),
            .nb_res0 = ss,
            .nb_res1 = (uint64_t)n_embd * ss,
            .nb_res2 = (uint64_t)n_hc * n_embd * ss,
            .nb_post0 = sizeof(float),
            .nb_post1 = mix_hc * sizeof(float),
            .nb_comb0 = sizeof(float),
            .nb_comb1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb2 = mix_hc * sizeof(float),
            .nb0 = ss,
            .nb1 = (uint64_t)n_embd * ss,
            .nb2 = (uint64_t)n_hc * n_embd * ss,
            .has_add = 1,
        };
        id<MTLComputePipelineState> expand_pipeline = sbf16
            ? ds4_gpu_get_pipeline("kernel_core_hc_expand4_sbf16")
            : ds4_gpu_hot_pipeline(g_core_hc_expand4_pipeline, "kernel_core_hc_expand4");
        if (!expand_pipeline) return 0;
        const uint64_t ralign = sbf16 ? 7u : 15u;
        const bool vec4 = n_tokens64 >= 16u && (n_embd & 3u) == 0u &&
            ((ds4_gpu_tensor_offset(block_out) | ds4_gpu_tensor_offset(block_add)) & 15u) == 0u &&
            ((ds4_gpu_tensor_offset(residual_hc) | ds4_gpu_tensor_offset(out_hc)) & ralign) == 0u;
        if (vec4) args.has_add |= 2;
        const uint64_t n_elem = (uint64_t)n_embd * n_tokens64;
        const NSUInteger nth = vec4 ? 256u : MIN((NSUInteger)256, MAX((NSUInteger)1, (NSUInteger)n_elem));
        const MTLSize grid = vec4
            ? MTLSizeMake(((NSUInteger)(n_embd >> 2) + 255u) / 256u, (NSUInteger)n_tokens64, 1)
            : MTLSizeMake(((NSUInteger)n_elem + nth - 1u) / nth, 1, 1);

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!sbf16) {
            expand_pipeline = ds4_gpu_store_bf16_pipeline(expand_pipeline, "kernel_core_hc_expand4_rbf16");
        }
        [enc setComputePipelineState:expand_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:blockbuf offset:ds4_gpu_tensor_offset(block_out) atIndex:1];
        [enc setBuffer:resbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:2];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) + (NSUInteger)n_hc * sizeof(float) atIndex:3];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) + (NSUInteger)(2u * n_hc) * sizeof(float) atIndex:4];
        [enc setBuffer:addbuf offset:ds4_gpu_tensor_offset(block_add) atIndex:5];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out_hc) atIndex:6];
        [enc dispatchThreadgroups:grid
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 HC expand add split");
    }
}

/* layer: own: GLM-5.3 Wave 10 runtime rollback switch */
static bool glm53_metal_w10_enabled(void) {
    const char *env = getenv("DS4_GLM53_W10");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

typedef struct {
    uint32_t n_embd;
    uint32_t rows;
    uint32_t ntgs;
    uint32_t has_expand;
    uint32_t has_add;
    uint32_t sinkhorn_iters;
    float eps;
    float hc_eps;
    float norm_eps;
    uint32_t split_in_stride;
    uint32_t split_out_stride;
} ds4_gpu_glm53_hc_expand_pre_bf16_args;

/* layer: faster than core: GLM-5.3 96-TG BF16 HC expand+pre saturates 80-core GPU and reuses BF16 weights across rows at 0-ULP */
int ds4_gpu_glm53_hc_expand_pre_bf16_tensor(
        ds4_gpu_tensor       *x,
        ds4_gpu_tensor       *collapsed,
        ds4_gpu_tensor       *normed,
        ds4_gpu_tensor       *split,
        ds4_gpu_tensor       *mix,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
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
        float                 norm_eps) {
    if (!glm53_metal_w10_enabled()) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t n = n_hc * n_embd, groups = n / 1024u;
    if (!split_in) split_in = split;
    if (n_hc != 4u || n_embd == 0u || (n_embd % 1024u) != 0u || n_embd > 8192u || groups > 32u ||
        rows == 0u || rows > 16u ||
        !x || !collapsed || !normed || !split || !mix ||
        (block_out != NULL) != (residual_prev != NULL) ||
        (block_add != NULL && block_out == NULL) ||
        !core_gpu_tensor_has(x, (uint64_t)rows * n, sizeof(float)) ||
        !core_gpu_tensor_has(collapsed, (uint64_t)rows * n_embd, sizeof(float)) ||
        !core_gpu_tensor_has(normed, (uint64_t)rows * n_embd, sizeof(float)) ||
        !core_gpu_tensor_has(split, (uint64_t)rows * 24u, sizeof(float)) ||
        !core_gpu_tensor_has(split_in, (uint64_t)rows * 24u, sizeof(float)) ||
        !core_gpu_tensor_has(mix, (uint64_t)rows * 24u, sizeof(float)) ||
        (block_out && (!core_gpu_tensor_has(block_out, (uint64_t)rows * n_embd, sizeof(float)) ||
                       !core_gpu_tensor_has(residual_prev, (uint64_t)rows * n, sizeof(float)))) ||
        (block_add && !core_gpu_tensor_has(block_add, (uint64_t)rows * n_embd, sizeof(float))) ||
        (ds4_gpu_tensor_offset(x) % 16u) != 0u ||
        (ds4_gpu_tensor_offset(split) % 16u) != 0u ||
        (ds4_gpu_tensor_offset(collapsed) % 16u) != 0u ||
        (ds4_gpu_tensor_offset(normed) % 16u) != 0u ||
        (mix_weight_offset % 16u) != 0u ||
        (scale_offset % 4u) != 0u || (base_offset % 16u) != 0u ||
        (norm_weight_offset % 16u) != 0u) {
        return 0;
    }

    @autoreleasepool {
        uint64_t w_inner = 0, sc_inner = 0, base_inner = 0, nw_inner = 0;
        id<MTLBuffer> wbuf = core_gpu_weight_buffer(model_map, model_size, mix_weight_offset,
                                                     (uint64_t)n * 24u * sizeof(uint16_t),
                                                     &w_inner, "GLM-5.3 BF16 HC mix matrix");
        id<MTLBuffer> scbuf = core_gpu_weight_buffer(model_map, model_size, scale_offset,
                                                      3u * sizeof(float), &sc_inner, "GLM-5.3 HC scale");
        id<MTLBuffer> basebuf = core_gpu_weight_buffer(model_map, model_size, base_offset,
                                                        24u * sizeof(float), &base_inner, "GLM-5.3 HC base");
        id<MTLBuffer> nwbuf = core_gpu_weight_buffer(model_map, model_size, norm_weight_offset,
                                                      (uint64_t)n_embd * sizeof(float), &nw_inner,
                                                      "GLM-5.3 HC norm weight");
        id<MTLComputePipelineState> p1 = ds4_gpu_hot_pipeline(
                g_glm53_hc_expand_pre_bf16_p1_pipeline, "kernel_glm53_hc_expand_pre_bf16_p1");
        id<MTLComputePipelineState> p2 = ds4_gpu_hot_pipeline(
                g_glm53_hc_expand_pre_bf16_p2_pipeline, "kernel_glm53_hc_expand_pre_bf16_p2");
        if (!wbuf || !scbuf || !basebuf || !nwbuf || !p1 || !p2) return 0;
        if (p1.maxTotalThreadsPerThreadgroup < 128u || p2.maxTotalThreadsPerThreadgroup < 1024u) return 0;
        const NSUInteger part_bytes = 16u * 32u * 32u * sizeof(float);
        if (!ds4_gpu_ensure_scratch_buffer(&g_glm53_hc_partials_buf, &g_glm53_hc_partials_bytes,
                                           part_bytes, "ds4_glm53_hc_partials")) {
            return 0;
        }
        const ds4_gpu_glm53_hc_expand_pre_bf16_args args = {
            .n_embd = n_embd,
            .rows = rows,
            .ntgs = groups,
            .has_expand = block_out != NULL ? 1u : 0u,
            .has_add = block_add != NULL ? 1u : 0u,
            .sinkhorn_iters = sinkhorn_iters,
            .eps = eps,
            .hc_eps = hc_eps,
            .norm_eps = norm_eps,
            .split_in_stride = 24u,
            .split_out_stride = 24u,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        const NSUInteger xoff = ds4_gpu_tensor_offset(x);
        [enc setComputePipelineState:p1];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)w_inner atIndex:1];
        [enc setBuffer:xbuf offset:xoff atIndex:2];
        [enc setBuffer:(block_out ? ds4_gpu_tensor_buffer(block_out) : xbuf)
                offset:(block_out ? ds4_gpu_tensor_offset(block_out) : xoff) atIndex:3];
        [enc setBuffer:(block_add ? ds4_gpu_tensor_buffer(block_add) : xbuf)
                offset:(block_add ? ds4_gpu_tensor_offset(block_add) : xoff) atIndex:4];
        [enc setBuffer:(residual_prev ? ds4_gpu_tensor_buffer(residual_prev) : xbuf)
                offset:(residual_prev ? ds4_gpu_tensor_offset(residual_prev) : xoff) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(split_in) offset:ds4_gpu_tensor_offset(split_in) atIndex:6];
        [enc setBuffer:g_glm53_hc_partials_buf offset:0 atIndex:7];
        [enc setThreadgroupMemoryLength:(1024u + 32u) * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 6u, rows)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc setComputePipelineState:p2];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:scbuf offset:(NSUInteger)sc_inner atIndex:1];
        [enc setBuffer:basebuf offset:(NSUInteger)base_inner atIndex:2];
        [enc setBuffer:nwbuf offset:(NSUInteger)nw_inner atIndex:3];
        [enc setBuffer:xbuf offset:xoff atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(split) offset:ds4_gpu_tensor_offset(split) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(mix) offset:ds4_gpu_tensor_offset(mix) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(collapsed) offset:ds4_gpu_tensor_offset(collapsed) atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(normed) offset:ds4_gpu_tensor_offset(normed) atIndex:8];
        [enc setBuffer:g_glm53_hc_partials_buf offset:0 atIndex:9];
        [enc setThreadgroupMemoryLength:(32u + 32u + 4u + MAX(32u * 32u, (NSUInteger)n_embd)) * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1024u, 1u, 1u)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 96-TG HC expand+pre");
    }
}

/* layer: faster than core: GLM-5.3 0-ULP grouped Q4_K MoE for verify and DFly2 with nr2 pair and nr4 down tiling */
int ds4_gpu_glm53_moe_q4k_grouped_exact_tensor(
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
        uint32_t              in_dim,
        uint32_t              mid_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_total_expert,
        uint32_t              n_expert,
        float                 swiglu_clamp,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens,
        uint32_t              mid_token_stride) {
    if (!glm53_metal_w10_enabled()) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_ssd_streaming_mode || g_tape_rec || ds4_gpu_tp_expert_slots_on() ||
        ds4_gpu_store_bf16_wanted()) {
        return 0;
    }
    if (!out || !mid || !model_map || !selected || !weights || !x ||
        gate_type != DS4_METAL_TENSOR_Q4_K ||
        up_type != DS4_METAL_TENSOR_Q4_K ||
        down_type != DS4_METAL_TENSOR_Q4_K ||
        in_dim == 0u || (in_dim % 1024u) != 0u ||
        mid_dim == 0u || (mid_dim % 1024u) != 0u ||
        out_dim == 0u || (out_dim % 4u) != 0u ||
        n_tokens < 2u || n_tokens > 16u ||
        n_expert == 0u || (uint64_t)n_tokens * n_expert > 256u ||
        n_total_expert == 0u || n_total_expert > 1024u ||
        mid_token_stride < n_expert * mid_dim ||
        !isfinite(swiglu_clamp) || swiglu_clamp < 0.0f) {
        return 0;
    }
    const uint64_t pairs = (uint64_t)n_tokens * n_expert;
    if (!core_gpu_tensor_has(x, (uint64_t)n_tokens * in_dim, sizeof(float)) ||
        !core_gpu_tensor_has(out, (uint64_t)n_tokens * out_dim, sizeof(float)) ||
        !core_gpu_tensor_has(selected, pairs, sizeof(int32_t)) ||
        !core_gpu_tensor_has(weights, pairs, sizeof(float)) ||
        !core_gpu_tensor_has(mid, (uint64_t)(n_tokens - 1u) * mid_token_stride + (uint64_t)n_expert * mid_dim,
                             sizeof(float))) {
        return 0;
    }

    uint32_t first_expert = 0u, owned_count = n_total_expert;
    const bool explicit_window = g_core_moe_expert_count != 0u &&
        g_core_moe_expert_first + g_core_moe_expert_count <= n_total_expert &&
        (g_core_moe_expert_first != 0u || g_core_moe_expert_count < n_total_expert);
    if (explicit_window) {
        first_expert = g_core_moe_expert_first;
        owned_count = g_core_moe_expert_count;
    } else {
        ds4_gpu_tp_expert_range(n_total_expert, &first_expert, &owned_count);
    }
    if (owned_count == 0u) return 0;

    const uint64_t gate_bytes = (uint64_t)owned_count * gate_expert_bytes;
    const uint64_t up_bytes = (uint64_t)owned_count * up_expert_bytes;
    const uint64_t down_bytes = (uint64_t)owned_count * down_expert_bytes;
    const uint64_t gate_off = gate_offset + (uint64_t)first_expert * gate_expert_bytes;
    const uint64_t up_off = up_offset + (uint64_t)first_expert * up_expert_bytes;
    const uint64_t down_off = down_offset + (uint64_t)first_expert * down_expert_bytes;
    if (gate_off > model_size || gate_bytes > model_size - gate_off ||
        up_off > model_size || up_bytes > model_size - up_off ||
        down_off > model_size || down_bytes > model_size - down_off) {
        return 0;
    }

    @autoreleasepool {
        id<MTLComputePipelineState> grp_pipe = g_core_moe_few_group_pipeline;
        id<MTLComputePipelineState> pair_pipe = ds4_gpu_hot_pipeline(
                g_glm53_moe_q4k_pair_grouped_nr2_pipeline, "kernel_glm53_moe_q4k_pair_grouped_nr2");
        id<MTLComputePipelineState> down_pipe = ds4_gpu_hot_pipeline(
                g_glm53_moe_q4k_down_grouped_nr4_pipeline, "kernel_glm53_moe_q4k_down_grouped_nr4");
        id<MTLComputePipelineState> sum_pipe = g_core_moe_f32_slot_sum_pipeline;
        if (!grp_pipe || !pair_pipe || !down_pipe || !sum_pipe) return 0;

        uint64_t gate_inner = 0, up_inner = 0, down_inner = 0;
        id<MTLBuffer> gatebuf = ds4_gpu_wrap_model_range(model_map, model_size, gate_off, gate_bytes, &gate_inner);
        id<MTLBuffer> upbuf = ds4_gpu_wrap_model_range(model_map, model_size, up_off, up_bytes, &up_inner);
        id<MTLBuffer> downbuf = ds4_gpu_wrap_model_range(model_map, model_size, down_off, down_bytes, &down_inner);
        if (!gatebuf || !upbuf || !downbuf) return 0;

        const NSUInteger grp_bytes = 32u + 256u * 24u;
        const uint64_t part_bytes = pairs * out_dim * sizeof(float);
        if (!ds4_gpu_ensure_scratch_buffer(&g_glm53_moe_group_buf, &g_glm53_moe_group_bytes,
                                           grp_bytes, "ds4_glm53_moe_group") ||
            !ds4_gpu_ensure_scratch_buffer(&g_glm53_moe_part_buf, &g_glm53_moe_part_bytes,
                                           (NSUInteger)part_bytes, "ds4_glm53_moe_part")) {
            return 0;
        }

        ds4_gpu_core_moe_pair_args args = {
            .tp_rank = explicit_window ? 0 : g_tp_split_rank,
            .tp_world = explicit_window ? 2 : g_tp_split_world,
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
            .exact_row_bytes = 0,
        };
        if (explicit_window) {
            args.tp_own_first = (int32_t)first_expert;
            args.tp_own_count = (int32_t)owned_count;
        } else {
            ds4_gpu_tp_own_fill(n_total_expert, &args.tp_own_first, &args.tp_own_count);
        }

        const uint32_t pair_x_groups = (mid_dim + 3u) / 4u;
        const uint32_t down_x_groups = (out_dim + 7u) / 8u;
        const struct {
            uint32_t n_tokens, n_expert_used, n_total_expert, pair_x_groups, down_x_groups;
            int32_t tp_rank, tp_world, tp_expert_base, tp_own_first, tp_own_count;
        } gargs = {
            n_tokens, n_expert, n_total_expert, pair_x_groups, down_x_groups,
            args.tp_rank, args.tp_world, args.tp_expert_base, args.tp_own_first, args.tp_own_count,
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:grp_pipe];
        [enc setBytes:&gargs length:sizeof(gargs) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:1];
        [enc setBuffer:g_glm53_moe_group_buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc setComputePipelineState:pair_pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:gatebuf offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:upbuf offset:(NSUInteger)up_inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:g_glm53_moe_group_buf offset:0 atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:ds4_gpu_tensor_offset(weights) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(mid) offset:ds4_gpu_tensor_offset(mid) atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:g_glm53_moe_group_buf
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc setComputePipelineState:down_pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:downbuf offset:(NSUInteger)down_inner atIndex:1];
        [enc setBuffer:g_glm53_moe_group_buf offset:0 atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(mid) offset:ds4_gpu_tensor_offset(mid) atIndex:3];
        [enc setBuffer:g_glm53_moe_part_buf offset:0 atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:g_glm53_moe_group_buf
                               indirectBufferOffset:16
                              threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        if (enc.dispatchType == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        const ds4_gpu_moe_exact_slots_args sargs = {
            n_tokens, n_expert, out_dim, n_total_expert,
            args.tp_rank, args.tp_world, args.tp_own_first, args.tp_own_count, 0u, 0u,
        };
        [enc setComputePipelineState:sum_pipe];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:0];
        [enc setBuffer:g_glm53_moe_part_buf offset:0 atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setBuffer:g_glm53_moe_part_buf offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((out_dim + 255u) / 256u, n_tokens, 1u)
             threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 0-ULP grouped Q4_K MoE");
    }
}

typedef struct {
    uint32_t at;
    uint32_t n;
    uint32_t sel_width;
    uint32_t ac_src_layer;
    uint32_t src_row[3];
    uint32_t picked[3];
} ds4_gpu_glm53_dfly_keys_args;

/* layer: own: GLM-5.3 DFly2 3-layer sparse key + causal tail + ac_sel builder without blit encoders */
int ds4_gpu_glm53_dfly_build_indexed_keys_tensor(
        ds4_gpu_tensor *const       *keys,
        ds4_gpu_tensor              *ac_sel,
        const ds4_gpu_tensor *const *sel,
        uint32_t                     at,
        uint32_t                     n,
        uint32_t                     sel_width,
        uint32_t                     ac_src_layer,
        const uint32_t               src_row[3],
        const uint32_t               picked[3]) {
    if (!glm53_metal_w10_enabled()) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!keys || !ac_sel || !sel || !src_row || !picked ||
        n == 0u || n > 16u || sel_width == 0u || ac_src_layer >= 3u) {
        return 0;
    }
    uint32_t max_kw = 0u;
    for (uint32_t i = 0u; i < 3u; i++) {
        if (!keys[i] || !sel[i] || picked[i] == 0u || picked[i] > sel_width) return 0;
        const uint32_t kw = picked[i] + n;
        if (!core_gpu_tensor_has(sel[i], ((uint64_t)src_row[i] + 1u) * sel_width, sizeof(uint32_t)) ||
            !core_gpu_tensor_has(keys[i], (uint64_t)n * kw, sizeof(uint32_t))) {
            return 0;
        }
        if (kw > max_kw) max_kw = kw;
    }
    if (!core_gpu_tensor_has(ac_sel, picked[ac_src_layer], sizeof(uint32_t))) return 0;

    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_hot_pipeline(
                g_glm53_dfly_build_indexed_keys_pipeline, "kernel_glm53_dfly_build_indexed_keys");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        const ds4_gpu_glm53_dfly_keys_args args = {
            .at = at,
            .n = n,
            .sel_width = sel_width,
            .ac_src_layer = ac_src_layer,
            .src_row = { src_row[0], src_row[1], src_row[2] },
            .picked = { picked[0], picked[1], picked[2] },
        };
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        for (uint32_t i = 0u; i < 3u; i++) {
            [enc setBuffer:ds4_gpu_tensor_buffer(sel[i]) offset:ds4_gpu_tensor_offset(sel[i]) atIndex:1u + i];
        }
        for (uint32_t i = 0u; i < 3u; i++) {
            [enc setBuffer:ds4_gpu_tensor_buffer(keys[i]) offset:ds4_gpu_tensor_offset(keys[i]) atIndex:4u + i];
        }
        [enc setBuffer:ds4_gpu_tensor_buffer(ac_sel) offset:ds4_gpu_tensor_offset(ac_sel) atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake((max_kw + 255u) / 256u, n, 3u)
             threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 DFly2 build indexed keys");
    }
}
