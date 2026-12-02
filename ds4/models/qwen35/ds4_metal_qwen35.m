static ds4_core_rope_override g_qwen35_rope = { .mscale = 1.0f };

void ds4_gpu_qwen35_set_rope(const float *freq, uint32_t n_pairs, float mscale) {
    core_rope_override_set(&g_qwen35_rope, freq, n_pairs, mscale);
}

typedef struct {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t conv_width;
    float norm_eps;
} qwen35_gpu_gdn_args;

typedef struct {
    uint32_t width;
    uint32_t rows;
    float eps;
} qwen35_gpu_rms_args;

typedef struct {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_cap;
    uint32_t n_heads;
    uint32_t head_dim;
} qwen35_gpu_kv_store_args;

typedef struct {
    uint32_t cache_len;
    uint32_t score_len;
    uint32_t cache_cap;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    float scale;
} qwen35_gpu_score_args;

typedef struct {
    uint32_t pos0;
    uint32_t rows;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    float rope_mscale;
    float eps;
    float rope_freq[32];
} qwen35_gpu_attention_prepare_args;

int ds4_gpu_qwen35_rms_norm_1p(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              width,
        uint32_t              rows,
        float                 eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t elements = 0, weight_bytes = 0;
    if (width == 0 || rows == 0 || eps <= 0.0f ||
        !core_gpu_mul_u64(width, rows, &elements) ||
        !core_gpu_mul_u64(width, sizeof(float), &weight_bytes) ||
        !core_gpu_tensor_has(x, elements, sizeof(float)) ||
        !core_gpu_tensor_has(out, elements, sizeof(float))) {
        fprintf(stderr, "ds4: Qwen3.5 RMSNorm received invalid buffers\n");
        return 0;
    }

    @autoreleasepool {
        uint64_t weight_inner = 0;
        id<MTLBuffer> weight = core_gpu_weight_buffer(
            model_map, model_size, weight_offset, weight_bytes,
            &weight_inner, "Qwen3.5 RMSNorm");
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_rms_norm_1p");
        if (!weight || !pipeline) return 0;

        qwen35_gpu_rms_args args = {
            .width = width,
            .rows = rows,
            .eps = eps,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x)
                offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:weight offset:(NSUInteger)weight_inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setThreadgroupMemoryLength:8u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned,
                                              "Qwen3.5 RMSNorm");
    }
}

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
        float                 norm_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t projection = 0, conv_dim = 0, activation_elements = 0;
    uint64_t qkv_elements = 0, scalar_elements = 0;
    uint64_t conv_state_elements = 0, recurrent_state_elements = 0;
    if (n_tokens == 0 || n_heads != 16u || head_dim != 128u ||
        conv_width != 4u || norm_eps <= 0.0f ||
        !core_gpu_mul_u64(n_heads, head_dim, &projection) ||
        !core_gpu_mul_u64(3u, projection, &conv_dim) ||
        !core_gpu_mul_u64(n_tokens, projection, &activation_elements) ||
        !core_gpu_mul_u64(n_tokens, conv_dim, &qkv_elements) ||
        !core_gpu_mul_u64(n_tokens, n_heads, &scalar_elements) ||
        !core_gpu_mul_u64(conv_width - 1u, conv_dim,
                           &conv_state_elements) ||
        !core_gpu_mul_u64(projection, head_dim,
                           &recurrent_state_elements) ||
        !core_gpu_tensor_has(prepared_qkv, qkv_elements, sizeof(float)) ||
        !core_gpu_tensor_has(raw_qkv, qkv_elements, sizeof(float)) ||
        !core_gpu_tensor_has(z, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(a, scalar_elements, sizeof(float)) ||
        !core_gpu_tensor_has(b, scalar_elements, sizeof(float)) ||
        !core_gpu_tensor_has(out, activation_elements, sizeof(float)) ||
        !core_gpu_tensor_has(conv_state, conv_state_elements,
                              sizeof(float)) ||
        !core_gpu_tensor_has(recurrent_state, recurrent_state_elements,
                              sizeof(float))) {
        fprintf(stderr, "ds4: Qwen3.5 GDN received invalid buffers\n");
        return 0;
    }

    uint64_t conv_weight_bytes = 0;
    if (!core_gpu_mul_u64((uint64_t)conv_width, conv_dim,
                           &conv_weight_bytes) ||
        !core_gpu_mul_u64(conv_weight_bytes, sizeof(float),
                           &conv_weight_bytes)) {
        return 0;
    }
    const uint64_t head_bytes = (uint64_t)n_heads * sizeof(float);
    const uint64_t norm_bytes = (uint64_t)head_dim * sizeof(float);

    @autoreleasepool {
        uint64_t conv_inner = 0, a_inner = 0, dt_inner = 0, norm_inner = 0;
        id<MTLBuffer> conv_weight = core_gpu_weight_buffer(
            model_map, model_size, conv_weight_offset, conv_weight_bytes,
            &conv_inner, "Qwen3.5 GDN convolution");
        id<MTLBuffer> a_log = core_gpu_weight_buffer(
            model_map, model_size, a_log_offset, head_bytes,
            &a_inner, "Qwen3.5 GDN A_log");
        id<MTLBuffer> dt_bias = core_gpu_weight_buffer(
            model_map, model_size, dt_bias_offset, head_bytes,
            &dt_inner, "Qwen3.5 GDN dt bias");
        id<MTLBuffer> norm_weight = core_gpu_weight_buffer(
            model_map, model_size, norm_weight_offset, norm_bytes,
            &norm_inner, "Qwen3.5 GDN output norm");
        id<MTLComputePipelineState> prep_pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_gdn_prepare");
        id<MTLComputePipelineState> conv_state_pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_gdn_conv_state_update");
        id<MTLComputePipelineState> recurrence_pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_gdn_recurrence_output");
        id<MTLComputePipelineState> norm_gate_pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_gdn_norm_gate");
        if (!conv_weight || !a_log || !dt_bias || !norm_weight ||
            !prep_pipeline || !conv_state_pipeline || !recurrence_pipeline ||
            !norm_gate_pipeline) {
            return 0;
        }

        qwen35_gpu_gdn_args args = {
            .n_tokens = n_tokens,
            .n_heads = n_heads,
            .head_dim = head_dim,
            .conv_width = conv_width,
            .norm_eps = norm_eps,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;

        [enc setComputePipelineState:prep_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_qkv)
                offset:ds4_gpu_tensor_offset(raw_qkv) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(prepared_qkv)
                offset:ds4_gpu_tensor_offset(prepared_qkv) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(a)
                offset:ds4_gpu_tensor_offset(a) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(b)
                offset:ds4_gpu_tensor_offset(b) atIndex:4];
        [enc setBuffer:conv_weight offset:(NSUInteger)conv_inner atIndex:5];
        [enc setBuffer:a_log offset:(NSUInteger)a_inner atIndex:6];
        [enc setBuffer:dt_bias offset:(NSUInteger)dt_inner atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(conv_state)
                offset:ds4_gpu_tensor_offset(conv_state) atIndex:8];
        [enc setThreadgroupMemoryLength:(2u * head_dim + 8u) * sizeof(float)
                                atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, n_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];

        [enc setComputePipelineState:conv_state_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_qkv)
                offset:ds4_gpu_tensor_offset(raw_qkv) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(conv_state)
                offset:ds4_gpu_tensor_offset(conv_state) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:recurrence_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(prepared_qkv)
                offset:ds4_gpu_tensor_offset(prepared_qkv) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(a)
                offset:ds4_gpu_tensor_offset(a) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(b)
                offset:ds4_gpu_tensor_offset(b) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(recurrent_state)
                offset:ds4_gpu_tensor_offset(recurrent_state) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(head_dim / 4u, n_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:norm_gate_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(z)
                offset:ds4_gpu_tensor_offset(z) atIndex:2];
        [enc setBuffer:norm_weight offset:(NSUInteger)norm_inner atIndex:3];
        [enc setThreadgroupMemoryLength:4u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, n_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];

        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Qwen3.5 GDN");
    }
}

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
        float                 rope_theta) {
    const uint32_t QWEN35_Q_HEADS = q_heads, QWEN35_KV_HEADS = kv_heads;
    const uint32_t QWEN35_HEAD_DIM = head_dim, QWEN35_ROPE_DIM = rope_dim;
    if (head_dim > 1024u) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t q_elements =
        (uint64_t)rows * QWEN35_Q_HEADS * QWEN35_HEAD_DIM;
    const uint64_t k_elements =
        (uint64_t)rows * QWEN35_KV_HEADS * QWEN35_HEAD_DIM;
    const uint64_t qg_elements = q_elements * 2u;
    if (!query || !gate || !key || !q_gate || !model_map || rows == 0 ||
        norm_eps <= 0.0f || rope_theta <= 0.0f ||
        !core_gpu_tensor_has(query, q_elements, sizeof(float)) ||
        !core_gpu_tensor_has(gate, q_elements, sizeof(float)) ||
        !core_gpu_tensor_has(key, k_elements, sizeof(float)) ||
        !core_gpu_tensor_has(q_gate, qg_elements, sizeof(float))) {
        fprintf(stderr,
                "ds4: Qwen3.5 attention preparation received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        uint64_t q_norm_inner = 0, k_norm_inner = 0;
        id<MTLBuffer> q_norm = core_gpu_weight_buffer(
            model_map, model_size, q_norm_offset,
            QWEN35_HEAD_DIM * sizeof(float), &q_norm_inner,
            "Qwen3.5 query norm");
        id<MTLBuffer> k_norm = core_gpu_weight_buffer(
            model_map, model_size, k_norm_offset,
            QWEN35_HEAD_DIM * sizeof(float), &k_norm_inner,
            "Qwen3.5 key norm");
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_attention_prepare");
        if (!q_norm || !k_norm || !pipeline) return 0;
        qwen35_gpu_attention_prepare_args args = {
            .pos0 = pos0,
            .rows = rows,
            .q_heads = QWEN35_Q_HEADS,
            .kv_heads = QWEN35_KV_HEADS,
            .head_dim = QWEN35_HEAD_DIM,
            .rope_dim = QWEN35_ROPE_DIM,
            .rope_mscale = 1.0f,
            .eps = norm_eps,
        };
        core_rope_override_fill(&g_qwen35_rope, args.rope_freq, &args.rope_mscale,
                         QWEN35_ROPE_DIM, rope_theta);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q_gate)
                offset:ds4_gpu_tensor_offset(q_gate) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(key)
                offset:ds4_gpu_tensor_offset(key) atIndex:2];
        [enc setBuffer:q_norm offset:(NSUInteger)q_norm_inner atIndex:3];
        [enc setBuffer:k_norm offset:(NSUInteger)k_norm_inner atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(query)
                offset:ds4_gpu_tensor_offset(query) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate)
                offset:ds4_gpu_tensor_offset(gate) atIndex:6];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, QWEN35_Q_HEADS, 1)
            threadsPerThreadgroup:MTLSizeMake(QWEN35_HEAD_DIM, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(
            cb, owned, "Qwen3.5 attention prepare");
    }
}

int ds4_gpu_qwen35_sigmoid_gate(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *attention,
        const ds4_gpu_tensor *gate,
        uint64_t              elements) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !attention || !gate || elements == 0 ||
        !core_gpu_tensor_has(out, elements, sizeof(float)) ||
        !core_gpu_tensor_has(attention, elements, sizeof(float)) ||
        !core_gpu_tensor_has(gate, elements, sizeof(float))) {
        fprintf(stderr, "ds4: Qwen3.5 attention gate received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_sigmoid_gate");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:ds4_gpu_tensor_buffer(attention)
                offset:ds4_gpu_tensor_offset(attention) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate)
                offset:ds4_gpu_tensor_offset(gate) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)elements, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(
            cb, owned, "Qwen3.5 attention sigmoid gate");
    }
}

int ds4_gpu_qwen35_store_kv(
        ds4_gpu_tensor       *key_cache_f16,
        ds4_gpu_tensor       *value_cache_f16,
        const ds4_gpu_tensor *key,
        const ds4_gpu_tensor *value,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              n_heads,
        uint32_t              head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t row_width = 0, input_elements = 0, cache_elements = 0;
    if (n_tokens == 0 || cache_cap == 0 || n_heads == 0 || head_dim == 0 ||
        pos0 > cache_cap || n_tokens > cache_cap - pos0 ||
        !core_gpu_mul_u64(n_heads, head_dim, &row_width) ||
        !core_gpu_mul_u64(n_tokens, row_width, &input_elements) ||
        !core_gpu_mul_u64(cache_cap, row_width, &cache_elements) ||
        !core_gpu_tensor_has(key, input_elements, sizeof(float)) ||
        !core_gpu_tensor_has(value, input_elements, sizeof(float)) ||
        !core_gpu_tensor_has(key_cache_f16, cache_elements,
                              sizeof(uint16_t)) ||
        !core_gpu_tensor_has(value_cache_f16, cache_elements,
                              sizeof(uint16_t)) ||
        input_elements > UINT32_MAX) {
        fprintf(stderr, "ds4: Qwen3.5 KV store received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_store_kv_f16");
        if (!pipeline) return 0;
        qwen35_gpu_kv_store_args args = {
            .pos0 = pos0,
            .n_tokens = n_tokens,
            .cache_cap = cache_cap,
            .n_heads = n_heads,
            .head_dim = head_dim,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(key)
                offset:ds4_gpu_tensor_offset(key) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(value)
                offset:ds4_gpu_tensor_offset(value) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(key_cache_f16)
                offset:ds4_gpu_tensor_offset(key_cache_f16) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(value_cache_f16)
                offset:ds4_gpu_tensor_offset(value_cache_f16) atIndex:4];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)input_elements, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned,
                                              "Qwen3.5 KV store");
    }
}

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
        uint32_t              head_dim) {
    if (head_dim != 256u || q_heads == 0u || kv_heads == 0u ||
        (q_heads % kv_heads) != 0u) {
        fprintf(stderr, "ds4: qwen35 fused attention needs head_dim=256 "
                "(got %u) and kv_heads|q_heads (got %u/%u)\n",
                head_dim, q_heads, kv_heads);
        return 0;
    }
    const uint32_t QWEN35_Q_HEADS_VAL = q_heads, QWEN35_HEAD_DIM_VAL = head_dim;
    static int qw_ablate = -1;
    if (qw_ablate < 0) {
        const char *e = getenv("DS4_QWEN35_ABLATE_ATTN");
        qw_ablate = e ? atoi(e) : 0;
    }
    if (qw_ablate) {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLBuffer> ob = ds4_gpu_tensor_buffer(out);
        ds4_gpu_close_batch_encoder();
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (!bl) return 0;
        [bl fillBuffer:ob range:NSMakeRange(ds4_gpu_tensor_offset(out),
            (NSUInteger)n_tokens * QWEN35_Q_HEADS_VAL * QWEN35_HEAD_DIM_VAL * 4u)
                 value:0];
        [bl endEncoding];
        return 1;
    }
    enum {
        QWEN35_FLASH_QUERIES = 8,
        QWEN35_FLASH_KEYS = 64,
    };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    static int qwen_nsg_env = -1;
    if (qwen_nsg_env < 0) {
        const char *e = getenv("DS4_QWEN35_ATTN_NSG");
        qwen_nsg_env = e ? atoi(e) : 0;
    }
    const int32_t qwen_nsg = qwen_nsg_env == 8 ? 8 : 4;
    const uint32_t padded_cache_len =
        (cache_len + QWEN35_FLASH_KEYS - 1u) &
        ~(QWEN35_FLASH_KEYS - 1u);
    uint64_t query_elements = 0, cache_elements = 0;
    if (!out || !q || !key_cache_f16 || !value_cache_f16 ||
        n_tokens == 0 || cache_len == 0 || cache_cap == 0 ||
        pos0 > cache_len || n_tokens != cache_len - pos0 ||
        padded_cache_len > cache_cap ||
        !core_gpu_mul_u64(n_tokens,
            q_heads * head_dim, &query_elements) ||
        !core_gpu_mul_u64(cache_cap,
            kv_heads * head_dim, &cache_elements) ||
        !core_gpu_tensor_has(q, query_elements, sizeof(float)) ||
        !core_gpu_tensor_has(out, query_elements, sizeof(float)) ||
        !core_gpu_tensor_has(key_cache_f16, cache_elements,
                              sizeof(uint16_t)) ||
        !core_gpu_tensor_has(value_cache_f16, cache_elements,
                              sizeof(uint16_t))) {
        fprintf(stderr, "ds4: Qwen3.5 attention received invalid buffers\n");
        return 0;
    }

    @autoreleasepool {
        static int qwen_fused_env = -1;
        if (qwen_fused_env < 0) {
            const char *e = getenv("DS4_QWEN35_ATTN_FUSED");
            qwen_fused_env = e ? atoi(e) : 1;
        }
        if (qwen_fused_env && g_metal4_tensor_api_enabled) {
            static int qwen_fused_split = -1;
            if (qwen_fused_split < 0) {
                const char *e = getenv("DS4_QWEN35_ATTN_SPLIT");
                qwen_fused_split = e ? atoi(e) : 16;
            }
            int32_t nsplit = qwen_fused_split < 1 ? 1 : qwen_fused_split;
            uint64_t tiles_max = ((uint64_t)cache_len + 31u) / 32u;
            uint64_t want = (tiles_max + 31u) / 32u;
            uint64_t partial_per_split =
                (uint64_t)n_tokens * q_heads * head_dim * 4ull;
            uint64_t cap = 256ull << 20;
            uint64_t mem_max = cap / (partial_per_split ? partial_per_split : 1);
            if ((uint64_t)nsplit > want)   nsplit = (int32_t)want;
            if ((uint64_t)nsplit > mem_max && mem_max > 0)
                nsplit = (int32_t)mem_max;
            if (nsplit < 1) nsplit = 1;

            struct __attribute__((aligned(16))) {
                int32_t n_tokens, cache_len, q_pos0, cache_cap;
                int32_t n_head, n_kv;
                float   scale;
                int32_t nsplit;
            } fused_args = {
                .n_tokens  = (int32_t)n_tokens,
                .cache_len = (int32_t)cache_len,
                .q_pos0    = (int32_t)pos0,
                .cache_cap = (int32_t)cache_cap,
                .n_head    = q_heads,
                .n_kv      = kv_heads,
                .scale     = (float)(M_LOG2E / sqrtf((float)head_dim)),
                .nsplit    = nsplit,
            };
            id<MTLComputePipelineState> fused_pipeline =
                ds4_gpu_get_pipeline("kernel_qwen35_attn_fused_mpp_d256");
            id<MTLBuffer> pbuf = nil, pm_sheet = nil, pl_sheet = nil;
            if (nsplit > 1) {
                static id<MTLBuffer> g_qwen35_fused_partial, g_qwen35_fused_pm,
                                     g_qwen35_fused_pl;
                static NSUInteger g_qwen35_fused_partial_cap,
                                  g_qwen35_fused_pm_cap, g_qwen35_fused_pl_cap;
                NSUInteger pbytes = (NSUInteger)nsplit *
                    (NSUInteger)partial_per_split;
                NSUInteger mbytes = (NSUInteger)nsplit * n_tokens *
                                    q_heads * sizeof(float);
                if (!ds4_gpu_ensure_scratch_buffer(&g_qwen35_fused_partial,
                        &g_qwen35_fused_partial_cap, pbytes,
                        "qwen35 fused partial")) return 0;
                if (!ds4_gpu_ensure_scratch_buffer(&g_qwen35_fused_pm,
                        &g_qwen35_fused_pm_cap, mbytes,
                        "qwen35 fused pm")) return 0;
                if (!ds4_gpu_ensure_scratch_buffer(&g_qwen35_fused_pl,
                        &g_qwen35_fused_pl_cap, mbytes,
                        "qwen35 fused pl")) return 0;
                pbuf = g_qwen35_fused_partial;
                pm_sheet = g_qwen35_fused_pm;
                pl_sheet = g_qwen35_fused_pl;
            }
            if (fused_pipeline) {
                int owned = 0;
                id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
                if (!cb) return 0;
                id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
                id<MTLBuffer> kbuf = ds4_gpu_tensor_buffer(key_cache_f16);
                id<MTLBuffer> vbuf = ds4_gpu_tensor_buffer(value_cache_f16);
                id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                if (!enc) return 0;
                [enc setComputePipelineState:fused_pipeline];
                [enc setBytes:&fused_args length:sizeof(fused_args) atIndex:0];
                [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
                [enc setBuffer:kbuf offset:ds4_gpu_tensor_offset(key_cache_f16)
                        atIndex:2];
                [enc setBuffer:vbuf offset:ds4_gpu_tensor_offset(value_cache_f16)
                        atIndex:3];
                [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out)
                        atIndex:4];
                [enc setBuffer:pbuf offset:0 atIndex:5];
                [enc setBuffer:pm_sheet offset:0 atIndex:6];
                [enc setBuffer:pl_sheet offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(
                        (n_tokens + 15u) / 16u, q_heads, nsplit)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);

                if (nsplit > 1) {
                    id<MTLComputePipelineState> combine_pipeline =
                        ds4_gpu_get_pipeline("kernel_qwen35_attn_fused_combine");
                    if (!combine_pipeline) return 0;
                    enc = ds4_gpu_compute_encoder(cb);
                    if (!enc) return 0;
                    [enc setComputePipelineState:combine_pipeline];
                    [enc setBytes:&fused_args length:sizeof(fused_args) atIndex:0];
                    [enc setBuffer:pbuf offset:0 atIndex:1];
                    [enc setBuffer:pm_sheet offset:0 atIndex:2];
                    [enc setBuffer:pl_sheet offset:0 atIndex:3];
                    [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out)
                            atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tokens,
                            q_heads, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    ds4_gpu_end_compute_encoder(cb, enc);
                }
                return ds4_gpu_finish_command_buffer(cb, owned,
                                                      "Qwen3.5 fused attention");
            }
            fprintf(stderr,
                    "ds4: fused Qwen3.5 attention unavailable, using classic path\n");
        }

        static int qwen_nwg_env = -1;
        if (qwen_nwg_env < 0) {
            const char *e = getenv("DS4_QWEN35_ATTN_NWG");
            qwen_nwg_env = e ? atoi(e) : 4;
        }
        if (qwen_nwg_env < 1) qwen_nwg_env = 1;
        if (qwen_nwg_env > 32) qwen_nwg_env = 32;
        const int32_t qwen_nwg = qwen_nwg_env;

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_flash_attn_pipeline(
                "kernel_flash_attn_ext_f16_dk256_dv256",
                false, false, false, false, false, false, true, false,
                head_dim, head_dim,
                qwen_nsg, qwen_nwg);
        if (!pipeline) return 0;

        const uint64_t q_row_bytes = head_dim * sizeof(float);
        const uint64_t kv_row_bytes = head_dim * sizeof(uint16_t);
        ds4_gpu_flash_attn_vec_args args = {
            .ne01 = (int32_t)n_tokens,
            .ne02 = q_heads,
            .ne03 = 1,
            .nb01 = q_heads * q_row_bytes,
            .nb02 = q_row_bytes,
            .nb03 = (uint64_t)n_tokens * q_heads * q_row_bytes,
            .ne11 = (int32_t)padded_cache_len,
            .ne_12_2 = kv_heads,
            .ne_12_3 = 1,
            .ns10 = head_dim,
            .nb11 = kv_row_bytes,
            .nb12 = (uint64_t)cache_cap * kv_row_bytes,
            .nb13 = (uint64_t)cache_cap * kv_heads * kv_row_bytes,
            .ns20 = head_dim,
            .nb21 = kv_row_bytes,
            .nb22 = (uint64_t)cache_cap * kv_row_bytes,
            .nb23 = (uint64_t)cache_cap * kv_heads * kv_row_bytes,
            .ne31 = (int32_t)n_tokens,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = 0,
            .nb32 = 0,
            .nb33 = 0,
            .ne1 = q_heads,
            .ne2 = (int32_t)n_tokens,
            .ne3 = 1,
            .scale = 1.0f / sqrtf((float)head_dim),
            .max_bias = 0.0f,
            .m0 = 0.0f,
            .m1 = 0.0f,
            .n_head_log2 = 0,
            .logit_softcap = 0.0f,
            .q_pos0 = (int32_t)pos0,
        };
        const NSUInteger padded_v =
            ds4_gpu_align_up_ns(head_dim, 64u);
        const NSUInteger shared_elems =
            QWEN35_FLASH_QUERIES *
                (head_dim + 2u * padded_v +
                 4u * QWEN35_FLASH_KEYS) +
            (NSUInteger)qwen_nsg * (4u * 16u * 8u);
        const NSUInteger shared_bytes =
            ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);
        if (shared_bytes > [g_device maxThreadgroupMemoryLength]) {
            fprintf(stderr,
                    "ds4: Qwen3.5 attention tile requires %lu bytes of "
                    "threadgroup memory (device limit %lu)\n",
                    (unsigned long)shared_bytes,
                    (unsigned long)[g_device maxThreadgroupMemoryLength]);
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> kbuf = ds4_gpu_tensor_buffer(key_cache_f16);
        id<MTLBuffer> vbuf = ds4_gpu_tensor_buffer(value_cache_f16);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);

        id<MTLBuffer> htmp = nil;
        const NSUInteger nrows = (NSUInteger)n_tokens * q_heads;
        if (qwen_nwg > 1) {
            const NSUInteger tmp_bytes = nrows * (NSUInteger)head_dim * (NSUInteger)qwen_nwg * sizeof(float) +
                                         nrows * (2u * (NSUInteger)qwen_nwg) * sizeof(float);
            if (!ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer,
                                                 &g_flash_attn_tmp_bytes,
                                                 tmp_bytes,
                                                 "ds4_qwen35_flash_attn_tmp")) {
                return 0;
            }
            htmp = g_flash_attn_tmp_buffer;
        }

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;

        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:kbuf offset:ds4_gpu_tensor_offset(key_cache_f16)
                atIndex:2];
        [enc setBuffer:vbuf offset:ds4_gpu_tensor_offset(value_cache_f16)
                atIndex:3];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:4];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:5];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:6];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:7];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:8];
        [enc setBuffer:htmp ? htmp : qbuf offset:(htmp ? 0 : ds4_gpu_tensor_offset(q))
                atIndex:9];
        [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(
                (n_tokens + QWEN35_FLASH_QUERIES - 1u) /
                    QWEN35_FLASH_QUERIES,
                q_heads, qwen_nwg)
            threadsPerThreadgroup:MTLSizeMake(
                32, qwen_nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (qwen_nwg > 1) {
            id<MTLComputePipelineState> reduce_pipeline =
                ds4_gpu_get_flash_attn_nonvec_reduce_pipeline((int32_t)head_dim,
                                                               (int32_t)qwen_nwg);
            if (!reduce_pipeline) return 0;

            ds4_gpu_flash_attn_reduce_args reduce_args = {
                .nrows = (int32_t)nrows,
            };
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:reduce_pipeline];
            [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
            [enc setBuffer:htmp offset:0 atIndex:1];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, nrows)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }

        return ds4_gpu_finish_command_buffer(cb, owned,
                                              "Qwen3.5 FlashAttention");
    }
}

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
        uint32_t              head_dim) {
    const uint32_t QWEN35_Q_HEADS = q_heads, QWEN35_KV_HEADS = kv_heads;
    const uint32_t QWEN35_HEAD_DIM = head_dim;
    enum { QWEN35_KEYS_PER_GROUP = 8 };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t cache_elements = 0, head_score_elements = 0;
    if (!scores || !head_scores || !q || !key_cache_f16 ||
        cache_len == 0 || score_len == 0 || score_len > cache_len ||
        cache_cap < cache_len ||
        !core_gpu_mul_u64(cache_cap,
            QWEN35_KV_HEADS * QWEN35_HEAD_DIM, &cache_elements) ||
        !core_gpu_mul_u64(cache_len, QWEN35_Q_HEADS,
                           &head_score_elements) ||
        !core_gpu_tensor_has(q, QWEN35_Q_HEADS * QWEN35_HEAD_DIM,
                              sizeof(float)) ||
        !core_gpu_tensor_has(key_cache_f16, cache_elements,
                              sizeof(uint16_t)) ||
        !core_gpu_tensor_has(head_scores, head_score_elements,
                              sizeof(float)) ||
        !core_gpu_tensor_has(scores, score_len, sizeof(float))) {
        fprintf(stderr,
                "ds4: Qwen3.5 attention score capture received invalid buffers\n");
        return 0;
    }

    @autoreleasepool {
        id<MTLComputePipelineState> logits_pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_score_logits");
        id<MTLComputePipelineState> softmax_pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_score_softmax");
        id<MTLComputePipelineState> reduce_pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_score_reduce_heads");
        if (!logits_pipeline || !softmax_pipeline || !reduce_pipeline)
            return 0;
        qwen35_gpu_score_args args = {
            .cache_len = cache_len,
            .score_len = score_len,
            .cache_cap = cache_cap,
            .q_heads = QWEN35_Q_HEADS,
            .kv_heads = QWEN35_KV_HEADS,
            .head_dim = QWEN35_HEAD_DIM,
            .scale = 1.0f / sqrtf((float)QWEN35_HEAD_DIM),
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;

        [enc setComputePipelineState:logits_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q)
                offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(key_cache_f16)
                offset:ds4_gpu_tensor_offset(key_cache_f16) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(head_scores)
                offset:ds4_gpu_tensor_offset(head_scores) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(
                (cache_len + QWEN35_KEYS_PER_GROUP - 1u) /
                    QWEN35_KEYS_PER_GROUP,
                QWEN35_Q_HEADS, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:softmax_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(head_scores)
                offset:ds4_gpu_tensor_offset(head_scores) atIndex:1];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(QWEN35_Q_HEADS, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:reduce_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(head_scores)
                offset:ds4_gpu_tensor_offset(head_scores) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(scores)
                offset:ds4_gpu_tensor_offset(scores) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(score_len, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(
            cb, owned, "Qwen3.5 attention score capture");
    }
}

static int ds4_gpu_qwen35_score_binary_inplace(
        ds4_gpu_tensor       *accumulator,
        const ds4_gpu_tensor *value,
        uint32_t              count,
        const char           *kernel_name,
        const char           *label) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!accumulator || !value || count == 0 ||
        !core_gpu_tensor_has(accumulator, count, sizeof(float)) ||
        !core_gpu_tensor_has(value, count, sizeof(float))) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline(kernel_name);
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:ds4_gpu_tensor_buffer(accumulator)
                offset:ds4_gpu_tensor_offset(accumulator) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(value)
                offset:ds4_gpu_tensor_offset(value) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, label);
    }
}

int ds4_gpu_qwen35_score_max_inplace(
        ds4_gpu_tensor       *accumulator,
        const ds4_gpu_tensor *value,
        uint32_t              count) {
    return ds4_gpu_qwen35_score_binary_inplace(
        accumulator, value, count, "kernel_qwen35_score_max_inplace",
        "Qwen3.5 score layer maximum");
}

int ds4_gpu_qwen35_score_add_inplace(
        ds4_gpu_tensor       *accumulator,
        const ds4_gpu_tensor *value,
        uint32_t              count) {
    return ds4_gpu_qwen35_score_binary_inplace(
        accumulator, value, count, "kernel_qwen35_score_add_inplace",
        "Qwen3.5 score step accumulation");
}

int ds4_gpu_qwen35_score_scale_inplace(
        ds4_gpu_tensor *scores,
        uint32_t        count,
        float           scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!scores || count == 0 || !isfinite(scale) ||
        !core_gpu_tensor_has(scores, count, sizeof(float))) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_qwen35_score_scale_inplace");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&scale length:sizeof(scale) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(scores)
                offset:ds4_gpu_tensor_offset(scores) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned,
                                              "Qwen3.5 score mean");
    }
}
