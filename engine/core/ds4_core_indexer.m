typedef struct {
    uint32_t n_rows;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t key_format;
    float    scale;
} ds4_gpu_core_indexer_score_one_args;

typedef struct {
    uint32_t n_rows;
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t pos0;
    uint32_t key_format;
    uint32_t row_group_size;
    uint32_t mask_rows;
    uint32_t mask_stride;
    uint64_t q_token_stride;
    uint64_t q_head_stride;
    uint64_t weights_token_stride;
    uint64_t score_token_stride;
    float    scale;
} ds4_gpu_core_indexer_scores_batch_args;

static id<MTLBuffer> g_core_idx_half_scratch;
static NSUInteger    g_core_idx_half_scratch_cap;

static void core_indexer_release_scratch(void) {
    g_core_idx_half_scratch = nil;
    g_core_idx_half_scratch_cap = 0;
}

static uint64_t ds4_gpu_index_key_row_bytes(uint32_t key_format, uint32_t head_dim) {
    if (key_format == DS4_GPU_INDEX_KEYS_F32) return (uint64_t)head_dim * sizeof(float);
    if (key_format == DS4_GPU_INDEX_KEYS_F16) return (uint64_t)head_dim * sizeof(uint16_t);
    if (key_format == DS4_GPU_INDEX_KEYS_FP4_E8M0 && head_dim == 128u) return DS4_GPU_FP4_E8M0_ROW128_BYTES;
    return 0;
}

static uint32_t ds4_gpu_indexer_rows_min(void) {
    const char *v = getenv("DS4_METAL_INDEXER_ROWS_MIN");
    if (v) return (uint32_t)strtoul(v, NULL, 10);
    static int ultra = -1;
    if (ultra < 0) ultra = ds4_gpu_device_name_contains("M5 Ultra") ? 1 : 0;
    return ultra ? 6144u : 2048u;
}

static int ds4_gpu_core_indexer_score_rows_one(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t              n_rows,
        float                 scale,
        uint32_t              key_format,
        const ds4_gpu_tensor *block_mask,
        uint32_t              mask_rows) {
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(block_mask ?
            "kernel_core_indexer_score_one_rows4_masked" : "kernel_core_indexer_score_one_rows4");
        if (!pipeline) return 0;
        ds4_gpu_core_indexer_scores_batch_args args = {
            .n_rows = n_rows,
            .n_tokens = 1,
            .n_head = 32,
            .head_dim = 128,
            .pos0 = n_rows - 1u,
            .key_format = key_format,
            .row_group_size = 1,
            .mask_rows = block_mask ? mask_rows : 1u,
            .q_token_stride = 32u * 128u * sizeof(float),
            .q_head_stride = 128u * sizeof(float),
            .weights_token_stride = 32u * sizeof(float),
            .score_token_stride = (uint64_t)n_rows * sizeof(float),
            .scale = scale,
        };
        id<MTLBuffer> scoresbuf = ds4_gpu_tensor_buffer(scores);
        id<MTLBuffer> maskbuf = block_mask ? ds4_gpu_tensor_buffer(block_mask) : scoresbuf;
        if (!maskbuf) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:ds4_gpu_tensor_offset(weights) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(indexer_key_cache)
                offset:ds4_gpu_tensor_offset(indexer_key_cache) atIndex:3];
        [enc setBuffer:scoresbuf offset:ds4_gpu_tensor_offset(scores) atIndex:4];
        [enc setBuffer:maskbuf offset:block_mask ? ds4_gpu_tensor_offset(block_mask) :
                                                   ds4_gpu_tensor_offset(scores) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_rows + 15u) / 16u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "indexer rows score")) return 0;
    }
    return 1;
}

int ds4_gpu_core_indexer_score_rows_q_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t              n_rows,
        uint32_t              n_q,
        uint32_t              pos0,
        uint32_t              row_group_size,
        uint32_t              key_format,
        float                 scale,
        const ds4_gpu_tensor *block_mask,
        uint32_t              mask_stride) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!scores || !q || !weights || !indexer_key_cache ||
        n_rows == 0 || n_q == 0 || n_q > 8u || row_group_size == 0 ||
        pos0 > UINT32_MAX - n_q ||
        (uint64_t)(pos0 + 1u) / row_group_size > n_rows ||
        !isfinite(scale) || scale <= 0.0f ||
        getenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE")) {
        return 0;
    }
    const uint64_t key_row_bytes = ds4_gpu_index_key_row_bytes(key_format, 128u);
    const uint64_t score_bytes = (uint64_t)n_q * n_rows * sizeof(float);
    const uint64_t q_bytes = (uint64_t)n_q * 32u * 128u * sizeof(float);
    const uint64_t weights_bytes = (uint64_t)n_q * 32u * sizeof(float);
    const uint64_t cache_bytes = (uint64_t)n_rows * key_row_bytes;
    const uint32_t mask_blocks = (n_rows + 7u) / 8u;
    const uint64_t mask_bytes = block_mask ?
        ((uint64_t)mask_stride * (n_q - 1u) + mask_blocks) * sizeof(float) : 0u;
    if (!key_row_bytes || !ds4_gpu_tensor_buffer(scores) || !ds4_gpu_tensor_buffer(q) ||
        !ds4_gpu_tensor_buffer(weights) || !ds4_gpu_tensor_buffer(indexer_key_cache) ||
        (block_mask && (!ds4_gpu_tensor_buffer(block_mask) || mask_stride < mask_blocks)) ||
        ds4_gpu_tensor_bytes(scores) < score_bytes ||
        ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(weights) < weights_bytes ||
        ds4_gpu_tensor_bytes(indexer_key_cache) < cache_bytes ||
        (block_mask && ds4_gpu_tensor_bytes(block_mask) < mask_bytes)) {
        fprintf(stderr, "ds4: Metal indexer rows-q score received undersized buffers\n");
        return 0;
    }
    if (block_mask && (pos0 + 1u) / row_group_size < ds4_gpu_indexer_rows_min()) return 0;

    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(block_mask ?
            "kernel_core_indexer_score_rows_q_masked" : "kernel_core_indexer_score_rows_q");
        if (!pipeline) return 0;
        ds4_gpu_core_indexer_scores_batch_args args = {
            .n_rows = n_rows,
            .n_tokens = n_q,
            .n_head = 32,
            .head_dim = 128,
            .pos0 = pos0,
            .key_format = key_format,
            .row_group_size = row_group_size,
            .mask_rows = block_mask ? 8u : 1u,
            .mask_stride = block_mask ? mask_stride : 0u,
            .q_token_stride = 32u * 128u * sizeof(float),
            .q_head_stride = 128u * sizeof(float),
            .weights_token_stride = 32u * sizeof(float),
            .score_token_stride = (uint64_t)n_rows * sizeof(float),
            .scale = scale,
        };
        id<MTLBuffer> scoresbuf = ds4_gpu_tensor_buffer(scores);
        id<MTLBuffer> maskbuf = block_mask ? ds4_gpu_tensor_buffer(block_mask) : scoresbuf;
        if (!maskbuf) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:ds4_gpu_tensor_offset(weights) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(indexer_key_cache)
                offset:ds4_gpu_tensor_offset(indexer_key_cache) atIndex:3];
        [enc setBuffer:scoresbuf offset:ds4_gpu_tensor_offset(scores) atIndex:4];
        [enc setBuffer:maskbuf offset:block_mask ? ds4_gpu_tensor_offset(block_mask) :
                                                   ds4_gpu_tensor_offset(scores) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_rows + 15u) / 16u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "indexer rows-q score")) return 0;
    }
    return 1;
}

int ds4_gpu_core_indexer_score_one_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t              n_rows,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 scale,
        uint32_t              key_format) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!scores || !q || !weights || !indexer_key_cache ||
        n_rows == 0 || n_head == 0 || head_dim == 0 ||
        !isfinite(scale) || scale <= 0.0f) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> scoresbuf = ds4_gpu_tensor_buffer(scores);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> cachebuf = ds4_gpu_tensor_buffer(indexer_key_cache);
        const uint64_t key_row_bytes = ds4_gpu_index_key_row_bytes(key_format, head_dim);
        const uint64_t score_bytes = (uint64_t)n_rows * sizeof(float);
        const uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
        const uint64_t weights_bytes = (uint64_t)n_head * sizeof(float);
        const uint64_t cache_bytes = (uint64_t)n_rows * key_row_bytes;
        if (!key_row_bytes || !scoresbuf || !qbuf || !weightsbuf || !cachebuf ||
            ds4_gpu_tensor_bytes(scores) < score_bytes ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(weights) < weights_bytes ||
            ds4_gpu_tensor_bytes(indexer_key_cache) < cache_bytes) {
            fprintf(stderr, "ds4: Metal GLM indexer score received undersized buffers\n");
            return 0;
        }

        ds4_gpu_core_indexer_score_one_args args = {
            .n_rows = n_rows,
            .n_head = n_head,
            .head_dim = head_dim,
            .key_format = key_format,
            .scale = scale,
        };

        if (n_head == 32u && head_dim == 128u && n_rows >= ds4_gpu_indexer_rows_min() &&
            !getenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE"))
            return ds4_gpu_core_indexer_score_rows_one(scores, q, weights, indexer_key_cache,
                                                       n_rows, scale, key_format, NULL, 0);
        if (n_head == 32u && head_dim == 128u) {
            id<MTLComputePipelineState> direct_pipeline =
                ds4_gpu_hot_pipeline(g_core_indexer_score_one_direct_pipeline,
                                     "kernel_core_indexer_score_one_direct");
            if (!direct_pipeline) return 0;

            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:direct_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
            [enc setBuffer:weightsbuf offset:ds4_gpu_tensor_offset(weights) atIndex:2];
            [enc setBuffer:cachebuf offset:ds4_gpu_tensor_offset(indexer_key_cache) atIndex:3];
            [enc setBuffer:scoresbuf offset:ds4_gpu_tensor_offset(scores) atIndex:4];
            [enc setThreadgroupMemoryLength:(128u + 4u) * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM indexer direct score")) return 0;
            return 1;
        }

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_hot_pipeline(g_core_indexer_score_one_pipeline,
                                 "kernel_core_indexer_score_one");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const NSUInteger nth = ds4_gpu_rms_norm_threads(head_dim);

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:weightsbuf offset:ds4_gpu_tensor_offset(weights) atIndex:2];
        [enc setBuffer:cachebuf offset:ds4_gpu_tensor_offset(indexer_key_cache) atIndex:3];
        [enc setBuffer:scoresbuf offset:ds4_gpu_tensor_offset(scores) atIndex:4];
        [enc setThreadgroupMemoryLength:nth * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM indexer score")) return 0;
    }

    return 1;
}

int ds4_gpu_core_indexer_score_one_masked_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t              n_rows,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 scale,
        uint32_t              key_format,
        const ds4_gpu_tensor *block_mask,
        uint32_t              mask_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!scores || !q || !weights || !indexer_key_cache || !block_mask || n_rows == 0 ||
        mask_rows == 0 || mask_rows % 4u != 0 || n_head != 32u || head_dim != 128u || !isfinite(scale) || scale <= 0.0f ||
        n_rows < ds4_gpu_indexer_rows_min() || getenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE")) {
        return 0;
    }
    const uint64_t key_row_bytes = ds4_gpu_index_key_row_bytes(key_format, 128u);
    if (!key_row_bytes || !ds4_gpu_tensor_buffer(scores) || !ds4_gpu_tensor_buffer(q) ||
        !ds4_gpu_tensor_buffer(weights) || !ds4_gpu_tensor_buffer(indexer_key_cache) ||
        ds4_gpu_tensor_bytes(scores) < (uint64_t)n_rows * sizeof(float) ||
        ds4_gpu_tensor_bytes(q) < 32u * 128u * sizeof(float) ||
        ds4_gpu_tensor_bytes(weights) < 32u * sizeof(float) ||
        ds4_gpu_tensor_bytes(indexer_key_cache) < (uint64_t)n_rows * key_row_bytes ||
        ds4_gpu_tensor_bytes(block_mask) < (((uint64_t)n_rows + mask_rows - 1u) / mask_rows) * sizeof(float)) {
        fprintf(stderr, "ds4: Metal masked indexer score received undersized buffers\n");
        return 0;
    }
    return ds4_gpu_core_indexer_score_rows_one(scores, q, weights, indexer_key_cache, n_rows,
                                               scale, key_format, block_mask, mask_rows);
}

int ds4_gpu_core_indexer_scores_batch_grouped_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t              n_rows,
        uint32_t              n_tokens,
        uint32_t              pos0,
        uint32_t              row_group_size,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 scale,
        uint32_t              key_format,
        bool                  tiled_f32) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!scores || !q || !weights || !indexer_key_cache ||
        n_rows == 0 || n_tokens == 0 || row_group_size == 0 ||
        n_head == 0 || head_dim != 128 ||
        pos0 > UINT32_MAX - n_tokens ||
        (uint64_t)(pos0 + n_tokens) / row_group_size > n_rows ||
        !isfinite(scale) || scale <= 0.0f) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> scoresbuf = ds4_gpu_tensor_buffer(scores);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> cachebuf = ds4_gpu_tensor_buffer(indexer_key_cache);
        const uint64_t key_row_bytes = ds4_gpu_index_key_row_bytes(key_format, head_dim);
        const uint64_t score_bytes = (uint64_t)n_rows * n_tokens * sizeof(float);
        const uint64_t q_bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
        const uint64_t weights_bytes = (uint64_t)n_tokens * n_head * sizeof(float);
        const uint64_t cache_bytes = (uint64_t)n_rows * key_row_bytes;
        if (!key_row_bytes || !scoresbuf || !qbuf || !weightsbuf || !cachebuf ||
            ds4_gpu_tensor_bytes(scores) < score_bytes ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(weights) < weights_bytes ||
            ds4_gpu_tensor_bytes(indexer_key_cache) < cache_bytes) {
            fprintf(stderr, "ds4: Metal GLM indexer batch scores received undersized buffers\n");
            return 0;
        }

        const bool force_scalar = g_quality_mode;
        const bool use_tiled_f32 = tiled_f32;
        const bool use_tiled = !force_scalar && n_tokens >= 8u &&
                               n_head == 32u && head_dim == 128u;
        const bool use_nax = use_tiled && !use_tiled_f32 && n_tokens > 32u && ds4_gpu_mpp_available();
        const bool use_rows = !use_tiled && !use_tiled_f32 && n_head == 32u && head_dim == 128u;
        const bool use_nax_skip = use_nax && !getenv("DS4_METAL_DISABLE_INDEXER_SCORES_SKIP");
        const bool use_nax_direct = use_nax && n_head == 32u && head_dim == 128u &&
            !getenv("DS4_METAL_DISABLE_INDEXER_NAX_DIRECT");
        if (use_nax_direct) {
            id<MTLComputePipelineState> pack_pipe = ds4_gpu_get_pipeline("kernel_core_indexer_pack_half");
            id<MTLComputePipelineState> dir_pipe = ds4_gpu_get_pipeline(
                use_nax_skip ? "kernel_core_indexer_scores_nax_direct_skip"
                             : "kernel_core_indexer_scores_nax_direct");
            const uint32_t t_pad = (n_tokens + 63u) & ~63u;
            const uint32_t r_pad = (n_rows + 127u) & ~127u;
            const uint64_t qh_bytes = ((uint64_t)n_head * t_pad * 128u * sizeof(uint16_t) + 255ull) & ~255ull;
            const uint64_t kh_bytes = ((uint64_t)r_pad * 128u * sizeof(uint16_t) + 255ull) & ~255ull;
            if (pack_pipe && dir_pipe &&
                ds4_gpu_ensure_scratch_buffer(&g_core_idx_half_scratch, &g_core_idx_half_scratch_cap,
                                              (NSUInteger)(qh_bytes + kh_bytes), "core idx half scratch")) {
                int owned = 0;
                id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
                if (!cb) return 0;
                ds4_gpu_core_indexer_scores_batch_args args = {
                    .n_rows = n_rows,
                    .n_tokens = n_tokens,
                    .n_head = n_head,
                    .head_dim = head_dim,
                    .pos0 = pos0,
                    .key_format = key_format,
                    .row_group_size = row_group_size,
                    .mask_rows = 1,
                    .q_token_stride = (uint64_t)n_head * head_dim * sizeof(float),
                    .q_head_stride = (uint64_t)head_dim * sizeof(float),
                    .weights_token_stride = (uint64_t)n_head * sizeof(float),
                    .score_token_stride = (uint64_t)n_rows * sizeof(float),
                    .scale = scale,
                };
                const uint32_t pack_rows = n_head * t_pad + r_pad;
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                [enc setComputePipelineState:pack_pipe];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
                [enc setBuffer:cachebuf offset:ds4_gpu_tensor_offset(indexer_key_cache) atIndex:2];
                [enc setBuffer:g_core_idx_half_scratch offset:0 atIndex:3];
                [enc setBuffer:g_core_idx_half_scratch offset:(NSUInteger)qh_bytes atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((pack_rows + 3u) / 4u, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);

                enc = ds4_gpu_compute_encoder(cb);
                [enc setComputePipelineState:dir_pipe];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:g_core_idx_half_scratch offset:0 atIndex:1];
                [enc setBuffer:weightsbuf offset:ds4_gpu_tensor_offset(weights) atIndex:2];
                [enc setBuffer:g_core_idx_half_scratch offset:(NSUInteger)qh_bytes atIndex:3];
                [enc setBuffer:scoresbuf offset:ds4_gpu_tensor_offset(scores) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(r_pad / 128u, t_pad / 64u, 1)
                     threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);
                return ds4_gpu_finish_command_buffer(cb, owned, "core indexer direct NAX batch scores");
            }
        }
        const bool use_rows_heads = use_rows && n_tokens < 8u && !getenv("DS4_METAL_DISABLE_INDEXER_ROWS_HEADS");
        const bool use_rows_heads_tok =
            use_rows_heads && n_tokens >= 2u && n_rows >= 1024u &&
            ds4_gpu_env_u64("DS4_METAL_INDEXER_ROWS_HEADS_SHARED_K", 1u, 0u, 1u) != 0;
        id<MTLComputePipelineState> pipeline =
            use_nax ? ds4_gpu_get_pipeline(use_nax_skip ? "kernel_core_indexer_scores_nax_skip"
                                                        : "kernel_core_indexer_scores_nax") :
            use_rows_heads_tok ? ds4_gpu_get_pipeline("kernel_core_indexer_scores_rows_heads_tok") :
            use_rows_heads ? ds4_gpu_get_pipeline("kernel_core_indexer_scores_rows_heads") :
            use_rows ? ds4_gpu_get_pipeline("kernel_core_indexer_scores_rows_direct") :
            use_tiled
                ? ds4_gpu_hot_pipeline(use_tiled_f32 ? g_core_indexer_scores_tiled_f32_pipeline
                                                     : g_core_indexer_scores_tiled_pipeline,
                                       use_tiled_f32 ? "kernel_core_indexer_scores_tiled_f32"
                                                     : "kernel_core_indexer_scores_tiled")
                : ds4_gpu_hot_pipeline(g_core_indexer_scores_batch_pipeline,
                                       "kernel_core_indexer_scores_batch");
        if (!pipeline) return 0;
        if (use_nax_skip) {
            static bool nax_skip_logged;
            if (!nax_skip_logged) {
                nax_skip_logged = true;
                fprintf(stderr, "ds4: indexer scores skip the key tiles past every row's visible keys "
                                "(%u keys x %u rows, scores skip)\n", n_rows, n_tokens);
            }
        }
        if (use_rows_heads) {
            static bool rows_heads_logged;
            if (!rows_heads_logged) {
                rows_heads_logged = true;
                fprintf(stderr, "ds4: indexer scores %u rows x %u tokens, eight heads a simdgroup (rows heads)\n",
                        n_rows, n_tokens);
            }
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_core_indexer_scores_batch_args args = {
            .n_rows = n_rows,
            .n_tokens = n_tokens,
            .n_head = n_head,
            .head_dim = head_dim,
            .pos0 = pos0,
            .key_format = key_format,
            .row_group_size = row_group_size,
            .mask_rows = 1,
            .q_token_stride = (uint64_t)n_head * head_dim * sizeof(float),
            .q_head_stride = (uint64_t)head_dim * sizeof(float),
            .weights_token_stride = (uint64_t)n_head * sizeof(float),
            .score_token_stride = (uint64_t)n_rows * sizeof(float),
            .scale = scale,
        };
        const NSUInteger nth = ds4_gpu_rms_norm_threads(head_dim);

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:weightsbuf offset:ds4_gpu_tensor_offset(weights) atIndex:2];
        [enc setBuffer:cachebuf offset:ds4_gpu_tensor_offset(indexer_key_cache) atIndex:3];
        [enc setBuffer:scoresbuf offset:ds4_gpu_tensor_offset(scores) atIndex:4];
        if (use_rows_heads_tok) {
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_rows + 3u) / 4u, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (use_rows_heads) {
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_rows + 3u) / 4u, (NSUInteger)n_tokens, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (use_rows) {
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_rows + 3u) / 4u, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (use_nax) {
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_rows + 63u) / 64u,
                                                  ((NSUInteger)n_tokens + 63u) / 64u,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (use_tiled) {
            const NSUInteger q_shared = 8u * 128u;
            const NSUInteger k_shared = 32u * 128u;
            const NSUInteger dot_shared = 8u * 32u;
            if (use_tiled_f32) {
                [enc setThreadgroupMemoryLength:(q_shared + k_shared + dot_shared) *
                                                sizeof(float) atIndex:0];
            } else {
                [enc setThreadgroupMemoryLength:(q_shared + k_shared) * sizeof(uint16_t) +
                                                dot_shared * sizeof(float) atIndex:0];
            }
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_rows + 31u) / 32u,
                                                  ((NSUInteger)n_tokens + 7u) / 8u,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            [enc setThreadgroupMemoryLength:nth * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows,
                                                  (NSUInteger)n_tokens,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM indexer batch scores")) return 0;
    }

    return 1;
}

int ds4_gpu_core_indexer_scores_batch_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t              n_rows,
        uint32_t              n_tokens,
        uint32_t              pos0,
        uint32_t              pool_size,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 scale,
        uint32_t              key_format) {
    if (pool_size != 1u && pool_size != 4u) return 0;
    return ds4_gpu_core_indexer_scores_batch_grouped_tensor(
            scores, q, weights, indexer_key_cache, n_rows, n_tokens, pos0,
            pool_size, n_head, head_dim, scale, key_format, false);
}

int ds4_gpu_core_expand_pool_selection_tensor(
        ds4_gpu_tensor       *raw_selected,
        const ds4_gpu_tensor *pool_selected,
        uint32_t              n_tokens,
        uint32_t              pos0,
        uint32_t              selected_pools,
        uint32_t              index_topk,
        uint32_t              pool_size,
        uint32_t              output_width) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!raw_selected || !pool_selected || n_tokens == 0 ||
        selected_pools == 0 || index_topk == 0 || pool_size == 0 ||
        selected_pools > index_topk / pool_size ||
        output_width < index_topk || output_width < index_topk + pool_size - 1u) {
        return 0;
    }
    struct { uint32_t n_tokens, n_sel_blocks, ratio, pos0, sel_stride, tail_at, fill_to, no_count; } args =
        { n_tokens, selected_pools, pool_size, pos0, output_width, index_topk, output_width, 1u };
    ds4_core_bind b[3];
    if (!ds4_core_bind_tensor(&b[0], pool_selected, (uint64_t)n_tokens * selected_pools * sizeof(uint32_t),
                              "pool selection") ||
        !ds4_core_bind_tensor(&b[1], raw_selected, (uint64_t)n_tokens * output_width * sizeof(uint32_t),
                              "expanded pool selection")) {
        return 0;
    }
    b[2] = b[1];
    return ds4_core_attention_dispatch(CORE_ATTN_P_EXPAND_BLOCK_SELECTION, &args, sizeof(args), b, 3,
                                       MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(256, 1, 1));
}

int ds4_gpu_core_expand_block_selection_tensor(
        ds4_gpu_tensor *sel_tokens, ds4_gpu_tensor *n_sel, const ds4_gpu_tensor *sel_blocks,
        uint32_t n_tokens, uint32_t n_sel_blocks, uint32_t ratio, uint32_t pos0, uint32_t sel_stride) {
    struct { uint32_t n_tokens, n_sel_blocks, ratio, pos0, sel_stride, tail_at, fill_to, no_count; } args =
        { n_tokens, n_sel_blocks, ratio, pos0, sel_stride, 0, 0, 0 };
    ds4_core_bind b[3];
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_tokens == 0 || ratio == 0 || sel_stride < n_sel_blocks * ratio + ratio - 1u ||
        !ds4_core_bind_tensor(&b[0], sel_blocks, (uint64_t)n_tokens * n_sel_blocks * sizeof(int32_t), "selected blocks") ||
        !ds4_core_bind_tensor(&b[1], sel_tokens, (uint64_t)n_tokens * sel_stride * sizeof(int32_t), "selected tokens") ||
        !ds4_core_bind_tensor(&b[2], n_sel, (uint64_t)n_tokens * sizeof(uint32_t), "selected counts")) {
        return 0;
    }
    return ds4_core_attention_dispatch(CORE_ATTN_P_EXPAND_BLOCK_SELECTION, &args, sizeof(args), b, 3,
                                       MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(256, 1, 1));
}

int ds4_gpu_core_indexer_block_scores_tensor(
        ds4_gpu_tensor *score, ds4_gpu_tensor *tile_max, const ds4_gpu_tensor *iq, const ds4_gpu_tensor *block_key,
        uint32_t n_tokens, uint32_t n_blocks, uint32_t n_idx_head, uint32_t idx_dim,
        uint32_t pos0, uint32_t ratio) {
    struct { uint32_t n_tokens, n_blocks, n_idx_head, idx_dim, pos0, ratio, pad0, pad1; } args =
        { n_tokens, n_blocks, n_idx_head, idx_dim, pos0, ratio, 0, 0 };
    ds4_core_bind b[4];
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_tokens == 0 || n_blocks == 0 || ratio == 0 ||
        !ds4_core_bind_tensor(&b[0], iq, (uint64_t)n_tokens * n_idx_head * idx_dim * sizeof(float), "indexer q") ||
        !ds4_core_bind_tensor(&b[1], block_key, (uint64_t)n_blocks * idx_dim * 2u, "block keys") ||
        !ds4_core_bind_tensor(&b[2], score, (uint64_t)n_tokens * n_blocks * sizeof(float), "indexer scores")) {
        return 0;
    }
    if (n_tokens > 2u && n_tokens > ds4_gpu_verify_rows_exact() && n_idx_head == 4u && idx_dim == 128u) {
        if (!g_quality_mode && ds4_gpu_mpp_available() && getenv("DS4_METAL_DISABLE_BLOCK_SCORES_NAX") == NULL) {
            return ds4_core_attention_dispatch(CORE_ATTN_P_BLOCK_SCORES_NAX, &args, sizeof(args), b, 3,
                                               MTLSizeMake((n_blocks + 127u) / 128u, (n_tokens + 63u) / 64u, 1),
                                               MTLSizeMake(128, 1, 1));
        }
        return ds4_core_attention_dispatch(CORE_ATTN_P_BLOCK_SCORES_MM, &args, sizeof(args), b, 3,
                                           MTLSizeMake((n_blocks + 63) / 64, (n_tokens + 15) / 16, 1),
                                           MTLSizeMake(128, 1, 1));
    }
    const int vec_override = ds4_gpu_env_bool("DS4_QWEN4_IDX_SCORE_VEC");
    const bool vec = tile_max && n_idx_head * idx_dim <= 512u && (idx_dim & 3u) == 0u &&
        (vec_override >= 0 ? vec_override != 0 : ds4_gpu_device_is_m5_apple_silicon());
    if (vec) {
        if (!ds4_core_bind_tensor(&b[3], tile_max, (uint64_t)n_tokens * ((n_blocks + 7u) / 8u) * sizeof(uint32_t),
                               "indexer tile maxima")) return 0;
        return ds4_core_attention_dispatch(CORE_ATTN_P_BLOCK_SCORES_VEC, &args, sizeof(args), b, 4,
                                           MTLSizeMake((n_blocks + 127) / 128, n_tokens, 1), MTLSizeMake(128, 1, 1));
    }
    return ds4_core_attention_dispatch(CORE_ATTN_P_BLOCK_SCORES, &args, sizeof(args), b, 3,
                                       MTLSizeMake((n_blocks + 127) / 128, n_tokens, 1), MTLSizeMake(128, 1, 1));
}

typedef struct {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_cap;
    uint32_t head_dim;
    uint32_t rot_dim;
    uint32_t n_ctx_orig;
    uint32_t cache_f16;
    uint32_t pad0;
    float    eps;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    float    pad1;
} ds4_gpu_core_indexer_key_store_args;

int ds4_gpu_core_indexer_key_store_tensor(
        ds4_gpu_tensor       *indexer_key_cache,
        const ds4_gpu_tensor *raw_k,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              bias_offset,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              head_dim,
        uint32_t              rot_dim,
        uint32_t              n_ctx_orig,
        float                 eps,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        bool                  cache_f16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!indexer_key_cache || !raw_k || !model_map ||
        n_tokens == 0 || cache_cap == 0 ||
        head_dim == 0 || rot_dim == 0 ||
        rot_dim > head_dim || (rot_dim & 1u) != 0 ||
        pos0 > cache_cap || n_tokens > cache_cap - pos0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> cachebuf = ds4_gpu_tensor_buffer(indexer_key_cache);
        id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_k);
        const uint64_t cache_elem_bytes = cache_f16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t cache_bytes =
            (uint64_t)cache_cap * head_dim * cache_elem_bytes;
        const uint64_t raw_bytes =
            (uint64_t)n_tokens * head_dim * sizeof(float);
        const uint64_t norm_bytes = (uint64_t)head_dim * sizeof(float);
        if (!cachebuf || !rawbuf ||
            ds4_gpu_tensor_bytes(indexer_key_cache) < cache_bytes ||
            ds4_gpu_tensor_bytes(raw_k) < raw_bytes) {
            fprintf(stderr, "ds4: Metal indexer K store received undersized buffers\n");
            return 0;
        }
        if (weight_offset > model_size || norm_bytes > model_size - weight_offset ||
            bias_offset > model_size || norm_bytes > model_size - bias_offset) {
            fprintf(stderr, "ds4: Metal indexer K norm range is outside the mapped model\n");
            return 0;
        }

        uint64_t weight_inner = 0;
        uint64_t bias_inner = 0;
        id<MTLBuffer> weightbuf =
            ds4_gpu_wrap_model_range(model_map, model_size,
                                     weight_offset, norm_bytes,
                                     &weight_inner);
        id<MTLBuffer> biasbuf =
            ds4_gpu_wrap_model_range(model_map, model_size,
                                     bias_offset, norm_bytes,
                                     &bias_inner);
        if (!weightbuf || !biasbuf) return 0;

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_hot_pipeline(g_core_indexer_key_store_pipeline,
                                 "kernel_core_indexer_key_store");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_core_indexer_key_store_args args = {
            .pos0 = pos0,
            .n_tokens = n_tokens,
            .cache_cap = cache_cap,
            .head_dim = head_dim,
            .rot_dim = rot_dim,
            .n_ctx_orig = n_ctx_orig,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .pad0 = 0,
            .eps = eps,
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
            .pad1 = 0.0f,
        };
        const NSUInteger nth = ds4_gpu_rms_norm_threads(head_dim);

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:rawbuf offset:ds4_gpu_tensor_offset(raw_k) atIndex:1];
        [enc setBuffer:weightbuf offset:(NSUInteger)weight_inner atIndex:2];
        [enc setBuffer:biasbuf offset:(NSUInteger)bias_inner atIndex:3];
        [enc setBuffer:cachebuf offset:ds4_gpu_tensor_offset(indexer_key_cache) atIndex:4];
        [enc setThreadgroupMemoryLength:nth * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "indexer K store")) return 0;
    }

    return 1;
}

int ds4_gpu_core_indexer_topk_radix_tensor(
        ds4_gpu_tensor *sel, const ds4_gpu_tensor *score, const ds4_gpu_tensor *tile_max,
        uint32_t n_blocks, uint32_t n_tokens, uint32_t top_k) {
    struct { uint32_t n_tokens, n_blocks, top_k, pad0; } args = { n_tokens, n_blocks, top_k, 0 };
    ds4_core_bind b[3];
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_tokens == 0 || top_k == 0 || top_k > n_blocks ||
        !ds4_core_bind_tensor(&b[0], score, (uint64_t)n_tokens * n_blocks * sizeof(float), "indexer scores") ||
        !ds4_core_bind_tensor(&b[2], sel, (uint64_t)n_tokens * top_k * sizeof(int32_t), "selected blocks")) {
        return 0;
    }
    const int pre_override = ds4_gpu_env_bool("DS4_QWEN4_IDX_PREFILTER");
    const int vec_override = ds4_gpu_env_bool("DS4_QWEN4_IDX_SCORE_VEC");
    const bool vec = vec_override >= 0 ? vec_override != 0 : ds4_gpu_device_is_m5_apple_silicon();
    const bool pre = tile_max && vec && (n_tokens <= 2u || n_tokens <= ds4_gpu_verify_rows_exact()) &&
        n_blocks > 8u * top_k &&
        (pre_override >= 0 ? pre_override != 0 : ds4_gpu_device_is_m5_apple_silicon());
    if (pre) {
        if (!ds4_core_bind_tensor(&b[1], tile_max, (uint64_t)n_tokens * ((n_blocks + 7u) / 8u) * sizeof(uint32_t),
                               "indexer tile maxima")) return 0;
        return ds4_core_attention_dispatch(CORE_ATTN_P_TOPK_RADIX_PRE, &args, sizeof(args), b, 3,
                                           MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(1024, 1, 1));
    }
    b[1] = b[2];
    return ds4_core_attention_dispatch(CORE_ATTN_P_TOPK_RADIX, &args, sizeof(args), b, 2,
                                       MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(1024, 1, 1));
}
