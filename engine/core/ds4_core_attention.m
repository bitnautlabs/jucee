static int ds4_gpu_ensure_zero_attention_mask(NSUInteger bytes) {
    const NSUInteger quantum = 8192u * sizeof(uint16_t);
    if (bytes > NSUIntegerMax - (quantum - 1u)) return 0;
    const NSUInteger capacity = (bytes + quantum - 1u) / quantum * quantum;
    if (g_flash_attn_zero_mask_buffer &&
        g_flash_attn_zero_mask_bytes >= capacity) {
        return 1;
    }
    if (!ds4_gpu_ensure_scratch_buffer(&g_flash_attn_zero_mask_buffer,
                                         &g_flash_attn_zero_mask_bytes,
                                         capacity,
                                         "ds4_flash_attn_zero_mask")) {
        return 0;
    }
    void *contents = [g_flash_attn_zero_mask_buffer contents];
    if (!contents) return 0;
    memset(contents, 0, g_flash_attn_zero_mask_bytes);
    return 1;
}

static id<MTLComputePipelineState> ds4_gpu_get_flash_attn_vec_pipeline(
        const char *function_name,
        bool        has_mask,
        bool        has_sinks,
        bool        has_bias,
        bool        has_scap,
        bool        has_kvpad,
        bool        shared_kvpad,
        int32_t     ns10,
        int32_t     ns20,
        int32_t     nsg,
        int32_t     nwg) {
    static struct {
        const char *fn;
        bool m, s, b, c, k, sp;
        int32_t n10, n20, sg, wg;
        id<MTLComputePipelineState> pipeline;
    } memo;
    if (memo.pipeline && memo.fn != NULL && strcmp(memo.fn, function_name) == 0 &&
        memo.m == has_mask && memo.s == has_sinks && memo.b == has_bias &&
        memo.c == has_scap && memo.k == has_kvpad && memo.sp == shared_kvpad &&
        memo.n10 == ns10 && memo.n20 == ns20 && memo.sg == nsg && memo.wg == nwg) {
        return memo.pipeline;
    }

    NSString *key = [NSString stringWithFormat:@"%s_mask=%d_sinks=%d_bias=%d_scap=%d_kvpad=%d_sharedpad=%d_ns10=%d_ns20=%d_nsg=%d_nwg=%d",
                     function_name,
                     has_mask ? 1 : 0,
                     has_sinks ? 1 : 0,
                     has_bias ? 1 : 0,
                     has_scap ? 1 : 0,
                     has_kvpad ? 1 : 0,
                     shared_kvpad ? 1 : 0,
                     (int)ns10,
                     (int)ns20,
                     (int)nsg,
                     (int)nwg];
    id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
    if (cached) {
        memo = (typeof(memo)){ function_name, has_mask, has_sinks, has_bias,
                               has_scap, has_kvpad, shared_kvpad, ns10, ns20,
                               nsg, nwg, cached };
        return cached;
    }

    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&has_mask  type:MTLDataTypeBool atIndex:400];
    [constants setConstantValue:&has_sinks type:MTLDataTypeBool atIndex:401];
    [constants setConstantValue:&has_bias  type:MTLDataTypeBool atIndex:402];
    [constants setConstantValue:&has_scap  type:MTLDataTypeBool atIndex:403];
    [constants setConstantValue:&has_kvpad type:MTLDataTypeBool atIndex:404];
    [constants setConstantValue:&shared_kvpad type:MTLDataTypeBool atIndex:405];
    [constants setConstantValue:&ns10 type:MTLDataTypeInt atIndex:420];
    [constants setConstantValue:&ns20 type:MTLDataTypeInt atIndex:421];
    [constants setConstantValue:&nsg  type:MTLDataTypeInt atIndex:422];
    [constants setConstantValue:&nwg  type:MTLDataTypeInt atIndex:423];

    NSError *error = nil;
    NSString *name = [NSString stringWithUTF8String:function_name];
    id<MTLFunction> fn = [g_library newFunctionWithName:name
                                         constantValues:constants
                                                  error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal %s function not found: %s\n",
                function_name, [[error localizedDescription] UTF8String]);
        return nil;
    }

    error = nil;
    id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        fprintf(stderr, "ds4: Metal %s pipeline failed: %s\n",
                function_name, [[error localizedDescription] UTF8String]);
        return nil;
    }

    [g_pipeline_cache setObject:pipeline forKey:key];
    memo = (typeof(memo)){ function_name, has_mask, has_sinks, has_bias,
                           has_scap, has_kvpad, shared_kvpad, ns10, ns20,
                           nsg, nwg, pipeline };
    return pipeline;
}

static char g_decode_reduce_epilogue_kernel[96];
static uint8_t g_decode_reduce_epilogue_args[4096];
static size_t g_decode_reduce_epilogue_len;
static int g_decode_reduce_epilogue_used;

void ds4_gpu_attention_decode_reduce_epilogue(const char *kernel, const void *args, uint64_t len) {
    g_decode_reduce_epilogue_used = 0;
    if (!kernel || !args || len >= sizeof(g_decode_reduce_epilogue_args) ||
        strlen(kernel) >= sizeof(g_decode_reduce_epilogue_kernel)) {
        g_decode_reduce_epilogue_kernel[0] = '\0';
        g_decode_reduce_epilogue_len = 0;
        return;
    }
    strcpy(g_decode_reduce_epilogue_kernel, kernel);
    memcpy(g_decode_reduce_epilogue_args, args, len);
    g_decode_reduce_epilogue_len = len;
}

int ds4_gpu_attention_decode_reduce_epilogue_used(void) {
    return g_decode_reduce_epilogue_used;
}

static id<MTLComputePipelineState> ds4_gpu_get_flash_attn_reduce_named_pipeline(
        const char *name, int32_t dv, int32_t nwg) {
    NSString *key = [NSString stringWithFormat:@"%s_dv=%d_nwg=%d", name, (int)dv, (int)nwg];
    id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
    if (cached) return cached;
    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&dv  type:MTLDataTypeInt atIndex:500];
    [constants setConstantValue:&nwg type:MTLDataTypeInt atIndex:501];
    NSError *error = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:[NSString stringWithUTF8String:name]
                                         constantValues:constants error:&error];
    if (!fn) return nil;
    id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (pipeline) [g_pipeline_cache setObject:pipeline forKey:key];
    return pipeline;
}

static id<MTLComputePipelineState> ds4_gpu_get_flash_attn_reduce_rope_pipeline(
        int32_t dv,
        int32_t nwg) {
    static int32_t memo_dv, memo_nwg;
    static id<MTLComputePipelineState> memo_pipeline;
    if (memo_pipeline && memo_dv == dv && memo_nwg == nwg) {
        return memo_pipeline;
    }
    NSString *key = [NSString stringWithFormat:@"kernel_flash_attn_ext_vec_reduce_rope_dv=%d_nwg=%d",
                     (int)dv, (int)nwg];
    id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
    if (cached) {
        memo_dv = dv; memo_nwg = nwg; memo_pipeline = cached;
        return cached;
    }
    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&dv  type:MTLDataTypeInt atIndex:500];
    [constants setConstantValue:&nwg type:MTLDataTypeInt atIndex:501];
    NSError *error = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:@"kernel_flash_attn_ext_vec_reduce_rope"
                                         constantValues:constants
                                                  error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_flash_attn_ext_vec_reduce_rope not found: %s\n",
                [[error localizedDescription] UTF8String]);
        return nil;
    }
    error = nil;
    id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        fprintf(stderr, "ds4: Metal kernel_flash_attn_ext_vec_reduce_rope pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return nil;
    }
    [g_pipeline_cache setObject:pipeline forKey:key];
    memo_dv = dv; memo_nwg = nwg; memo_pipeline = pipeline;
    return pipeline;
}

static uint32_t ds4_gpu_flash_attn_vec_nsg(uint32_t n_keys, uint32_t nwg, uint32_t ncpsg) {
    uint32_t nsg = 1;
    while (2u * nwg * nsg * ncpsg < n_keys && nsg < 4u) {
        nsg *= 2u;
    }
    return nsg;
}

typedef struct {
    uint32_t n_rows;
    uint32_t head_dim;
    uint64_t row_stride;
} ds4_gpu_core_indexer_qat_args;

typedef struct {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_raw;
    uint32_t raw_cap;
    uint32_t raw_start;
    uint32_t n_comp;
    uint32_t top_k;
    uint32_t pos0;
    uint32_t window;
    uint32_t ratio;
    uint32_t comp_kv_format;
    uint32_t n_splits;
    uint64_t q_token_stride;
    uint64_t q_head_stride;
    uint64_t raw_row_stride;
    uint64_t comp_row_stride;
    uint64_t topk_token_stride;
    uint64_t dst_token_stride;
    uint64_t dst_head_stride;
    float    scale;
} ds4_gpu_core_indexed_attention_args;

static int ds4_gpu_core_topk_mask_impl(
        ds4_gpu_tensor       *mask,
        const ds4_gpu_tensor *topk,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k,
        uint32_t                mask_stride) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!mask || !topk || n_comp == 0 || n_tokens == 0 || top_k == 0 || mask_stride < n_comp) return 0;

    @autoreleasepool {
        const uint64_t topk_bytes = (uint64_t)top_k * n_tokens * sizeof(int32_t);
        const uint64_t mask_bytes = ((uint64_t)mask_stride * (n_tokens - 1u) + n_comp) * sizeof(float);
        id<MTLBuffer> topkbuf = ds4_gpu_tensor_buffer(topk);
        id<MTLBuffer> maskbuf = ds4_gpu_tensor_buffer(mask);
        if (!topkbuf || !maskbuf ||
            ds4_gpu_tensor_bytes(topk) < topk_bytes ||
            ds4_gpu_tensor_bytes(mask) < mask_bytes) {
            fprintf(stderr, "ds4: Metal dsv4 top-k mask received undersized buffers\n");
            return 0;
        }

        ds4_gpu_core_topk_mask_args args = {
            .ne00 = (int64_t)top_k,
            .ne01 = (int64_t)n_tokens,
            .nb00 = sizeof(int32_t),
            .nb01 = (uint64_t)top_k * sizeof(int32_t),
            .ne0 = (int64_t)n_comp,
            .ne1 = (int64_t)n_tokens,
            .nb0 = sizeof(float),
            .nb1 = (uint64_t)mask_stride * sizeof(float),
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_core_topk_mask_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:topkbuf offset:ds4_gpu_tensor_offset(topk) atIndex:1];
        [enc setBuffer:maskbuf offset:ds4_gpu_tensor_offset(mask) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((((NSUInteger)n_comp * n_tokens) + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_core_topk_mask_scatter_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:topkbuf offset:ds4_gpu_tensor_offset(topk) atIndex:1];
        [enc setBuffer:maskbuf offset:ds4_gpu_tensor_offset(mask) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((((NSUInteger)top_k * n_tokens) + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "dsv4 top-k mask")) return 0;
    }

    return 1;
}

int ds4_gpu_core_topk_mask_tensor(
        ds4_gpu_tensor       *mask,
        const ds4_gpu_tensor *topk,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k) {
    return ds4_gpu_core_topk_mask_impl(mask, topk, n_comp, n_tokens, top_k, n_comp);
}

int ds4_gpu_core_topk_mask_rows_tensor(
        ds4_gpu_tensor       *mask,
        const ds4_gpu_tensor *topk,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k,
        uint32_t                mask_stride) {
    return ds4_gpu_core_topk_mask_impl(mask, topk, n_comp, n_tokens, top_k, mask_stride);
}

int ds4_gpu_core_indexer_qat_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_rows,
        uint32_t          head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_rows == 0 || head_dim != 128u) return 0;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        const uint64_t bytes = (uint64_t)n_rows * head_dim * sizeof(float);
        if (!xbuf || ds4_gpu_tensor_bytes(x) < bytes) {
            fprintf(stderr, "ds4: Metal DSV4 indexer QAT received undersized activation buffer\n");
            return 0;
        }

        ds4_gpu_core_indexer_qat_args args = {
            .n_rows = n_rows,
            .head_dim = head_dim,
            .row_stride = (uint64_t)head_dim * sizeof(float),
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_core_indexer_qat_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setThreadgroupMemoryLength:256u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "DSV4 indexer Hadamard+FP4")) return 0;
    }

    return 1;
}

static int ds4_gpu_encode_fill_f16_1d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        buf,
        NSUInteger           offset,
        uint32_t             n,
        float                value) {
    if (!cb || !buf || n == 0) return 0;

    ds4_gpu_unary_args args = ds4_gpu_make_unary_rows_args(n, 1, 0, 0.0f, 0.0f);
    args.val = value;

    NSUInteger nth = (NSUInteger)n;
    const NSUInteger max_threads = g_unary_fill_f16_pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > max_threads) nth = max_threads;
    if (nth > 256u) nth = 256u;
    if (nth == 0) nth = 1u;
    const NSUInteger groups = ((NSUInteger)n + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_unary_fill_f16_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:buf offset:offset atIndex:1];
    [enc setBuffer:buf offset:offset atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

static int ds4_gpu_encode_flash_attention_raw_heads(
        id<MTLCommandBuffer>  cb,
        ds4_gpu_tensor     *heads,
        id<MTLBuffer>         sinks_buf,
        NSUInteger            sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t              n_raw,
        uint32_t              raw_cap,
        uint32_t              raw_start,
        uint32_t              n_head,
        uint32_t              head_dim) {
    if (head_dim != 512 || n_head == 0 || n_raw == 0 || raw_cap < n_raw) {
        return 0;
    }

    id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
    id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_kv);
    id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
    const uint64_t raw_bytes = (uint64_t)raw_cap * head_dim * sizeof(float);
    const uint64_t heads_bytes = q_bytes;
    if (!qbuf || !rawbuf || !headsbuf || !sinks_buf ||
        ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
        ds4_gpu_tensor_bytes(heads) < heads_bytes) {
        fprintf(stderr, "ds4: Metal DS4 FlashAttention received undersized buffers\n");
        return 0;
    }

    const uint32_t ncpsg = 32;
    const uint32_t nwg = 32;
    const uint32_t nsg = ds4_gpu_flash_attn_vec_nsg(n_raw, nwg, ncpsg);
    const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
    const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
    const NSUInteger mask_bytes = (NSUInteger)n_raw * sizeof(uint16_t);
    const NSUInteger kv_bytes = (NSUInteger)n_raw * row_bytes_f16;
    const NSUInteger pad_bytes = 2u * (NSUInteger)ncpsg * row_bytes_f16 +
                                 (NSUInteger)ncpsg * sizeof(uint16_t);
    const NSUInteger nrows = (NSUInteger)n_head;
    const NSUInteger tmp_bytes = nrows * (NSUInteger)head_dim * (NSUInteger)nwg * sizeof(float) +
                                 nrows * (2u * (NSUInteger)nwg) * sizeof(float);

    const bool use_persistent_zero_mask =
        ds4_gpu_device_is_pre_m5_apple_silicon() &&
        getenv("DS4_METAL_DISABLE_PRE_M5_DECODE_RAW_ZERO_ATTN_MASK") == NULL &&
        !g_quality_mode &&
        !g_ssd_streaming_mode &&
        g_tp_split_world == 1;
    id<MTLBuffer> mask_buffer = nil;
    if (use_persistent_zero_mask &&
        ds4_gpu_ensure_zero_attention_mask(mask_bytes)) {
        mask_buffer = g_flash_attn_zero_mask_buffer;
    } else {
        mask_buffer =
            ds4_gpu_new_transient_buffer(mask_bytes, "ds4_flash_attn_mask");
        if (mask_buffer) memset([mask_buffer contents], 0, mask_bytes);
    }
    if (!mask_buffer ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer,
                                         &g_flash_attn_kv_bytes,
                                         kv_bytes,
                                         "ds4_flash_attn_kv_f16") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer,
                                         &g_flash_attn_pad_bytes,
                                         pad_bytes,
                                         "ds4_flash_attn_pad") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer,
                                         &g_flash_attn_tmp_bytes,
                                         tmp_bytes,
                                         "ds4_flash_attn_tmp")) {
        return 0;
    }
    id<MTLComputePipelineState> pad_pipeline = nil;
    if ((n_raw % ncpsg) != 0) {
        pad_pipeline = ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)ncpsg);
        if (!pad_pipeline) return 0;
    }
    id<MTLComputePipelineState> vec_pipeline =
        ds4_gpu_get_flash_attn_vec_pipeline("kernel_flash_attn_ext_vec_f16_dk512_dv512",
                                              true, true, false, false, (n_raw % ncpsg) != 0,
                                              false,
                                              (int32_t)head_dim,
                                              (int32_t)head_dim,
                                              (int32_t)nsg,
                                              (int32_t)nwg);
    id<MTLComputePipelineState> reduce_pipeline =
        ds4_gpu_get_flash_attn_reduce_pipeline((int32_t)head_dim, (int32_t)nwg);
    if (!vec_pipeline || !reduce_pipeline) return 0;

    g_verify_join = g_verify_join_kv_stage;
    const int raw_copied = ds4_gpu_encode_copy_raw_ring_to_f16(cb,
                                              rawbuf,
                                              ds4_gpu_tensor_offset(raw_kv),
                                              raw_cap,
                                              raw_start,
                                              n_raw,
                                              head_dim,
                                              g_flash_attn_kv_buffer,
                                              0);
    g_verify_join = 0;
    if (!raw_copied) return 0;

    if ((n_raw % ncpsg) != 0) {
        ds4_gpu_flash_attn_pad_args pad_args = {
            .ne11 = (int32_t)n_raw,
            .ne_12_2 = 1,
            .ne_12_3 = 1,
            .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_raw * row_bytes_f16,
            .nb13 = (uint64_t)n_raw * row_bytes_f16,
            .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_raw * row_bytes_f16,
            .nb23 = (uint64_t)n_raw * row_bytes_f16,
            .ne31 = 1,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = mask_bytes,
            .nb32 = mask_bytes,
            .nb33 = mask_bytes,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pad_pipeline];
        [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
        [enc setBuffer:mask_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ncpsg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
    }

    ds4_gpu_flash_attn_vec_args vec_args = {
        .ne01 = 1,
        .ne02 = (int32_t)n_head,
        .ne03 = 1,
        .nb01 = (uint64_t)n_head * row_bytes,
        .nb02 = row_bytes,
        .nb03 = (uint64_t)n_head * row_bytes,
        .ne11 = (int32_t)n_raw,
        .ne_12_2 = 1,
        .ne_12_3 = 1,
        .ns10 = (int32_t)head_dim,
        .nb11 = row_bytes_f16,
        .nb12 = (uint64_t)n_raw * row_bytes_f16,
        .nb13 = (uint64_t)n_raw * row_bytes_f16,
        .ns20 = (int32_t)head_dim,
        .nb21 = row_bytes_f16,
        .nb22 = (uint64_t)n_raw * row_bytes_f16,
        .nb23 = (uint64_t)n_raw * row_bytes_f16,
        .ne31 = 1,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = mask_bytes,
        .nb32 = mask_bytes,
        .nb33 = mask_bytes,
        .ne1 = (int32_t)n_head,
        .ne2 = 1,
        .ne3 = 1,
        .scale = 1.0f / sqrtf((float)head_dim),
        .max_bias = 0.0f,
        .m0 = 0.0f,
        .m1 = 0.0f,
        .n_head_log2 = 0,
        .logit_softcap = 0.0f,
    };

    const NSUInteger shared_elems = (ds4_gpu_align_up_ns(head_dim, 128u) +
                                     4u * ncpsg +
                                     2u * ds4_gpu_align_up_ns(head_dim, 128u)) * nsg;
    const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:vec_pipeline];
    [enc setBytes:&vec_args length:sizeof(vec_args) atIndex:0];
    [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
    [enc setBuffer:mask_buffer offset:0 atIndex:4];
    [enc setBuffer:sinks_buf offset:sinks_offset atIndex:5];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
    [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:7];
    [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, n_head, nwg)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    ds4_gpu_flash_attn_reduce_args reduce_args = {
        .nrows = (int32_t)nrows,
    };
    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:reduce_pipeline];
    [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
    [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:1];
    [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32u * nwg, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

static uint64_t ds4_gpu_comp_row_bytes(uint32_t format, uint32_t head_dim) {
    if (format == DS4_GPU_COMP_KV_F32) return (uint64_t)head_dim * sizeof(float);
    if (format == DS4_GPU_COMP_KV_F16) return (uint64_t)head_dim * sizeof(uint16_t);
    if ((format == DS4_GPU_COMP_KV_FP4_E4M3 || format == DS4_GPU_COMP_KV_FP4_E4M3_SPLIT) && head_dim == 512u)
        return DS4_GPU_FP4_E4M3_ROW512_BYTES;
    return 0;
}

static int ds4_gpu_encode_flash_attention_gathered_heads(
        id<MTLCommandBuffer>   cb,
        ds4_gpu_tensor      *heads,
        id<MTLBuffer>          sinks_buf,
        NSUInteger             sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t               n_raw,
        uint32_t               raw_cap,
        uint32_t               raw_start,
        const ds4_gpu_tensor *comp_kv,
        uint32_t               comp_kv_f16,
        uint32_t               n_comp,
        const ds4_gpu_tensor *comp_mask,
        uint32_t               use_mask,
        uint32_t               n_head,
        uint32_t               head_dim,
        const ds4_gpu_tensor *comp_ids,
        uint32_t               comp_source_rows) {
    const uint32_t n_keys = n_raw + n_comp;
    if (head_dim != 512 || n_head == 0 || n_raw == 0 || n_keys == 0 ||
        raw_cap < n_raw || n_keys < n_raw) {
        return 0;
    }

    id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
    id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_kv);
    id<MTLBuffer> compbuf = n_comp ? ds4_gpu_tensor_buffer(comp_kv) : nil;
    id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
    id<MTLBuffer> maskbuf = use_mask ? ds4_gpu_tensor_buffer(comp_mask) : nil;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
    const uint64_t raw_bytes = (uint64_t)raw_cap * head_dim * sizeof(float);
    const uint64_t comp_bytes = (uint64_t)(comp_ids ? comp_source_rows : n_comp) *
                                ds4_gpu_comp_row_bytes(comp_kv_f16, head_dim);
    const uint64_t comp_mask_bytes = use_mask ? (uint64_t)n_comp * sizeof(float) : 0u;
    if (n_comp && !ds4_gpu_comp_row_bytes(comp_kv_f16, head_dim)) return 0;
    if (comp_ids && (use_mask || comp_kv_f16 == DS4_GPU_COMP_KV_F16 || !n_comp ||
                     ds4_gpu_tensor_bytes(comp_ids) < (uint64_t)n_comp * sizeof(int32_t))) return 0;
    if (!qbuf || !rawbuf || !headsbuf || !sinks_buf ||
        (n_comp && !compbuf) ||
        (use_mask && !maskbuf) ||
        ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
        (n_comp && ds4_gpu_tensor_bytes(comp_kv) < comp_bytes) ||
        ds4_gpu_tensor_bytes(heads) < q_bytes ||
        (use_mask && ds4_gpu_tensor_bytes(comp_mask) < comp_mask_bytes)) {
        fprintf(stderr, "ds4: Metal gathered DS4 FlashAttention received undersized buffers\n");
        return 0;
    }

    const uint32_t ncpsg = 32;
    static int nwg_env = -1;
    if (nwg_env < 0) {
        const char *e = getenv("DS4_METAL_FLASH_NWG");
        nwg_env = e ? atoi(e) : 0;
    }
    uint32_t nwg = 32;
    if (nwg_env > 0) {
        nwg = (uint32_t)nwg_env;
    } else {
        nwg = 32u;
    }
    if (nwg > 32u) nwg = 32u;
    if (nwg < 1u) nwg = 1u;
    const uint32_t nsg = ds4_gpu_flash_attn_vec_nsg(n_keys, nwg, ncpsg);
    const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
    const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
    const NSUInteger mask_bytes = (NSUInteger)n_keys * sizeof(uint16_t);
    const NSUInteger kv_bytes = (NSUInteger)n_keys * row_bytes_f16;
    const NSUInteger pad_bytes = 2u * (NSUInteger)ncpsg * row_bytes_f16 +
                                 (NSUInteger)ncpsg * sizeof(uint16_t);
    const NSUInteger nrows = (NSUInteger)n_head;
    const NSUInteger tmp_bytes = nrows * (NSUInteger)head_dim * (NSUInteger)nwg * sizeof(float) +
                                 nrows * (2u * (NSUInteger)nwg) * sizeof(float);

    const bool packed_shape =
        ds4_gpu_ported_m5_decode_feature_enabled(
            "DS4_METAL_DISABLE_PRE_M5_FLASH_ATTN_PACKED32_REDUCE",
            NULL) &&
        !g_quality_mode && use_mask == 0u && comp_kv_f16 == DS4_GPU_COMP_KV_F16 && n_comp != 0u &&
        n_head == 64u && head_dim == 512u && nsg == 1u && nwg == 32u &&
        n_keys <= 1024u && g_decode_attn_rope_fuse != 0 &&
        g_decode_attn_rope_args.head_dim == 512 &&
        g_decode_attn_rope_args.n_dims == 64 &&
        g_decode_attn_rope_args.row_bytes == 2048 &&
        g_decode_attn_rope_args.inverse != 0;
    const bool m5_persistent_zero_mask =
        ds4_gpu_device_is_m5_apple_silicon() &&
        getenv("DS4_METAL_DISABLE_M5_PERSISTENT_ZERO_ATTN_MASK") == NULL &&
        (!packed_shape ||
         getenv("DS4_METAL_DISABLE_M5_PACKED_ZERO_MASK") == NULL);
    const bool use_persistent_zero_mask =
        use_mask == 0u &&
        (ds4_gpu_device_name_contains("M3") ||
         m5_persistent_zero_mask) &&
        getenv("DS4_METAL_DISABLE_PERSISTENT_ZERO_ATTN_MASK") == NULL;

    if (!(use_persistent_zero_mask
              ? ds4_gpu_ensure_zero_attention_mask(mask_bytes)
              : ds4_gpu_ensure_scratch_buffer(&g_flash_attn_mask_buffer,
                                                &g_flash_attn_mask_bytes,
                                                mask_bytes,
                                                "ds4_flash_attn_mask")) ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer,
                                         &g_flash_attn_kv_bytes,
                                         kv_bytes,
                                         "ds4_flash_attn_kv") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer,
                                         &g_flash_attn_pad_bytes,
                                         pad_bytes,
                                         "ds4_flash_attn_pad") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer,
                                         &g_flash_attn_tmp_bytes,
                                         tmp_bytes,
                                         "ds4_flash_attn_tmp")) {
        return 0;
    }
    id<MTLBuffer> flash_mask_buffer = use_persistent_zero_mask
        ? g_flash_attn_zero_mask_buffer
        : g_flash_attn_mask_buffer;

    const bool has_kvpad = (n_keys % ncpsg) != 0;
    const bool use_shared_kvpad =
        has_kvpad &&
        ds4_gpu_device_name_contains("M3") &&
        getenv("DS4_METAL_DISABLE_SHARED_KV_PAD") == NULL;
    const NSUInteger packed_threads = 8u * 32u;
    const NSUInteger packed_shared_bytes =
        512u * sizeof(uint16_t) +
        8u * 128u * sizeof(uint16_t) +
        (32u * 32u + 2u * 32u + 32u) * sizeof(float) +
        32u * 33u * 4u * sizeof(float);
    const bool packed_requested =
        packed_shape &&
        getenv("DS4_METAL_DISABLE_M5_FLASH_ATTN_PACKED32_REDUCE") == NULL;

    id<MTLComputePipelineState> packed_pipeline = nil;
    if (packed_requested) {
        packed_pipeline = ds4_gpu_get_flash_attn_vec_pipeline(
            "kernel_core_flash_attn_vec_packed32_reduce_rope_f16_dk512_dv512",
            true, true, false, false, has_kvpad, use_shared_kvpad,
            (int32_t)head_dim, (int32_t)head_dim, 1, 32);
    }
    const NSUInteger max_tgmem = [g_device maxThreadgroupMemoryLength];
    const bool use_packed =
        packed_pipeline != nil &&
        packed_pipeline.threadExecutionWidth == 32u &&
        packed_pipeline.maxTotalThreadsPerThreadgroup >= packed_threads &&
        (max_tgmem == 0u || max_tgmem >= packed_shared_bytes);
    if (packed_requested &&
        getenv("DS4_METAL_TRACE_M5_FLASH_ATTN_PACKED32_REDUCE") != NULL) {
        fprintf(stderr,
                "ds4: packed FA use=%d max_threads=%lu tew=%lu tgmem=%lu need=%lu\n",
                use_packed ? 1 : 0,
                (unsigned long)(packed_pipeline ?
                    packed_pipeline.maxTotalThreadsPerThreadgroup : 0u),
                (unsigned long)(packed_pipeline ?
                    packed_pipeline.threadExecutionWidth : 0u),
                (unsigned long)max_tgmem,
                (unsigned long)packed_shared_bytes);
    }

    id<MTLComputePipelineState> vec_pipeline = nil;
    id<MTLComputePipelineState> reduce_pipeline = nil;
    if (!use_packed) {
        vec_pipeline = ds4_gpu_get_flash_attn_vec_pipeline(
            "kernel_flash_attn_ext_vec_f16_dk512_dv512",
            true, true, false, false, has_kvpad, use_shared_kvpad,
            (int32_t)head_dim, (int32_t)head_dim,
            (int32_t)nsg, (int32_t)nwg);
        reduce_pipeline =
            ds4_gpu_get_flash_attn_reduce_pipeline((int32_t)head_dim,
                                                     (int32_t)nwg);
        if (!vec_pipeline || !reduce_pipeline) return 0;
    }

    if (!use_persistent_zero_mask &&
        !ds4_gpu_encode_fill_f16_1d(cb, flash_mask_buffer, 0, n_keys, 0.0f)) {
        return 0;
    }
    if (use_mask && n_comp &&
        !ds4_gpu_encode_cpy_f32_f16_1d(cb,
                                         maskbuf,
                                         ds4_gpu_tensor_offset(comp_mask),
                                         flash_mask_buffer,
                                         (NSUInteger)n_raw * sizeof(uint16_t),
                                         n_comp)) {
        return 0;
    }

    bool pad_fused = false;
    g_verify_join = g_verify_join_kv_stage && use_persistent_zero_mask && !(use_mask && n_comp);
    const int staged = ds4_gpu_encode_flash_kv_stage_f16(
            cb,
            rawbuf,
            ds4_gpu_tensor_offset(raw_kv),
            raw_cap,
            raw_start,
            n_raw,
            compbuf,
            ds4_gpu_tensor_offset(comp_kv),
            comp_kv_f16,
            n_comp,
            head_dim,
            g_flash_attn_kv_buffer,
            0,
            flash_mask_buffer,
            0,
            g_flash_attn_pad_buffer,
            0,
            has_kvpad,
            use_shared_kvpad,
            &pad_fused,
            comp_ids ? ds4_gpu_tensor_buffer(comp_ids) : nil,
            comp_ids ? (NSUInteger)ds4_gpu_tensor_offset(comp_ids) : 0u);
    g_verify_join = 0;
    if (!staged) return 0;

    id<MTLComputePipelineState> pad_pipeline = nil;
    if (has_kvpad && !pad_fused) {
        pad_pipeline = ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)ncpsg);
        if (!pad_pipeline) return 0;
    }

    if (has_kvpad && !pad_fused) {
        ds4_gpu_flash_attn_pad_args pad_args = {
            .ne11 = (int32_t)n_keys,
            .ne_12_2 = 1,
            .ne_12_3 = 1,
            .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_keys * row_bytes_f16,
            .nb13 = (uint64_t)n_keys * row_bytes_f16,
            .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_keys * row_bytes_f16,
            .nb23 = (uint64_t)n_keys * row_bytes_f16,
            .ne31 = 1,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = mask_bytes,
            .nb32 = mask_bytes,
            .nb33 = mask_bytes,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pad_pipeline];
        [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
        [enc setBuffer:flash_mask_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ncpsg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
    }

    ds4_gpu_flash_attn_vec_args vec_args = {
        .ne01 = 1,
        .ne02 = (int32_t)n_head,
        .ne03 = 1,
        .nb01 = (uint64_t)n_head * row_bytes,
        .nb02 = row_bytes,
        .nb03 = (uint64_t)n_head * row_bytes,
        .ne11 = (int32_t)n_keys,
        .ne_12_2 = 1,
        .ne_12_3 = 1,
        .ns10 = (int32_t)head_dim,
        .nb11 = row_bytes_f16,
        .nb12 = (uint64_t)n_keys * row_bytes_f16,
        .nb13 = (uint64_t)n_keys * row_bytes_f16,
        .ns20 = (int32_t)head_dim,
        .nb21 = row_bytes_f16,
        .nb22 = (uint64_t)n_keys * row_bytes_f16,
        .nb23 = (uint64_t)n_keys * row_bytes_f16,
        .ne31 = 1,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = mask_bytes,
        .nb32 = mask_bytes,
        .nb33 = mask_bytes,
        .ne1 = (int32_t)n_head,
        .ne2 = 1,
        .ne3 = 1,
        .scale = 1.0f / sqrtf((float)head_dim),
        .max_bias = 0.0f,
        .m0 = 0.0f,
        .m1 = 0.0f,
        .n_head_log2 = 0,
        .logit_softcap = 0.0f,
    };

    const NSUInteger shared_elems = (ds4_gpu_align_up_ns(head_dim, 128u) +
                                     4u * ncpsg +
                                     2u * ds4_gpu_align_up_ns(head_dim, 128u)) * nsg;
    const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);

    if (use_packed) {
        id<MTLComputeCommandEncoder> packed_enc = ds4_gpu_compute_encoder(cb);
        [packed_enc setComputePipelineState:packed_pipeline];
        [packed_enc setBytes:&vec_args length:sizeof(vec_args) atIndex:0];
        [packed_enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [packed_enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
        [packed_enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
        [packed_enc setBuffer:flash_mask_buffer offset:0 atIndex:4];
        [packed_enc setBuffer:sinks_buf offset:sinks_offset atIndex:5];
        [packed_enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
        [packed_enc setBuffer:headsbuf
                        offset:ds4_gpu_tensor_offset(heads) atIndex:7];
        [packed_enc setBytes:&g_decode_attn_rope_args
                       length:sizeof(g_decode_attn_rope_args) atIndex:8];
        [packed_enc setThreadgroupMemoryLength:packed_shared_bytes atIndex:0];
        [packed_enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(packed_threads, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, packed_enc);
        g_decode_attn_rope_fuse = 0;
        g_decode_attn_rope_fuse_used = 1;
        return 1;
    }

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:vec_pipeline];
    [enc setBytes:&vec_args length:sizeof(vec_args) atIndex:0];
    [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
    [enc setBuffer:flash_mask_buffer offset:0 atIndex:4];
    [enc setBuffer:sinks_buf offset:sinks_offset atIndex:5];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
    [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:7];
    [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, n_head, nwg)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    ds4_gpu_flash_attn_reduce_args reduce_args = {
        .nrows = (int32_t)nrows,
    };
    const int fuse_rope = g_decode_attn_rope_fuse;
    g_decode_attn_rope_fuse = 0;
    if (fuse_rope) g_decode_attn_rope_fuse_used = 1;
    id<MTLComputePipelineState> reduce_pso = reduce_pipeline;
    if (fuse_rope) {
        reduce_pso = ds4_gpu_get_flash_attn_reduce_rope_pipeline((int32_t)head_dim,
                                                                   (int32_t)nwg);
        if (!reduce_pso) return 0;
    }
    bool epilogue = false;
    if (!fuse_rope && g_decode_reduce_epilogue_kernel[0]) {
        id<MTLComputePipelineState> pso = ds4_gpu_get_flash_attn_reduce_named_pipeline(
            g_decode_reduce_epilogue_kernel, (int32_t)head_dim, (int32_t)nwg);
        if (pso) { reduce_pso = pso; epilogue = true; }
        g_decode_reduce_epilogue_kernel[0] = '\0';
    }
    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:reduce_pso];
    [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
    [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:1];
    [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:2];
    if (fuse_rope) {
        [enc setBytes:&g_decode_attn_rope_args
               length:sizeof(g_decode_attn_rope_args) atIndex:3];
    }
    if (epilogue) {
        [enc setBytes:g_decode_reduce_epilogue_args length:g_decode_reduce_epilogue_len atIndex:3];
        g_decode_reduce_epilogue_used = 1;
    }
    [enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32u * nwg, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

int ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *topk,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_comp,
        uint32_t                top_k,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !model_map || !q || !raw_kv || !comp_kv || !topk ||
        n_tokens == 0 || n_raw == 0 || raw_cap < n_raw || raw_start >= raw_cap ||
        n_comp == 0 || top_k == 0 || top_k > n_comp || (top_k & (top_k - 1u)) != 0 ||
        ratio == 0 || n_head == 0 || head_dim != 512) {
        return 0;
    }

    @autoreleasepool {
        if (sinks_offset > model_size || (uint64_t)n_head * sizeof(float) > model_size - sinks_offset) {
            fprintf(stderr, "ds4: Metal indexed attention sinks range is outside the mapped model\n");
            return 0;
        }

        const uint64_t row_bytes = (uint64_t)head_dim * sizeof(float);
        const uint64_t q_bytes = (uint64_t)n_tokens * n_head * row_bytes;
        const uint64_t raw_bytes = (uint64_t)raw_cap * row_bytes;
        const uint64_t comp_row = ds4_gpu_comp_row_bytes(comp_kv_f16, head_dim);
        const uint64_t comp_bytes = (uint64_t)n_comp * comp_row;
        const uint64_t topk_bytes = (uint64_t)top_k * n_tokens * sizeof(int32_t);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_kv);
        id<MTLBuffer> compbuf = ds4_gpu_tensor_buffer(comp_kv);
        id<MTLBuffer> topkbuf = ds4_gpu_tensor_buffer(topk);
        id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
        if (!comp_row || !qbuf || !rawbuf || !compbuf || !topkbuf || !headsbuf ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
            ds4_gpu_tensor_bytes(comp_kv) < comp_bytes ||
            ds4_gpu_tensor_bytes(topk) < topk_bytes ||
            ds4_gpu_tensor_bytes(heads) < q_bytes) {
            fprintf(stderr, "ds4: Metal indexed mixed attention received undersized buffers\n");
            return 0;
        }

        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                             sinks_offset,
                                                             (uint64_t)n_head * sizeof(float),
                                                             &sinks_inner);
        if (!sinks_buf) return 0;

        id<MTLComputePipelineState> sort_pipeline =
            ds4_gpu_hot_pipeline(g_core_sort_i32_rows_asc_pipeline,
                                    "kernel_core_sort_i32_rows_asc");
        const bool decode_one_token = n_tokens == 1u;
        const bool prefill_nax =
            !decode_one_token && ds4_gpu_mpp_available() && n_tokens >= 16u &&
            top_k == 512u && window == 128u && head_dim == 512u &&
            g_core_indexed_attention_nax_pipeline != nil &&
            ds4_gpu_env_bool("DS4_METAL_V4_ATTN_NAX") != 0;
        const bool prefill_dual_heads =
            !prefill_nax && !decode_one_token && !g_quality_mode &&
            (n_head == 64u || n_head == 32u) &&
            top_k == 512u && window == 128u && head_dim == 512u &&
            (ds4_gpu_mpp_available() || getenv("DS4_METAL_DISABLE_ATTN_DUAL_M3") == NULL);
        const uint32_t decode_splits =
            decode_one_token && !g_quality_mode ? 12u : 1u;
        const bool split_decode = decode_splits > 1u;
        const bool rbf16 = !decode_one_token && !prefill_nax && ds4_gpu_store_bf16_wanted();
        id<MTLComputePipelineState> attn_pipeline =
            split_decode ?
            ds4_gpu_hot_pipeline(
                g_core_indexed_attention_heads8_split_pipeline,
                "kernel_core_indexed_mixed_attention_heads8_split") :
            decode_one_token ?
            ds4_gpu_hot_pipeline(g_core_indexed_attention_heads8_rb16_pipeline,
                                   "kernel_core_indexed_mixed_attention_heads8_rb16") :
            prefill_nax ?
            ds4_gpu_hot_pipeline(g_core_indexed_attention_nax_pipeline,
                                   "kernel_core_indexed_mixed_attention_nax") :
            rbf16 ?
            ds4_gpu_get_pipeline(prefill_dual_heads ? "kernel_core_indexed_mixed_attention_heads16_dual_rbf16"
                                                    : "kernel_core_indexed_mixed_attention_heads8_rbf16") :
            prefill_dual_heads ?
            ds4_gpu_hot_pipeline(g_core_indexed_attention_heads16_dual_pipeline,
                                   "kernel_core_indexed_mixed_attention_heads16_dual") :
            ds4_gpu_hot_pipeline(g_core_indexed_attention_heads8_pipeline,
                                   "kernel_core_indexed_mixed_attention_heads8");
        id<MTLComputePipelineState> split_reduce_pipeline = split_decode ?
            ds4_gpu_hot_pipeline(
                g_core_indexed_attention_heads8_split_reduce_pipeline,
                "kernel_core_indexed_mixed_attention_heads8_split_reduce") :
            nil;
        if (!sort_pipeline || !attn_pipeline ||
            (split_decode && !split_reduce_pipeline)) {
            return 0;
        }
        static bool said_prefill_nax;
        if (prefill_nax && !said_prefill_nax) {
            said_prefill_nax = true;
            fprintf(stderr, "ds4: prefill indexed attention runs on the tensor units (%u heads, %u rows)\n",
                    n_head, n_tokens);
        }
        if ((NSUInteger)top_k > sort_pipeline.maxTotalThreadsPerThreadgroup) {
            fprintf(stderr, "ds4: Metal indexed attention top-k exceeds sort threadgroup limit\n");
            return 0;
        }
        const bool skip_decode_sort = !g_quality_mode && decode_one_token;
        if (!skip_decode_sort &&
            !ds4_gpu_ensure_scratch_buffer(&g_indexed_topk_buffer,
                                             &g_indexed_topk_bytes,
                                             (NSUInteger)topk_bytes,
                                             "ds4_indexed_topk_sorted")) {
            return 0;
        }

        ds4_gpu_core_topk_mask_args sort_args = {
            .ne00 = (int64_t)top_k,
            .ne01 = (int64_t)n_tokens,
            .nb00 = sizeof(int32_t),
            .nb01 = (uint64_t)top_k * sizeof(int32_t),
            .ne0 = (int64_t)top_k,
            .ne1 = (int64_t)n_tokens,
            .nb0 = sizeof(int32_t),
            .nb1 = (uint64_t)top_k * sizeof(int32_t),
        };
        ds4_gpu_core_indexed_attention_args attn_args = {
            .n_tokens = n_tokens,
            .n_head = n_head,
            .n_raw = n_raw,
            .raw_cap = raw_cap,
            .raw_start = raw_start,
            .n_comp = n_comp,
            .top_k = top_k,
            .pos0 = pos0,
            .window = window,
            .ratio = ratio,
            .comp_kv_format = comp_kv_f16,
            .n_splits = decode_splits,
            .q_token_stride = (uint64_t)n_head * row_bytes,
            .q_head_stride = row_bytes,
            .raw_row_stride = row_bytes,
            .comp_row_stride = comp_row,
            .topk_token_stride = (uint64_t)top_k * sizeof(int32_t),
            .dst_token_stride = (uint64_t)n_head * row_bytes,
            .dst_head_stride = row_bytes,
            .scale = 1.0f / sqrtf((float)head_dim),
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = nil;
        if (!skip_decode_sort) {
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:sort_pipeline];
            [enc setBytes:&sort_args length:sizeof(sort_args) atIndex:0];
            [enc setBuffer:topkbuf offset:ds4_gpu_tensor_offset(topk) atIndex:1];
            [enc setBuffer:g_indexed_topk_buffer offset:0 atIndex:2];
            [enc setThreadgroupMemoryLength:(NSUInteger)top_k * sizeof(int32_t) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(top_k, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }

        if (split_decode) {
            const uint64_t nrows = (uint64_t)n_tokens * n_head;
            const uint64_t partial_bytes =
                nrows * head_dim * decode_splits * sizeof(float);
            const uint64_t stats_bytes =
                nrows * decode_splits * 2u * sizeof(float);
            if (partial_bytes > NSUIntegerMax - stats_bytes ||
                !ds4_gpu_ensure_scratch_buffer(
                    &g_flash_attn_tmp_buffer,
                    &g_flash_attn_tmp_bytes,
                    (NSUInteger)(partial_bytes + stats_bytes),
                    "ds4_dsv4_indexed_attention_split_tmp")) {
                return 0;
            }

            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:attn_pipeline];
            [enc setBytes:&attn_args length:sizeof(attn_args) atIndex:0];
            [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
            [enc setBuffer:rawbuf offset:ds4_gpu_tensor_offset(raw_kv) atIndex:2];
            [enc setBuffer:compbuf offset:ds4_gpu_tensor_offset(comp_kv) atIndex:3];
            [enc setBuffer:skip_decode_sort ? topkbuf : g_indexed_topk_buffer
                  offset:skip_decode_sort ? ds4_gpu_tensor_offset(topk) : 0
                 atIndex:4];
            [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:5];
            [enc setThreadgroupMemoryLength:16u * 128u * sizeof(uint16_t) * 4u
                                    atIndex:0];
            [enc dispatchThreadgroups:
                    MTLSizeMake((NSUInteger)n_tokens,
                                ((NSUInteger)n_head + 7u) / 8u,
                                decode_splits)
                 threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:split_reduce_pipeline];
            [enc setBytes:&attn_args length:sizeof(attn_args) atIndex:0];
            [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:1];
            [enc setBuffer:sinks_buf offset:(NSUInteger)sinks_inner atIndex:2];
            [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nrows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        } else {
            enc = ds4_gpu_compute_encoder(cb);
            if (rbf16) ds4_gpu_store_bf16_took();
            [enc setComputePipelineState:attn_pipeline];
            [enc setBytes:&attn_args length:sizeof(attn_args) atIndex:0];
            [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
            [enc setBuffer:rawbuf offset:ds4_gpu_tensor_offset(raw_kv) atIndex:2];
            [enc setBuffer:compbuf offset:ds4_gpu_tensor_offset(comp_kv) atIndex:3];
            [enc setBuffer:skip_decode_sort ? topkbuf : g_indexed_topk_buffer
                  offset:skip_decode_sort ? ds4_gpu_tensor_offset(topk) : 0
                 atIndex:4];
            [enc setBuffer:sinks_buf offset:(NSUInteger)sinks_inner atIndex:5];
            [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:6];
            if (!prefill_nax) {
                [enc setThreadgroupMemoryLength:(decode_one_token ? 16u : 1u) *
                                                128u * 4u * sizeof(uint16_t)
                                        atIndex:0];
            }
            const NSUInteger heads_per_group = prefill_nax || prefill_dual_heads ? 16u : 8u;
            [enc dispatchThreadgroups:
                    MTLSizeMake((NSUInteger)n_tokens,
                                ((NSUInteger)n_head + heads_per_group - 1u) / heads_per_group,
                                1)
                 threadsPerThreadgroup:MTLSizeMake(32, prefill_nax ? 4 : 8, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph indexed mixed attention heads")) return 0;
    }

    return 1;
}

static int ds4_gpu_attention_decode_heads_impl(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                n_comp,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_mask,
        uint32_t                n_head,
        uint32_t                head_dim,
        const ds4_gpu_tensor *comp_ids,
        uint32_t                comp_source_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !model_map || !q || !raw_kv ||
        n_raw == 0 || n_head == 0 || head_dim == 0 ||
        raw_cap < n_raw || raw_start >= raw_cap ||
        n_raw > UINT32_MAX - n_comp ||
        (n_comp != 0 && !comp_kv) ||
        (use_mask != 0 && !comp_mask)) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
        const uint64_t raw_bytes = (uint64_t)raw_cap * head_dim * sizeof(float);
        const uint64_t comp_bytes = (uint64_t)(comp_ids ? comp_source_rows : n_comp) *
                                    ds4_gpu_comp_row_bytes(comp_kv_f16, head_dim);
        const uint64_t sink_bytes = (uint64_t)n_head * sizeof(float);
        if (sinks_offset > model_size || sink_bytes > model_size - sinks_offset) {
            fprintf(stderr, "ds4: Metal graph attention heads sink range is outside the mapped model\n");
            return 0;
        }

        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_kv);
        id<MTLBuffer> compbuf = n_comp ? ds4_gpu_tensor_buffer(comp_kv) : rawbuf;
        id<MTLBuffer> maskbuf = use_mask ? ds4_gpu_tensor_buffer(comp_mask) : rawbuf;
        id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
        const uint64_t comp_mask_bytes = use_mask ? (uint64_t)n_comp * sizeof(float) : 0u;
        if (!qbuf || !rawbuf || !compbuf || !maskbuf || !headsbuf ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
            (n_comp && ds4_gpu_tensor_bytes(comp_kv) < comp_bytes) ||
            (use_mask && ds4_gpu_tensor_bytes(comp_mask) < comp_mask_bytes) ||
            ds4_gpu_tensor_bytes(heads) < q_bytes) {
            fprintf(stderr, "ds4: Metal graph attention heads received undersized buffers\n");
            return 0;
        }

        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, sink_bytes, &sinks_inner);
        if (!sinks_buf) return 0;

        if (n_comp == 0) {
            if (g_kv_task.pending && !ds4_gpu_kv_norm_task_flush()) return 0;
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;

            if (!ds4_gpu_encode_flash_attention_raw_heads(cb,
                                                            heads,
                                                            sinks_buf,
                                                            (NSUInteger)sinks_inner,
                                                            q,
                                                            raw_kv,
                                                            n_raw,
                                                            raw_cap,
                                                            raw_start,
                                                            n_head,
                                                            head_dim)) {
                return 0;
            }

            if (!ds4_gpu_finish_command_buffer(cb, owned, "graph raw attention heads")) return 0;
            return 1;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_flash_attention_gathered_heads(cb,
                                                             heads,
                                                             sinks_buf,
                                                             (NSUInteger)sinks_inner,
                                                             q,
                                                             raw_kv,
                                                             n_raw,
                                                             raw_cap,
                                                             raw_start,
                                                             comp_kv,
                                                             comp_kv_f16,
                                                             n_comp,
                                                             comp_mask,
                                                             use_mask,
                                                             n_head,
                                                             head_dim,
                                                             comp_ids,
                                                             comp_source_rows)) {
            return 0;
        }

        if (g_kv_task.pending) {
            static int warned;
            if (!warned) {
                warned = 1;
                fprintf(stderr, "ds4: deferred kv norm task was not consumed by the attention path\n");
            }
            if (!ds4_gpu_kv_norm_task_flush()) return 0;
        }
        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph attention heads")) return 0;
    }

    return 1;
}

int ds4_gpu_attention_decode_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                n_comp,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_mask,
        uint32_t                n_head,
        uint32_t                head_dim) {
    return ds4_gpu_attention_decode_heads_impl(heads, model_map, model_size, sinks_offset, q, raw_kv,
        n_raw, raw_cap, raw_start, comp_kv, comp_kv_f16, n_comp, comp_mask, use_mask, n_head, head_dim,
        NULL, 0);
}

int ds4_gpu_attention_decode_heads_gather_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        const ds4_gpu_tensor *comp_cache,
        uint32_t                comp_format,
        uint32_t                comp_rows,
        const ds4_gpu_tensor *comp_ids,
        uint32_t                n_comp,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!comp_cache || !comp_ids || !n_comp || n_comp > comp_rows) return 0;
    if (comp_format != DS4_GPU_COMP_KV_F32 && comp_format != DS4_GPU_COMP_KV_FP4_E4M3) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_flash_kv_stage_gather_ready(head_dim)) return 0;
    return ds4_gpu_attention_decode_heads_impl(heads, model_map, model_size, sinks_offset, q, raw_kv,
        n_raw, raw_cap, raw_start, comp_cache, comp_format, n_comp, NULL, 0, n_head, head_dim, comp_ids,
        comp_rows);
}

int ds4_gpu_attention_decode_heads_gather_rows_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                pos0,
        const ds4_gpu_tensor *fresh_kv,
        const ds4_gpu_tensor *comp_cache,
        uint32_t                comp_format,
        uint32_t                comp_rows,
        const ds4_gpu_tensor *comp_ids,
        uint32_t                comp_ids_stride,
        uint32_t                n_comp,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t n_keys = n_raw + n_comp;
    if (!heads || !model_map || !q || !raw_kv || !fresh_kv || !comp_cache || !comp_ids || rows < 2u ||
        rows > 8u || head_dim != 512u || n_head == 0u || n_raw == 0u || n_raw > raw_cap || n_raw < rows ||
        n_comp == 0u || n_comp > comp_rows || comp_ids_stride < n_comp || n_keys > 8192u ||
        (comp_format != DS4_GPU_COMP_KV_F32 && comp_format != DS4_GPU_COMP_KV_FP4_E4M3) ||
        pos0 + 1u < n_raw || !ds4_gpu_flash_kv_stage_gather_ready(head_dim) ||
        !g_flash_kv_stage_gather_f16_rows_pipeline || g_decode_attn_rope_fuse ||
        getenv("DS4_METAL_DISABLE_V41_ATTN_ROWS") != NULL) return 0;
    @autoreleasepool {
        const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
        const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
        const uint64_t sink_bytes = (uint64_t)n_head * sizeof(float);
        if (sinks_offset > model_size || sink_bytes > model_size - sinks_offset ||
            ds4_gpu_tensor_bytes(q) < (uint64_t)rows * n_head * row_bytes ||
            ds4_gpu_tensor_bytes(heads) < (uint64_t)rows * n_head * row_bytes ||
            ds4_gpu_tensor_bytes(raw_kv) < (uint64_t)raw_cap * row_bytes ||
            ds4_gpu_tensor_bytes(fresh_kv) < (uint64_t)rows * row_bytes ||
            ds4_gpu_tensor_bytes(comp_cache) < (uint64_t)comp_rows * ds4_gpu_comp_row_bytes(comp_format, head_dim) ||
            ds4_gpu_tensor_bytes(comp_ids) < ((uint64_t)(rows - 1u) * comp_ids_stride + n_comp) * sizeof(int32_t))
            return 0;
        const uint32_t ncpsg = 32;
        static int nwg_env = -1;
        if (nwg_env < 0) {
            const char *e = getenv("DS4_METAL_FLASH_NWG");
            nwg_env = e ? atoi(e) : 0;
        }
        uint32_t nwg = nwg_env > 0 ? (uint32_t)nwg_env : 32u;
        if (nwg > 32u) nwg = 32u;
        if (nwg < 1u) nwg = 1u;
        const uint32_t nsg = ds4_gpu_flash_attn_vec_nsg(n_keys, nwg, ncpsg);
        const bool m5_persistent_zero_mask =
            ds4_gpu_device_is_m5_apple_silicon() &&
            getenv("DS4_METAL_DISABLE_M5_PERSISTENT_ZERO_ATTN_MASK") == NULL;
        const bool use_persistent_zero_mask =
            (ds4_gpu_device_name_contains("M3") || m5_persistent_zero_mask) &&
            getenv("DS4_METAL_DISABLE_PERSISTENT_ZERO_ATTN_MASK") == NULL;
        const bool has_kvpad = (n_keys % ncpsg) != 0;
        const bool use_shared_kvpad = has_kvpad && ds4_gpu_device_name_contains("M3") &&
            getenv("DS4_METAL_DISABLE_SHARED_KV_PAD") == NULL;
        if (!use_persistent_zero_mask ||
            (has_kvpad && getenv("DS4_METAL_DISABLE_GATHERED_KV_PAD_FUSION") != NULL)) return 0;
        const NSUInteger mask_bytes = (NSUInteger)n_keys * sizeof(uint16_t);
        const NSUInteger kv_bytes = (NSUInteger)n_keys * row_bytes_f16;
        const NSUInteger pad_bytes = 2u * (NSUInteger)ncpsg * row_bytes_f16 + (NSUInteger)ncpsg * sizeof(uint16_t);
        const NSUInteger nrows = (NSUInteger)n_head * rows;
        const NSUInteger tmp_bytes = nrows * (NSUInteger)head_dim * (NSUInteger)nwg * sizeof(float) +
                                     nrows * (2u * (NSUInteger)nwg) * sizeof(float);
        id<MTLComputePipelineState> vec_pipeline = ds4_gpu_get_flash_attn_vec_pipeline(
            "kernel_flash_attn_ext_vec_f16_dk512_dv512", true, true, false, false, has_kvpad, use_shared_kvpad,
            (int32_t)head_dim, (int32_t)head_dim, (int32_t)nsg, (int32_t)nwg);
        id<MTLComputePipelineState> reduce_pso = ds4_gpu_get_flash_attn_reduce_pipeline((int32_t)head_dim,
                                                                                         (int32_t)nwg);
        bool epilogue = false;
        if (g_decode_reduce_epilogue_kernel[0]) {
            id<MTLComputePipelineState> pso = ds4_gpu_get_flash_attn_reduce_named_pipeline(
                g_decode_reduce_epilogue_kernel, (int32_t)head_dim, (int32_t)nwg);
            if (pso) { reduce_pso = pso; epilogue = true; }
        }
        if (!vec_pipeline || !reduce_pso ||
            !ds4_gpu_ensure_zero_attention_mask(mask_bytes) ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer, &g_flash_attn_kv_bytes, kv_bytes * rows,
                                           "ds4_flash_attn_kv") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer, &g_flash_attn_pad_bytes, pad_bytes * rows,
                                           "ds4_flash_attn_pad") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer, &g_flash_attn_tmp_bytes, tmp_bytes,
                                           "ds4_flash_attn_tmp")) return 0;
        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, sink_bytes,
                                                           &sinks_inner);
        if (!sinks_buf) return 0;
        if (epilogue) g_decode_reduce_epilogue_kernel[0] = '\0';
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        struct {
            uint32_t raw_cap, pos0, n_raw, n_comp, pad_rows, shared_pad, rows, ids_stride, comp_format;
        } stage_args = {raw_cap, pos0, n_raw, n_comp, has_kvpad ? ncpsg : 0u, use_shared_kvpad ? 1u : 0u, rows,
                        comp_ids_stride, comp_format};
        const NSUInteger total = (NSUInteger)n_keys * 128u + (has_kvpad ? (NSUInteger)ncpsg * 128u + ncpsg : 0u);
        NSUInteger nth = g_flash_kv_stage_gather_f16_rows_pipeline.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        if (nth > total) nth = total;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (g_kv_task.pending) {
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_kv_norm_task_flush()) return 0;
            enc = ds4_gpu_compute_encoder(cb);
        }
        [enc setComputePipelineState:g_flash_kv_stage_gather_f16_rows_pipeline];
        [enc setBytes:&stage_args length:sizeof(stage_args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_kv) offset:ds4_gpu_tensor_offset(raw_kv) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(comp_cache) offset:ds4_gpu_tensor_offset(comp_cache) atIndex:2];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_zero_mask_buffer offset:0 atIndex:4];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(comp_ids) offset:ds4_gpu_tensor_offset(comp_ids) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(fresh_kv) offset:ds4_gpu_tensor_offset(fresh_kv) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((total + nth - 1u) / nth, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        ds4_gpu_flash_attn_vec_args vec_args = {
            .ne01 = 1, .ne02 = (int32_t)n_head, .ne03 = (int32_t)rows,
            .nb01 = (uint64_t)n_head * row_bytes, .nb02 = row_bytes, .nb03 = (uint64_t)n_head * row_bytes,
            .ne11 = (int32_t)n_keys, .ne_12_2 = 1, .ne_12_3 = (int32_t)rows,
            .ns10 = (int32_t)head_dim, .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_keys * row_bytes_f16, .nb13 = (uint64_t)n_keys * row_bytes_f16,
            .ns20 = (int32_t)head_dim, .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_keys * row_bytes_f16, .nb23 = (uint64_t)n_keys * row_bytes_f16,
            .ne31 = 1, .ne32 = 1, .ne33 = (int32_t)rows,
            .nb31 = mask_bytes, .nb32 = mask_bytes, .nb33 = 0,
            .ne1 = (int32_t)n_head, .ne2 = 1, .ne3 = (int32_t)rows,
            .scale = 1.0f / sqrtf((float)head_dim), .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f,
            .n_head_log2 = 0, .logit_softcap = 0.0f,
        };
        const NSUInteger shared_elems = (ds4_gpu_align_up_ns(head_dim, 128u) + 4u * ncpsg +
                                         2u * ds4_gpu_align_up_ns(head_dim, 128u)) * nsg;
        const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:vec_pipeline];
        [enc setBytes:&vec_args length:sizeof(vec_args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_zero_mask_buffer offset:0 atIndex:4];
        [enc setBuffer:sinks_buf offset:(NSUInteger)sinks_inner atIndex:5];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
        [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:7];
        [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, n_head, (NSUInteger)rows * nwg)
             threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        ds4_gpu_flash_attn_reduce_args reduce_args = { .nrows = (int32_t)nrows };
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:reduce_pso];
        [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
        [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:2];
        if (epilogue) {
            [enc setBytes:g_decode_reduce_epilogue_args length:g_decode_reduce_epilogue_len atIndex:3];
            g_decode_reduce_epilogue_used = 1;
        }
        [enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32u * nwg, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph attention heads, rows")) return 0;
    }
    return 1;
}

typedef struct {
    ds4_gpu_flash_kv_stage_f16_args stage;
    uint32_t group_rows, slot, q_vecs, q_row;
    uint64_t kv_off, pad_off, q_off;
} ds4_gpu_flash_kv_stage_session_args;

typedef struct {
    int32_t  nrows;
    uint32_t rid0, dst_row;
    uint64_t tmp_off;
} ds4_gpu_flash_reduce_session_args;

int ds4_gpu_attention_decode_heads_gather_sessions_tensor(
        ds4_gpu_tensor        *heads,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               sinks_offset,
        const ds4_gpu_tensor  *q,
        ds4_gpu_tensor *const *raw_kv,
        const uint32_t        *n_raw,
        uint32_t               raw_cap,
        const uint32_t        *raw_start,
        ds4_gpu_tensor *const *comp_cache,
        uint32_t               comp_format,
        const uint32_t        *comp_rows,
        ds4_gpu_tensor *const *comp_ids,
        const uint32_t        *n_comp,
        const uint32_t        *batch_row,
        uint32_t               n_head,
        uint32_t               head_dim,
        uint32_t               rows,
        uint32_t              *groups_out) {
    enum { R = DS4_GPU_BIND_ROWS_MAX };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !model_map || !q || !raw_kv || !n_raw || !raw_start || !comp_cache || !comp_rows || !comp_ids ||
        !n_comp || !batch_row || rows == 0u || rows > R || head_dim != 512u || n_head == 0u || raw_cap == 0u ||
        (comp_format != DS4_GPU_COMP_KV_F32 && comp_format != DS4_GPU_COMP_KV_FP4_E4M3) ||
        !ds4_gpu_flash_kv_stage_gather_ready(head_dim) || g_decode_attn_rope_fuse ||
        !g_decode_reduce_epilogue_kernel[0]) return 0;
    const uint32_t ncpsg = 32;
    static int nwg_env = -1;
    if (nwg_env < 0) {
        const char *e = getenv("DS4_METAL_FLASH_NWG");
        nwg_env = e ? atoi(e) : 0;
    }
    uint32_t nwg = nwg_env > 0 ? (uint32_t)nwg_env : 32u;
    if (nwg > 32u) nwg = 32u;
    if (nwg < 1u) nwg = 1u;
    const bool use_persistent_zero_mask =
        (ds4_gpu_device_name_contains("M3") ||
         (ds4_gpu_device_is_m5_apple_silicon() && getenv("DS4_METAL_DISABLE_M5_PERSISTENT_ZERO_ATTN_MASK") == NULL)) &&
        getenv("DS4_METAL_DISABLE_PERSISTENT_ZERO_ATTN_MASK") == NULL;
    const bool use_shared_kvpad = ds4_gpu_device_name_contains("M3") &&
        getenv("DS4_METAL_DISABLE_SHARED_KV_PAD") == NULL;
    const bool pad_fusion = getenv("DS4_METAL_DISABLE_GATHERED_KV_PAD_FUSION") == NULL;
    if (!use_persistent_zero_mask) return 0;
    const uint64_t row_bytes = (uint64_t)head_dim * sizeof(float), row_bytes_f16 = (uint64_t)head_dim * sizeof(uint16_t);
    const uint64_t q_row_bytes = (uint64_t)n_head * row_bytes;
    const uint64_t comp_row = ds4_gpu_comp_row_bytes(comp_format, head_dim);
    const uint64_t tmp_row = (uint64_t)n_head * ((uint64_t)head_dim * nwg + 2u * nwg) * sizeof(float);
    uint32_t group[R], keys[R], g_keys[R], g_rows[R] = {0}, g_slot0[R], g_seen[R] = {0}, n_groups = 0, max_keys = 0;
    bool g_copy[R] = {false};
    uint64_t g_kv[R], g_pad[R], g_tmp[R], kv_total = 0, pad_total = 0, tmp_total = 0;
    for (uint32_t r = 0; r < rows; r++) {
        if (!raw_kv[r] || !comp_cache[r] || !comp_ids[r] || n_raw[r] == 0u || n_raw[r] > raw_cap ||
            raw_start[r] >= raw_cap || n_comp[r] == 0u || n_comp[r] > comp_rows[r] || n_raw[r] > UINT32_MAX - n_comp[r] ||
            ds4_gpu_tensor_bytes(comp_cache[r]) < (uint64_t)comp_rows[r] * comp_row ||
            ds4_gpu_tensor_bytes(comp_ids[r]) < (uint64_t)n_comp[r] * sizeof(int32_t) ||
            ds4_gpu_tensor_bytes(q) < ((uint64_t)batch_row[r] + 1u) * q_row_bytes ||
            ds4_gpu_tensor_bytes(heads) < ((uint64_t)batch_row[r] + 1u) * q_row_bytes) return 0;
        keys[r] = n_raw[r] + n_comp[r];
        if ((keys[r] % ncpsg) != 0u && !pad_fusion) return 0;
        if (keys[r] > max_keys) max_keys = keys[r];
        uint32_t g = 0;
        while (g < n_groups && g_keys[g] != keys[r]) g++;
        if (g == n_groups) g_keys[n_groups++] = keys[r];
        group[r] = g;
        g_rows[g]++;
    }
    for (uint32_t g = 0, slot = 0; g < n_groups; g++) {
        const uint64_t pad_rows = (g_keys[g] % ncpsg) != 0u ? ncpsg : 0u;
        g_slot0[g] = slot;
        slot += g_rows[g];
        g_kv[g] = kv_total;
        g_pad[g] = pad_total;
        g_tmp[g] = tmp_total;
        kv_total += (uint64_t)g_rows[g] * g_keys[g] * row_bytes_f16;
        pad_total += (uint64_t)g_rows[g] * (2u * pad_rows * row_bytes_f16 + pad_rows * sizeof(uint16_t));
        tmp_total += (uint64_t)g_rows[g] * tmp_row;
    }
    uint32_t slot[R];
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t g = group[r];
        slot[r] = g_slot0[g] + g_seen[g]++;
        if (slot[r] != batch_row[r]) g_copy[g] = true;
    }
    bool any_copy = false;
    for (uint32_t g = 0; g < n_groups; g++) any_copy = any_copy || g_copy[g];
    ds4_gpu_flash_kv_stage_session_args stage_args[R];
    ds4_gpu_flash_reduce_session_args reduce_args[R];
    uint64_t raw_off[R] = {0}, comp_off[R] = {0}, ids_off[R] = {0};
    uint32_t max_total = 0;
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t g = group[r], local = slot[r] - g_slot0[g];
        const uint32_t pad_rows = (keys[r] % ncpsg) != 0u ? ncpsg : 0u;
        stage_args[r] = (ds4_gpu_flash_kv_stage_session_args){
            .stage = {.raw_cap = raw_cap, .raw_start = raw_start[r], .n_raw = n_raw[r], .n_comp = n_comp[r],
                      .pad_rows = pad_rows, .shared_pad = pad_rows && use_shared_kvpad ? 1u : 0u,
                      .comp_format = comp_format},
            .group_rows = g_rows[g], .slot = local,
            .q_vecs = g_copy[g] ? (uint32_t)(q_row_bytes / 16u) : 0u, .q_row = batch_row[r],
            .kv_off = g_kv[g] + (uint64_t)local * keys[r] * row_bytes_f16, .pad_off = g_pad[g],
            .q_off = (uint64_t)slot[r] * q_row_bytes,
        };
        reduce_args[r] = (ds4_gpu_flash_reduce_session_args){
            .nrows = (int32_t)(g_rows[g] * n_head), .rid0 = local * n_head, .dst_row = batch_row[r],
            .tmp_off = g_tmp[g],
        };
        const uint32_t total = keys[r] * 128u + (pad_rows ? pad_rows * 128u + pad_rows : 0u);
        const uint32_t q_vecs = stage_args[r].q_vecs;
        if (total > max_total) max_total = total;
        if (q_vecs > max_total) max_total = q_vecs;
    }
    const uint64_t sink_bytes = (uint64_t)n_head * sizeof(float);
    if (sinks_offset > model_size || sink_bytes > model_size - sinks_offset) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> stage_pso = ds4_gpu_get_pipeline("kernel_core_flash_kv_stage_gather_f16_sessions");
        id<MTLComputePipelineState> reduce_pso = ds4_gpu_get_flash_attn_reduce_named_pipeline(
            g_decode_reduce_epilogue_kernel, (int32_t)head_dim, (int32_t)nwg);
        if (!stage_pso || !reduce_pso ||
            !ds4_gpu_ensure_zero_attention_mask((NSUInteger)max_keys * sizeof(uint16_t)) ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer, &g_flash_attn_kv_bytes, (NSUInteger)kv_total,
                                           "ds4_flash_attn_kv") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer, &g_flash_attn_pad_bytes,
                                           (NSUInteger)(pad_total ? pad_total : 16u), "ds4_flash_attn_pad") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer, &g_flash_attn_tmp_bytes, (NSUInteger)tmp_total,
                                           "ds4_flash_attn_tmp") ||
            (any_copy && !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_q_buffer, &g_flash_attn_q_bytes,
                                                        (NSUInteger)rows * q_row_bytes, "ds4_flash_attn_q")))
            return 0;
        id<MTLComputePipelineState> vec_pso[R];
        for (uint32_t g = 0; g < n_groups; g++) {
            const bool has_kvpad = (g_keys[g] % ncpsg) != 0u;
            vec_pso[g] = ds4_gpu_get_flash_attn_vec_pipeline("kernel_flash_attn_ext_vec_f16_dk512_dv512", true, true,
                false, false, has_kvpad, has_kvpad && use_shared_kvpad, (int32_t)head_dim, (int32_t)head_dim,
                (int32_t)ds4_gpu_flash_attn_vec_nsg(g_keys[g], nwg, ncpsg), (int32_t)nwg);
            if (!vec_pso[g]) return 0;
        }
        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, sink_bytes,
                                                           &sinks_inner);
        if (!sinks_buf) return 0;
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        const NSUInteger q_offset = ds4_gpu_tensor_offset(q);
        id<MTLBuffer> q_dst = any_copy ? g_flash_attn_q_buffer : qbuf;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (g_kv_task.pending) {
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_kv_norm_task_flush()) return -1;
            enc = ds4_gpu_compute_encoder(cb);
        }
        [enc setComputePipelineState:stage_pso];
        [enc setBytes:stage_args length:(NSUInteger)rows * sizeof(stage_args[0]) atIndex:0];
        if (!ds4_core_bind_rows(enc, 1, raw_kv, raw_off, (uint64_t)raw_cap * row_bytes, rows, MTLResourceUsageRead)) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return -1;
        }
        if (!ds4_core_bind_rows(enc, 2, comp_cache, comp_off, comp_row, rows, MTLResourceUsageRead) ||
            !ds4_core_bind_rows(enc, 6, comp_ids, ids_off, sizeof(int32_t), rows, MTLResourceUsageRead)) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return -1;
        }
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_zero_mask_buffer offset:0 atIndex:4];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:5];
        [enc setBuffer:qbuf offset:q_offset atIndex:7];
        [enc setBuffer:q_dst offset:any_copy ? 0u : q_offset atIndex:8];
        NSUInteger nth = stage_pso.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        if (nth > max_total) nth = max_total;
        [enc dispatchThreadgroups:MTLSizeMake((max_total + nth - 1u) / nth, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        for (uint32_t g = 0; g < n_groups; g++) {
            const uint64_t n_keys = g_keys[g], mask_bytes = n_keys * sizeof(uint16_t);
            const uint32_t nsg = ds4_gpu_flash_attn_vec_nsg(g_keys[g], nwg, ncpsg);
            ds4_gpu_flash_attn_vec_args vec_args = {
                .ne01 = 1, .ne02 = (int32_t)n_head, .ne03 = (int32_t)g_rows[g],
                .nb01 = q_row_bytes, .nb02 = row_bytes, .nb03 = q_row_bytes,
                .ne11 = (int32_t)n_keys, .ne_12_2 = 1, .ne_12_3 = (int32_t)g_rows[g],
                .ns10 = (int32_t)head_dim, .nb11 = row_bytes_f16,
                .nb12 = n_keys * row_bytes_f16, .nb13 = n_keys * row_bytes_f16,
                .ns20 = (int32_t)head_dim, .nb21 = row_bytes_f16,
                .nb22 = n_keys * row_bytes_f16, .nb23 = n_keys * row_bytes_f16,
                .ne31 = 1, .ne32 = 1, .ne33 = (int32_t)g_rows[g],
                .nb31 = mask_bytes, .nb32 = mask_bytes, .nb33 = 0,
                .ne1 = (int32_t)n_head, .ne2 = 1, .ne3 = (int32_t)g_rows[g],
                .scale = 1.0f / sqrtf((float)head_dim), .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f,
                .n_head_log2 = 0, .logit_softcap = 0.0f,
            };
            const NSUInteger shared_elems = (ds4_gpu_align_up_ns(head_dim, 128u) + 4u * ncpsg +
                                             2u * ds4_gpu_align_up_ns(head_dim, 128u)) * nsg;
            const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:vec_pso[g]];
            [enc setBytes:&vec_args length:sizeof(vec_args) atIndex:0];
            if (g_copy[g]) [enc setBuffer:g_flash_attn_q_buffer offset:(NSUInteger)g_slot0[g] * q_row_bytes atIndex:1];
            else [enc setBuffer:qbuf offset:q_offset + (NSUInteger)g_slot0[g] * q_row_bytes atIndex:1];
            [enc setBuffer:g_flash_attn_kv_buffer offset:(NSUInteger)g_kv[g] atIndex:2];
            [enc setBuffer:g_flash_attn_kv_buffer offset:(NSUInteger)g_kv[g] atIndex:3];
            [enc setBuffer:g_flash_attn_zero_mask_buffer offset:0 atIndex:4];
            [enc setBuffer:sinks_buf offset:(NSUInteger)sinks_inner atIndex:5];
            [enc setBuffer:g_flash_attn_pad_buffer offset:(NSUInteger)g_pad[g] atIndex:6];
            [enc setBuffer:g_flash_attn_tmp_buffer offset:(NSUInteger)g_tmp[g] atIndex:7];
            [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, n_head, (NSUInteger)g_rows[g] * nwg)
                 threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:reduce_pso];
        [enc setBytes:reduce_args length:(NSUInteger)rows * sizeof(reduce_args[0]) atIndex:0];
        [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:2];
        [enc setBytes:g_decode_reduce_epilogue_args length:g_decode_reduce_epilogue_len atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows * n_head, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32u * nwg, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        g_decode_reduce_epilogue_kernel[0] = '\0';
        g_decode_reduce_epilogue_used = 1;
        if (groups_out) *groups_out = n_groups;
        return ds4_gpu_finish_command_buffer(cb, owned, "graph attention heads, each row its own session") ? 1 : -1;
    }
}

int ds4_gpu_attention_decode_heads_span_rows_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        const ds4_gpu_tensor *block_kv,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                rows,
        bool                    shared_keys) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !model_map || !q || !raw_kv || !block_kv || rows < 2u || rows > 8u || head_dim != 512u ||
        n_head == 0u || n_raw == 0u || n_raw > raw_cap || raw_start >= raw_cap || n_raw > 8192u - rows ||
        g_decode_attn_rope_fuse || g_decode_reduce_epilogue_kernel[0]) return 0;
    const uint32_t n_keys = n_raw + rows;
    const uint32_t copies = shared_keys ? 1u : rows;
    @autoreleasepool {
        const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
        const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
        const uint64_t sink_bytes = (uint64_t)n_head * sizeof(float);
        if (sinks_offset > model_size || sink_bytes > model_size - sinks_offset ||
            ds4_gpu_tensor_bytes(q) < (uint64_t)rows * n_head * row_bytes ||
            ds4_gpu_tensor_bytes(heads) < (uint64_t)rows * n_head * row_bytes ||
            ds4_gpu_tensor_bytes(raw_kv) < (uint64_t)raw_cap * row_bytes ||
            ds4_gpu_tensor_bytes(block_kv) < (uint64_t)rows * row_bytes)
            return 0;
        const uint32_t ncpsg = 32;
        static int nwg_env = -1;
        if (nwg_env < 0) {
            const char *e = getenv("DS4_METAL_FLASH_NWG");
            nwg_env = e ? atoi(e) : 0;
        }
        uint32_t nwg = nwg_env > 0 ? (uint32_t)nwg_env : 32u;
        if (nwg > 32u) nwg = 32u;
        const uint32_t nsg = ds4_gpu_flash_attn_vec_nsg(n_keys, nwg, ncpsg);
        const bool m5_persistent_zero_mask =
            ds4_gpu_device_is_m5_apple_silicon() &&
            getenv("DS4_METAL_DISABLE_M5_PERSISTENT_ZERO_ATTN_MASK") == NULL;
        const bool use_persistent_zero_mask =
            (ds4_gpu_device_name_contains("M3") || m5_persistent_zero_mask) &&
            getenv("DS4_METAL_DISABLE_PERSISTENT_ZERO_ATTN_MASK") == NULL;
        if (!use_persistent_zero_mask) return 0;
        const bool has_kvpad = (n_keys % ncpsg) != 0;
        const bool use_shared_kvpad = has_kvpad && ds4_gpu_device_name_contains("M3") &&
            getenv("DS4_METAL_DISABLE_SHARED_KV_PAD") == NULL;
        const NSUInteger mask_bytes = (NSUInteger)n_keys * sizeof(uint16_t);
        const NSUInteger kv_bytes = (NSUInteger)n_keys * row_bytes_f16;
        const NSUInteger pad_bytes = 2u * (NSUInteger)ncpsg * row_bytes_f16 + (NSUInteger)ncpsg * sizeof(uint16_t);
        const NSUInteger nrows = (NSUInteger)n_head * rows;
        const NSUInteger tmp_bytes = nrows * (NSUInteger)head_dim * (NSUInteger)nwg * sizeof(float) +
                                     nrows * (2u * (NSUInteger)nwg) * sizeof(float);
        id<MTLComputePipelineState> stage_pipeline = ds4_gpu_get_pipeline("kernel_core_flash_kv_stage_span_f16_rows");
        id<MTLComputePipelineState> vec_pipeline = ds4_gpu_get_flash_attn_vec_pipeline(
            "kernel_flash_attn_ext_vec_f16_dk512_dv512", true, true, false, false, has_kvpad, use_shared_kvpad,
            (int32_t)head_dim, (int32_t)head_dim, (int32_t)nsg, (int32_t)nwg);
        id<MTLComputePipelineState> reduce_pipeline = ds4_gpu_get_flash_attn_reduce_pipeline((int32_t)head_dim,
                                                                                              (int32_t)nwg);
        if (!stage_pipeline || !vec_pipeline || !reduce_pipeline ||
            !ds4_gpu_ensure_zero_attention_mask(mask_bytes) ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer, &g_flash_attn_kv_bytes, kv_bytes * copies,
                                           "ds4_flash_attn_kv") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer, &g_flash_attn_pad_bytes, pad_bytes * copies,
                                           "ds4_flash_attn_pad") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer, &g_flash_attn_tmp_bytes, tmp_bytes,
                                           "ds4_flash_attn_tmp")) return 0;
        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, sink_bytes,
                                                           &sinks_inner);
        if (!sinks_buf) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        struct {
            uint32_t raw_cap, raw_start, n_raw, n_block, pad_rows, shared_pad, copies;
        } stage_args = {raw_cap, raw_start, n_raw, rows, has_kvpad ? ncpsg : 0u, use_shared_kvpad ? 1u : 0u, copies};
        const NSUInteger total = (NSUInteger)n_keys * 128u + (has_kvpad ? (NSUInteger)ncpsg * 128u + ncpsg : 0u);
        NSUInteger nth = stage_pipeline.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        if (nth > total) nth = total;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (g_kv_task.pending) {
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_kv_norm_task_flush()) return 0;
            enc = ds4_gpu_compute_encoder(cb);
        }
        [enc setComputePipelineState:stage_pipeline];
        [enc setBytes:&stage_args length:sizeof(stage_args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_kv) offset:ds4_gpu_tensor_offset(raw_kv) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(block_kv) offset:ds4_gpu_tensor_offset(block_kv) atIndex:2];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_zero_mask_buffer offset:0 atIndex:4];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((total + nth - 1u) / nth, copies, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        ds4_gpu_flash_attn_vec_args vec_args = {
            .ne01 = 1, .ne02 = (int32_t)n_head, .ne03 = (int32_t)rows,
            .nb01 = (uint64_t)n_head * row_bytes, .nb02 = row_bytes, .nb03 = (uint64_t)n_head * row_bytes,
            .ne11 = (int32_t)n_keys, .ne_12_2 = 1, .ne_12_3 = (int32_t)copies,
            .ns10 = (int32_t)head_dim, .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_keys * row_bytes_f16, .nb13 = (uint64_t)n_keys * row_bytes_f16,
            .ns20 = (int32_t)head_dim, .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_keys * row_bytes_f16, .nb23 = (uint64_t)n_keys * row_bytes_f16,
            .ne31 = 1, .ne32 = 1, .ne33 = (int32_t)copies,
            .nb31 = mask_bytes, .nb32 = mask_bytes, .nb33 = 0,
            .ne1 = (int32_t)n_head, .ne2 = 1, .ne3 = (int32_t)rows,
            .scale = 1.0f / sqrtf((float)head_dim), .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f,
            .n_head_log2 = 0, .logit_softcap = 0.0f,
        };
        const NSUInteger shared_elems = (ds4_gpu_align_up_ns(head_dim, 128u) + 4u * ncpsg +
                                         2u * ds4_gpu_align_up_ns(head_dim, 128u)) * nsg;
        const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:vec_pipeline];
        [enc setBytes:&vec_args length:sizeof(vec_args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_zero_mask_buffer offset:0 atIndex:4];
        [enc setBuffer:sinks_buf offset:(NSUInteger)sinks_inner atIndex:5];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
        [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:7];
        [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, n_head, (NSUInteger)rows * nwg)
             threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        ds4_gpu_flash_attn_reduce_args reduce_args = { .nrows = (int32_t)nrows };
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:reduce_pipeline];
        [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
        [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32u * nwg, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph attention heads, span rows")) return 0;
    }
    return 1;
}

int ds4_gpu_attention_decode_heads_gather_block_rows_tensor(
        ds4_gpu_tensor       *heads,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t              n_raw,
        uint32_t              raw_cap,
        uint32_t              raw_start,
        const ds4_gpu_tensor *comp_cache,
        uint32_t              comp_format,
        uint32_t              comp_rows,
        const ds4_gpu_tensor *comp_ids,
        uint32_t              n_comp,
        const ds4_gpu_tensor *block_kv,
        uint32_t              n_block,
        ds4_gpu_tensor       *ctx_out_f16,
        uint32_t              n_head,
        uint32_t              head_dim,
        uint32_t              rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !model_map || !q || !block_kv || rows == 0u || rows > 8u || head_dim != 512u ||
        n_head == 0u || n_block == 0u || (n_raw != 0u && (!raw_kv || n_raw > raw_cap || raw_start >= raw_cap)) ||
        (n_comp != 0u && (!comp_cache || !comp_ids || n_comp > comp_rows ||
                          (comp_format != DS4_GPU_COMP_KV_F32 && comp_format != DS4_GPU_COMP_KV_FP4_E4M3))) ||
        n_raw > 8192u || n_comp > 8192u - n_raw || n_block > 8192u - n_raw - n_comp ||
        g_decode_attn_rope_fuse)
        return 0;
    const uint32_t n_ctx = n_raw + n_comp;
    const uint32_t n_keys = n_ctx + n_block;
    @autoreleasepool {
        const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
        const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
        const uint64_t sink_bytes = (uint64_t)n_head * sizeof(float);
        if (sinks_offset > model_size || sink_bytes > model_size - sinks_offset ||
            ds4_gpu_tensor_bytes(q) < (uint64_t)rows * n_head * row_bytes ||
            ds4_gpu_tensor_bytes(heads) < (uint64_t)rows * n_head * row_bytes ||
            (n_raw && ds4_gpu_tensor_bytes(raw_kv) < (uint64_t)raw_cap * row_bytes) ||
            (n_comp && (ds4_gpu_tensor_bytes(comp_cache) <
                            (uint64_t)comp_rows * ds4_gpu_comp_row_bytes(comp_format, head_dim) ||
                        ds4_gpu_tensor_bytes(comp_ids) < (uint64_t)n_comp * sizeof(int32_t))) ||
            ds4_gpu_tensor_bytes(block_kv) < (uint64_t)n_block * row_bytes ||
            (ctx_out_f16 && n_ctx && ds4_gpu_tensor_bytes(ctx_out_f16) < (uint64_t)n_ctx * row_bytes_f16))
            return 0;
        const uint32_t ncpsg = 32;
        static int nwg_env = -1;
        if (nwg_env < 0) {
            const char *e = getenv("DS4_METAL_FLASH_NWG");
            nwg_env = e ? atoi(e) : 0;
        }
        uint32_t nwg = nwg_env > 0 ? (uint32_t)nwg_env : 32u;
        if (nwg > 32u) nwg = 32u;
        if (nwg < 1u) nwg = 1u;
        const uint32_t nsg = ds4_gpu_flash_attn_vec_nsg(n_keys, nwg, ncpsg);
        const bool has_kvpad = (n_keys % ncpsg) != 0;
        const bool use_shared_kvpad = has_kvpad && ds4_gpu_device_name_contains("M3") &&
            getenv("DS4_METAL_DISABLE_SHARED_KV_PAD") == NULL;
        const NSUInteger mask_bytes = (NSUInteger)n_keys * sizeof(uint16_t);
        const NSUInteger kv_bytes = (NSUInteger)n_keys * row_bytes_f16;
        const NSUInteger pad_bytes = 2u * (NSUInteger)ncpsg * row_bytes_f16 + (NSUInteger)ncpsg * sizeof(uint16_t);
        const NSUInteger nrows = (NSUInteger)n_head * rows;
        const NSUInteger tmp_bytes = nrows * (NSUInteger)head_dim * (NSUInteger)nwg * sizeof(float) +
                                     nrows * (2u * (NSUInteger)nwg) * sizeof(float);
        id<MTLComputePipelineState> stage_pipeline = ds4_gpu_get_pipeline("kernel_core_flash_kv_stage_gather_block_f16");
        id<MTLComputePipelineState> vec_pipeline = ds4_gpu_get_flash_attn_vec_pipeline(
            "kernel_flash_attn_ext_vec_f16_dk512_dv512", true, true, false, false, has_kvpad, use_shared_kvpad,
            (int32_t)head_dim, (int32_t)head_dim, (int32_t)nsg, (int32_t)nwg);
        id<MTLComputePipelineState> reduce_pso = ds4_gpu_get_flash_attn_reduce_pipeline((int32_t)head_dim,
                                                                                         (int32_t)nwg);
        bool epilogue = false;
        if (g_decode_reduce_epilogue_kernel[0]) {
            id<MTLComputePipelineState> pso = ds4_gpu_get_flash_attn_reduce_named_pipeline(
                g_decode_reduce_epilogue_kernel, (int32_t)head_dim, (int32_t)nwg);
            if (pso) { reduce_pso = pso; epilogue = true; }
        }
        if (!stage_pipeline || !vec_pipeline || !reduce_pso ||
            !ds4_gpu_ensure_zero_attention_mask(mask_bytes) ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer, &g_flash_attn_kv_bytes, kv_bytes,
                                           "ds4_flash_attn_kv") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer, &g_flash_attn_pad_bytes, pad_bytes,
                                           "ds4_flash_attn_pad") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer, &g_flash_attn_tmp_bytes, tmp_bytes,
                                           "ds4_flash_attn_tmp"))
            return 0;
        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, sink_bytes,
                                                           &sinks_inner);
        if (!sinks_buf) return 0;
        if (epilogue) g_decode_reduce_epilogue_kernel[0] = '\0';
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        struct {
            uint32_t raw_cap, raw_start, n_raw, n_comp, n_block, pad_rows, shared_pad, comp_format, write_ctx;
        } stage_args = {
            n_raw ? raw_cap : 1u, n_raw ? raw_start : 0u, n_raw, n_comp, n_block,
            has_kvpad ? ncpsg : 0u, use_shared_kvpad ? 1u : 0u, comp_format,
            (ctx_out_f16 && n_ctx) ? 1u : 0u,
        };
        const NSUInteger total = (NSUInteger)n_keys * 128u + (has_kvpad ? (NSUInteger)ncpsg * 128u + ncpsg : 0u);
        NSUInteger nth = stage_pipeline.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        if (nth > total) nth = total;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (g_kv_task.pending) {
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_kv_norm_task_flush()) return 0;
            enc = ds4_gpu_compute_encoder(cb);
        }
        const ds4_gpu_tensor *raw_b = n_raw ? raw_kv : block_kv;
        const ds4_gpu_tensor *comp_b = n_comp ? comp_cache : block_kv;
        const ds4_gpu_tensor *ids_b = n_comp ? comp_ids : block_kv;
        [enc setComputePipelineState:stage_pipeline];
        [enc setBytes:&stage_args length:sizeof(stage_args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(raw_b) offset:ds4_gpu_tensor_offset(raw_b) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(comp_b) offset:ds4_gpu_tensor_offset(comp_b) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(ids_b) offset:ds4_gpu_tensor_offset(ids_b) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(block_kv) offset:ds4_gpu_tensor_offset(block_kv) atIndex:4];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:5];
        [enc setBuffer:g_flash_attn_zero_mask_buffer offset:0 atIndex:6];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:7];
        [enc setBuffer:ctx_out_f16 && n_ctx ? ds4_gpu_tensor_buffer(ctx_out_f16) : g_flash_attn_kv_buffer
                offset:ctx_out_f16 && n_ctx ? ds4_gpu_tensor_offset(ctx_out_f16) : 0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((total + nth - 1u) / nth, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        ds4_gpu_flash_attn_vec_args vec_args = {
            .ne01 = 1, .ne02 = (int32_t)n_head, .ne03 = (int32_t)rows,
            .nb01 = (uint64_t)n_head * row_bytes, .nb02 = row_bytes, .nb03 = (uint64_t)n_head * row_bytes,
            .ne11 = (int32_t)n_keys, .ne_12_2 = 1, .ne_12_3 = 1,
            .ns10 = (int32_t)head_dim, .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_keys * row_bytes_f16, .nb13 = (uint64_t)n_keys * row_bytes_f16,
            .ns20 = (int32_t)head_dim, .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_keys * row_bytes_f16, .nb23 = (uint64_t)n_keys * row_bytes_f16,
            .ne31 = 1, .ne32 = 1, .ne33 = 1,
            .nb31 = mask_bytes, .nb32 = mask_bytes, .nb33 = 0,
            .ne1 = (int32_t)n_head, .ne2 = 1, .ne3 = (int32_t)rows,
            .scale = 1.0f / sqrtf((float)head_dim), .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f,
            .n_head_log2 = 0, .logit_softcap = 0.0f,
        };
        const NSUInteger shared_elems = (ds4_gpu_align_up_ns(head_dim, 128u) + 4u * ncpsg +
                                         2u * ds4_gpu_align_up_ns(head_dim, 128u)) * nsg;
        const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:vec_pipeline];
        [enc setBytes:&vec_args length:sizeof(vec_args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_zero_mask_buffer offset:0 atIndex:4];
        [enc setBuffer:sinks_buf offset:(NSUInteger)sinks_inner atIndex:5];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
        [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:7];
        [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, n_head, (NSUInteger)rows * nwg)
             threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        ds4_gpu_flash_attn_reduce_args reduce_args = { .nrows = (int32_t)nrows };
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:reduce_pso];
        [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
        [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:2];
        if (epilogue) {
            [enc setBytes:g_decode_reduce_epilogue_args length:g_decode_reduce_epilogue_len atIndex:3];
            g_decode_reduce_epilogue_used = 1;
        }
        [enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32u * nwg, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph attention heads, gathered block rows")) return 0;
    }
    return 1;
}

int ds4_gpu_attention_decode_heads_f16_staged_tensor(
        ds4_gpu_tensor       *heads,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv_f16,
        uint32_t              n_keys,
        uint32_t              n_head,
        uint32_t              head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !model_map || !q || !kv_f16 || head_dim != 512u || n_head == 0u ||
        n_keys == 0u || n_keys > 8192u || g_decode_attn_rope_fuse)
        return 0;
    @autoreleasepool {
        const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
        const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
        const uint64_t sink_bytes = (uint64_t)n_head * sizeof(float);
        if (sinks_offset > model_size || sink_bytes > model_size - sinks_offset ||
            ds4_gpu_tensor_bytes(q) < (uint64_t)n_head * row_bytes ||
            ds4_gpu_tensor_bytes(heads) < (uint64_t)n_head * row_bytes ||
            ds4_gpu_tensor_bytes(kv_f16) < (uint64_t)n_keys * row_bytes_f16)
            return 0;
        const uint32_t ncpsg = 32;
        static int nwg_env = -1;
        if (nwg_env < 0) {
            const char *e = getenv("DS4_METAL_FLASH_NWG");
            nwg_env = e ? atoi(e) : 0;
        }
        uint32_t nwg = nwg_env > 0 ? (uint32_t)nwg_env : 32u;
        if (nwg > 32u) nwg = 32u;
        if (nwg < 1u) nwg = 1u;
        const uint32_t nsg = ds4_gpu_flash_attn_vec_nsg(n_keys, nwg, ncpsg);
        const bool has_kvpad = (n_keys % ncpsg) != 0;
        const NSUInteger mask_bytes = (NSUInteger)n_keys * sizeof(uint16_t);
        const NSUInteger pad_bytes = 2u * (NSUInteger)ncpsg * row_bytes_f16 + (NSUInteger)ncpsg * sizeof(uint16_t);
        const NSUInteger tmp_bytes = (NSUInteger)n_head * (NSUInteger)head_dim * (NSUInteger)nwg * sizeof(float) +
                                     (NSUInteger)n_head * (2u * (NSUInteger)nwg) * sizeof(float);
        id<MTLComputePipelineState> pad_pipeline = has_kvpad ? ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)ncpsg) : nil;
        id<MTLComputePipelineState> vec_pipeline = ds4_gpu_get_flash_attn_vec_pipeline(
            "kernel_flash_attn_ext_vec_f16_dk512_dv512", true, true, false, false, has_kvpad, false,
            (int32_t)head_dim, (int32_t)head_dim, (int32_t)nsg, (int32_t)nwg);
        id<MTLComputePipelineState> reduce_pso = ds4_gpu_get_flash_attn_reduce_pipeline((int32_t)head_dim,
                                                                                         (int32_t)nwg);
        bool epilogue = false;
        if (g_decode_reduce_epilogue_kernel[0]) {
            id<MTLComputePipelineState> pso = ds4_gpu_get_flash_attn_reduce_named_pipeline(
                g_decode_reduce_epilogue_kernel, (int32_t)head_dim, (int32_t)nwg);
            if (pso) { reduce_pso = pso; epilogue = true; }
        }
        if ((has_kvpad && !pad_pipeline) || !vec_pipeline || !reduce_pso ||
            !ds4_gpu_ensure_zero_attention_mask(mask_bytes) ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer, &g_flash_attn_pad_bytes, pad_bytes,
                                           "ds4_flash_attn_pad") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer, &g_flash_attn_tmp_bytes, tmp_bytes,
                                           "ds4_flash_attn_tmp"))
            return 0;
        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, sink_bytes,
                                                           &sinks_inner);
        if (!sinks_buf) return 0;
        if (epilogue) g_decode_reduce_epilogue_kernel[0] = '\0';
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (has_kvpad) {
            ds4_gpu_flash_attn_pad_args pad_args = {
                .ne11 = (int32_t)n_keys, .ne_12_2 = 1, .ne_12_3 = 1,
                .nb11 = row_bytes_f16, .nb12 = (uint64_t)n_keys * row_bytes_f16, .nb13 = (uint64_t)n_keys * row_bytes_f16,
                .nb21 = row_bytes_f16, .nb22 = (uint64_t)n_keys * row_bytes_f16, .nb23 = (uint64_t)n_keys * row_bytes_f16,
                .ne31 = 1, .ne32 = 1, .ne33 = 1,
                .nb31 = mask_bytes, .nb32 = mask_bytes, .nb33 = mask_bytes,
            };
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pad_pipeline];
            [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(kv_f16) offset:ds4_gpu_tensor_offset(kv_f16) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(kv_f16) offset:ds4_gpu_tensor_offset(kv_f16) atIndex:2];
            [enc setBuffer:g_flash_attn_zero_mask_buffer offset:0 atIndex:3];
            [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ncpsg, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }

        ds4_gpu_flash_attn_vec_args vec_args = {
            .ne01 = 1, .ne02 = (int32_t)n_head, .ne03 = 1,
            .nb01 = (uint64_t)n_head * row_bytes, .nb02 = row_bytes, .nb03 = (uint64_t)n_head * row_bytes,
            .ne11 = (int32_t)n_keys, .ne_12_2 = 1, .ne_12_3 = 1,
            .ns10 = (int32_t)head_dim, .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_keys * row_bytes_f16, .nb13 = (uint64_t)n_keys * row_bytes_f16,
            .ns20 = (int32_t)head_dim, .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_keys * row_bytes_f16, .nb23 = (uint64_t)n_keys * row_bytes_f16,
            .ne31 = 1, .ne32 = 1, .ne33 = 1,
            .nb31 = mask_bytes, .nb32 = mask_bytes, .nb33 = mask_bytes,
            .ne1 = (int32_t)n_head, .ne2 = 1, .ne3 = 1,
            .scale = 1.0f / sqrtf((float)head_dim), .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f,
            .n_head_log2 = 0, .logit_softcap = 0.0f,
        };
        const NSUInteger shared_elems = (ds4_gpu_align_up_ns(head_dim, 128u) + 4u * ncpsg +
                                         2u * ds4_gpu_align_up_ns(head_dim, 128u)) * nsg;
        const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:vec_pipeline];
        [enc setBytes:&vec_args length:sizeof(vec_args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv_f16) offset:ds4_gpu_tensor_offset(kv_f16) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv_f16) offset:ds4_gpu_tensor_offset(kv_f16) atIndex:3];
        [enc setBuffer:g_flash_attn_zero_mask_buffer offset:0 atIndex:4];
        [enc setBuffer:sinks_buf offset:(NSUInteger)sinks_inner atIndex:5];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
        [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:7];
        [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, n_head, nwg)
             threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        ds4_gpu_flash_attn_reduce_args reduce_args = { .nrows = (int32_t)n_head };
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:reduce_pso];
        [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
        [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:2];
        if (epilogue) {
            [enc setBytes:g_decode_reduce_epilogue_args length:g_decode_reduce_epilogue_len atIndex:3];
            g_decode_reduce_epilogue_used = 1;
        }
        [enc dispatchThreadgroups:MTLSizeMake(n_head, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32u * nwg, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph attention heads, staged f16")) return 0;
    }
    return 1;
}

static int ds4_gpu_zero_prefix_prefill_mask_cache_enabled(void) {
    if (getenv("DS4_METAL_DISABLE_ZERO_PREFIX_PREFILL_MASK_CACHE") != NULL ||
        getenv("DS4_METAL_FLASH_ATTN_STAGE_PROFILE") != NULL) {
        return 0;
    }
    return ds4_gpu_device_name_contains("M3");
}

static ds4_gpu_zero_prefix_prefill_mask_cache_entry *
ds4_gpu_get_zero_prefix_prefill_mask_cache(
        uint32_t   kind,
        uint32_t   n_tokens,
        uint32_t   n_comp,
        uint32_t   n_keys,
        uint32_t   window,
        uint32_t   ratio,
        uint32_t   nqptg,
        uint32_t   ncpsg,
        bool       has_kvpad,
        bool       bc_mask,
        NSUInteger mask_bytes,
        NSUInteger blk_bytes,
        bool      *created) {
    if (created) *created = false;
    if (!created || !ds4_gpu_zero_prefix_prefill_mask_cache_enabled() ||
        mask_bytes == 0 || blk_bytes == 0) {
        return NULL;
    }

    uint32_t slot = UINT32_MAX;
    switch (kind) {
        case DS4_GPU_PREFILL_MASK_CACHE_RAW:      slot = 0; break;
        case DS4_GPU_PREFILL_MASK_CACHE_RATIO4:   slot = 1; break;
        case DS4_GPU_PREFILL_MASK_CACHE_RATIO128: slot = 2; break;
        default: return NULL;
    }

    ds4_gpu_zero_prefix_prefill_mask_cache_entry *entry =
        &g_zero_prefix_prefill_mask_cache[slot];
    if (entry->valid && entry->mask && entry->blk &&
        entry->mask_bytes == mask_bytes && entry->blk_bytes == blk_bytes &&
        entry->kind == kind && entry->n_tokens == n_tokens &&
        entry->n_comp == n_comp && entry->n_keys == n_keys &&
        entry->window == window && entry->ratio == ratio &&
        entry->nqptg == nqptg && entry->ncpsg == ncpsg &&
        entry->has_kvpad == has_kvpad && entry->bc_mask == bc_mask) {
        return entry;
    }

    id<MTLBuffer> mask = [g_device newBufferWithLength:mask_bytes
                                                options:MTLResourceStorageModeShared];
    id<MTLBuffer> blk = [g_device newBufferWithLength:blk_bytes
                                               options:MTLResourceStorageModePrivate];
    if (!blk) {
        blk = [g_device newBufferWithLength:blk_bytes
                                    options:MTLResourceStorageModeShared];
    }
    if (!mask || !blk) return NULL;

    mask.label = [NSString stringWithFormat:@"ds4_prefill_mask_cache_%u", kind];
    blk.label = [NSString stringWithFormat:@"ds4_prefill_blk_cache_%u", kind];

    if (entry->mask) [g_transient_buffers addObject:entry->mask];
    if (entry->blk) [g_transient_buffers addObject:entry->blk];

    entry->mask = mask;
    entry->blk = blk;
    entry->mask_bytes = mask_bytes;
    entry->blk_bytes = blk_bytes;
    entry->kind = kind;
    entry->n_tokens = n_tokens;
    entry->n_comp = n_comp;
    entry->n_keys = n_keys;
    entry->window = window;
    entry->ratio = ratio;
    entry->nqptg = nqptg;
    entry->ncpsg = ncpsg;
    entry->has_kvpad = has_kvpad;
    entry->bc_mask = bc_mask;
    entry->valid = false;
    entry->blk_ready = false;
    *created = true;
    return entry;
}

static id<MTLComputePipelineState> ds4_gpu_get_flash_attn_pad_pipeline(
        bool    has_mask,
        int32_t ncpsg) {
    static struct {
        bool m;
        int32_t nc;
        id<MTLComputePipelineState> pipeline;
    } memo;
    const bool memo_disabled =
        getenv("DS4_METAL_DISABLE_PRE_M5_FLASH_ATTN_PAD_BLK_MEMO") != NULL;
    if (!memo_disabled && memo.pipeline && memo.m == has_mask && memo.nc == ncpsg) {
        return memo.pipeline;
    }

    NSString *key = [NSString stringWithFormat:@"kernel_flash_attn_ext_pad_mask=%d_ncpsg=%d",
                     has_mask ? 1 : 0, (int)ncpsg];
    id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
    if (cached) {
        if (!memo_disabled) {
            memo = (typeof(memo)){ has_mask, ncpsg, cached };
        }
        return cached;
    }

    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&has_mask type:MTLDataTypeBool atIndex:100];
    [constants setConstantValue:&ncpsg type:MTLDataTypeInt atIndex:125];

    NSError *error = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:@"kernel_flash_attn_ext_pad"
                                         constantValues:constants
                                                  error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_flash_attn_ext_pad function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        return nil;
    }

    error = nil;
    id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        fprintf(stderr, "ds4: Metal kernel_flash_attn_ext_pad pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return nil;
    }

    [g_pipeline_cache setObject:pipeline forKey:key];
    if (!memo_disabled) {
        memo = (typeof(memo)){ has_mask, ncpsg, pipeline };
    }
    return pipeline;
}

static id<MTLComputePipelineState> ds4_gpu_get_flash_attn_blk_pipeline(
        int32_t nqptg,
        int32_t ncpsg) {
    static struct {
        int32_t nq;
        int32_t nc;
        id<MTLComputePipelineState> pipeline;
    } memo;
    const bool memo_disabled =
        getenv("DS4_METAL_DISABLE_PRE_M5_FLASH_ATTN_PAD_BLK_MEMO") != NULL;
    if (!memo_disabled && memo.pipeline && memo.nq == nqptg && memo.nc == ncpsg) {
        return memo.pipeline;
    }

    NSString *key = [NSString stringWithFormat:@"kernel_flash_attn_ext_blk_nqptg=%d_ncpsg=%d",
                     (int)nqptg, (int)ncpsg];
    id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
    if (cached) {
        if (!memo_disabled) {
            memo = (typeof(memo)){ nqptg, ncpsg, cached };
        }
        return cached;
    }

    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&nqptg type:MTLDataTypeInt atIndex:224];
    [constants setConstantValue:&ncpsg type:MTLDataTypeInt atIndex:225];

    NSError *error = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:@"kernel_flash_attn_ext_blk"
                                         constantValues:constants
                                                  error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_flash_attn_ext_blk function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        return nil;
    }

    error = nil;
    id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        fprintf(stderr, "ds4: Metal kernel_flash_attn_ext_blk pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return nil;
    }

    [g_pipeline_cache setObject:pipeline forKey:key];
    if (!memo_disabled) {
        memo = (typeof(memo)){ nqptg, ncpsg, pipeline };
    }
    return pipeline;
}

static id<MTLComputePipelineState> ds4_gpu_get_flash_attn_reduce_pipeline(
        int32_t dv,
        int32_t nwg) {
    static int32_t memo_dv, memo_nwg;
    static id<MTLComputePipelineState> memo_pipeline;
    if (memo_pipeline && memo_dv == dv && memo_nwg == nwg) {
        return memo_pipeline;
    }

    NSString *key = [NSString stringWithFormat:@"kernel_flash_attn_ext_vec_reduce_dv=%d_nwg=%d",
                     (int)dv, (int)nwg];
    id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
    if (cached) {
        memo_dv = dv; memo_nwg = nwg; memo_pipeline = cached;
        return cached;
    }

    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&dv  type:MTLDataTypeInt atIndex:500];
    [constants setConstantValue:&nwg type:MTLDataTypeInt atIndex:501];

    NSError *error = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:@"kernel_flash_attn_ext_vec_reduce"
                                         constantValues:constants
                                                  error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_flash_attn_ext_vec_reduce function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        return nil;
    }

    error = nil;
    id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        fprintf(stderr, "ds4: Metal kernel_flash_attn_ext_vec_reduce pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return nil;
    }

    [g_pipeline_cache setObject:pipeline forKey:key];
    memo_dv = dv; memo_nwg = nwg; memo_pipeline = pipeline;
    return pipeline;
}

static id<MTLComputePipelineState> ds4_gpu_get_flash_attn_nonvec_reduce_pipeline(
        int32_t dv,
        int32_t nwg) {
    static int32_t memo_dv, memo_nwg;
    static id<MTLComputePipelineState> memo_pipeline;
    if (memo_pipeline && memo_dv == dv && memo_nwg == nwg) {
        return memo_pipeline;
    }

    NSString *key = [NSString stringWithFormat:@"kernel_flash_attn_ext_nonvec_reduce_dv=%d_nwg=%d",
                     (int)dv, (int)nwg];
    id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
    if (cached) {
        memo_dv = dv; memo_nwg = nwg; memo_pipeline = cached;
        return cached;
    }

    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&dv  type:MTLDataTypeInt atIndex:502];
    [constants setConstantValue:&nwg type:MTLDataTypeInt atIndex:503];

    NSError *error = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:@"kernel_flash_attn_ext_nonvec_reduce"
                                         constantValues:constants
                                                  error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_flash_attn_ext_nonvec_reduce function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        return nil;
    }

    error = nil;
    id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        fprintf(stderr, "ds4: Metal kernel_flash_attn_ext_nonvec_reduce pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        return nil;
    }

    [g_pipeline_cache setObject:pipeline forKey:key];
    memo_dv = dv; memo_nwg = nwg; memo_pipeline = pipeline;
    return pipeline;
}

static int ds4_gpu_flash_attn_stage_profile_boundary(
        id<MTLCommandBuffer> __strong *cbp,
        const char           *mode,
        const char           *stage,
        uint32_t              n_tokens,
        uint32_t              n_comp,
        uint32_t              n_keys,
        uint32_t              n_head,
        uint32_t              head_dim,
        uint32_t              window,
        uint32_t              ratio,
        double               *stage_t0) {
    if (!cbp || !*cbp || !stage_t0 || !stage) return 0;
    if (ds4_gpu_end_commands() == 0) return 0;

    const double now_ms = ds4_gpu_now_ms();
    const char *filter = getenv("DS4_METAL_FLASH_ATTN_STAGE_PROFILE_FILTER");
    const int print_stage =
        !filter || !filter[0] ||
        strstr(stage, filter) != NULL ||
        (mode && strstr(mode, filter) != NULL);
    if (print_stage) {
        fprintf(stderr,
                "ds4: Metal FlashAttention prefill stage mode=%s tokens=%u comp=%u "
                "keys=%u heads=%u dim=%u window=%u ratio=%u %s=%.3f ms\n",
                mode ? mode : "unknown",
                n_tokens,
                n_comp,
                n_keys,
                n_head,
                head_dim,
                window,
                ratio,
                stage,
                now_ms - *stage_t0);
    }
    *stage_t0 = now_ms;

    if (ds4_gpu_begin_commands() == 0) return 0;
    int owned = 0;
    *cbp = ds4_gpu_command_buffer(&owned);
    return *cbp != nil && owned == 0;
}

static void ds4_gpu_fill_raw_prefill_mask(
        uint16_t *mask,
        uint32_t  q_row0,
        uint32_t  n_q,
        uint32_t  n_kv,
        uint32_t  window) {
    const uint16_t neg_inf_half = 0xfc00u;
    for (uint32_t q = 0; q < n_q; q++) {
        const uint32_t qpos = q_row0 + q;
        uint16_t *row = mask + (uint64_t)q * n_kv;
        for (uint32_t k = 0; k < n_kv; k++) {
            const bool causal = k <= qpos;
            const bool in_window = window == 0 || qpos - k < window;
            row[k] = causal && in_window ? 0u : neg_inf_half;
        }
    }
}

static void ds4_gpu_fill_raw_decode_batch_mask(
        uint16_t *mask,
        uint32_t  n_tokens,
        uint32_t  n_raw,
        uint32_t  pos0,
        uint32_t  window) {
    const uint16_t neg_inf_half = 0xfc00u;
    const uint32_t last_pos = pos0 + n_tokens - 1u;
    const uint32_t first_raw_pos = last_pos + 1u - n_raw;
    for (uint32_t q = 0; q < n_tokens; q++) {
        const uint32_t qpos = pos0 + q;
        uint16_t *row = mask + (uint64_t)q * n_raw;
        for (uint32_t k = 0; k < n_raw; k++) {
            const uint32_t kpos = first_raw_pos + k;
            const bool causal = kpos <= qpos;
            const bool in_window = causal && (window == 0 || qpos - kpos < window);
            row[k] = causal && in_window ? 0u : neg_inf_half;
        }
    }
}

typedef struct {
    uint32_t n_comp;
    uint32_t n_rows;
    uint32_t pos0;
    uint32_t ratio;
    uint32_t n_keys;
} ds4_gpu_core_causal_comp_mask_args;

static int ds4_gpu_encode_causal_comp_mask(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             n_comp,
        uint32_t             n_rows,
        uint32_t             pos0,
        uint32_t             ratio,
        uint32_t             n_keys) {
    if (!cb || !src || !dst || !g_core_causal_comp_mask_pipeline || ratio == 0) return 0;
    if (n_comp == 0 || n_rows == 0) return 1;
    const ds4_gpu_core_causal_comp_mask_args args = {
        .n_comp = n_comp, .n_rows = n_rows, .pos0 = pos0, .ratio = ratio, .n_keys = n_keys,
    };
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_core_causal_comp_mask_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBuffer:dst offset:dst_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((((NSUInteger)n_comp * n_rows) + 255u) / 256u, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static void ds4_gpu_fill_mixed_decode_batch_mask(
        uint16_t *mask,
        uint32_t  n_tokens,
        uint32_t  n_raw,
        uint32_t  n_comp,
        uint32_t  pos0,
        uint32_t  window,
        uint32_t  ratio) {
    const uint16_t neg_inf_half = 0xfc00u;
    const uint32_t n_keys = n_raw + n_comp;
    const uint32_t last_pos = pos0 + n_tokens - 1u;
    const uint32_t first_raw_pos = last_pos + 1u - n_raw;
    for (uint32_t q = 0; q < n_tokens; q++) {
        const uint32_t qpos = pos0 + q;
        uint16_t *row = mask + (uint64_t)q * n_keys;
        for (uint32_t k = 0; k < n_raw; k++) {
            const uint32_t kpos = first_raw_pos + k;
            const bool causal = kpos <= qpos;
            const bool in_window = causal && (window == 0 || qpos - kpos < window);
            row[k] = causal && in_window ? 0u : neg_inf_half;
        }
        const uint32_t n_visible = (qpos + 1u) / ratio;
        for (uint32_t c = 0; c < n_comp; c++) {
            row[n_raw + c] = c < n_visible ? 0u : neg_inf_half;
        }
    }
}

static bool ds4_gpu_fill_visual_mixed_batch_mask(
        uint16_t     *mask,
        const int32_t *tokens,
        uint32_t       vocab_size,
        uint32_t       n_tokens,
        uint32_t       n_raw,
        uint32_t       n_comp,
        uint32_t       pos0,
        uint32_t       window,
        uint32_t       ratio) {
    if (!mask || !tokens || vocab_size == 0 || n_tokens == 0 || n_raw == 0) {
        return false;
    }
    const uint16_t neg_inf_half = 0xfc00u;
    const uint32_t n_keys = n_raw + n_comp;
    const uint32_t first_raw_pos = pos0 + n_tokens - n_raw;
    uint32_t *bounds = malloc((size_t)n_tokens * 2u * sizeof(*bounds));
    if (!bounds || !ds4_deepseek4_attention_bounds(
            (const int *)tokens, n_tokens, vocab_size,
            pos0, n_raw, window, bounds)) {
        free(bounds);
        return false;
    }

    for (uint32_t q = 0; q < n_tokens; q++) {
        const uint32_t qpos = pos0 + q;
        uint16_t *row = mask + (uint64_t)q * n_keys;
        for (uint32_t k = 0; k < n_raw; k++) {
            const uint32_t kpos = first_raw_pos + k;
            row[k] = kpos >= bounds[2u * q] &&
                     kpos <= bounds[2u * q + 1u]
                ? 0u : neg_inf_half;
        }
        const uint32_t n_visible = ratio ? (qpos + 1u) / ratio : 0u;
        for (uint32_t c = 0; c < n_comp; c++) {
            row[n_raw + c] = c < n_visible ? 0u : neg_inf_half;
        }
    }

    free(bounds);
    return true;
}

static void ds4_gpu_fill_static_mixed_prefill_mask(
        uint16_t *mask,
        uint32_t  q_row0,
        uint32_t  n_q,
        uint32_t  n_tokens,
        uint32_t  n_comp,
        uint32_t  window,
        uint32_t  ratio) {
    const uint16_t neg_inf_half = 0xfc00u;
    const uint32_t n_keys = n_tokens + n_comp;
    for (uint32_t q = 0; q < n_q; q++) {
        const uint32_t qpos = q_row0 + q;
        uint16_t *row = mask + (uint64_t)q * n_keys;
        for (uint32_t k = 0; k < n_tokens; k++) {
            const bool causal = k <= qpos;
            const bool in_window = window == 0 || qpos - k < window;
            row[k] = causal && in_window ? 0u : neg_inf_half;
        }

        const uint32_t n_visible = (qpos + 1u) / ratio;
        for (uint32_t c = 0; c < n_comp; c++) {
            row[n_tokens + c] = c < n_visible ? 0u : neg_inf_half;
        }
    }
}

static int ds4_gpu_encode_flash_attention_prefill_static_mixed_heads_nonvec_long(
        id<MTLCommandBuffer> __strong *cbp,
        ds4_gpu_tensor      *heads,
        id<MTLBuffer>          sinks_buf,
        NSUInteger             sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t               comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t               use_comp_mask,
        uint32_t               q_row0,
        uint32_t               n_q,
        uint32_t               n_tokens,
        uint32_t               n_comp,
        uint32_t               window,
        uint32_t               ratio,
        uint32_t               n_head,
        uint32_t               head_dim) {
    if (!cbp || !*cbp) return 0;
    id<MTLCommandBuffer> cb = *cbp;
    if (head_dim != 512 || n_head == 0 || n_q == 0 || n_tokens == 0 || ratio == 0) {
        return 0;
    }

    const uint32_t n_keys = n_tokens + n_comp;
    id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
    id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_kv);
    id<MTLBuffer> compbuf = n_comp ? ds4_gpu_tensor_buffer(comp_kv) : rawbuf;
    id<MTLBuffer> maskbuf = use_comp_mask ? ds4_gpu_tensor_buffer(comp_mask) : rawbuf;
    id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
    const uint64_t q_bytes = (uint64_t)n_q * n_head * head_dim * sizeof(float);
    const uint64_t raw_bytes = (uint64_t)n_tokens * head_dim * sizeof(float);
    const uint64_t comp_bytes = (uint64_t)n_comp *
                                ds4_gpu_comp_row_bytes(comp_kv_f16, head_dim);
    const uint64_t comp_mask_bytes = use_comp_mask
        ? (uint64_t)n_comp * (q_row0 + n_q) * sizeof(float) : 0u;
    if (!qbuf || !rawbuf || !compbuf || !maskbuf || !headsbuf || !sinks_buf ||
        ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
        (n_comp && ds4_gpu_tensor_bytes(comp_kv) < comp_bytes) ||
        (use_comp_mask && ds4_gpu_tensor_bytes(comp_mask) < comp_mask_bytes) ||
        ds4_gpu_tensor_bytes(heads) < q_bytes) {
        fprintf(stderr, "ds4: Metal prefill static mixed DS4 non-vector FlashAttention received undersized buffers\n");
        return 0;
    }

    const uint32_t nqptg = 8;
    const uint32_t ncpsg = 64;
    const uint32_t nsg = head_dim >= 512 ? 8u : 4u;
    const bool has_kvpad = (n_keys % ncpsg) != 0;
    const bool bc_mask = (n_q % nqptg) != 0;
    const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
    const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
    const NSUInteger mask_bytes = (NSUInteger)n_keys * (NSUInteger)n_q * sizeof(uint16_t);
    const NSUInteger kv_bytes = (NSUInteger)n_keys * row_bytes_f16;
    const NSUInteger pad_bytes = has_kvpad
        ? (NSUInteger)ncpsg * (2u * row_bytes_f16 + (NSUInteger)n_q * sizeof(uint16_t))
        : 1u;
    const NSUInteger nblk0 = ((NSUInteger)n_keys + ncpsg - 1u) / ncpsg;
    const NSUInteger nblk1 = ((NSUInteger)n_q + nqptg - 1u) / nqptg;
    const NSUInteger blk_bytes = ds4_gpu_align_up_ns(nblk0 * nblk1, 32u);

    const uint32_t mask_cache_kind = ratio == 4u
        ? DS4_GPU_PREFILL_MASK_CACHE_RATIO4
        : (ratio == 128u ? DS4_GPU_PREFILL_MASK_CACHE_RATIO128 : 0u);
    bool mask_cache_created = false;
    ds4_gpu_zero_prefix_prefill_mask_cache_entry *mask_cache =
        use_comp_mask == 0u && mask_cache_kind != 0u &&
        q_row0 == 0u && n_q == n_tokens
            ? ds4_gpu_get_zero_prefix_prefill_mask_cache(mask_cache_kind,
                                                          n_tokens,
                                                          n_comp,
                                                          n_keys,
                                                          window,
                                                          ratio,
                                                          nqptg,
                                                          ncpsg,
                                                          has_kvpad,
                                                          bc_mask,
                                                          mask_bytes,
                                                          blk_bytes,
                                                          &mask_cache_created)
            : NULL;
    id<MTLBuffer> mask_buffer = mask_cache
        ? mask_cache->mask
        : ds4_gpu_new_transient_buffer(mask_bytes, "ds4_flash_attn_mask");
    if (mask_cache && mask_cache_created) {
        ds4_gpu_fill_static_mixed_prefill_mask((uint16_t *)[mask_buffer contents],
                                                 0u,
                                                 n_tokens,
                                                 n_tokens,
                                                 n_comp,
                                                 window,
                                                 ratio);
        mask_cache->valid = true;
    }
    if (!mask_buffer ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer,
                                         &g_flash_attn_kv_bytes,
                                         kv_bytes,
                                         "ds4_flash_attn_kv_f16") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer,
                                         &g_flash_attn_pad_bytes,
                                         pad_bytes,
                                         "ds4_flash_attn_pad") ||
        (!mask_cache &&
         !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_blk_buffer,
                                          &g_flash_attn_blk_bytes,
                                          blk_bytes,
                                          "ds4_flash_attn_blk"))) {
        return 0;
    }
    id<MTLBuffer> blk_buffer = mask_cache
        ? mask_cache->blk
        : g_flash_attn_blk_buffer;

    const bool flash_stage_profile =
        getenv("DS4_METAL_FLASH_ATTN_STAGE_PROFILE") != NULL && g_batch_cb != nil;
    double flash_stage_t0 = 0.0;
    if (flash_stage_profile) {
        if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
            return 0;
        }
        int profile_owned = 0;
        cb = ds4_gpu_command_buffer(&profile_owned);
        if (!cb || profile_owned) return 0;
        *cbp = cb;
        flash_stage_t0 = ds4_gpu_now_ms();
    }
#define DS4_METAL_PROFILE_FLASH_ATTN_STAGE(name) do { \
        if (flash_stage_profile) { \
            if (!ds4_gpu_flash_attn_stage_profile_boundary(cbp, \
                    "static_mixed_nonvec", (name), n_q, n_comp, n_keys, \
                    n_head, head_dim, window, ratio, &flash_stage_t0)) { \
                return 0; \
            } \
            cb = *cbp; \
        } \
    } while (0)

    if (!ds4_gpu_encode_cpy_f32_f16_1d(cb,
                                         rawbuf,
                                         ds4_gpu_tensor_offset(raw_kv),
                                         g_flash_attn_kv_buffer,
                                         0,
                                         n_tokens * head_dim)) {
        return 0;
    }
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("copy_raw");
    if (n_comp &&
        !ds4_gpu_encode_copy_to_f16_1d(cb,
                                       compbuf,
                                       ds4_gpu_tensor_offset(comp_kv),
                                       comp_kv_f16,
                                       g_flash_attn_kv_buffer,
                                       (NSUInteger)n_tokens * row_bytes_f16,
                                       n_comp * head_dim)) {
        return 0;
    }
    if (n_comp) {
        DS4_METAL_PROFILE_FLASH_ATTN_STAGE("copy_comp");
    }

    if (!mask_cache) {
        ds4_gpu_fill_static_mixed_prefill_mask((uint16_t *)[mask_buffer contents],
                                                 q_row0,
                                                 n_q,
                                                 n_tokens,
                                                 n_comp,
                                                 window,
                                                 ratio);
    }
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("mask_fill");
    if (use_comp_mask && n_comp != 0) {
        if (!ds4_gpu_encode_causal_comp_mask(cb,
                                               maskbuf,
                                               ds4_gpu_tensor_offset(comp_mask) +
                                                   (NSUInteger)((uint64_t)q_row0 * n_comp * sizeof(float)),
                                               mask_buffer,
                                               (NSUInteger)n_tokens * sizeof(uint16_t),
                                               n_comp,
                                               n_q,
                                               q_row0,
                                               ratio,
                                               n_keys)) {
            return 0;
        }
        DS4_METAL_PROFILE_FLASH_ATTN_STAGE("mask_comp_copy");
    }

    id<MTLComputePipelineState> pad_pipeline = nil;
    if (has_kvpad) {
        pad_pipeline = ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)ncpsg);
        if (!pad_pipeline) return 0;
    }
    id<MTLComputePipelineState> blk_pipeline =
        ds4_gpu_get_flash_attn_blk_pipeline((int32_t)nqptg, (int32_t)ncpsg);
    id<MTLComputePipelineState> attn_pipeline =
        ds4_gpu_get_flash_attn_pipeline("kernel_flash_attn_ext_f16_dk512_dv512",
                                          true, true, false, false, has_kvpad, bc_mask, false, false,
                                          (int32_t)head_dim,
                                          (int32_t)head_dim,
                                          (int32_t)nsg,
                                          1);
    if (!blk_pipeline || !attn_pipeline) return 0;

    if (has_kvpad) {
        ds4_gpu_flash_attn_pad_args pad_args = {
            .ne11 = (int32_t)n_keys,
            .ne_12_2 = 1,
            .ne_12_3 = 1,
            .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_keys * row_bytes_f16,
            .nb13 = (uint64_t)n_keys * row_bytes_f16,
            .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_keys * row_bytes_f16,
            .nb23 = (uint64_t)n_keys * row_bytes_f16,
            .ne31 = (int32_t)n_q,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = (uint64_t)n_keys * sizeof(uint16_t),
            .nb32 = mask_bytes,
            .nb33 = mask_bytes,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pad_pipeline];
        [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
        [enc setBuffer:mask_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ncpsg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        DS4_METAL_PROFILE_FLASH_ATTN_STAGE("pad");
    }

    ds4_gpu_flash_attn_blk_args blk_args = {
        .ne01 = (int32_t)n_q,
        .ne30 = (int32_t)n_keys,
        .ne31 = (int32_t)n_q,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = (uint64_t)n_keys * sizeof(uint16_t),
        .nb32 = mask_bytes,
        .nb33 = mask_bytes,
    };

    id<MTLComputeCommandEncoder> enc = nil;
    if (!mask_cache || !mask_cache->blk_ready) {
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:blk_pipeline];
        [enc setBytes:&blk_args length:sizeof(blk_args) atIndex:0];
        [enc setBuffer:mask_buffer offset:0 atIndex:1];
        [enc setBuffer:blk_buffer offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(nblk0, nblk1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (mask_cache) mask_cache->blk_ready = true;
    }
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("block_map");

    ds4_gpu_flash_attn_vec_args args = {
        .ne01 = (int32_t)n_q,
        .ne02 = (int32_t)n_head,
        .ne03 = 1,
        .nb01 = (uint64_t)n_head * row_bytes,
        .nb02 = row_bytes,
        .nb03 = (uint64_t)n_q * n_head * row_bytes,
        .ne11 = (int32_t)n_keys,
        .ne_12_2 = 1,
        .ne_12_3 = 1,
        .ns10 = (int32_t)head_dim,
        .nb11 = row_bytes_f16,
        .nb12 = (uint64_t)n_keys * row_bytes_f16,
        .nb13 = (uint64_t)n_keys * row_bytes_f16,
        .ns20 = (int32_t)head_dim,
        .nb21 = row_bytes_f16,
        .nb22 = (uint64_t)n_keys * row_bytes_f16,
        .nb23 = (uint64_t)n_keys * row_bytes_f16,
        .ne31 = (int32_t)n_q,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = (uint64_t)n_keys * sizeof(uint16_t),
        .nb32 = mask_bytes,
        .nb33 = mask_bytes,
        .ne1 = (int32_t)n_head,
        .ne2 = (int32_t)n_q,
        .ne3 = 1,
        .scale = 1.0f / sqrtf((float)head_dim),
        .max_bias = 0.0f,
        .m0 = 0.0f,
        .m1 = 0.0f,
        .n_head_log2 = 0,
        .logit_softcap = 0.0f,
    };

    const NSUInteger padded_v = ds4_gpu_align_up_ns(head_dim, 64u);
    const NSUInteger shared_elems = (NSUInteger)nqptg *
        ((NSUInteger)head_dim + 2u * padded_v + 2u * (2u * (NSUInteger)ncpsg));
    const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);

    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:attn_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
    [enc setBuffer:mask_buffer offset:0 atIndex:4];
    [enc setBuffer:sinks_buf offset:sinks_offset atIndex:5];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
    [enc setBuffer:blk_buffer offset:0 atIndex:7];
    [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:8];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:9];
    [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nblk1, n_head, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("attention");

#undef DS4_METAL_PROFILE_FLASH_ATTN_STAGE
    return 1;
}

static int ds4_gpu_encode_flash_attention_prefill_static_mixed_heads_vec(
        id<MTLCommandBuffer> __strong *cbp,
        ds4_gpu_tensor      *heads,
        id<MTLBuffer>          sinks_buf,
        NSUInteger             sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t               comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t               use_comp_mask,
        uint32_t               n_tokens,
        uint32_t               n_comp,
        uint32_t               window,
        uint32_t               ratio,
        uint32_t               n_head,
        uint32_t               head_dim) {
    if (!cbp || !*cbp) return 0;
    id<MTLCommandBuffer> cb = *cbp;
    if (head_dim != 512 || n_head == 0 || n_tokens == 0 || ratio == 0) {
        return 0;
    }

    const uint32_t n_keys = n_tokens + n_comp;
    id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
    id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_kv);
    id<MTLBuffer> compbuf = n_comp ? ds4_gpu_tensor_buffer(comp_kv) : rawbuf;
    id<MTLBuffer> maskbuf = use_comp_mask ? ds4_gpu_tensor_buffer(comp_mask) : rawbuf;
    id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
    const uint64_t q_bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
    const uint64_t raw_bytes = (uint64_t)n_tokens * head_dim * sizeof(float);
    const uint64_t comp_bytes = (uint64_t)n_comp *
                                ds4_gpu_comp_row_bytes(comp_kv_f16, head_dim);
    const uint64_t comp_mask_bytes = use_comp_mask ? (uint64_t)n_comp * n_tokens * sizeof(float) : 0u;
    if (!qbuf || !rawbuf || !compbuf || !maskbuf || !headsbuf || !sinks_buf ||
        ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
        (n_comp && ds4_gpu_tensor_bytes(comp_kv) < comp_bytes) ||
        (use_comp_mask && ds4_gpu_tensor_bytes(comp_mask) < comp_mask_bytes) ||
        ds4_gpu_tensor_bytes(heads) < q_bytes) {
        fprintf(stderr, "ds4: Metal prefill static mixed DS4 FlashAttention received undersized buffers\n");
        return 0;
    }

    const uint32_t ncpsg = 32;
    const uint32_t nwg = 32;
    const uint32_t nsg = ds4_gpu_flash_attn_vec_nsg(n_keys, nwg, ncpsg);
    const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
    const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
    const NSUInteger mask_bytes = (NSUInteger)n_keys * (NSUInteger)n_tokens * sizeof(uint16_t);
    const NSUInteger kv_bytes = (NSUInteger)n_keys * row_bytes_f16;
    const bool has_kvpad = (n_keys % ncpsg) != 0;
    const NSUInteger pad_bytes = has_kvpad
        ? (NSUInteger)ncpsg * (2u * row_bytes_f16 + (NSUInteger)n_tokens * sizeof(uint16_t))
        : 1u;
    const NSUInteger nrows = (NSUInteger)n_tokens * n_head;
    const NSUInteger tmp_bytes = nrows * (NSUInteger)head_dim * (NSUInteger)nwg * sizeof(float) +
                                 nrows * (2u * (NSUInteger)nwg) * sizeof(float);

    id<MTLBuffer> mask_buffer =
        ds4_gpu_new_transient_buffer(mask_bytes, "ds4_flash_attn_mask");
    if (!mask_buffer ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer,
                                         &g_flash_attn_kv_bytes,
                                         kv_bytes,
                                         "ds4_flash_attn_kv") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer,
                                         &g_flash_attn_pad_bytes,
                                         pad_bytes,
                                         "ds4_flash_attn_pad") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer,
                                         &g_flash_attn_tmp_bytes,
                                         tmp_bytes,
                                         "ds4_flash_attn_tmp")) {
        return 0;
    }

    const bool flash_stage_profile =
        getenv("DS4_METAL_FLASH_ATTN_STAGE_PROFILE") != NULL && g_batch_cb != nil;
    double flash_stage_t0 = 0.0;
    if (flash_stage_profile) {
        if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
            return 0;
        }
        int profile_owned = 0;
        cb = ds4_gpu_command_buffer(&profile_owned);
        if (!cb || profile_owned) return 0;
        *cbp = cb;
        flash_stage_t0 = ds4_gpu_now_ms();
    }
#define DS4_METAL_PROFILE_FLASH_ATTN_STAGE(name) do { \
        if (flash_stage_profile) { \
            if (!ds4_gpu_flash_attn_stage_profile_boundary(cbp, \
                    "static_mixed_vec", (name), n_tokens, n_comp, n_keys, \
                    n_head, head_dim, window, ratio, &flash_stage_t0)) { \
                return 0; \
            } \
            cb = *cbp; \
        } \
    } while (0)

    if (!ds4_gpu_encode_cpy_f32_f16_1d(cb,
                                         rawbuf,
                                         ds4_gpu_tensor_offset(raw_kv),
                                         g_flash_attn_kv_buffer,
                                         0,
                                         n_tokens * head_dim)) {
        return 0;
    }
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("copy_raw");
    if (n_comp) {
        if (!ds4_gpu_encode_copy_to_f16_1d(cb,
                                           compbuf,
                                           ds4_gpu_tensor_offset(comp_kv),
                                           comp_kv_f16,
                                           g_flash_attn_kv_buffer,
                                           (NSUInteger)n_tokens * row_bytes_f16,
                                           n_comp * head_dim)) {
            return 0;
        }
        DS4_METAL_PROFILE_FLASH_ATTN_STAGE("copy_comp");
    }

    ds4_gpu_fill_static_mixed_prefill_mask((uint16_t *)[mask_buffer contents],
                                             0,
                                             n_tokens,
                                             n_tokens,
                                             n_comp,
                                             window,
                                             ratio);
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("mask_fill");
    if (use_comp_mask && n_comp != 0) {
        if (!ds4_gpu_encode_causal_comp_mask(cb,
                                               maskbuf,
                                               ds4_gpu_tensor_offset(comp_mask),
                                               mask_buffer,
                                               (NSUInteger)n_tokens * sizeof(uint16_t),
                                               n_comp,
                                               n_tokens,
                                               0,
                                               ratio,
                                               n_keys)) {
            return 0;
        }
        DS4_METAL_PROFILE_FLASH_ATTN_STAGE("mask_comp_copy");
    }

    id<MTLComputePipelineState> pad_pipeline = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    if (has_kvpad) {
        pad_pipeline = ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)ncpsg);
        if (!pad_pipeline) return 0;
    }
    id<MTLComputePipelineState> vec_pipeline =
        ds4_gpu_get_flash_attn_vec_pipeline("kernel_flash_attn_ext_vec_f16_dk512_dv512",
                                              true, true, false, false, has_kvpad,
                                              false,
                                              (int32_t)head_dim,
                                              (int32_t)head_dim,
                                              (int32_t)nsg,
                                              (int32_t)nwg);
    id<MTLComputePipelineState> reduce_pipeline =
        ds4_gpu_get_flash_attn_reduce_pipeline((int32_t)head_dim, (int32_t)nwg);
    if (!vec_pipeline || !reduce_pipeline) return 0;

    if (has_kvpad) {
        ds4_gpu_flash_attn_pad_args pad_args = {
            .ne11 = (int32_t)n_keys,
            .ne_12_2 = 1,
            .ne_12_3 = 1,
            .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_keys * row_bytes_f16,
            .nb13 = (uint64_t)n_keys * row_bytes_f16,
            .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_keys * row_bytes_f16,
            .nb23 = (uint64_t)n_keys * row_bytes_f16,
            .ne31 = (int32_t)n_tokens,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = (uint64_t)n_keys * sizeof(uint16_t),
            .nb32 = mask_bytes,
            .nb33 = mask_bytes,
        };

        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pad_pipeline];
        [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
        [enc setBuffer:mask_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ncpsg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        DS4_METAL_PROFILE_FLASH_ATTN_STAGE("pad");
    }

    ds4_gpu_flash_attn_vec_args vec_args = {
        .ne01 = (int32_t)n_tokens,
        .ne02 = (int32_t)n_head,
        .ne03 = 1,
        .nb01 = (uint64_t)n_head * row_bytes,
        .nb02 = row_bytes,
        .nb03 = (uint64_t)n_tokens * n_head * row_bytes,
        .ne11 = (int32_t)n_keys,
        .ne_12_2 = 1,
        .ne_12_3 = 1,
        .ns10 = (int32_t)head_dim,
        .nb11 = row_bytes_f16,
        .nb12 = (uint64_t)n_keys * row_bytes_f16,
        .nb13 = (uint64_t)n_keys * row_bytes_f16,
        .ns20 = (int32_t)head_dim,
        .nb21 = row_bytes_f16,
        .nb22 = (uint64_t)n_keys * row_bytes_f16,
        .nb23 = (uint64_t)n_keys * row_bytes_f16,
        .ne31 = (int32_t)n_tokens,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = (uint64_t)n_keys * sizeof(uint16_t),
        .nb32 = mask_bytes,
        .nb33 = mask_bytes,
        .ne1 = (int32_t)n_head,
        .ne2 = (int32_t)n_tokens,
        .ne3 = 1,
        .scale = 1.0f / sqrtf((float)head_dim),
        .max_bias = 0.0f,
        .m0 = 0.0f,
        .m1 = 0.0f,
        .n_head_log2 = 0,
        .logit_softcap = 0.0f,
    };

    const NSUInteger shared_elems = (ds4_gpu_align_up_ns(head_dim, 128u) +
                                     4u * ncpsg +
                                     2u * ds4_gpu_align_up_ns(head_dim, 128u)) * nsg;
    const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);

    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:vec_pipeline];
    [enc setBytes:&vec_args length:sizeof(vec_args) atIndex:0];
    [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
    [enc setBuffer:mask_buffer offset:0 atIndex:4];
    [enc setBuffer:sinks_buf offset:sinks_offset atIndex:5];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
    [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:7];
    [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(n_tokens, n_head, nwg)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("attention_vec");

    ds4_gpu_flash_attn_reduce_args reduce_args = {
        .nrows = (int32_t)nrows,
    };
    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:reduce_pipeline];
    [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
    [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:1];
    [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32u * nwg, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("attention_reduce");

#undef DS4_METAL_PROFILE_FLASH_ATTN_STAGE
    return 1;
}

static int ds4_gpu_encode_flash_attention_prefill_static_mixed_heads_nonvec(
        id<MTLCommandBuffer> __strong *cbp,
        ds4_gpu_tensor      *heads,
        id<MTLBuffer>          sinks_buf,
        NSUInteger             sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t               comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t               use_comp_mask,
        uint32_t               q_row0,
        uint32_t               n_q,
        uint32_t               n_tokens,
        uint32_t               n_comp,
        uint32_t               window,
        uint32_t               ratio,
        uint32_t               n_head,
        uint32_t               head_dim) {
    if (n_tokens >= 20 || q_row0 != 0 || n_q != n_tokens) {
        return ds4_gpu_encode_flash_attention_prefill_static_mixed_heads_nonvec_long(cbp,
                                                                                       heads,
                                                                                       sinks_buf,
                                                                                       sinks_offset,
                                                                                       q,
                                                                                       raw_kv,
                                                                                       comp_kv,
                                                                                       comp_kv_f16,
                                                                                       comp_mask,
                                                                                       use_comp_mask,
                                                                                       q_row0,
                                                                                       n_q,
                                                                                       n_tokens,
                                                                                       n_comp,
                                                                                       window,
                                                                                       ratio,
                                                                                       n_head,
                                                                                       head_dim);
    }
    return ds4_gpu_encode_flash_attention_prefill_static_mixed_heads_vec(cbp,
                                                                           heads,
                                                                           sinks_buf,
                                                                           sinks_offset,
                                                                           q,
                                                                           raw_kv,
                                                                           comp_kv,
                                                                           comp_kv_f16,
                                                                           comp_mask,
                                                                           use_comp_mask,
                                                                           n_tokens,
                                                                           n_comp,
                                                                           window,
                                                                           ratio,
                                                                           n_head,
                                                                           head_dim);
}

static int ds4_gpu_encode_flash_attention_prefill_raw_heads_nonvec(
        id<MTLCommandBuffer> __strong *cbp,
        ds4_gpu_tensor      *heads,
        id<MTLBuffer>          sinks_buf,
        NSUInteger             sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t               q_row0,
        uint32_t               n_q,
        uint32_t               n_kv,
        uint32_t               window,
        uint32_t               n_head,
        uint32_t               head_dim,
        bool                   raw_kv_f16,
        bool                   has_sinks,
        float                  scale) {
    if (!cbp || !*cbp) return 0;
    id<MTLCommandBuffer> cb = *cbp;
    if (head_dim != 512 || n_head == 0 || n_q == 0 || n_kv == 0) {
        return 0;
    }

    id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
    id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_kv);
    id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
    const uint64_t q_bytes = (uint64_t)n_q * n_head * head_dim * sizeof(float);
    const uint64_t raw_bytes = (uint64_t)n_kv * head_dim *
                               (raw_kv_f16 ? sizeof(uint16_t) : sizeof(float));
    if (!qbuf || !rawbuf || !headsbuf || (has_sinks && !sinks_buf) ||
        ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
        ds4_gpu_tensor_bytes(heads) < q_bytes) {
        fprintf(stderr, "ds4: Metal prefill shared-KV FlashAttention received undersized buffers\n");
        return 0;
    }

    const uint32_t nqptg = 8;
    const uint32_t ncpsg = 64;
    const uint32_t nsg = head_dim >= 512 ? 8u : 4u;
    const bool has_kvpad = (n_kv % ncpsg) != 0;
    const bool bc_mask = (n_q % nqptg) != 0;
    const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
    const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
    const NSUInteger mask_bytes = (NSUInteger)n_q * (NSUInteger)n_kv * sizeof(uint16_t);
    const NSUInteger kv_bytes = (NSUInteger)n_kv * row_bytes_f16;
    const NSUInteger pad_bytes = has_kvpad
        ? (NSUInteger)ncpsg * (2u * row_bytes_f16 + (NSUInteger)n_q * sizeof(uint16_t))
        : 1u;
    const NSUInteger nblk0 = ((NSUInteger)n_kv + ncpsg - 1u) / ncpsg;
    const NSUInteger nblk1 = ((NSUInteger)n_q + nqptg - 1u) / nqptg;
    const NSUInteger blk_bytes = ds4_gpu_align_up_ns(nblk0 * nblk1, 32u);

    bool mask_cache_created = false;
    ds4_gpu_zero_prefix_prefill_mask_cache_entry *mask_cache =
        q_row0 == 0u && n_q == n_kv
            ? ds4_gpu_get_zero_prefix_prefill_mask_cache(
                  DS4_GPU_PREFILL_MASK_CACHE_RAW,
                  n_kv,
                  0u,
                  n_kv,
                  window,
                  0u,
                  nqptg,
                  ncpsg,
                  has_kvpad,
                  bc_mask,
                  mask_bytes,
                  blk_bytes,
                  &mask_cache_created)
            : NULL;
    id<MTLBuffer> mask_buffer = mask_cache
        ? mask_cache->mask
        : ds4_gpu_new_transient_buffer(mask_bytes, "ds4_flash_attn_mask");
    if (mask_cache && mask_cache_created) {
        ds4_gpu_fill_raw_prefill_mask((uint16_t *)[mask_buffer contents],
                                      0u, n_kv, n_kv, window);
        mask_cache->valid = true;
    }
    if (!mask_buffer ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer,
                                         &g_flash_attn_kv_bytes,
                                         kv_bytes,
                                         "ds4_flash_attn_kv_f16") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer,
                                         &g_flash_attn_pad_bytes,
                                         pad_bytes,
                                         "ds4_flash_attn_pad") ||
        (!mask_cache &&
         !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_blk_buffer,
                                          &g_flash_attn_blk_bytes,
                                          blk_bytes,
                                          "ds4_flash_attn_blk"))) {
        return 0;
    }
    id<MTLBuffer> blk_buffer = mask_cache
        ? mask_cache->blk
        : g_flash_attn_blk_buffer;

    const bool flash_stage_profile =
        getenv("DS4_METAL_FLASH_ATTN_STAGE_PROFILE") != NULL && g_batch_cb != nil;
    double flash_stage_t0 = 0.0;
    if (flash_stage_profile) {
        if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
            return 0;
        }
        int profile_owned = 0;
        cb = ds4_gpu_command_buffer(&profile_owned);
        if (!cb || profile_owned) return 0;
        *cbp = cb;
        flash_stage_t0 = ds4_gpu_now_ms();
    }
#define DS4_METAL_PROFILE_FLASH_ATTN_STAGE(name) do { \
        if (flash_stage_profile) { \
            if (!ds4_gpu_flash_attn_stage_profile_boundary(cbp, \
                    "raw_nonvec", (name), n_q, 0, n_kv, \
                    n_head, head_dim, window, 0, &flash_stage_t0)) { \
                return 0; \
            } \
            cb = *cbp; \
        } \
    } while (0)

    if (!mask_cache) {
        ds4_gpu_fill_raw_prefill_mask((uint16_t *)[mask_buffer contents],
                                      q_row0, n_q, n_kv, window);
    }
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("mask_fill");

    id<MTLComputePipelineState> pad_pipeline = nil;
    if (has_kvpad) {
        pad_pipeline = ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)ncpsg);
        if (!pad_pipeline) return 0;
    }
    id<MTLComputePipelineState> blk_pipeline =
        ds4_gpu_get_flash_attn_blk_pipeline((int32_t)nqptg, (int32_t)ncpsg);
    id<MTLComputePipelineState> attn_pipeline =
        ds4_gpu_get_flash_attn_pipeline("kernel_flash_attn_ext_f16_dk512_dv512",
                                          true, has_sinks, false, false, has_kvpad, bc_mask, false, false,
                                          (int32_t)head_dim,
                                          (int32_t)head_dim,
                                          (int32_t)nsg,
                                          1);
    if (!blk_pipeline || !attn_pipeline) return 0;

    if (!ds4_gpu_encode_copy_to_f16_1d(cb,
                                        rawbuf,
                                        ds4_gpu_tensor_offset(raw_kv),
                                        raw_kv_f16,
                                        g_flash_attn_kv_buffer,
                                        0,
                                        n_kv * head_dim)) {
        return 0;
    }
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("copy_raw");

    if (has_kvpad) {
        ds4_gpu_flash_attn_pad_args pad_args = {
            .ne11 = (int32_t)n_kv,
            .ne_12_2 = 1,
            .ne_12_3 = 1,
            .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_kv * row_bytes_f16,
            .nb13 = (uint64_t)n_kv * row_bytes_f16,
            .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_kv * row_bytes_f16,
            .nb23 = (uint64_t)n_kv * row_bytes_f16,
            .ne31 = (int32_t)n_q,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = (uint64_t)n_kv * sizeof(uint16_t),
            .nb32 = mask_bytes,
            .nb33 = mask_bytes,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pad_pipeline];
        [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
        [enc setBuffer:mask_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ncpsg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        DS4_METAL_PROFILE_FLASH_ATTN_STAGE("pad");
    }

    ds4_gpu_flash_attn_blk_args blk_args = {
        .ne01 = (int32_t)n_q,
        .ne30 = (int32_t)n_kv,
        .ne31 = (int32_t)n_q,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = (uint64_t)n_kv * sizeof(uint16_t),
        .nb32 = mask_bytes,
        .nb33 = mask_bytes,
    };

    id<MTLComputeCommandEncoder> enc = nil;
    if (!mask_cache || !mask_cache->blk_ready) {
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:blk_pipeline];
        [enc setBytes:&blk_args length:sizeof(blk_args) atIndex:0];
        [enc setBuffer:mask_buffer offset:0 atIndex:1];
        [enc setBuffer:blk_buffer offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(nblk0, nblk1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (mask_cache) mask_cache->blk_ready = true;
    }
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("block_map");

    ds4_gpu_flash_attn_vec_args args = {
        .ne01 = (int32_t)n_q,
        .ne02 = (int32_t)n_head,
        .ne03 = 1,
        .nb01 = (uint64_t)n_head * row_bytes,
        .nb02 = row_bytes,
        .nb03 = (uint64_t)n_q * n_head * row_bytes,
        .ne11 = (int32_t)n_kv,
        .ne_12_2 = 1,
        .ne_12_3 = 1,
        .ns10 = (int32_t)head_dim,
        .nb11 = row_bytes_f16,
        .nb12 = (uint64_t)n_kv * row_bytes_f16,
        .nb13 = (uint64_t)n_kv * row_bytes_f16,
        .ns20 = (int32_t)head_dim,
        .nb21 = row_bytes_f16,
        .nb22 = (uint64_t)n_kv * row_bytes_f16,
        .nb23 = (uint64_t)n_kv * row_bytes_f16,
        .ne31 = (int32_t)n_q,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = (uint64_t)n_kv * sizeof(uint16_t),
        .nb32 = mask_bytes,
        .nb33 = mask_bytes,
        .ne1 = (int32_t)n_head,
        .ne2 = (int32_t)n_q,
        .ne3 = 1,
        .scale = scale,
        .max_bias = 0.0f,
        .m0 = 0.0f,
        .m1 = 0.0f,
        .n_head_log2 = 0,
        .logit_softcap = 0.0f,
    };

    const NSUInteger padded_v = ds4_gpu_align_up_ns(head_dim, 64u);
    const NSUInteger shared_elems = (NSUInteger)nqptg *
        ((NSUInteger)head_dim + 2u * padded_v + 2u * (2u * (NSUInteger)ncpsg));
    const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);

    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:attn_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
    [enc setBuffer:mask_buffer offset:0 atIndex:4];
    [enc setBuffer:has_sinks ? sinks_buf : qbuf
             offset:has_sinks ? sinks_offset : ds4_gpu_tensor_offset(q)
            atIndex:5];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
    [enc setBuffer:blk_buffer offset:0 atIndex:7];
    [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:8];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:9];
    [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nblk1, n_head, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("attention");

#undef DS4_METAL_PROFILE_FLASH_ATTN_STAGE
    return 1;
}

static int ds4_gpu_encode_flash_attention_prefill_raw_heads(
        id<MTLCommandBuffer> __strong *cbp,
        ds4_gpu_tensor      *heads,
        id<MTLBuffer>          sinks_buf,
        NSUInteger             sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t               q_row0,
        uint32_t               n_q,
        uint32_t               n_kv,
        uint32_t               window,
        uint32_t               n_head,
        uint32_t               head_dim) {
    if (!cbp || !*cbp) return 0;
    id<MTLCommandBuffer> cb = *cbp;
    if (head_dim != 512 || n_head == 0 || n_q == 0 || n_kv == 0) {
        return 0;
    }
    if (n_kv >= 20 || q_row0 != 0 || n_q != n_kv) {
        return ds4_gpu_encode_flash_attention_prefill_raw_heads_nonvec(cbp,
                                                                         heads,
                                                                         sinks_buf,
                                                                         sinks_offset,
                                                                         q,
                                                                         raw_kv,
                                                                         q_row0,
                                                                         n_q,
                                                                         n_kv,
                                                                         window,
                                                                         n_head,
                                                                         head_dim,
                                                                         false,
                                                                         true,
                                                                         1.0f / sqrtf((float)head_dim));
    }
    const uint32_t n_tokens = n_q;

    id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
    id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_kv);
    id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
    const uint64_t q_bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
    const uint64_t raw_bytes = (uint64_t)n_tokens * head_dim * sizeof(float);
    if (!qbuf || !rawbuf || !headsbuf || !sinks_buf ||
        ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
        ds4_gpu_tensor_bytes(heads) < q_bytes) {
        fprintf(stderr, "ds4: Metal prefill raw DS4 FlashAttention received undersized buffers\n");
        return 0;
    }

    const uint32_t ncpsg = 32;
    const uint32_t nwg = 32;
    const uint32_t nsg = ds4_gpu_flash_attn_vec_nsg(n_tokens, nwg, ncpsg);
    const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
    const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
    const NSUInteger mask_bytes = (NSUInteger)n_tokens * (NSUInteger)n_tokens * sizeof(uint16_t);
    const NSUInteger kv_f16_offset = 0;
    const NSUInteger kv_f16_bytes = (NSUInteger)n_tokens * row_bytes_f16;
    const NSUInteger pad_bytes = 2u * (NSUInteger)ncpsg * row_bytes_f16 +
                                 (NSUInteger)ncpsg * (NSUInteger)n_tokens * sizeof(uint16_t);
    const NSUInteger nrows = (NSUInteger)n_tokens * n_head;
    const NSUInteger tmp_bytes = nrows * (NSUInteger)head_dim * (NSUInteger)nwg * sizeof(float) +
                                 nrows * (2u * (NSUInteger)nwg) * sizeof(float);

    id<MTLBuffer> mask_buffer =
        ds4_gpu_new_transient_buffer(mask_bytes, "ds4_flash_attn_mask");
    if (!mask_buffer ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer,
                                         &g_flash_attn_pad_bytes,
                                         pad_bytes,
                                         "ds4_flash_attn_pad") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer,
                                         &g_flash_attn_kv_bytes,
                                         kv_f16_bytes,
                                         "ds4_flash_attn_kv_f16") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer,
                                         &g_flash_attn_tmp_bytes,
                                         tmp_bytes,
                                         "ds4_flash_attn_tmp")) {
        return 0;
    }

    const bool flash_stage_profile =
        getenv("DS4_METAL_FLASH_ATTN_STAGE_PROFILE") != NULL && g_batch_cb != nil;
    double flash_stage_t0 = 0.0;
    if (flash_stage_profile) {
        if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
            return 0;
        }
        int profile_owned = 0;
        cb = ds4_gpu_command_buffer(&profile_owned);
        if (!cb || profile_owned) return 0;
        *cbp = cb;
        flash_stage_t0 = ds4_gpu_now_ms();
    }
#define DS4_METAL_PROFILE_FLASH_ATTN_STAGE(name) do { \
        if (flash_stage_profile) { \
            if (!ds4_gpu_flash_attn_stage_profile_boundary(cbp, \
                    "raw_vec", (name), n_tokens, 0, n_tokens, \
                    n_head, head_dim, window, 0, &flash_stage_t0)) { \
                return 0; \
            } \
            cb = *cbp; \
        } \
    } while (0)

    ds4_gpu_fill_raw_prefill_mask((uint16_t *)[mask_buffer contents], 0, n_tokens, n_tokens, window);
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("mask_fill");

    id<MTLComputePipelineState> pad_pipeline = nil;
    if ((n_tokens % ncpsg) != 0) {
        pad_pipeline = ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)ncpsg);
        if (!pad_pipeline) return 0;
    }
    id<MTLComputePipelineState> vec_pipeline =
        ds4_gpu_get_flash_attn_vec_pipeline("kernel_flash_attn_ext_vec_f16_dk512_dv512",
                                              true, true, false, false, true,
                                              false,
                                              (int32_t)head_dim,
                                              (int32_t)head_dim,
                                              (int32_t)nsg,
                                              (int32_t)nwg);
    id<MTLComputePipelineState> reduce_pipeline =
        ds4_gpu_get_flash_attn_reduce_pipeline((int32_t)head_dim, (int32_t)nwg);
    if (!vec_pipeline || !reduce_pipeline) return 0;

    if (!ds4_gpu_encode_cpy_f32_f16_1d(cb,
                                         rawbuf,
                                         ds4_gpu_tensor_offset(raw_kv),
                                         g_flash_attn_kv_buffer,
                                         kv_f16_offset,
                                         n_tokens * head_dim)) {
        return 0;
    }
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("copy_raw");

    if ((n_tokens % ncpsg) != 0) {
        ds4_gpu_flash_attn_pad_args pad_args = {
            .ne11 = (int32_t)n_tokens,
            .ne_12_2 = 1,
            .ne_12_3 = 1,
            .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_tokens * row_bytes_f16,
            .nb13 = (uint64_t)n_tokens * row_bytes_f16,
            .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_tokens * row_bytes_f16,
            .nb23 = (uint64_t)n_tokens * row_bytes_f16,
            .ne31 = (int32_t)n_tokens,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = (uint64_t)n_tokens * sizeof(uint16_t),
            .nb32 = mask_bytes,
            .nb33 = mask_bytes,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pad_pipeline];
        [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
        [enc setBuffer:g_flash_attn_kv_buffer offset:kv_f16_offset atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:kv_f16_offset atIndex:2];
        [enc setBuffer:mask_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ncpsg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        DS4_METAL_PROFILE_FLASH_ATTN_STAGE("pad");
    }

    ds4_gpu_flash_attn_vec_args vec_args = {
        .ne01 = (int32_t)n_tokens,
        .ne02 = (int32_t)n_head,
        .ne03 = 1,
        .nb01 = (uint64_t)n_head * row_bytes,
        .nb02 = row_bytes,
        .nb03 = (uint64_t)n_tokens * n_head * row_bytes,
        .ne11 = (int32_t)n_tokens,
        .ne_12_2 = 1,
        .ne_12_3 = 1,
        .ns10 = (int32_t)head_dim,
        .nb11 = row_bytes_f16,
        .nb12 = (uint64_t)n_tokens * row_bytes_f16,
        .nb13 = (uint64_t)n_tokens * row_bytes_f16,
        .ns20 = (int32_t)head_dim,
        .nb21 = row_bytes_f16,
        .nb22 = (uint64_t)n_tokens * row_bytes_f16,
        .nb23 = (uint64_t)n_tokens * row_bytes_f16,
        .ne31 = (int32_t)n_tokens,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = (uint64_t)n_tokens * sizeof(uint16_t),
        .nb32 = mask_bytes,
        .nb33 = mask_bytes,
        .ne1 = (int32_t)n_head,
        .ne2 = (int32_t)n_tokens,
        .ne3 = 1,
        .scale = 1.0f / sqrtf((float)head_dim),
        .max_bias = 0.0f,
        .m0 = 0.0f,
        .m1 = 0.0f,
        .n_head_log2 = 0,
        .logit_softcap = 0.0f,
    };

    const NSUInteger shared_elems = (ds4_gpu_align_up_ns(head_dim, 128u) +
                                     4u * ncpsg +
                                     2u * ds4_gpu_align_up_ns(head_dim, 128u)) * nsg;
    const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:vec_pipeline];
    [enc setBytes:&vec_args length:sizeof(vec_args) atIndex:0];
    [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
    [enc setBuffer:g_flash_attn_kv_buffer offset:kv_f16_offset atIndex:2];
    [enc setBuffer:g_flash_attn_kv_buffer offset:kv_f16_offset atIndex:3];
    [enc setBuffer:mask_buffer offset:0 atIndex:4];
    [enc setBuffer:sinks_buf offset:sinks_offset atIndex:5];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
    [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:7];
    [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(n_tokens, n_head, nwg)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("attention_vec");

    ds4_gpu_flash_attn_reduce_args reduce_args = {
        .nrows = (int32_t)nrows,
    };
    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:reduce_pipeline];
    [enc setBytes:&reduce_args length:sizeof(reduce_args) atIndex:0];
    [enc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:1];
    [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32u * nwg, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    DS4_METAL_PROFILE_FLASH_ATTN_STAGE("attention_reduce");

#undef DS4_METAL_PROFILE_FLASH_ATTN_STAGE
    return 1;
}

static int ds4_gpu_encode_flash_attention_decode_raw_batch_heads(
        id<MTLCommandBuffer>   cb,
        ds4_gpu_tensor      *heads,
        id<MTLBuffer>          sinks_buf,
        NSUInteger             sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t               n_tokens,
        uint32_t               pos0,
        uint32_t               n_raw,
        uint32_t               raw_cap,
        uint32_t               raw_start,
        uint32_t               window,
        uint32_t               n_head,
        uint32_t               head_dim,
        bool                   noncausal,
        const int32_t         *visual_tokens,
        uint32_t               vocab_size) {
    if (head_dim != 512 || n_head == 0 || n_tokens == 0 ||
        n_raw == 0 || raw_cap < n_raw || raw_start >= raw_cap) {
        return 0;
    }

    id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
    id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_kv);
    id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
    const uint64_t q_bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
    const uint64_t raw_bytes = (uint64_t)raw_cap * head_dim * sizeof(float);
    if (!qbuf || !rawbuf || !headsbuf || !sinks_buf ||
        ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
        ds4_gpu_tensor_bytes(heads) < q_bytes) {
        fprintf(stderr, "ds4: Metal decode raw batch FlashAttention received undersized buffers\n");
        return 0;
    }

    const uint32_t nqptg = 8;
    const uint32_t ncpsg = 64;
    const uint32_t nsg = head_dim >= 512 ? 8u : 4u;
    const bool has_kvpad = (n_raw % ncpsg) != 0;
    const bool bc_mask = (n_tokens % nqptg) != 0;
    const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
    const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
    const NSUInteger mask_bytes = (NSUInteger)n_raw * (NSUInteger)n_tokens * sizeof(uint16_t);
    const NSUInteger kv_bytes = (NSUInteger)n_raw * row_bytes_f16;
    const NSUInteger pad_bytes = has_kvpad
        ? (NSUInteger)ncpsg * (2u * row_bytes_f16 + (NSUInteger)n_tokens * sizeof(uint16_t))
        : 1u;
    const NSUInteger nblk0 = ((NSUInteger)n_raw + ncpsg - 1u) / ncpsg;
    const NSUInteger nblk1 = ((NSUInteger)n_tokens + nqptg - 1u) / nqptg;
    const NSUInteger blk_bytes = ds4_gpu_align_up_ns(nblk0 * nblk1, 32u);

    id<MTLBuffer> mask_buffer =
        ds4_gpu_new_transient_buffer(mask_bytes, "ds4_flash_attn_mask");
    if (!mask_buffer ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer,
                                         &g_flash_attn_kv_bytes,
                                         kv_bytes,
                                         "ds4_flash_attn_kv_f16") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer,
                                         &g_flash_attn_pad_bytes,
                                         pad_bytes,
                                         "ds4_flash_attn_pad") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_blk_buffer,
                                         &g_flash_attn_blk_bytes,
                                         blk_bytes,
                                         "ds4_flash_attn_blk")) {
        return 0;
    }

    if (!ds4_gpu_encode_copy_raw_ring_to_f16(cb,
                                              rawbuf,
                                              ds4_gpu_tensor_offset(raw_kv),
                                              raw_cap,
                                              raw_start,
                                              n_raw,
                                              head_dim,
                                              g_flash_attn_kv_buffer,
                                              0)) {
        return 0;
    }

    if (visual_tokens) {
        if (!ds4_gpu_fill_visual_mixed_batch_mask(
                    (uint16_t *)[mask_buffer contents],
                    visual_tokens, vocab_size, n_tokens, n_raw, 0u,
                    pos0, window, 0u)) return 0;
    } else if (noncausal) {
        memset([mask_buffer contents], 0, mask_bytes);
    } else {
        ds4_gpu_fill_raw_decode_batch_mask((uint16_t *)[mask_buffer contents],
                                             n_tokens,
                                             n_raw,
                                             pos0,
                                             window);
    }

    id<MTLComputePipelineState> pad_pipeline = nil;
    if (has_kvpad) {
        pad_pipeline = ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)ncpsg);
        if (!pad_pipeline) return 0;
    }
    id<MTLComputePipelineState> blk_pipeline =
        ds4_gpu_get_flash_attn_blk_pipeline((int32_t)nqptg, (int32_t)ncpsg);
    const bool rbf16 = ds4_gpu_store_bf16_wanted();
    id<MTLComputePipelineState> attn_pipeline =
        ds4_gpu_get_flash_attn_pipeline("kernel_flash_attn_ext_f16_dk512_dv512",
                                          true, true, false, false, has_kvpad, bc_mask, false, rbf16,
                                          (int32_t)head_dim,
                                          (int32_t)head_dim,
                                          (int32_t)nsg,
                                          1);
    if (!blk_pipeline || !attn_pipeline) return 0;

    if (has_kvpad) {
        ds4_gpu_flash_attn_pad_args pad_args = {
            .ne11 = (int32_t)n_raw,
            .ne_12_2 = 1,
            .ne_12_3 = 1,
            .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_raw * row_bytes_f16,
            .nb13 = (uint64_t)n_raw * row_bytes_f16,
            .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_raw * row_bytes_f16,
            .nb23 = (uint64_t)n_raw * row_bytes_f16,
            .ne31 = (int32_t)n_tokens,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = (uint64_t)n_raw * sizeof(uint16_t),
            .nb32 = mask_bytes,
            .nb33 = mask_bytes,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pad_pipeline];
        [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
        [enc setBuffer:mask_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ncpsg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
    }

    ds4_gpu_flash_attn_blk_args blk_args = {
        .ne01 = (int32_t)n_tokens,
        .ne30 = (int32_t)n_raw,
        .ne31 = (int32_t)n_tokens,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = (uint64_t)n_raw * sizeof(uint16_t),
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
        .nb01 = (uint64_t)n_head * row_bytes,
        .nb02 = row_bytes,
        .nb03 = (uint64_t)n_tokens * n_head * row_bytes,
        .ne11 = (int32_t)n_raw,
        .ne_12_2 = 1,
        .ne_12_3 = 1,
        .ns10 = (int32_t)head_dim,
        .nb11 = row_bytes_f16,
        .nb12 = (uint64_t)n_raw * row_bytes_f16,
        .nb13 = (uint64_t)n_raw * row_bytes_f16,
        .ns20 = (int32_t)head_dim,
        .nb21 = row_bytes_f16,
        .nb22 = (uint64_t)n_raw * row_bytes_f16,
        .nb23 = (uint64_t)n_raw * row_bytes_f16,
        .ne31 = (int32_t)n_tokens,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = (uint64_t)n_raw * sizeof(uint16_t),
        .nb32 = mask_bytes,
        .nb33 = mask_bytes,
        .ne1 = (int32_t)n_head,
        .ne2 = (int32_t)n_tokens,
        .ne3 = 1,
        .scale = 1.0f / sqrtf((float)head_dim),
        .max_bias = 0.0f,
        .m0 = 0.0f,
        .m1 = 0.0f,
        .n_head_log2 = 0,
        .logit_softcap = 0.0f,
    };

    const NSUInteger padded_v = ds4_gpu_align_up_ns(head_dim, 64u);
    const NSUInteger shared_elems = (NSUInteger)nqptg *
        ((NSUInteger)head_dim + 2u * padded_v + 2u * (2u * (NSUInteger)ncpsg));
    const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);

    enc = ds4_gpu_compute_encoder(cb);
    if (rbf16) ds4_gpu_store_bf16_took();
    [enc setComputePipelineState:attn_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
    [enc setBuffer:mask_buffer offset:0 atIndex:4];
    [enc setBuffer:sinks_buf offset:sinks_offset atIndex:5];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
    [enc setBuffer:g_flash_attn_blk_buffer offset:0 atIndex:7];
    [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:8];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:9];
    [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nblk1, n_head, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

static int ds4_gpu_encode_flash_attention_decode_mixed_batch_heads(
        id<MTLCommandBuffer>   cb,
        ds4_gpu_tensor      *heads,
        id<MTLBuffer>          sinks_buf,
        NSUInteger             sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t               comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t               use_comp_mask,
        uint32_t               n_tokens,
        uint32_t               pos0,
        uint32_t               n_raw,
        uint32_t               raw_cap,
        uint32_t               raw_start,
        uint32_t               n_comp,
        uint32_t               window,
        uint32_t               ratio,
        uint32_t               n_head,
        uint32_t               head_dim,
        const int32_t         *visual_tokens,
        uint32_t               vocab_size) {
    if (n_comp == 0) {
        return ds4_gpu_encode_flash_attention_decode_raw_batch_heads(cb,
                                                                       heads,
                                                                       sinks_buf,
                                                                       sinks_offset,
                                                                       q,
                                                                       raw_kv,
                                                                       n_tokens,
                                                                       pos0,
                                                                       n_raw,
                                                                       raw_cap,
                                                                       raw_start,
                                                                       window,
                                                                       n_head,
                                                                       head_dim,
                                                                       false,
                                                                       visual_tokens,
                                                                       vocab_size);
    }
    if (head_dim != 512 || n_head == 0 || n_tokens == 0 ||
        n_raw == 0 || raw_cap < n_raw || raw_start >= raw_cap ||
        ratio == 0 || !comp_kv || (use_comp_mask && !comp_mask)) {
        return 0;
    }

    const uint32_t n_keys = n_raw + n_comp;
    id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
    id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_kv);
    id<MTLBuffer> compbuf = ds4_gpu_tensor_buffer(comp_kv);
    id<MTLBuffer> maskbuf = use_comp_mask ? ds4_gpu_tensor_buffer(comp_mask) : rawbuf;
    id<MTLBuffer> headsbuf = ds4_gpu_tensor_buffer(heads);
    const uint64_t q_bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
    const uint64_t raw_bytes = (uint64_t)raw_cap * head_dim * sizeof(float);
    const uint64_t comp_bytes = (uint64_t)n_comp *
                                ds4_gpu_comp_row_bytes(comp_kv_f16, head_dim);
    const uint64_t comp_mask_bytes = use_comp_mask ? (uint64_t)n_comp * n_tokens * sizeof(float) : 0u;
    if (!qbuf || !rawbuf || !compbuf || !maskbuf || !headsbuf || !sinks_buf ||
        ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
        ds4_gpu_tensor_bytes(comp_kv) < comp_bytes ||
        (use_comp_mask && ds4_gpu_tensor_bytes(comp_mask) < comp_mask_bytes) ||
        ds4_gpu_tensor_bytes(heads) < q_bytes) {
        fprintf(stderr, "ds4: Metal decode mixed batch FlashAttention received undersized buffers\n");
        return 0;
    }

    const uint32_t nqptg = 8;
    const uint32_t ncpsg = 64;
    const uint32_t nsg = head_dim >= 512 ? 8u : 4u;
    const bool has_kvpad = (n_keys % ncpsg) != 0;
    const bool bc_mask = (n_tokens % nqptg) != 0;
    const NSUInteger row_bytes = (NSUInteger)head_dim * sizeof(float);
    const NSUInteger row_bytes_f16 = (NSUInteger)head_dim * sizeof(uint16_t);
    const NSUInteger mask_bytes = (NSUInteger)n_keys * (NSUInteger)n_tokens * sizeof(uint16_t);
    const NSUInteger kv_bytes = (NSUInteger)n_keys * row_bytes_f16;
    const NSUInteger pad_bytes = has_kvpad
        ? (NSUInteger)ncpsg * (2u * row_bytes_f16 + (NSUInteger)n_tokens * sizeof(uint16_t))
        : 1u;
    const NSUInteger nblk0 = ((NSUInteger)n_keys + ncpsg - 1u) / ncpsg;
    const NSUInteger nblk1 = ((NSUInteger)n_tokens + nqptg - 1u) / nqptg;
    const NSUInteger blk_bytes = ds4_gpu_align_up_ns(nblk0 * nblk1, 32u);

    id<MTLBuffer> mask_buffer =
        ds4_gpu_new_transient_buffer(mask_bytes, "ds4_flash_attn_mask");
    if (!mask_buffer ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer,
                                         &g_flash_attn_kv_bytes,
                                         kv_bytes,
                                         "ds4_flash_attn_kv_f16") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer,
                                         &g_flash_attn_pad_bytes,
                                         pad_bytes,
                                         "ds4_flash_attn_pad") ||
        !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_blk_buffer,
                                         &g_flash_attn_blk_bytes,
                                         blk_bytes,
                                         "ds4_flash_attn_blk")) {
        return 0;
    }

    if (!ds4_gpu_encode_copy_raw_ring_to_f16(cb,
                                              rawbuf,
                                              ds4_gpu_tensor_offset(raw_kv),
                                              raw_cap,
                                              raw_start,
                                              n_raw,
                                              head_dim,
                                              g_flash_attn_kv_buffer,
                                              0) ||
        !ds4_gpu_encode_copy_to_f16_1d(cb,
                                       compbuf,
                                       ds4_gpu_tensor_offset(comp_kv),
                                       comp_kv_f16,
                                       g_flash_attn_kv_buffer,
                                       (NSUInteger)n_raw * row_bytes_f16,
                                       n_comp * head_dim)) {
        return 0;
    }

    if (visual_tokens) {
        if (!ds4_gpu_fill_visual_mixed_batch_mask(
                    (uint16_t *)[mask_buffer contents],
                    visual_tokens, vocab_size, n_tokens, n_raw, n_comp,
                    pos0, window, ratio)) return 0;
    } else {
        ds4_gpu_fill_mixed_decode_batch_mask((uint16_t *)[mask_buffer contents],
                                               n_tokens,
                                               n_raw,
                                               n_comp,
                                               pos0,
                                               window,
                                               ratio);
    }
    if (use_comp_mask) {
        if (!ds4_gpu_encode_causal_comp_mask(cb,
                                               maskbuf,
                                               ds4_gpu_tensor_offset(comp_mask),
                                               mask_buffer,
                                               (NSUInteger)n_raw * sizeof(uint16_t),
                                               n_comp,
                                               n_tokens,
                                               pos0,
                                               ratio,
                                               n_keys)) {
            return 0;
        }
    }

    id<MTLComputePipelineState> pad_pipeline = nil;
    if (has_kvpad) {
        pad_pipeline = ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)ncpsg);
        if (!pad_pipeline) return 0;
    }
    id<MTLComputePipelineState> blk_pipeline =
        ds4_gpu_get_flash_attn_blk_pipeline((int32_t)nqptg, (int32_t)ncpsg);
    const bool rbf16 = ds4_gpu_store_bf16_wanted();
    id<MTLComputePipelineState> attn_pipeline =
        ds4_gpu_get_flash_attn_pipeline("kernel_flash_attn_ext_f16_dk512_dv512",
                                          true, true, false, false, has_kvpad, bc_mask, false, rbf16,
                                          (int32_t)head_dim,
                                          (int32_t)head_dim,
                                          (int32_t)nsg,
                                          1);
    if (!blk_pipeline || !attn_pipeline) return 0;

    if (has_kvpad) {
        ds4_gpu_flash_attn_pad_args pad_args = {
            .ne11 = (int32_t)n_keys,
            .ne_12_2 = 1,
            .ne_12_3 = 1,
            .nb11 = row_bytes_f16,
            .nb12 = (uint64_t)n_keys * row_bytes_f16,
            .nb13 = (uint64_t)n_keys * row_bytes_f16,
            .nb21 = row_bytes_f16,
            .nb22 = (uint64_t)n_keys * row_bytes_f16,
            .nb23 = (uint64_t)n_keys * row_bytes_f16,
            .ne31 = (int32_t)n_tokens,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = (uint64_t)n_keys * sizeof(uint16_t),
            .nb32 = mask_bytes,
            .nb33 = mask_bytes,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pad_pipeline];
        [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:1];
        [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
        [enc setBuffer:mask_buffer offset:0 atIndex:3];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ncpsg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
    }

    ds4_gpu_flash_attn_blk_args blk_args = {
        .ne01 = (int32_t)n_tokens,
        .ne30 = (int32_t)n_keys,
        .ne31 = (int32_t)n_tokens,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = (uint64_t)n_keys * sizeof(uint16_t),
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
        .nb01 = (uint64_t)n_head * row_bytes,
        .nb02 = row_bytes,
        .nb03 = (uint64_t)n_tokens * n_head * row_bytes,
        .ne11 = (int32_t)n_keys,
        .ne_12_2 = 1,
        .ne_12_3 = 1,
        .ns10 = (int32_t)head_dim,
        .nb11 = row_bytes_f16,
        .nb12 = (uint64_t)n_keys * row_bytes_f16,
        .nb13 = (uint64_t)n_keys * row_bytes_f16,
        .ns20 = (int32_t)head_dim,
        .nb21 = row_bytes_f16,
        .nb22 = (uint64_t)n_keys * row_bytes_f16,
        .nb23 = (uint64_t)n_keys * row_bytes_f16,
        .ne31 = (int32_t)n_tokens,
        .ne32 = 1,
        .ne33 = 1,
        .nb31 = (uint64_t)n_keys * sizeof(uint16_t),
        .nb32 = mask_bytes,
        .nb33 = mask_bytes,
        .ne1 = (int32_t)n_head,
        .ne2 = (int32_t)n_tokens,
        .ne3 = 1,
        .scale = 1.0f / sqrtf((float)head_dim),
        .max_bias = 0.0f,
        .m0 = 0.0f,
        .m1 = 0.0f,
        .n_head_log2 = 0,
        .logit_softcap = 0.0f,
    };

    const NSUInteger padded_v = ds4_gpu_align_up_ns(head_dim, 64u);
    const NSUInteger shared_elems = (NSUInteger)nqptg *
        ((NSUInteger)head_dim + 2u * padded_v + 2u * (2u * (NSUInteger)ncpsg));
    const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * (sizeof(float) / 2u), 16u);

    enc = ds4_gpu_compute_encoder(cb);
    if (rbf16) ds4_gpu_store_bf16_took();
    [enc setComputePipelineState:attn_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
    [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
    [enc setBuffer:mask_buffer offset:0 atIndex:4];
    [enc setBuffer:sinks_buf offset:sinks_offset atIndex:5];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
    [enc setBuffer:g_flash_attn_blk_buffer offset:0 atIndex:7];
    [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:8];
    [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:9];
    [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nblk1, n_head, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

int ds4_gpu_attention_prefill_raw_heads_range_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                q_row0,
        uint32_t                n_q,
        uint32_t                n_kv,
        uint32_t                window,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !raw_kv || !model_map || n_q == 0 || n_kv == 0) return 0;

    @autoreleasepool {
        if (sinks_offset > model_size || (uint64_t)n_head * sizeof(float) > model_size - sinks_offset) {
            fprintf(stderr, "ds4: Metal attention sinks range is outside the mapped model\n");
            return 0;
        }

        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                             sinks_offset,
                                                             (uint64_t)n_head * sizeof(float),
                                                             &sinks_inner);
        if (!sinks_buf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_flash_attention_prefill_raw_heads(&cb,
                                                                heads,
                                                                sinks_buf,
                                                                (NSUInteger)sinks_inner,
                                                                q,
                                                                raw_kv,
                                                                q_row0,
                                                                n_q,
                                                                n_kv,
                                                                window,
                                                                n_head,
                                                                head_dim)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph prefill raw attention heads")) return 0;
    }

    return 1;
}

int ds4_gpu_attention_decode_raw_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                window,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !raw_kv || !model_map || n_tokens == 0 ||
        n_raw == 0 || raw_cap < n_raw || raw_start >= raw_cap) {
        return 0;
    }

    @autoreleasepool {
        if (sinks_offset > model_size || (uint64_t)n_head * sizeof(float) > model_size - sinks_offset) {
            fprintf(stderr, "ds4: Metal attention sinks range is outside the mapped model\n");
            return 0;
        }

        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                             sinks_offset,
                                                             (uint64_t)n_head * sizeof(float),
                                                             &sinks_inner);
        if (!sinks_buf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_flash_attention_decode_raw_batch_heads(cb,
                                                                     heads,
                                                                     sinks_buf,
                                                                     (NSUInteger)sinks_inner,
                                                                     q,
                                                                     raw_kv,
                                                                     n_tokens,
                                                                     pos0,
                                                                     n_raw,
                                                                     raw_cap,
                                                                     raw_start,
                                                                     window,
                                                                     n_head,
                                                                     head_dim,
                                                                     false,
                                                                     NULL,
                                                                     0)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph decode raw batch attention heads")) return 0;
    }

    return 1;
}

int ds4_gpu_attention_noncausal_raw_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_tokens,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !raw_kv || !model_map ||
        n_tokens == 0 || n_raw == 0 || raw_cap < n_raw ||
        raw_start >= raw_cap || n_head == 0 || head_dim == 0) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t sink_bytes = (uint64_t)n_head * sizeof(float);
        if (sinks_offset > model_size || sink_bytes > model_size - sinks_offset) {
            fprintf(stderr, "ds4: Metal noncausal attention sinks range is outside the mapped model\n");
            return 0;
        }

        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                             sinks_offset,
                                                             sink_bytes,
                                                             &sinks_inner);
        if (!sinks_buf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_flash_attention_decode_raw_batch_heads(cb,
                                                                     heads,
                                                                     sinks_buf,
                                                                     (NSUInteger)sinks_inner,
                                                                     q,
                                                                     raw_kv,
                                                                     n_tokens,
                                                                     0,
                                                                     n_raw,
                                                                     raw_cap,
                                                                     raw_start,
                                                                     0,
                                                                     n_head,
                                                                     head_dim,
                                                                     true,
                                                                     NULL,
                                                                     0)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph noncausal raw batch attention heads")) return 0;
    }

    return 1;
}

int ds4_gpu_attention_decode_mixed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_comp_mask,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !raw_kv || !model_map || n_tokens == 0 ||
        n_raw == 0 || raw_cap < n_raw || raw_start >= raw_cap ||
        ratio == 0 || (n_comp != 0 && !comp_kv) ||
        (use_comp_mask != 0 && !comp_mask)) {
        return 0;
    }

    @autoreleasepool {
        if (sinks_offset > model_size || (uint64_t)n_head * sizeof(float) > model_size - sinks_offset) {
            fprintf(stderr, "ds4: Metal attention sinks range is outside the mapped model\n");
            return 0;
        }

        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                             sinks_offset,
                                                             (uint64_t)n_head * sizeof(float),
                                                             &sinks_inner);
        if (!sinks_buf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_flash_attention_decode_mixed_batch_heads(cb,
                                                                       heads,
                                                                       sinks_buf,
                                                                       (NSUInteger)sinks_inner,
                                                                       q,
                                                                       raw_kv,
                                                                       comp_kv,
                                                                       comp_kv_f16,
                                                                       comp_mask,
                                                                       use_comp_mask,
                                                                       n_tokens,
                                                                       pos0,
                                                                       n_raw,
                                                                       raw_cap,
                                                                       raw_start,
                                                                       n_comp,
                                                                       window,
                                                                       ratio,
                                                                       n_head,
                                                                       head_dim,
                                                                       NULL,
                                                                       0)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph decode mixed batch attention heads")) return 0;
    }

    return 1;
}

int ds4_gpu_attention_visual_mixed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_comp_mask,
        const int32_t          *tokens,
        uint32_t                vocab_size,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !raw_kv || !model_map || !tokens || vocab_size == 0 ||
        n_tokens == 0 || n_raw == 0 || raw_cap < n_raw || raw_start >= raw_cap ||
        (n_comp != 0 && (!comp_kv || ratio == 0)) ||
        (use_comp_mask != 0 && !comp_mask)) return 0;

    @autoreleasepool {
        const uint64_t sink_bytes = (uint64_t)n_head * sizeof(float);
        if (sinks_offset > model_size || sink_bytes > model_size - sinks_offset) {
            fprintf(stderr, "ds4: Metal visual attention sinks are outside the mapped model\n");
            return 0;
        }
        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(
                model_map, model_size, sinks_offset, sink_bytes, &sinks_inner);
        if (!sinks_buf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb || !ds4_gpu_encode_flash_attention_decode_mixed_batch_heads(
                    cb, heads, sinks_buf, (NSUInteger)sinks_inner,
                    q, raw_kv, comp_kv, comp_kv_f16,
                    comp_mask, use_comp_mask,
                    n_tokens, pos0, n_raw, raw_cap, raw_start,
                    n_comp, window, ratio, n_head, head_dim,
                    tokens, vocab_size)) return 0;
        if (!ds4_gpu_finish_command_buffer(
                    cb, owned, "graph visual mixed batch attention heads")) return 0;
    }
    return 1;
}

int ds4_gpu_attention_prefill_static_mixed_heads_range_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                q_row0,
        uint32_t                n_q,
        uint32_t                n_tokens,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !raw_kv || !model_map || n_q == 0 || n_tokens == 0 ||
        ratio == 0 || (n_comp != 0 && !comp_kv)) {
        return 0;
    }

    @autoreleasepool {
        if (sinks_offset > model_size || (uint64_t)n_head * sizeof(float) > model_size - sinks_offset) {
            fprintf(stderr, "ds4: Metal attention sinks range is outside the mapped model\n");
            return 0;
        }

        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                             sinks_offset,
                                                             (uint64_t)n_head * sizeof(float),
                                                             &sinks_inner);
        if (!sinks_buf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_flash_attention_prefill_static_mixed_heads_nonvec(&cb,
                                                                                heads,
                                                                                sinks_buf,
                                                                                (NSUInteger)sinks_inner,
                                                                                q,
                                                                                raw_kv,
                                                                                comp_kv,
                                                                                comp_kv_f16,
                                                                                NULL,
                                                                                0,
                                                                                q_row0,
                                                                                n_q,
                                                                                n_tokens,
                                                                                n_comp,
                                                                                window,
                                                                                ratio,
                                                                                n_head,
                                                                                head_dim)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph prefill static mixed attention heads")) return 0;
    }

    return 1;
}

int ds4_gpu_attention_prefill_masked_mixed_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                n_tokens,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !raw_kv || !comp_kv || !comp_mask || !model_map ||
        n_tokens == 0 || n_comp == 0 || ratio == 0) {
        return 0;
    }

    @autoreleasepool {
        if (sinks_offset > model_size || (uint64_t)n_head * sizeof(float) > model_size - sinks_offset) {
            fprintf(stderr, "ds4: Metal attention sinks range is outside the mapped model\n");
            return 0;
        }

        uint64_t sinks_inner = 0;
        id<MTLBuffer> sinks_buf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                             sinks_offset,
                                                             (uint64_t)n_head * sizeof(float),
                                                             &sinks_inner);
        if (!sinks_buf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_flash_attention_prefill_static_mixed_heads_nonvec(&cb,
                                                                                heads,
                                                                                sinks_buf,
                                                                                (NSUInteger)sinks_inner,
                                                                                q,
                                                                                raw_kv,
                                                                                comp_kv,
                                                                                comp_kv_f16,
                                                                                comp_mask,
                                                                                1,
                                                                                0,
                                                                                n_tokens,
                                                                                n_tokens,
                                                                                n_comp,
                                                                                window,
                                                                                ratio,
                                                                                n_head,
                                                                                head_dim)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph prefill masked mixed attention heads")) return 0;
    }

    return 1;
}

typedef struct {
    uint32_t width;
    uint32_t rows;
    uint32_t layer;
    uint32_t n_threads;
    float    scale;
} ds4_gpu_directional_steering_project_args;

int ds4_gpu_directional_steering_project_tensor(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *directions,
        uint32_t                layer,
        uint32_t                width,
        uint32_t                rows,
        float                   scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || !directions || width == 0 || rows == 0 || scale == 0.0f) return 0;

    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_core_directional_steering_project_f32");
        if (!pipeline) return 0;

        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> dbuf = ds4_gpu_tensor_buffer(directions);
        const uint64_t x_bytes = (uint64_t)width * rows * sizeof(float);
        const uint64_t dir_bytes = (uint64_t)(layer + 1u) * width * sizeof(float);
        if (!xbuf || !dbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(directions) < dir_bytes) {
            fprintf(stderr, "ds4: Metal directional steering received undersized buffers\n");
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        NSUInteger nth = pipeline.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        while (nth > width && nth > 1u) nth >>= 1;
        if (nth == 0) nth = 1;

        ds4_gpu_directional_steering_project_args args = {
            .width = width,
            .rows = rows,
            .layer = layer,
            .n_threads = (uint32_t)nth,
            .scale = scale,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:dbuf offset:ds4_gpu_tensor_offset(directions) atIndex:2];
        [enc setThreadgroupMemoryLength:nth * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "directional steering")) return 0;
    }

    return 1;
}

typedef struct {
    uint32_t rows;
    uint32_t n_head;
    uint32_t stride;
    float    scale;
} ds4_metal_args_vision_attention;

int ds4_gpu_vision_attention_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        uint32_t              rows,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t bytes = (uint64_t)rows * n_head * head_dim * sizeof(float);
    if (!out || !q || !k || !v || rows == 0 || n_head == 0 || !ds4_gpu_vision_attention_head_dim_supported(head_dim) ||
        ds4_gpu_tensor_bytes(q) < bytes || ds4_gpu_tensor_bytes(k) < bytes ||
        ds4_gpu_tensor_bytes(v) < bytes || ds4_gpu_tensor_bytes(out) < bytes) {
        fprintf(stderr, "ds4: vision attention received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            head_dim == 64u ? "kernel_vision_attention_f32_d64" :
            head_dim == 72u ? "kernel_vision_attention_f32_d72" : "kernel_vision_attention_f32_d96");
        if (!pipeline) return 0;
        ds4_metal_args_vision_attention args = { rows, n_head, n_head * head_dim, scale };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(k) offset:ds4_gpu_tensor_offset(k) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(v) offset:ds4_gpu_tensor_offset(v) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:4];
        [enc setThreadgroupMemoryLength:(2u * 32u * head_dim + 4u * (8u * 32u + 64u)) * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 31u) / 32u, n_head, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "vision attention");
    }
}

static id<MTLBuffer> g_core_hm_fa_pad_buffer;
static NSUInteger    g_core_hm_fa_pad_bytes;
static id<MTLBuffer> g_core_hm_fa_blk_buffer;
static NSUInteger    g_core_hm_fa_blk_bytes;
static id<MTLBuffer> g_core_hm_fa_split_buffer;
static NSUInteger    g_core_hm_fa_split_bytes;

static id<MTLBuffer> g_core_gqa_q_half;
static NSUInteger    g_core_gqa_q_half_bytes;

static void core_hm_attention_release_scratch(void) {
    g_core_hm_fa_pad_buffer = nil;
    g_core_hm_fa_pad_bytes = 0;
    g_core_hm_fa_blk_buffer = nil;
    g_core_hm_fa_blk_bytes = 0;
    g_core_hm_fa_split_buffer = nil;
    g_core_hm_fa_split_bytes = 0;
    g_core_gqa_q_half = nil;
    g_core_gqa_q_half_bytes = 0;
}

static bool core_hm_tensor_has_bytes(const ds4_gpu_tensor *t, uint64_t bytes) {
    return t && ds4_gpu_tensor_buffer(t) && ds4_gpu_tensor_bytes(t) >= bytes;
}

int ds4_gpu_core_kv_store_at_tensor(
        ds4_gpu_tensor *k_cache, ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        uint32_t n_tokens, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t cap, uint32_t pos0, bool ring, const ds4_gpu_tensor *pos_base) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_tokens == 0 || n_head_kv == 0 || head_dim == 0 || cap == 0 || (ring && n_tokens > cap) ||
        (!pos_base && !ring && (pos0 > cap || n_tokens > cap - pos0)) ||
        (pos_base && ds4_gpu_tensor_bytes(pos_base) < sizeof(uint32_t))) return 0;
    const uint64_t in_bytes = (uint64_t)n_tokens * n_head_kv * head_dim * sizeof(float);
    const uint64_t cache_bytes = (uint64_t)n_head_kv * cap * head_dim * sizeof(uint16_t);
    if (!core_hm_tensor_has_bytes(k, in_bytes) || !core_hm_tensor_has_bytes(v, in_bytes) ||
        !core_hm_tensor_has_bytes(k_cache, cache_bytes) || !core_hm_tensor_has_bytes(v_cache, cache_bytes)) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_kv_store_f16");
        if (!pipeline) return 0;
        const struct { uint32_t n_tokens, n_head_kv, head_dim, cap, pos0, ring, pos_from_base, pad0; } args =
            { n_tokens, n_head_kv, head_dim, cap, pos0, ring ? 1u : 0u, pos_base ? 1u : 0u, 0u };
        const ds4_gpu_tensor *base = pos_base ? pos_base : k;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(k) offset:ds4_gpu_tensor_offset(k) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(v) offset:ds4_gpu_tensor_offset(v) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(k_cache) offset:ds4_gpu_tensor_offset(k_cache) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(v_cache) offset:ds4_gpu_tensor_offset(v_cache) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(base) offset:ds4_gpu_tensor_offset(base) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, n_head_kv, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "core K/V store");
    }
}

int ds4_gpu_core_kv_store_tensor(
        ds4_gpu_tensor *k_cache, ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        uint32_t n_tokens, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t cap, uint32_t pos0, bool ring) {
    return ds4_gpu_core_kv_store_at_tensor(k_cache, v_cache, k, v, n_tokens, n_head_kv, head_dim, cap, pos0, ring,
                                           NULL);
}

int ds4_gpu_core_window_mask_tensor(
        ds4_gpu_tensor *mask, uint32_t n_tokens, uint32_t cap, uint32_t window, uint32_t pos0, uint32_t n_keys) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_tokens == 0 || cap == 0 || window == 0 || window > cap || n_keys == 0 || n_keys > cap ||
        !core_hm_tensor_has_bytes(mask, (uint64_t)n_tokens * n_keys * sizeof(uint16_t))) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_window_mask");
        if (!pipeline) return 0;
        const struct { uint32_t n_tokens, cap, window, pos0, n_keys; } args = { n_tokens, cap, window, pos0, n_keys };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(mask) offset:ds4_gpu_tensor_offset(mask) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((n_keys + 255u) / 256u, n_tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "core window mask");
    }
}

static uint32_t core_attention_decode_causal_bucket(uint32_t pos0) {
    if (ds4_gpu_device_name_contains("M5 Ultra")) {
        return pos0 < 16384u ? 1u : (pos0 < 65536u ? 2u : 3u);
    }
    return pos0 < 32768u ? 1u : (pos0 < 131072u ? 2u : 3u);
}

static uint32_t core_attention_decode_causal_split_k(uint32_t pos0) {
    const uint32_t b = core_attention_decode_causal_bucket(pos0);
    if (ds4_gpu_device_name_contains("M5 Ultra")) {
        return b == 1u ? 256u : (b == 2u ? 512u : 1024u);
    }
    return b == 1u ? 512u : (b == 2u ? 1024u : 2048u);
}

static uint32_t core_attention_decode_window_split_k(uint32_t window) {
    return window <= 4096u ? 256u : 512u;
}

static bool core_attention_decode_nax_takes(uint32_t n_tokens, uint32_t pos0, uint32_t n_head, uint32_t n_head_kv,
                                            uint32_t head_dim, bool has_mask) {
    if (has_mask || pos0 < 4096u || head_dim != 64u || n_tokens == 0 || n_head == 0 || n_head_kv == 0 ||
        n_head % n_head_kv != 0) return false;
    if (core_attention_decode_causal_bucket(pos0) !=
        core_attention_decode_causal_bucket(pos0 + n_tokens - 1u)) return false;
    const uint32_t g = n_head / n_head_kv;
    if (g == 0 || (16u % g) != 0) return false;
    const uint32_t tpt = 16u / g;
    const uint32_t ntiles = (n_tokens + tpt - 1u) / tpt;
    return ntiles >= 1u && ntiles <= 4u && ds4_gpu_mpp_available() &&
           ds4_gpu_env_bool("DS4_CORE_ATTN_NAX") != 0 &&
           ds4_gpu_env_bool("DS4_CORE_ATTN_DECODE_NAX") != 0;
}

static bool core_attention_decode_window_takes(uint32_t n_tokens, uint32_t pos0, uint32_t n_keys, uint32_t cap,
                                               uint32_t window, uint32_t n_head, uint32_t n_head_kv,
                                               uint32_t head_dim) {
    if (window < 64u || head_dim != 64u || n_tokens == 0 || n_keys == 0 || n_keys > cap ||
        n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0)
        return false;
    const uint32_t split_k = core_attention_decode_window_split_k(window);
    if ((uint64_t)window + split_k + n_tokens - 2u > cap) return false;
    const uint32_t raw0 = pos0 + 1u > window ? pos0 + 1u - window : 0u;
    const uint32_t pos_end = pos0 + n_tokens - 1u;
    const uint32_t raw1 = pos_end + 1u > window ? pos_end + 1u - window : 0u;
    if (raw0 / split_k != raw1 / split_k) return false;
    const uint32_t p_first = (raw0 / split_k) * split_k;
    const uint32_t n_valid = (pos0 + n_tokens) - p_first;
    if (n_valid < 64u || n_valid > n_keys) return false;
    const uint32_t g = n_head / n_head_kv;
    if (g == 0 || (16u % g) != 0) return false;
    const uint32_t tpt = 16u / g;
    const uint32_t ntiles = (n_tokens + tpt - 1u) / tpt;
    return ntiles >= 1u && ntiles <= 4u && ds4_gpu_mpp_available() &&
           ds4_gpu_env_bool("DS4_CORE_ATTN_NAX") != 0 &&
           ds4_gpu_env_bool("DS4_CORE_ATTN_DECODE_NAX") != 0 &&
           getenv("DS4_CORE_ATTN_WINDOW_NAX_OFF") == NULL;
}

int ds4_gpu_core_attention_decode_causal_ok(uint32_t n_tokens, uint32_t pos0, uint32_t n_head, uint32_t n_head_kv,
                                            uint32_t head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return core_attention_decode_nax_takes(n_tokens, pos0, n_head, n_head_kv, head_dim, false)
        ? (int)core_attention_decode_causal_bucket(pos0) : 0;
}

int ds4_gpu_core_attention_decode_window_ok(uint32_t n_tokens, uint32_t pos0, uint32_t n_keys, uint32_t cap,
                                            uint32_t window, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!core_attention_decode_window_takes(n_tokens, pos0, n_keys, cap, window, n_head, n_head_kv, head_dim))
        return 0;
    const uint32_t split_k = core_attention_decode_window_split_k(window);
    const uint32_t raw0 = pos0 + 1u > window ? pos0 + 1u - window : 0u;
    return (int)(1u + (raw0 / split_k));
}

static int core_attention_decode_nax_dispatch(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_keys, uint32_t cap, uint32_t window,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim) {
    const uint32_t g = n_head / n_head_kv;
    const uint32_t tpt = 16u / g;
    const uint32_t ntiles = (n_tokens + tpt - 1u) / tpt;
    const uint32_t split_k = window != 0u
        ? core_attention_decode_window_split_k(window)
        : core_attention_decode_causal_split_k(pos0);
    const uint32_t raw_first = (window != 0u && pos0 + 1u > window) ? (pos0 + 1u - window) : 0u;
    const uint32_t p_first = window != 0u ? (raw_first / split_k) * split_k : 0u;
    const uint32_t n_valid = window != 0u
        ? (pos0 + n_tokens) - p_first
        : (pos0 + n_tokens < n_keys ? pos0 + n_tokens : n_keys);
    const uint32_t n_splits = (n_valid + split_k - 1u) / split_k;
    const uint32_t splits = n_splits ? n_splits : 1u;
    char fn[64];
    snprintf(fn, sizeof(fn), "kernel_core_attn_decode_nax_d64_t%u", ntiles);
    id<MTLComputePipelineState> split_pipe = ds4_gpu_get_pipeline(fn);
    id<MTLComputePipelineState> merge_pipe = splits > 1u
        ? ds4_gpu_get_pipeline("kernel_core_attn_decode_nax_merge_d64") : nil;
    if (!split_pipe || (splits > 1u && !merge_pipe)) return 0;
    const NSUInteger split_bytes = splits > 1u
        ? (NSUInteger)((uint64_t)n_tokens * n_head * splits * 66ull * sizeof(float)) : 16u;
    if (!ds4_gpu_ensure_scratch_buffer(&g_core_hm_fa_split_buffer, &g_core_hm_fa_split_bytes,
                                       split_bytes, "ds4_core_hm_flash_attn_split")) {
        return 0;
    }
    const struct {
        uint32_t n_tokens, n_head, n_head_kv, n_keys, cap, pos0, split_k, n_splits, window;
        float scale;
    } args = {
        n_tokens, n_head, n_head_kv, n_keys, cap, pos0, split_k, splits, window,
        1.0f / sqrtf((float)head_dim),
    };
    @autoreleasepool {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:split_pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(k_cache) offset:ds4_gpu_tensor_offset(k_cache) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(v_cache) offset:ds4_gpu_tensor_offset(v_cache) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:4];
        [enc setBuffer:g_core_hm_fa_split_buffer offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(splits, n_head_kv, 1)
             threadsPerThreadgroup:MTLSizeMake(64u * ntiles, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (splits > 1u) {
            enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:merge_pipe];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:g_core_hm_fa_split_buffer offset:0 atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_head, n_tokens, 1)
                 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        return ds4_gpu_finish_command_buffer(cb, owned, "core decode attention, tensor units");
    }
}

int ds4_gpu_core_attention_decode_window_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_keys, uint32_t cap, uint32_t window,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!core_attention_decode_window_takes(n_tokens, pos0, n_keys, cap, window, n_head, n_head_kv, head_dim))
        return 0;
    const uint64_t q_bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
    const uint64_t cache_bytes = (uint64_t)n_head_kv * cap * head_dim * sizeof(uint16_t);
    if (!core_hm_tensor_has_bytes(q, q_bytes) || !core_hm_tensor_has_bytes(heads, q_bytes) ||
        !core_hm_tensor_has_bytes(k_cache, cache_bytes) || !core_hm_tensor_has_bytes(v_cache, cache_bytes))
        return 0;
    return core_attention_decode_nax_dispatch(heads, q, k_cache, v_cache,
                                             n_tokens, pos0, n_keys, cap, window,
                                             n_head, n_head_kv, head_dim);
}

static int core_attention_head_major(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *mask,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_keys, uint32_t cap,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, bool decode_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const bool vec = n_tokens == 1 || decode_rows;
    const bool use_decode_nax = vec &&
        core_attention_decode_nax_takes(n_tokens, pos0, n_head, n_head_kv, head_dim, mask != NULL);
    if ((head_dim != 64u && head_dim != 256u && head_dim != 512u) || n_tokens == 0 || n_keys == 0 || n_keys > cap ||
        n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 || n_keys > INT32_MAX || n_tokens > INT32_MAX ||
        (!mask && (uint64_t)pos0 + n_tokens > n_keys) || (decode_rows && !mask && !use_decode_nax)) return 0;
    if (vec && head_dim == 256u) return 0;
    char nonvec_name[64], vec_name[64];
    snprintf(nonvec_name, sizeof(nonvec_name), "kernel_flash_attn_ext_f16_dk%u_dv%u", head_dim, head_dim);
    snprintf(vec_name, sizeof(vec_name), "kernel_flash_attn_ext_vec_f16_dk%u_dv%u", head_dim, head_dim);
    const uint64_t row_f32 = (uint64_t)head_dim * sizeof(float);
    const uint64_t row_f16 = (uint64_t)head_dim * sizeof(uint16_t);
    const uint64_t q_bytes = (uint64_t)n_tokens * n_head * row_f32;
    const uint64_t cache_bytes = (uint64_t)n_head_kv * cap * row_f16;
    const uint64_t mask_row = (uint64_t)n_keys * sizeof(uint16_t);
    const uint64_t mask_bytes = (uint64_t)n_tokens * mask_row;
    if (!core_hm_tensor_has_bytes(q, q_bytes) || !core_hm_tensor_has_bytes(heads, q_bytes) ||
        !core_hm_tensor_has_bytes(k_cache, cache_bytes) || !core_hm_tensor_has_bytes(v_cache, cache_bytes) ||
        (mask && !core_hm_tensor_has_bytes(mask, mask_bytes))) return 0;
    const bool has_mask = mask != NULL;
    if (use_decode_nax) {
        return core_attention_decode_nax_dispatch(heads, q, k_cache, v_cache,
                                                 n_tokens, pos0, n_keys, cap, 0u,
                                                 n_head, n_head_kv, head_dim);
    }
    if (!vec && head_dim == 64u && (16u % (n_head / n_head_kv)) == 0 && ds4_gpu_mpp_available() &&
        ds4_gpu_env_bool("DS4_CORE_ATTN_NAX") != 0) {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_attn_prefill_nax_d64");
        if (!pipeline) return 0;
        const uint32_t skip_closed = ds4_gpu_env_bool("DS4_CORE_ATTN_SKIP_CLOSED") != 0 ? 1u : 0u;
        const struct { uint32_t n_tokens, n_head, n_head_kv, n_keys, cap, pos0, has_mask; float scale; uint32_t skip_closed; } args =
            { n_tokens, n_head, n_head_kv, n_keys, cap, pos0, has_mask ? 1u : 0u, 1.0f / sqrtf((float)head_dim), skip_closed };
        const uint32_t tpt = 16u / (n_head / n_head_kv);
        @autoreleasepool {
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(k_cache) offset:ds4_gpu_tensor_offset(k_cache) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(v_cache) offset:ds4_gpu_tensor_offset(v_cache) atIndex:3];
            [enc setBuffer:has_mask ? ds4_gpu_tensor_buffer(mask) : ds4_gpu_tensor_buffer(q)
                    offset:has_mask ? ds4_gpu_tensor_offset(mask) : ds4_gpu_tensor_offset(q) atIndex:4];
            [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_head_kv, (n_tokens + tpt - 1u) / tpt, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            return ds4_gpu_finish_command_buffer(cb, owned, "core prefill attention, tensor units");
        }
    }
    @autoreleasepool {
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> kbuf = ds4_gpu_tensor_buffer(k_cache);
        id<MTLBuffer> vbuf = ds4_gpu_tensor_buffer(v_cache);
        id<MTLBuffer> hbuf = ds4_gpu_tensor_buffer(heads);
        id<MTLBuffer> mbuf = has_mask ? ds4_gpu_tensor_buffer(mask) : qbuf;
        const NSUInteger moff = has_mask ? ds4_gpu_tensor_offset(mask) : ds4_gpu_tensor_offset(q);
        const uint32_t ncpsg = vec ? 32u : 64u;
        const uint32_t nqptg = vec ? 1u : 8u;
        const uint32_t nsg = 4u;
        const bool has_kvpad = (n_keys % ncpsg) != 0;
        const NSUInteger nblk0 = ((NSUInteger)n_keys + ncpsg - 1u) / ncpsg;
        const NSUInteger nblk1 = ((NSUInteger)n_tokens + nqptg - 1u) / nqptg;
        const NSUInteger pad_bytes = has_kvpad
            ? (NSUInteger)ncpsg * ((NSUInteger)n_head_kv * 2u * row_f16 + (NSUInteger)n_tokens * sizeof(uint16_t))
            : 16u;
        const NSUInteger blk_bytes = ds4_gpu_align_up_ns(nblk0 * nblk1, 32u);
        if (!ds4_gpu_ensure_scratch_buffer(&g_core_hm_fa_pad_buffer, &g_core_hm_fa_pad_bytes, pad_bytes, "ds4_core_hm_flash_attn_pad") ||
            !ds4_gpu_ensure_scratch_buffer(&g_core_hm_fa_blk_buffer, &g_core_hm_fa_blk_bytes, blk_bytes, "ds4_core_hm_flash_attn_blk")) {
            return 0;
        }
        id<MTLComputePipelineState> pad_pipeline = nil;
        if (has_kvpad) {
            pad_pipeline = ds4_gpu_get_flash_attn_pad_pipeline(has_mask, (int32_t)ncpsg);
            if (!pad_pipeline) return 0;
        }
        id<MTLComputePipelineState> attn_pipeline = vec
            ? ds4_gpu_get_flash_attn_vec_pipeline(vec_name, has_mask, false, false, false, has_kvpad, false,
                                                  (int32_t)head_dim, (int32_t)head_dim, (int32_t)nsg, 1)
            : ds4_gpu_get_flash_attn_pipeline(nonvec_name, has_mask, false, false, false, has_kvpad,
                                              (n_tokens % nqptg) != 0, !has_mask, false,
                                              (int32_t)head_dim, (int32_t)head_dim, (int32_t)nsg, 1);
        id<MTLComputePipelineState> blk_pipeline = nil;
        if (has_mask && !vec) {
            blk_pipeline = ds4_gpu_get_flash_attn_blk_pipeline((int32_t)nqptg, (int32_t)ncpsg);
            if (!blk_pipeline) return 0;
        }
        if (!attn_pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (has_kvpad) {
            ds4_gpu_flash_attn_pad_args pad_args = {
                .ne11 = (int32_t)n_keys,
                .ne_12_2 = (int32_t)n_head_kv,
                .ne_12_3 = 1,
                .nb11 = row_f16,
                .nb12 = (uint64_t)cap * row_f16,
                .nb13 = (uint64_t)n_head_kv * cap * row_f16,
                .nb21 = row_f16,
                .nb22 = (uint64_t)cap * row_f16,
                .nb23 = (uint64_t)n_head_kv * cap * row_f16,
                .ne31 = (int32_t)n_tokens,
                .ne32 = 1,
                .ne33 = 1,
                .nb31 = mask_row,
                .nb32 = mask_bytes,
                .nb33 = mask_bytes,
            };
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pad_pipeline];
            [enc setBytes:&pad_args length:sizeof(pad_args) atIndex:0];
            [enc setBuffer:kbuf offset:ds4_gpu_tensor_offset(k_cache) atIndex:1];
            [enc setBuffer:vbuf offset:ds4_gpu_tensor_offset(v_cache) atIndex:2];
            [enc setBuffer:mbuf offset:moff atIndex:3];
            [enc setBuffer:g_core_hm_fa_pad_buffer offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ncpsg, n_head_kv, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }

        if (blk_pipeline) {
            ds4_gpu_flash_attn_blk_args blk_args = {
                .ne01 = (int32_t)n_tokens,
                .ne30 = (int32_t)n_keys,
                .ne31 = (int32_t)n_tokens,
                .ne32 = 1,
                .ne33 = 1,
                .nb31 = mask_row,
                .nb32 = mask_bytes,
                .nb33 = mask_bytes,
            };
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:blk_pipeline];
            [enc setBytes:&blk_args length:sizeof(blk_args) atIndex:0];
            [enc setBuffer:mbuf offset:moff atIndex:1];
            [enc setBuffer:g_core_hm_fa_blk_buffer offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(nblk0, nblk1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }

        ds4_gpu_flash_attn_vec_args args = {
            .ne01 = (int32_t)n_tokens,
            .ne02 = (int32_t)n_head,
            .ne03 = 1,
            .nb01 = (uint64_t)n_head * row_f32,
            .nb02 = row_f32,
            .nb03 = (uint64_t)n_tokens * n_head * row_f32,
            .ne11 = (int32_t)n_keys,
            .ne_12_2 = (int32_t)n_head_kv,
            .ne_12_3 = 1,
            .ns10 = (int32_t)head_dim,
            .nb11 = row_f16,
            .nb12 = (uint64_t)cap * row_f16,
            .nb13 = (uint64_t)n_head_kv * cap * row_f16,
            .ns20 = (int32_t)head_dim,
            .nb21 = row_f16,
            .nb22 = (uint64_t)cap * row_f16,
            .nb23 = (uint64_t)n_head_kv * cap * row_f16,
            .ne31 = (int32_t)n_tokens,
            .ne32 = 1,
            .ne33 = 1,
            .nb31 = mask_row,
            .nb32 = mask_bytes,
            .nb33 = mask_bytes,
            .ne1 = (int32_t)n_head,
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

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:attn_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:kbuf offset:ds4_gpu_tensor_offset(k_cache) atIndex:2];
        [enc setBuffer:vbuf offset:ds4_gpu_tensor_offset(v_cache) atIndex:3];
        [enc setBuffer:mbuf offset:moff atIndex:4];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:5];
        [enc setBuffer:g_core_hm_fa_pad_buffer offset:0 atIndex:6];
        if (vec) {
            const NSUInteger shared_elems = (ds4_gpu_align_up_ns(head_dim, 128u) + 4u * ncpsg +
                                             2u * ds4_gpu_align_up_ns(head_dim, 128u)) * nsg;
            const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * sizeof(uint16_t), 16u);
            [enc setBuffer:hbuf offset:ds4_gpu_tensor_offset(heads) atIndex:7];
            [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(n_tokens, n_head, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        } else {
            const NSUInteger padded_v = ds4_gpu_align_up_ns(head_dim, 64u);
            const NSUInteger shared_elems = (NSUInteger)nqptg *
                ((NSUInteger)head_dim + 2u * padded_v + 2u * (2u * (NSUInteger)ncpsg));
            const NSUInteger shared_bytes = ds4_gpu_align_up_ns(shared_elems * sizeof(uint16_t), 16u);
            [enc setBuffer:g_core_hm_fa_blk_buffer offset:0 atIndex:7];
            [enc setBuffer:hbuf offset:ds4_gpu_tensor_offset(heads) atIndex:8];
            [enc setBuffer:g_core_hm_fa_pad_buffer offset:0 atIndex:9];
            [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(nblk1, n_head, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "core attention, head-major caches");
    }
}

int ds4_gpu_core_attention_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *mask,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_keys, uint32_t cap,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim) {
    return core_attention_head_major(heads, q, k_cache, v_cache, mask, n_tokens, pos0, n_keys, cap, n_head, n_head_kv,
                                     head_dim, false);
}

int ds4_gpu_core_attention_decode_rows_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *mask,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_keys, uint32_t cap,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim) {
    return core_attention_head_major(heads, q, k_cache, v_cache, mask, n_tokens, pos0, n_keys, cap, n_head, n_head_kv,
                                     head_dim, true);
}

static uint32_t ds4_gpu_core_attention_full_max_cache_len(void) {
    return 7680u;
}

typedef struct {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_len;
    uint32_t cache_cap;
    uint32_t n_head;
    uint32_t qk_dim;
    uint32_t value_dim;
    uint32_t pad0;
    uint32_t cache_f16;
    uint32_t pad1;
    uint32_t pad2;
    float    scale;
} ds4_gpu_core_attention_full_args;

int ds4_gpu_core_attention_full_tensor(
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
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !key_cache || !value_cache ||
        n_tokens == 0 || cache_len == 0 || cache_cap == 0 ||
        n_head == 0 || qk_dim == 0 || value_dim == 0 ||
        (qk_dim & 3u) != 0 ||
        cache_len > cache_cap ||
        pos0 > cache_len || n_tokens > cache_len - pos0 ||
        cache_len > ds4_gpu_core_attention_full_max_cache_len()) {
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
            fprintf(stderr, "ds4: Metal full attention received undersized buffers\n");
            return 0;
        }

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_hot_pipeline(g_core_attention_full_pipeline,
                                 "kernel_core_attention_full");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const uint32_t full_attn_mode = 2u;
        ds4_gpu_core_attention_full_args args = {
            .pos0 = pos0,
            .n_tokens = n_tokens,
            .cache_len = cache_len,
            .cache_cap = cache_cap,
            .n_head = n_head,
            .qk_dim = qk_dim,
            .value_dim = value_dim,
            .pad0 = full_attn_mode,
            .cache_f16 = cache_f16 ? 1u : 0u,
            .pad1 = 0u,
            .pad2 = 0u,
            .scale = 1.0f / sqrtf((float)qk_dim),
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:keybuf offset:ds4_gpu_tensor_offset(key_cache) atIndex:2];
        [enc setBuffer:valbuf offset:ds4_gpu_tensor_offset(value_cache) atIndex:3];
        [enc setBuffer:headsbuf offset:ds4_gpu_tensor_offset(heads) atIndex:4];
        [enc setThreadgroupMemoryLength:ds4_gpu_align_up_ns(
                (256u + (NSUInteger)cache_len) * sizeof(float), 16u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens, (NSUInteger)n_head, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "full attention")) return 0;
    }

    return 1;
}

static int ds4_core_attention_dispatch(int which, const void *args, size_t args_len, const ds4_core_bind *binds,
                                       int n_binds, MTLSize grid, MTLSize tg) {
    return ds4_core_dispatch_pipe(ds4_core_attention_pipeline(which), g_core_attn_lazy_names[which], args, args_len,
                                  binds, n_binds, grid, tg);
}

int ds4_gpu_core_attn_prep_tensor(
        ds4_gpu_tensor *q_out, ds4_gpu_tensor *gate_out, ds4_gpu_tensor *k_cache, ds4_gpu_tensor *v_cache,
        ds4_gpu_tensor *iq_out, ds4_gpu_tensor *ik_cache,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kproj, const ds4_gpu_tensor *vproj,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *ik, const ds4_gpu_tensor *pos3,
        const void *model_map, uint64_t model_size,
        uint64_t g_q_offset, uint64_t g_k_offset, uint64_t g_iq_offset,
        uint32_t n_tokens, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rot,
        uint32_t n_idx_head, uint32_t idx_dim, uint32_t pos0, uint32_t cache_cap,
        float rope_base, float eps, const float *rope_freq, float rope_mscale) {
    struct {
        uint32_t n_tokens, n_head, n_head_kv, head_dim, n_rot, n_idx_head, idx_dim, pos0, cache_cap;
        float rope_base, eps; uint32_t pad0; float rope_mscale; float rope_freq[32];
    } args = { n_tokens, n_head, n_head_kv, head_dim, n_rot, n_idx_head, idx_dim, pos0, cache_cap,
               rope_base, eps, 0, rope_mscale, { 0 } };
    if (!rope_freq || (!g_initialized && !ds4_gpu_init())) return 0;
    memcpy(args.rope_freq, rope_freq, sizeof(args.rope_freq));
    const uint64_t q_bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
    const uint64_t kv_bytes = (uint64_t)n_tokens * n_head_kv * head_dim * sizeof(float);
    const uint64_t iq_bytes = (uint64_t)n_tokens * n_idx_head * idx_dim * sizeof(float);
    const uint64_t cache_bytes = (uint64_t)cache_cap * n_head_kv * head_dim * 2u;
    ds4_core_bind b[15];
    if (n_tokens == 0 || head_dim < 32 || head_dim > 256 || (head_dim % 32) != 0 ||
        idx_dim < 32 || idx_dim > 128 || (idx_dim % 32) != 0 || n_rot > 64 || (n_rot % 2) != 0 ||
        n_rot > idx_dim || (uint64_t)pos0 + n_tokens > cache_cap || n_head_kv == 0 || (n_head % n_head_kv) != 0 ||
        !ds4_core_bind_tensor(&b[0], qg, 2u * q_bytes, "attn q/gate projection") ||
        !ds4_core_bind_tensor(&b[1], kproj, kv_bytes, "attn k projection") ||
        !ds4_core_bind_tensor(&b[2], vproj, kv_bytes, "attn v projection") ||
        !ds4_core_bind_tensor(&b[3], iq, iq_bytes, "indexer q projection") ||
        !ds4_core_bind_tensor(&b[4], ik, (uint64_t)n_tokens * idx_dim * sizeof(float), "indexer k projection") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, g_q_offset, (uint64_t)head_dim * sizeof(float),
                           "attn q_norm") ||
        !ds4_core_bind_weight(&b[6], model_map, model_size, g_k_offset, (uint64_t)head_dim * sizeof(float),
                           "attn k_norm") ||
        !ds4_core_bind_weight(&b[7], model_map, model_size, g_iq_offset, (uint64_t)idx_dim * sizeof(float),
                           "indexer q_norm") ||
        !ds4_core_bind_tensor(&b[8], q_out, q_bytes, "attn q") ||
        !ds4_core_bind_tensor(&b[9], gate_out, q_bytes, "attn gate") ||
        !ds4_core_bind_tensor(&b[10], k_cache, cache_bytes, "k cache") ||
        !ds4_core_bind_tensor(&b[11], v_cache, cache_bytes, "v cache") ||
        !ds4_core_bind_tensor(&b[12], iq_out, iq_bytes, "indexer q") ||
        !ds4_core_bind_tensor(&b[13], ik_cache, (uint64_t)cache_cap * idx_dim * sizeof(float), "indexer k cache") ||
        !ds4_core_bind_tensor(&b[14], pos3, (uint64_t)cache_cap * 16u, "rope positions")) {
        return 0;
    }
    return ds4_core_attention_dispatch(CORE_ATTN_P_ATTN_PREP, &args, sizeof(args), b, 15,
                                       MTLSizeMake(n_head + n_head_kv + n_idx_head + 1u, n_tokens, 1),
                                       MTLSizeMake(32, 1, 1));
}

#define CORE_GQA_ATTN_NSG 4
#define CORE_GQA_ATTN_NSG_6X2 6
#define CORE_GQA_ATTN_MAX_SPLITS 128

static bool core_gqa_attn_use_6x2(void) {
    const int disable = ds4_gpu_env_bool("DS4_METAL_DISABLE_GQA_TILE_6X2");
    if (disable > 0) return false;
    if (disable == 0) return true;
    return ds4_gpu_device_is_m5_apple_silicon();
}

static bool core_gqa_attn_use_merge_max16(void) {
    return ds4_gpu_env_bool("DS4_METAL_DISABLE_GQA_MERGE_MAX16") <= 0;
}

static uint32_t core_gqa_attn_split_keys(void) {
    const char *env = getenv("DS4_QWEN4_ATTN_SPLIT_KEYS");
    const int v = env ? atoi(env) : 0;
    return v > 0 ? (uint32_t)v : 32u;
}

uint64_t ds4_gpu_core_gqa_attn_part_floats(uint32_t n_tokens, uint32_t n_head, uint32_t head_dim) {
    return (uint64_t)n_tokens * n_head * CORE_GQA_ATTN_MAX_SPLITS * (2u + head_dim);
}

static inline bool core_gqa_same_splits(uint32_t pos0, uint32_t n_tokens, uint32_t split_keys, uint32_t max_splits) {
    if (n_tokens <= 1u) return true;
    const uint32_t k0 = pos0 + 1u;
    const uint32_t k1 = pos0 + n_tokens;
    uint32_t s0 = (k0 + split_keys - 1u) / split_keys;
    if (s0 < 1u) s0 = 1u;
    if (s0 > max_splits) s0 = max_splits;
    uint32_t s1 = (k1 + split_keys - 1u) / split_keys;
    if (s1 < 1u) s1 = 1u;
    if (s1 > max_splits) s1 = max_splits;
    return s0 == s1 && ((k0 + s0 - 1u) / s0) == ((k1 + s1 - 1u) / s1);
}

int ds4_gpu_core_gqa_attn_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *sel_tokens, const ds4_gpu_tensor *n_sel, ds4_gpu_tensor *part,
        uint32_t n_tokens, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t pos0, bool use_sel, uint32_t sel_stride, float scale, uint32_t kv_window0,
        uint32_t kv_window_stride) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t gqa_group = n_head_kv ? n_head / n_head_kv : 0u;
    const uint32_t n_keys = use_sel ? sel_stride : pos0 + n_tokens;
    const bool use_shared_kv = !use_sel && head_dim == 256u && n_keys >= 512u &&
        n_tokens >= 1u && n_tokens <= 8u &&
        (gqa_group == 8u || gqa_group == 12u || gqa_group == 16u) &&
        getenv("DS4_METAL_DISABLE_GQA_SHARED_KV") == NULL;
    const bool sel_nax_ok =
        use_sel && !g_quality_mode && ds4_gpu_mpp_available() &&
        head_dim == 256u && gqa_group <= 16u && n_tokens >= 1u && n_tokens <= 8u &&
        n_keys >= 1024u && getenv("DS4_METAL_DISABLE_GQA_SEL_NAX") == NULL;
    const uint32_t split_keys = sel_nax_ok
        ? (uint32_t)ds4_gpu_env_u64("DS4_GQA_SEL_NAX_SPLIT_KEYS", 128u, 32u, 256u)
        : core_gqa_attn_split_keys();
    uint32_t n_splits = 1;
    if (part) {
        n_splits = (n_keys + split_keys - 1) / split_keys;
        if (n_splits < 1) n_splits = 1;
        if (n_splits > CORE_GQA_ATTN_MAX_SPLITS) n_splits = CORE_GQA_ATTN_MAX_SPLITS;
    }
    const uint32_t keys_per_split = split_keys;
    const uint32_t kv_stride = kv_window_stride > n_head_kv ? kv_window_stride : 0u;
    const uint32_t kv0 = kv_stride ? kv_window0 : 0u;
    if (kv_stride && kv0 + n_head_kv > kv_stride) return 0;
    struct { uint32_t n_tokens, n_head, n_head_kv, head_dim, pos0, use_sel, sel_stride; float scale;
             uint32_t n_splits, keys_per_split, kv0, kv_stride; } args =
        { n_tokens, n_head, n_head_kv, head_dim, pos0, use_sel ? 1u : 0u, sel_stride, scale,
          n_splits, keys_per_split, kv0, kv_stride };
    const uint64_t q_bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
    const uint64_t cache_bytes = (uint64_t)(pos0 + n_tokens) * (kv_stride ? kv_stride : n_head_kv) *
                                 head_dim * 2u;
    const uint64_t part_bytes = (uint64_t)n_tokens * n_head * n_splits * (2u + head_dim) * sizeof(float);
    ds4_core_bind b[8];
    if (n_tokens == 0 || n_head_kv == 0 || (n_head % n_head_kv) != 0 ||
        n_head / n_head_kv > (head_dim == 256u ? 32u : 12u) ||
        (head_dim != 32 && head_dim != 128 && head_dim != 256) ||
        !ds4_core_bind_tensor(&b[0], q, q_bytes, "attn q") ||
        !ds4_core_bind_tensor(&b[1], gate, q_bytes, "attn gate") ||
        !ds4_core_bind_tensor(&b[2], k_cache, cache_bytes, "k cache") ||
        !ds4_core_bind_tensor(&b[3], v_cache, cache_bytes, "v cache") ||
        !ds4_core_bind_tensor(&b[6], out, q_bytes, "attn out")) {
        return 0;
    }
    if (use_sel) {
        if (!ds4_core_bind_tensor(&b[4], sel_tokens, (uint64_t)n_tokens * sel_stride * sizeof(int32_t),
                               "selected tokens") ||
            !ds4_core_bind_tensor(&b[5], n_sel, (uint64_t)n_tokens * sizeof(uint32_t), "selected counts")) {
            return 0;
        }
    } else {
        b[4] = b[0];
        b[5] = b[0];
    }
    if (n_splits > 1) {
        if (!ds4_core_bind_tensor(&b[7], part, part_bytes, "attn partials")) return 0;
    } else {
        b[7] = b[6];
    }
    if (n_splits == 1 && n_tokens > 8u && head_dim == 256u && n_head / n_head_kv <= 16u &&
        getenv("DS4_QWEN4_NO_ATTN_MM") == NULL) {
        return ds4_core_attention_dispatch(ds4_gpu_mpp_available() ? CORE_ATTN_P_GQA_T1 : CORE_ATTN_P_GQA_MM, &args,
                                           sizeof(args), b, 7, MTLSizeMake(n_head_kv, n_tokens, 1),
                                           MTLSizeMake(128, 1, 1));
    }
    const int km = head_dim == 256u ? CORE_ATTN_P_GQA_MERGE_NPT8 :
                   head_dim == 128u ? CORE_ATTN_P_GQA_MERGE_NPT4 : CORE_ATTN_P_GQA_MERGE_NPT1;
    const bool nax_decode_ok =
        use_shared_kv && ds4_gpu_mpp_available() && n_keys >= 4096u &&
        core_gqa_same_splits(pos0, n_tokens, keys_per_split, n_splits) &&
        getenv("DS4_METAL_DISABLE_GQA_DECODE_NAX") == NULL;
    if (nax_decode_ok) {
        const uint32_t nt = n_tokens == 1u ? 1u : 4u;
        const uint32_t t_blocks = (n_tokens + nt - 1u) / nt;
        const int knax = nt == 1u ? CORE_ATTN_P_GQA_DECODE_NAX_M16 : CORE_ATTN_P_GQA_DECODE_NAX_M64_HQ;
        const uint32_t nsg_nax = nt == 1u ? 4u : 8u;
        if (nt > 1u) {
            const uint64_t qh_bytes = (uint64_t)t_blocks * n_head_kv * 64u * 256u * sizeof(uint16_t);
            if (!ds4_gpu_ensure_scratch_buffer(&g_core_gqa_q_half, &g_core_gqa_q_half_bytes,
                                               (NSUInteger)qh_bytes, "gqa q half")) {
                return 0;
            }
            ds4_core_bind pb[2] = { b[0], { g_core_gqa_q_half, 0u } };
            if (!ds4_core_attention_dispatch(CORE_ATTN_P_GQA_PACK_Q_HALF, &args, sizeof(args), pb, 2,
                                             MTLSizeMake(1, 64, t_blocks * n_head_kv),
                                             MTLSizeMake(64, 1, 1))) {
                return 0;
            }
            b[4].buf = g_core_gqa_q_half;
            b[4].off = 0u;
        }
        if (!ds4_core_attention_dispatch(knax, &args, sizeof(args), b, 8,
                                         MTLSizeMake(n_splits, n_head_kv, t_blocks),
                                         MTLSizeMake(32u * nsg_nax, 1, 1))) {
            return 0;
        }
    } else if (sel_nax_ok) {
        if (!ds4_core_attention_dispatch(CORE_ATTN_P_GQA_DECODE_SEL_NAX, &args, sizeof(args), b, 8,
                                         MTLSizeMake(n_splits, n_head_kv, n_tokens),
                                         MTLSizeMake(128, 1, 1))) {
            return 0;
        }
    } else if (use_shared_kv) {
        const uint32_t nt = n_tokens >= 2u ? 2u : 1u;
        const uint32_t nsg_tg = gqa_group;
        const uint32_t qgroups = (gqa_group + nsg_tg - 1u) / nsg_tg;
        const uint32_t t_blocks = (n_tokens + nt - 1u) / nt;
        const int kmt = nt == 2u ? CORE_ATTN_P_GQA_DECODE_MTOK2 : CORE_ATTN_P_GQA_DECODE_MTOK1;
        if (!ds4_core_attention_dispatch(kmt, &args, sizeof(args), b, 8,
                                         MTLSizeMake(n_splits, n_head_kv * qgroups, t_blocks),
                                         MTLSizeMake(32u * nsg_tg, 1, 1))) {
            return 0;
        }
    } else {
        int kd = head_dim == 256u ? CORE_ATTN_P_GQA_DECODE_NPT8 :
                 head_dim == 128u ? CORE_ATTN_P_GQA_DECODE_NPT4 : CORE_ATTN_P_GQA_DECODE_NPT1;
        uint32_t query_groups = 1u;
        uint32_t decode_nsg = CORE_GQA_ATTN_NSG;
        if (head_dim == 256u && !kv_stride && n_tokens <= 8u && (gqa_group == 12u || gqa_group == 16u)) {
            const uint32_t default_heads = gqa_group == 16u ? 4u : (core_moe_m5_ultra_tuning() ? 4u : 12u);
            const uint32_t heads = (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_ATTN_QUERY_GROUP", default_heads, 0u, gqa_group);
            if (heads == 4u && (gqa_group % 4u) == 0u) {
                query_groups = gqa_group / 4u;
                kd = CORE_ATTN_P_GQA_DECODE_NPT8_QH4;
            } else if (heads == 6u && (gqa_group % 6u) == 0u) {
                query_groups = gqa_group / 6u;
                kd = CORE_ATTN_P_GQA_DECODE_NPT8_QH6;
            }
        }
        if (query_groups == 1u && core_gqa_attn_use_6x2() && gqa_group <= 12u) {
            kd = head_dim == 256u ? CORE_ATTN_P_GQA_DECODE_6X2_NPT8 :
                 head_dim == 128u ? CORE_ATTN_P_GQA_DECODE_6X2_NPT4 : CORE_ATTN_P_GQA_DECODE_6X2_NPT1;
            decode_nsg = CORE_GQA_ATTN_NSG_6X2;
        }
        if (query_groups == 1u && head_dim == 256u && gqa_group > 12u) {
            kd = gqa_group <= 16u ? CORE_ATTN_P_GQA_DECODE_NPT8_G16 : CORE_ATTN_P_GQA_DECODE_NPT8_G32;
            decode_nsg = CORE_GQA_ATTN_NSG;
        }
        if (!ds4_core_attention_dispatch(kd, &args, sizeof(args), b, 8,
                                         MTLSizeMake(n_splits, n_head_kv * query_groups, n_tokens),
                                         MTLSizeMake(32 * decode_nsg, 1, 1))) {
            return 0;
        }
    }
    if (n_splits == 1) return 1;
    ds4_core_bind mb[3] = { b[7], b[1], b[6] };
    const int wide_override = ds4_gpu_env_bool("DS4_QWEN4_ATTN_MERGE_WIDE");
    const bool wide = head_dim >= 128u &&
        (wide_override >= 0 ? wide_override != 0 : ds4_gpu_device_is_m5_apple_silicon());
    if (wide) {
        const bool max16 = core_gqa_attn_use_merge_max16();
        const int kw = max16
            ? (head_dim == 256u ? CORE_ATTN_P_GQA_MERGE_WIDE_MAX16_NPT8 : CORE_ATTN_P_GQA_MERGE_WIDE_MAX16_NPT4)
            : (head_dim == 256u ? CORE_ATTN_P_GQA_MERGE_WIDE_NPT8 : CORE_ATTN_P_GQA_MERGE_WIDE_NPT4);
        return ds4_core_attention_dispatch(kw, &args, sizeof(args), mb, 3, MTLSizeMake(n_head, n_tokens, 1),
                                           MTLSizeMake(head_dim, 1, 1));
    }
    return ds4_core_attention_dispatch(km, &args, sizeof(args), mb, 3, MTLSizeMake(n_head, n_tokens, 1),
                                       MTLSizeMake(32, 1, 1));
}

static bool ds4_core_head_rowdot_weight_row_bytes(uint32_t weight_type, uint32_t n_in, uint64_t *row_bytes) {
    if (!n_in) return false;
    switch (weight_type) {
        case DS4_METAL_TENSOR_F16:
        case DS4_METAL_TENSOR_BF16:
            *row_bytes = (uint64_t)n_in * sizeof(uint16_t);
            return true;
        case DS4_METAL_TENSOR_F32:
            *row_bytes = (uint64_t)n_in * sizeof(float);
            return true;
        case DS4_METAL_TENSOR_Q8_0:
        case DS4_METAL_TENSOR_Q4_0:
        case DS4_METAL_TENSOR_Q4_K:
        case DS4_METAL_TENSOR_Q5_K:
        case DS4_METAL_TENSOR_Q6_K:
            return ds4_gpu_quant_row_bytes(weight_type, n_in, row_bytes);
        default:
            return false;
    }
}

int ds4_gpu_core_head_rowdot_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                         const void *model_map, uint64_t model_size,
                                         uint64_t weight_offset, uint32_t weight_type,
                                         uint32_t n_head, uint32_t n_head_total, uint32_t head0,
                                         uint32_t n_in, uint32_t x_stride, uint32_t n_out,
                                         uint32_t rows) {
    if (!out || !x || !model_map || !rows || !n_head || !n_out || x_stride < n_in ||
        head0 > n_head_total || n_head > n_head_total - head0 ||
        ds4_gpu_tensor_offset(x) % sizeof(float) || ds4_gpu_tensor_offset(out) % sizeof(float)) return 0;
    const bool sg = weight_type == DS4_METAL_TENSOR_Q8_0 && (n_in % 32u) == 0;
    if (!sg && n_out > UINT32_MAX - 255u) return 0;
    uint64_t row_bytes = 0;
    if (!ds4_core_head_rowdot_weight_row_bytes(weight_type, n_in, &row_bytes) || row_bytes > UINT32_MAX) return 0;
    ds4_core_head_layout layout;
    if (!ds4_core_head_layout_make(&layout, out, x, model_size, weight_offset, row_bytes,
                                   n_head_total, x_stride, n_out, rows)) {
        fprintf(stderr, "ds4: Metal head row dot received undersized buffers\n");
        return 0;
    }
    if (layout.x_row > UINT32_MAX || layout.out_row > UINT32_MAX ||
        (!g_initialized && !ds4_gpu_init())) return 0;
    @autoreleasepool {
        uint64_t inner = 0;
        id<MTLBuffer> weight = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, layout.weight_bytes,
                                                       &inner);
        const uint32_t weight_alignment = weight_type == DS4_METAL_TENSOR_F32 ? sizeof(float) : sizeof(uint16_t);
        if (!weight || inner % weight_alignment) return 0;
        const struct {
            uint32_t n_head, kv_lora_dim, qk_nope, qk_dim, row_bytes, weight_type, q_row_floats, out_row_floats;
        } args = {
            n_head, n_out, n_in, x_stride, (uint32_t)row_bytes, weight_type,
            (uint32_t)layout.x_row, (uint32_t)layout.out_row,
        };
        const int reuse_env = ds4_gpu_env_bool("DS4_CORE_HEAD_ROWDOT_ROWS");
        const bool reuse_rows = sg && rows >= 2u && (reuse_env < 0 || reuse_env != 0);
        const uint32_t full = reuse_rows ? rows / 8u : 0u;
        const uint32_t rem = reuse_rows ? rows % 8u : 0u;
        id<MTLComputePipelineState> p8 = nil, pr = nil, pipeline = nil;
        if (reuse_rows) {
            if (full) {
                p8 = ds4_gpu_get_pipeline("kernel_core_head_rowdot_sg_q8_0_t8");
                if (!p8) return 0;
            }
            if (rem) {
                char fn[48];
                if (rem >= 2u) snprintf(fn, sizeof(fn), "kernel_core_head_rowdot_sg_q8_0_t%u", rem);
                else snprintf(fn, sizeof(fn), "kernel_core_head_rowdot_sg_q8_0");
                pr = ds4_gpu_get_pipeline(fn);
                if (!pr) return 0;
            }
        } else {
            pipeline = ds4_gpu_get_pipeline(sg ? "kernel_core_head_rowdot_sg_q8_0" : "kernel_core_head_rowdot_rows");
            if (!pipeline) return 0;
        }
        const NSUInteger woff = (NSUInteger)(inner + (uint64_t)head0 * layout.head_bytes);
        const NSUInteger xoff0 = ds4_gpu_tensor_offset(x) + (NSUInteger)head0 * x_stride * sizeof(float);
        const NSUInteger ooff0 = ds4_gpu_tensor_offset(out) + (NSUInteger)head0 * n_out * sizeof(float);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        if (reuse_rows) {
            if (full) {
                [enc setComputePipelineState:p8];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:weight offset:woff atIndex:1];
                [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:xoff0 atIndex:2];
                [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ooff0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_head, ((uint64_t)n_out + 7u) / 8u, full)
                     threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            if (rem) {
                const uint64_t done = (uint64_t)full * 8u;
                [enc setComputePipelineState:pr];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:weight offset:woff atIndex:1];
                [enc setBuffer:ds4_gpu_tensor_buffer(x)
                        offset:xoff0 + (NSUInteger)(done * layout.x_row * sizeof(float)) atIndex:2];
                [enc setBuffer:ds4_gpu_tensor_buffer(out)
                        offset:ooff0 + (NSUInteger)(done * layout.out_row * sizeof(float)) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_head, ((uint64_t)n_out + 7u) / 8u, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
        } else {
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:weight offset:woff atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:xoff0 atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ooff0 atIndex:3];
            if (sg)
                [enc dispatchThreadgroups:MTLSizeMake(n_head, ((uint64_t)n_out + 7u) / 8u, rows)
                     threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            else
                [enc dispatchThreadgroups:MTLSizeMake(rows, n_head, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "head row dot");
    }
}
