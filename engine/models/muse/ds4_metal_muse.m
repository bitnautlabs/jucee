int ds4_gpu_muse_logit_softcap_tensor(ds4_gpu_tensor *x, uint64_t n, float scale, float cap) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n == 0 || n > UINT32_MAX || !(cap > 0.0f) || !x || !ds4_gpu_tensor_buffer(x) ||
        ds4_gpu_tensor_bytes(x) < n * sizeof(float)) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_muse_logit_softcap");
        if (!pipeline) return 0;
        const struct { uint32_t n; float scale, cap; } args = { (uint32_t)n, scale, cap };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Muse logit softcap");
    }
}

typedef struct {
    uint64_t k_addr;
    uint64_t v_addr;
    uint32_t pos;
    uint32_t cap;
    uint32_t row_idx;
    uint32_t r_splits;
} ds4_metal_muse_attn_row_args;

typedef struct {
    uint32_t n_rows;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t sliding;
    float eps;
    float freq_base;
    ds4_metal_muse_attn_row_args rows[48];
} ds4_metal_muse_attn_prep_args;

typedef struct {
    uint32_t n_rows;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t sliding;
    uint32_t swa;
    uint32_t max_splits;
    float eps;
    float q_scale_log2e;
    ds4_metal_muse_attn_row_args rows[48];
} ds4_metal_muse_attn_decode_args;

/* layer: own: Muse Spark's head-dim 64 sliding-window split count */
uint32_t ds4_gpu_muse_attn_row_splits(uint32_t pos, uint32_t cap, uint32_t swa, int sliding) {
    const uint32_t total = pos + 1u;
    const uint32_t win = sliding ? (swa < cap ? swa : cap) : cap;
    const uint32_t k_len = total > win ? win : total;
    if (k_len <= 256u) return 1u;
    const uint32_t s = (k_len + 255u) / 256u;
    return s > 16u ? 16u : s;
}

/* layer: own: Muse Spark's head-dim 64 split-attention scratch sizing */
uint64_t ds4_gpu_muse_attn_part_bytes(uint32_t n_rows, uint32_t n_head, uint32_t max_splits) {
    if (max_splits <= 1u) return 0u;
    return (uint64_t)n_rows * (uint64_t)n_head * (uint64_t)max_splits * 264u;
}

/* layer: own: Muse Spark's head-dim 64 Q/K norm, sliding-only RoPE, and ring KV store across sessions */
int ds4_gpu_muse_attn_prep_rows_tensor(
        ds4_gpu_tensor *qn,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const void *model_map,
        uint64_t model_size,
        uint64_t q_norm_offset,
        uint64_t k_norm_offset,
        const ds4_muse_attn_row *rows,
        uint32_t n_rows,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        int sliding,
        float eps,
        float freq_base) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!qn || !q || !k || !v || !model_map || !rows ||
        n_rows == 0u || n_rows > 48u || head_dim != 64u ||
        n_head == 0u || n_head_kv == 0u || (n_head % n_head_kv) != 0u) return 0;
    const uint64_t norm_bytes = (uint64_t)head_dim * sizeof(float);
    if (q_norm_offset > model_size || norm_bytes > model_size - q_norm_offset ||
        k_norm_offset > model_size || norm_bytes > model_size - k_norm_offset) return 0;
    @autoreleasepool {
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> kbuf = ds4_gpu_tensor_buffer(k);
        id<MTLBuffer> vbuf = ds4_gpu_tensor_buffer(v);
        id<MTLBuffer> qnbuf = ds4_gpu_tensor_buffer(qn);
        if (!qbuf || !kbuf || !vbuf || !qnbuf) return 0;
        uint64_t qn_inner = 0u, kn_inner = 0u;
        id<MTLBuffer> qwbuf = ds4_gpu_wrap_model_range(model_map, model_size, q_norm_offset, norm_bytes, &qn_inner);
        id<MTLBuffer> kwbuf = ds4_gpu_wrap_model_range(model_map, model_size, k_norm_offset, norm_bytes, &kn_inner);
        if (!qwbuf || !kwbuf) return 0;
        ds4_metal_muse_attn_prep_args args;
        memset(&args, 0, sizeof(args));
        args.n_rows = n_rows;
        args.n_head = n_head;
        args.n_head_kv = n_head_kv;
        args.sliding = sliding ? 1u : 0u;
        args.eps = eps;
        args.freq_base = freq_base;
        id<MTLResource> res[96];
        uint32_t n_res = 0u;
        uint32_t max_row_idx = 0u;
        for (uint32_t r = 0; r < n_rows; r++) {
            const ds4_muse_attn_row *row = &rows[r];
            if (!row->k_cache || !row->v_cache || row->cap == 0u || row->pos == UINT32_MAX ||
                (!sliding && row->pos >= row->cap)) return 0;
            const uint64_t kv_bytes = (uint64_t)n_head_kv * row->cap * head_dim * sizeof(uint16_t);
            id<MTLBuffer> kcb = ds4_gpu_tensor_buffer(row->k_cache);
            id<MTLBuffer> vcb = ds4_gpu_tensor_buffer(row->v_cache);
            if (!kcb || !vcb ||
                ds4_gpu_tensor_bytes(row->k_cache) < kv_bytes ||
                ds4_gpu_tensor_bytes(row->v_cache) < kv_bytes) return 0;
            args.rows[r].k_addr = [kcb gpuAddress] + (uint64_t)ds4_gpu_tensor_offset(row->k_cache);
            args.rows[r].v_addr = [vcb gpuAddress] + (uint64_t)ds4_gpu_tensor_offset(row->v_cache);
            args.rows[r].pos = row->pos;
            args.rows[r].cap = row->cap;
            args.rows[r].row_idx = row->row_idx;
            if (row->row_idx > max_row_idx) max_row_idx = row->row_idx;
            res[n_res++] = kcb;
            res[n_res++] = vcb;
        }
        const uint64_t q_need = ((uint64_t)max_row_idx + 1u) * n_head * head_dim * sizeof(float);
        const uint64_t kv_need = ((uint64_t)max_row_idx + 1u) * n_head_kv * head_dim * sizeof(float);
        if (ds4_gpu_tensor_bytes(q) < q_need || ds4_gpu_tensor_bytes(qn) < q_need ||
            ds4_gpu_tensor_bytes(k) < kv_need || ds4_gpu_tensor_bytes(v) < kv_need) return 0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_muse_attn_prep_rows");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:kbuf offset:ds4_gpu_tensor_offset(k) atIndex:2];
        [enc setBuffer:vbuf offset:ds4_gpu_tensor_offset(v) atIndex:3];
        [enc setBuffer:qwbuf offset:(NSUInteger)qn_inner atIndex:4];
        [enc setBuffer:kwbuf offset:(NSUInteger)kn_inner atIndex:5];
        [enc setBuffer:qnbuf offset:ds4_gpu_tensor_offset(qn) atIndex:6];
        [enc useResources:res count:n_res usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(n_head + n_head_kv), (NSUInteger)n_rows, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Muse attn prep rows");
    }
}

/* layer: own: Muse Spark's head-dim 64 sliding-ring GQA decode fused with sigmoid head RMSNorm-gate across sessions */
int ds4_gpu_muse_attn_decode_rows_tensor(
        ds4_gpu_tensor *heads,
        const ds4_gpu_tensor *qn,
        const ds4_gpu_tensor *gate,
        ds4_gpu_tensor *part,
        const ds4_muse_attn_row *rows,
        uint32_t n_rows,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        uint32_t swa,
        int sliding,
        float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !qn || !gate || !rows ||
        n_rows == 0u || n_rows > 48u || head_dim != 64u ||
        n_head == 0u || n_head_kv == 0u || (n_head % n_head_kv) != 0u ||
        (sliding && swa == 0u)) return 0;
    @autoreleasepool {
        id<MTLBuffer> hbuf = ds4_gpu_tensor_buffer(heads);
        id<MTLBuffer> qnbuf = ds4_gpu_tensor_buffer(qn);
        id<MTLBuffer> gbuf = ds4_gpu_tensor_buffer(gate);
        if (!hbuf || !qnbuf || !gbuf) return 0;
        ds4_metal_muse_attn_decode_args args;
        memset(&args, 0, sizeof(args));
        args.n_rows = n_rows;
        args.n_head = n_head;
        args.n_head_kv = n_head_kv;
        args.sliding = sliding ? 1u : 0u;
        args.swa = swa;
        args.eps = eps;
        args.q_scale_log2e = (1.0f / sqrtf((float)head_dim)) * 1.4426950408889634f;
        id<MTLResource> res[96];
        uint32_t n_res = 0u;
        uint32_t max_row_idx = 0u;
        uint32_t max_splits = 1u;
        for (uint32_t r = 0; r < n_rows; r++) {
            const ds4_muse_attn_row *row = &rows[r];
            if (!row->k_cache || !row->v_cache || row->cap == 0u || row->pos == UINT32_MAX ||
                (!sliding && row->pos >= row->cap)) return 0;
            const uint64_t kv_bytes = (uint64_t)n_head_kv * row->cap * head_dim * sizeof(uint16_t);
            id<MTLBuffer> kcb = ds4_gpu_tensor_buffer(row->k_cache);
            id<MTLBuffer> vcb = ds4_gpu_tensor_buffer(row->v_cache);
            if (!kcb || !vcb ||
                ds4_gpu_tensor_bytes(row->k_cache) < kv_bytes ||
                ds4_gpu_tensor_bytes(row->v_cache) < kv_bytes) return 0;
            const uint32_t rs = ds4_gpu_muse_attn_row_splits(row->pos, row->cap, swa, sliding);
            args.rows[r].k_addr = [kcb gpuAddress] + (uint64_t)ds4_gpu_tensor_offset(row->k_cache);
            args.rows[r].v_addr = [vcb gpuAddress] + (uint64_t)ds4_gpu_tensor_offset(row->v_cache);
            args.rows[r].pos = row->pos;
            args.rows[r].cap = row->cap;
            args.rows[r].row_idx = row->row_idx;
            args.rows[r].r_splits = rs;
            if (row->row_idx > max_row_idx) max_row_idx = row->row_idx;
            if (rs > max_splits) max_splits = rs;
            res[n_res++] = kcb;
            res[n_res++] = vcb;
        }
        args.max_splits = max_splits;
        const uint64_t q_need = ((uint64_t)max_row_idx + 1u) * n_head * head_dim * sizeof(float);
        if (ds4_gpu_tensor_bytes(heads) < q_need || ds4_gpu_tensor_bytes(qn) < q_need ||
            ds4_gpu_tensor_bytes(gate) < q_need) return 0;
        const NSUInteger head_groups = (NSUInteger)((n_head + 3u) / 4u);
        if (max_splits == 1u) {
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_muse_attn_decode_rows_direct");
            if (!pipeline) return 0;
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
            if (!enc) return 0;
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:qnbuf offset:ds4_gpu_tensor_offset(qn) atIndex:1];
            [enc setBuffer:gbuf offset:ds4_gpu_tensor_offset(gate) atIndex:2];
            [enc setBuffer:hbuf offset:ds4_gpu_tensor_offset(heads) atIndex:3];
            [enc useResources:res count:n_res usage:MTLResourceUsageRead];
            [enc dispatchThreadgroups:MTLSizeMake(head_groups, (NSUInteger)n_rows, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            return ds4_gpu_finish_command_buffer(cb, owned, "Muse attn decode rows direct");
        }
        const uint64_t part_need = ds4_gpu_muse_attn_part_bytes(n_rows, n_head, max_splits);
        id<MTLBuffer> pbuf = part ? ds4_gpu_tensor_buffer(part) : nil;
        if (!pbuf || ds4_gpu_tensor_bytes(part) < part_need) return 0;
        const uint64_t part_o_bytes = (uint64_t)n_rows * (uint64_t)n_head * (uint64_t)max_splits * 256u;
        const NSUInteger p_off = ds4_gpu_tensor_offset(part);
        id<MTLComputePipelineState> p_split = ds4_gpu_get_pipeline("kernel_muse_attn_decode_rows_split");
        id<MTLComputePipelineState> p_merge = ds4_gpu_get_pipeline("kernel_muse_attn_decode_rows_merge");
        if (!p_split || !p_merge) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:p_split];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qnbuf offset:ds4_gpu_tensor_offset(qn) atIndex:1];
        [enc setBuffer:gbuf offset:ds4_gpu_tensor_offset(gate) atIndex:2];
        [enc setBuffer:hbuf offset:ds4_gpu_tensor_offset(heads) atIndex:3];
        [enc setBuffer:pbuf offset:p_off atIndex:4];
        [enc setBuffer:pbuf offset:p_off + (NSUInteger)part_o_bytes atIndex:5];
        [enc useResources:res count:n_res usage:MTLResourceUsageRead];
        [enc dispatchThreadgroups:MTLSizeMake(head_groups, (NSUInteger)max_splits, (NSUInteger)n_rows)
             threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        if ([enc dispatchType] == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc setComputePipelineState:p_merge];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:pbuf offset:p_off atIndex:1];
        [enc setBuffer:pbuf offset:p_off + (NSUInteger)part_o_bytes atIndex:2];
        [enc setBuffer:gbuf offset:ds4_gpu_tensor_offset(gate) atIndex:3];
        [enc setBuffer:hbuf offset:ds4_gpu_tensor_offset(heads) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(head_groups, (NSUInteger)n_rows, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Muse attn decode rows split");
    }
}

/* layer: own: Muse Spark's fused head-dim 64 Q/K RMSNorm, sliding RoPE, and F16 KV cache store */
int ds4_gpu_muse_qk_norm_rope_kv_tensor(
        ds4_gpu_tensor *qn,
        ds4_gpu_tensor *kn_opt,
        ds4_gpu_tensor *k_cache,
        ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const void *model_map,
        uint64_t model_size,
        uint64_t q_norm_offset,
        uint64_t k_norm_offset,
        uint32_t n_tokens,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        uint32_t cap,
        uint32_t pos0,
        int sliding,
        float eps,
        float freq_base) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!qn || !k_cache || !v_cache || !q || !k || !v || !model_map ||
        n_tokens == 0u || head_dim != 64u || cap == 0u ||
        n_head == 0u || n_head_kv == 0u || (n_head % n_head_kv) != 0u ||
        (sliding ? (n_tokens > cap) : (pos0 > cap || n_tokens > cap - pos0))) return 0;
    if (ds4_gpu_env_bool("DS4_MUSE_QK_PREP_FUSED") == 0) return 0;
    const uint64_t norm_bytes = (uint64_t)head_dim * sizeof(float);
    if (q_norm_offset > model_size || norm_bytes > model_size - q_norm_offset ||
        k_norm_offset > model_size || norm_bytes > model_size - k_norm_offset) return 0;
    const uint64_t q_bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
    const uint64_t kv_in_bytes = (uint64_t)n_tokens * n_head_kv * head_dim * sizeof(float);
    const uint64_t kv_cache_bytes = (uint64_t)n_head_kv * cap * head_dim * sizeof(uint16_t);
    if (ds4_gpu_tensor_bytes(q) < q_bytes || ds4_gpu_tensor_bytes(qn) < q_bytes ||
        ds4_gpu_tensor_bytes(k) < kv_in_bytes || ds4_gpu_tensor_bytes(v) < kv_in_bytes ||
        (kn_opt && ds4_gpu_tensor_bytes(kn_opt) < kv_in_bytes) ||
        ds4_gpu_tensor_bytes(k_cache) < kv_cache_bytes || ds4_gpu_tensor_bytes(v_cache) < kv_cache_bytes)
        return 0;
    @autoreleasepool {
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> kbuf = ds4_gpu_tensor_buffer(k);
        id<MTLBuffer> vbuf = ds4_gpu_tensor_buffer(v);
        id<MTLBuffer> qnbuf = ds4_gpu_tensor_buffer(qn);
        id<MTLBuffer> knbuf = kn_opt ? ds4_gpu_tensor_buffer(kn_opt) : qnbuf;
        id<MTLBuffer> kcbuf = ds4_gpu_tensor_buffer(k_cache);
        id<MTLBuffer> vcbuf = ds4_gpu_tensor_buffer(v_cache);
        if (!qbuf || !kbuf || !vbuf || !qnbuf || !knbuf || !kcbuf || !vcbuf) return 0;
        const NSUInteger knoff = kn_opt ? ds4_gpu_tensor_offset(kn_opt) : ds4_gpu_tensor_offset(qn);
        uint64_t qn_inner = 0u, kn_inner = 0u;
        id<MTLBuffer> qwbuf = ds4_gpu_wrap_model_range(model_map, model_size, q_norm_offset, norm_bytes, &qn_inner);
        id<MTLBuffer> kwbuf = ds4_gpu_wrap_model_range(model_map, model_size, k_norm_offset, norm_bytes, &kn_inner);
        if (!qwbuf || !kwbuf) return 0;
        if (((ds4_gpu_tensor_offset(q) | ds4_gpu_tensor_offset(k) | ds4_gpu_tensor_offset(v) |
              ds4_gpu_tensor_offset(qn) | knoff | ds4_gpu_tensor_offset(k_cache) |
              ds4_gpu_tensor_offset(v_cache) | (NSUInteger)qn_inner | (NSUInteger)kn_inner) & 15u) != 0u)
            return 0;
        const bool w10 = ds4_gpu_env_bool("DS4_MUSE_W10") != 0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            w10 ? "kernel_muse_qk_norm_rope_kv_w10" : "kernel_muse_qk_norm_rope_kv");
        if (!pipeline) return 0;
        const struct {
            uint32_t n_tokens, n_head, n_head_kv, cap, pos0, sliding, write_kn;
            float eps, freq_base;
        } args = {
            n_tokens, n_head, n_head_kv, cap, pos0, sliding ? 1u : 0u, kn_opt ? 1u : 0u, eps, freq_base
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:kbuf offset:ds4_gpu_tensor_offset(k) atIndex:2];
        [enc setBuffer:vbuf offset:ds4_gpu_tensor_offset(v) atIndex:3];
        [enc setBuffer:qwbuf offset:(NSUInteger)qn_inner atIndex:4];
        [enc setBuffer:kwbuf offset:(NSUInteger)kn_inner atIndex:5];
        [enc setBuffer:qnbuf offset:ds4_gpu_tensor_offset(qn) atIndex:6];
        [enc setBuffer:knbuf offset:knoff atIndex:7];
        [enc setBuffer:kcbuf offset:ds4_gpu_tensor_offset(k_cache) atIndex:8];
        [enc setBuffer:vcbuf offset:ds4_gpu_tensor_offset(v_cache) atIndex:9];
        const NSUInteger nsg = w10 && n_tokens > 8u ? 8u : 4u;
        const NSUInteger heads_per_tg = w10 ? (nsg * 2u) : 4u;
        const NSUInteger hgroups = ((NSUInteger)(n_head + n_head_kv) + heads_per_tg - 1u) / heads_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(hgroups, (NSUInteger)n_tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Muse QK norm rope KV");
    }
}

static uint32_t muse_attn_nax_causal_bucket(uint32_t pos) {
    if (ds4_gpu_device_name_contains("M5 Ultra")) {
        return pos < 16384u ? 1u : (pos < 65536u ? 2u : 3u);
    }
    return pos < 4096u ? 1u : (pos < 32768u ? 2u : (pos < 131072u ? 3u : 4u));
}

static uint32_t muse_attn_nax_causal_split_k(uint32_t pos) {
    const uint32_t b = muse_attn_nax_causal_bucket(pos);
    if (ds4_gpu_device_name_contains("M5 Ultra")) {
        return b == 1u ? 256u : (b == 2u ? 512u : 1024u);
    }
    return b == 1u ? 256u : (b == 2u ? 512u : (b == 3u ? 1024u : 2048u));
}

static uint32_t muse_attn_nax_window_split_k(uint32_t swa) {
    return swa <= 4096u ? 256u : 512u;
}

/* layer: own: Muse Spark's head-dim 64 GQA split-KV tensor-unit decode eligibility */
int ds4_gpu_muse_attn_decode_nax_ok(
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_keys,
        uint32_t cap,
        uint32_t swa,
        int sliding,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (head_dim != 64u || n_tokens == 0u || n_keys == 0u || n_keys > cap ||
        n_head == 0u || n_head_kv == 0u || (n_head % n_head_kv) != 0u) return 0;
    const uint32_t g = n_head / n_head_kv;
    if (g == 0u || (16u % g) != 0u) return 0;
    const uint32_t tpt = 16u / g;
    const uint32_t ntiles = (n_tokens + tpt - 1u) / tpt;
    if (ntiles < 1u || ntiles > 5u) return 0;
    if (!ds4_gpu_mpp_available() ||
        ds4_gpu_env_bool("DS4_CORE_ATTN_NAX") == 0 ||
        ds4_gpu_env_bool("DS4_CORE_ATTN_DECODE_NAX") == 0 ||
        ds4_gpu_env_bool("DS4_MUSE_ATTN_DECODE_NAX_GATE") == 0) return 0;
    if (sliding) {
        if (swa < 64u || getenv("DS4_CORE_ATTN_WINDOW_NAX_OFF") != NULL) return 0;
        const uint32_t split_k = muse_attn_nax_window_split_k(swa);
        if ((uint64_t)swa + split_k + n_tokens - 2u > (uint64_t)cap) return 0;
        const uint32_t raw0 = pos0 + 1u > swa ? pos0 + 1u - swa : 0u;
        const uint32_t pos_end = pos0 + n_tokens - 1u;
        const uint32_t raw1 = pos_end + 1u > swa ? pos_end + 1u - swa : 0u;
        if (raw0 / split_k != raw1 / split_k) return 0;
        const uint32_t p_first = (raw0 / split_k) * split_k;
        const uint32_t n_valid = (pos0 + n_tokens) - p_first;
        if (n_valid == 0u || n_valid > n_keys) return 0;
        return (int)(1u + (raw0 / split_k));
    }
    if ((uint64_t)pos0 + n_tokens > (uint64_t)n_keys) return 0;
    const uint32_t b0 = muse_attn_nax_causal_bucket(pos0);
    const uint32_t b1 = muse_attn_nax_causal_bucket(pos0 + n_tokens - 1u);
    return b0 == b1 ? (int)b0 : 0;
}

/* layer: own: Muse Spark's head-dim 64 GQA split-KV tensor-unit split count */
uint32_t ds4_gpu_muse_attn_decode_nax_splits(
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_keys,
        uint32_t swa,
        int sliding) {
    const uint32_t split_k = sliding ? muse_attn_nax_window_split_k(swa) : muse_attn_nax_causal_split_k(pos0);
    const uint32_t raw_first = (sliding && pos0 + 1u > swa) ? (pos0 + 1u - swa) : 0u;
    const uint32_t p_first = sliding ? (raw_first / split_k) * split_k : 0u;
    const uint32_t n_valid = sliding
        ? (pos0 + n_tokens) - p_first
        : (pos0 + n_tokens < n_keys ? pos0 + n_tokens : n_keys);
    const uint32_t n_splits = (n_valid + split_k - 1u) / split_k;
    return n_splits ? n_splits : 1u;
}

/* layer: own: Muse Spark's head-dim 64 GQA split-KV tensor-unit decode fused with per-head RMSNorm and sigmoid gate */
int ds4_gpu_muse_attn_decode_nax_gate_tensor(
        ds4_gpu_tensor *heads,
        const ds4_gpu_tensor *qn,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *k_cache,
        const ds4_gpu_tensor *v_cache,
        ds4_gpu_tensor *part,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_keys,
        uint32_t cap,
        uint32_t swa,
        int sliding,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t head_dim,
        float eps) {
    if (!ds4_gpu_muse_attn_decode_nax_ok(n_tokens, pos0, n_keys, cap, swa, sliding, n_head, n_head_kv, head_dim))
        return 0;
    if (!heads || !qn || !gate || !k_cache || !v_cache || !part) return 0;
    const uint64_t q_bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
    const uint64_t cache_bytes = (uint64_t)n_head_kv * cap * head_dim * sizeof(uint16_t);
    const uint32_t splits = ds4_gpu_muse_attn_decode_nax_splits(n_tokens, pos0, n_keys, swa, sliding);
    const uint64_t part_need = (uint64_t)n_tokens * n_head * splits * 264ull;
    if (ds4_gpu_tensor_bytes(qn) < q_bytes || ds4_gpu_tensor_bytes(gate) < q_bytes ||
        ds4_gpu_tensor_bytes(heads) < q_bytes || ds4_gpu_tensor_bytes(part) < part_need ||
        ds4_gpu_tensor_bytes(k_cache) < cache_bytes || ds4_gpu_tensor_bytes(v_cache) < cache_bytes)
        return 0;
    @autoreleasepool {
        id<MTLBuffer> hbuf = ds4_gpu_tensor_buffer(heads);
        id<MTLBuffer> qnbuf = ds4_gpu_tensor_buffer(qn);
        id<MTLBuffer> gbuf = ds4_gpu_tensor_buffer(gate);
        id<MTLBuffer> kcbuf = ds4_gpu_tensor_buffer(k_cache);
        id<MTLBuffer> vcbuf = ds4_gpu_tensor_buffer(v_cache);
        id<MTLBuffer> pbuf = ds4_gpu_tensor_buffer(part);
        if (!hbuf || !qnbuf || !gbuf || !kcbuf || !vcbuf || !pbuf) return 0;
        const uint32_t g = n_head / n_head_kv;
        const uint32_t tpt = 16u / g;
        const uint32_t ntiles = (n_tokens + tpt - 1u) / tpt;
        const uint32_t split_k = sliding ? muse_attn_nax_window_split_k(swa) : muse_attn_nax_causal_split_k(pos0);
        char fn[64];
        snprintf(fn, sizeof(fn), "kernel_muse_attn_decode_nax_d64_t%u", ntiles);
        id<MTLComputePipelineState> split_pipe = ds4_gpu_get_pipeline(fn);
        id<MTLComputePipelineState> merge_pipe = ds4_gpu_get_pipeline("kernel_muse_attn_decode_nax_merge_gate_d64");
        if (!split_pipe || !merge_pipe) return 0;
        const struct {
            uint32_t n_tokens, n_head, n_head_kv, n_keys, cap, pos0, split_k, n_splits, window;
            float scale, eps;
        } args = {
            n_tokens, n_head, n_head_kv, n_keys, cap, pos0, split_k, splits, sliding ? swa : 0u,
            1.0f / sqrtf((float)head_dim), eps
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:split_pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qnbuf offset:ds4_gpu_tensor_offset(qn) atIndex:1];
        [enc setBuffer:kcbuf offset:ds4_gpu_tensor_offset(k_cache) atIndex:2];
        [enc setBuffer:vcbuf offset:ds4_gpu_tensor_offset(v_cache) atIndex:3];
        [enc setBuffer:pbuf offset:ds4_gpu_tensor_offset(part) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)splits, (NSUInteger)n_head_kv, 1)
             threadsPerThreadgroup:MTLSizeMake(64u * (NSUInteger)ntiles, 1, 1)];
        if ([enc dispatchType] == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc setComputePipelineState:merge_pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:pbuf offset:ds4_gpu_tensor_offset(part) atIndex:1];
        [enc setBuffer:gbuf offset:ds4_gpu_tensor_offset(gate) atIndex:2];
        [enc setBuffer:hbuf offset:ds4_gpu_tensor_offset(heads) atIndex:3];
        const NSUInteger hgroups = (NSUInteger)((n_head + 3u) / 4u);
        [enc dispatchThreadgroups:MTLSizeMake(hgroups, (NSUInteger)n_tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Muse attn decode nax gate");
    }
}

/* layer: own: Muse Spark host read of already-synchronized verify logits during overlapped DFlash draft */
int ds4_gpu_muse_read_synced_tensor_unwaited(
        const ds4_gpu_tensor *tensor,
        uint64_t offset,
        void *data,
        uint64_t bytes) {
    if (!tensor || (!data && bytes != 0u) || ds4_gpu_held_refuses("a host read")) return 0;
    if (!ds4_gpu_tp_pending_block()) return 0;
    const DS4MetalTensor *obj = ds4_gpu_tensor_const_obj(tensor);
    if (offset > obj->_bytes || bytes > obj->_bytes - offset) return 0;
    if (bytes != 0u) {
        memcpy(data, ds4_gpu_tensor_host_bytes(obj) + offset, (size_t)bytes);
    }
    return 1;
}

/* layer: own: Muse Spark fused parallel 0-ULP sigmoid top-k router and pre-expert latent RMSNorm */
int ds4_gpu_muse_router_pre_norm_tensor(
        ds4_gpu_tensor *selected,
        ds4_gpu_tensor *weights,
        ds4_gpu_tensor *l_out,
        const ds4_gpu_tensor *router_logits,
        const ds4_gpu_tensor *ld,
        const void *model_map,
        uint64_t model_size,
        uint64_t bias_offset,
        uint64_t pre_norm_offset,
        uint32_t n_tokens,
        uint32_t n_expert,
        uint32_t n_used,
        uint32_t lat_dim,
        float router_floor,
        float norm_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const bool do_pre_norm = l_out != NULL;
    if (do_pre_norm && !ld) return 0;
    const bool w10 = ds4_gpu_env_bool("DS4_MUSE_W10") != 0;
    const NSUInteger norm_nth = do_pre_norm && lat_dim > 0u && (lat_dim & 3u) == 0u
        ? ds4_gpu_rms_norm_threads(lat_dim) : 0u;
    const bool can_fast = w10 && selected && weights && router_logits && model_map &&
        n_tokens > 0u && n_expert > 0u && n_expert <= 256u &&
        n_used > 0u && n_used <= 32u && n_used <= n_expert &&
        (!do_pre_norm || (lat_dim > 0u && (lat_dim & 3u) == 0u &&
                          norm_nth > 0u && norm_nth <= 1024u && !ds4_gpu_store_bf16_wanted()));
    if (!can_fast) {
        if (!ds4_gpu_core_moe_router_sigmoid_topk_tensor(selected, weights, router_logits,
                                                         model_map, model_size, bias_offset,
                                                         n_tokens, n_expert, n_used, router_floor))
            return 0;
        if (do_pre_norm &&
            !ds4_gpu_rms_norm_weight_rows_tensor(l_out, ld, model_map, model_size,
                                                 pre_norm_offset, lat_dim, n_tokens, norm_eps))
            return 0;
        return 1;
    }
    const uint64_t router_bytes = (uint64_t)n_tokens * n_expert * sizeof(float);
    const uint64_t bias_bytes = (uint64_t)n_expert * sizeof(float);
    const uint64_t sel_bytes = (uint64_t)n_tokens * n_used * sizeof(int32_t);
    const uint64_t w_bytes = (uint64_t)n_tokens * n_used * sizeof(float);
    const uint64_t lat_bytes = do_pre_norm ? (uint64_t)n_tokens * lat_dim * sizeof(float) : 0u;
    const uint64_t norm_w_bytes = do_pre_norm ? (uint64_t)lat_dim * sizeof(float) : 0u;
    if (ds4_gpu_tensor_bytes(router_logits) < router_bytes ||
        ds4_gpu_tensor_bytes(selected) < sel_bytes ||
        ds4_gpu_tensor_bytes(weights) < w_bytes ||
        bias_offset > model_size || bias_bytes > model_size - bias_offset ||
        (do_pre_norm && (ds4_gpu_tensor_bytes(ld) < lat_bytes ||
                         ds4_gpu_tensor_bytes(l_out) < lat_bytes ||
                         pre_norm_offset > model_size ||
                         norm_w_bytes > model_size - pre_norm_offset)))
        return 0;
    @autoreleasepool {
        id<MTLBuffer> rbuf = ds4_gpu_tensor_buffer(router_logits);
        id<MTLBuffer> sbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> wbuf = ds4_gpu_tensor_buffer(weights);
        uint64_t b_inner = 0u, pn_inner = 0u;
        id<MTLBuffer> bbuf = ds4_gpu_wrap_model_range(model_map, model_size, bias_offset, bias_bytes, &b_inner);
        id<MTLBuffer> ldbuf = do_pre_norm ? ds4_gpu_tensor_buffer(ld) : rbuf;
        id<MTLBuffer> lobuf = do_pre_norm ? ds4_gpu_tensor_buffer(l_out) : wbuf;
        id<MTLBuffer> pnbuf = do_pre_norm
            ? ds4_gpu_wrap_model_range(model_map, model_size, pre_norm_offset, norm_w_bytes, &pn_inner)
            : bbuf;
        if (!rbuf || !sbuf || !wbuf || !bbuf || !ldbuf || !lobuf || !pnbuf) return 0;
        const NSUInteger ldoff = do_pre_norm ? ds4_gpu_tensor_offset(ld) : ds4_gpu_tensor_offset(router_logits);
        const NSUInteger looff = do_pre_norm ? ds4_gpu_tensor_offset(l_out) : ds4_gpu_tensor_offset(weights);
        const NSUInteger pnoff = do_pre_norm ? (NSUInteger)pn_inner : (NSUInteger)b_inner;
        const bool aligned = ((ds4_gpu_tensor_offset(router_logits) | ds4_gpu_tensor_offset(selected) |
                               ds4_gpu_tensor_offset(weights) | (NSUInteger)b_inner) & 3u) == 0u &&
                             (!do_pre_norm || ((ldoff | looff | pnoff) & 15u) == 0u);
        id<MTLComputePipelineState> pipeline = aligned ? ds4_gpu_get_pipeline("kernel_muse_router_pre_norm") : nil;
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 1024u) {
            if (!ds4_gpu_core_moe_router_sigmoid_topk_tensor(selected, weights, router_logits,
                                                             model_map, model_size, bias_offset,
                                                             n_tokens, n_expert, n_used, router_floor))
                return 0;
            if (do_pre_norm &&
                !ds4_gpu_rms_norm_weight_rows_tensor(l_out, ld, model_map, model_size,
                                                     pre_norm_offset, lat_dim, n_tokens, norm_eps))
                return 0;
            return 1;
        }
        const struct {
            uint32_t n_tokens, n_expert, n_used, lat_dim, norm_nth, do_pre_norm;
            float router_floor, norm_eps;
        } args = {
            n_tokens, n_expert, n_used, lat_dim, (uint32_t)norm_nth, do_pre_norm ? 1u : 0u,
            router_floor, norm_eps
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:rbuf offset:ds4_gpu_tensor_offset(router_logits) atIndex:1];
        [enc setBuffer:bbuf offset:(NSUInteger)b_inner atIndex:2];
        [enc setBuffer:sbuf offset:ds4_gpu_tensor_offset(selected) atIndex:3];
        [enc setBuffer:wbuf offset:ds4_gpu_tensor_offset(weights) atIndex:4];
        [enc setBuffer:ldbuf offset:ldoff atIndex:5];
        [enc setBuffer:pnbuf offset:pnoff atIndex:6];
        [enc setBuffer:lobuf offset:looff atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(do_pre_norm ? 2u : 1u, (NSUInteger)n_tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Muse router topk and pre-norm");
    }
}

/* layer: own: Muse Spark multi-TG 0-ULP MoE post-expert RMSNorm scale and exact fixed-point combine */
int ds4_gpu_muse_moe_reduce_norm_tensor(
        ds4_gpu_tensor *out,
        ds4_gpu_tensor *scale_scratch,
        const ds4_gpu_tensor *part,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *selected,
        int partial_i64,
        const void *model_map,
        uint64_t model_size,
        uint64_t norm_offset,
        uint32_t n_tokens,
        uint32_t n_slots,
        uint32_t part_stride,
        uint32_t dim,
        float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const bool w10 = ds4_gpu_env_bool("DS4_MUSE_W10") != 0;
    const uint64_t scale_need = (uint64_t)n_tokens * n_slots * sizeof(float);
    const bool can_multi = w10 && out && scale_scratch && part && weights && model_map &&
        n_tokens >= 1u && n_tokens <= 16u &&
        n_slots >= 1u && n_slots <= 8u && part_stride >= n_slots &&
        dim >= 128u && dim <= 4096u && (dim & 127u) == 0u &&
        ds4_gpu_tensor_bytes(scale_scratch) >= scale_need;
    if (!can_multi) {
        return ds4_gpu_core_moe_reduce_norm_tensor(out, part, weights, selected, partial_i64,
                                                   model_map, model_size, norm_offset,
                                                   n_tokens, n_slots, part_stride, dim, eps);
    }
    const uint64_t out_elem = partial_i64 ? sizeof(int64_t) : sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tokens * dim * out_elem;
    const uint64_t part_bytes = (uint64_t)n_tokens * part_stride * dim * sizeof(float);
    const uint64_t w_bytes = (uint64_t)n_tokens * n_slots * sizeof(float);
    const uint64_t sel_bytes = selected ? (uint64_t)n_tokens * n_slots * sizeof(int32_t) : 0u;
    const uint64_t norm_bytes = (uint64_t)dim * sizeof(float);
    if (ds4_gpu_tensor_bytes(out) < out_bytes ||
        ds4_gpu_tensor_bytes(part) < part_bytes ||
        ds4_gpu_tensor_bytes(weights) < w_bytes ||
        (selected && ds4_gpu_tensor_bytes(selected) < sel_bytes) ||
        norm_offset > model_size || norm_bytes > model_size - norm_offset)
        return 0;
    @autoreleasepool {
        id<MTLBuffer> obuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> scbuf = ds4_gpu_tensor_buffer(scale_scratch);
        id<MTLBuffer> pbuf = ds4_gpu_tensor_buffer(part);
        id<MTLBuffer> wbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> sbuf = selected ? ds4_gpu_tensor_buffer(selected) : obuf;
        uint64_t n_inner = 0u;
        id<MTLBuffer> nbuf = ds4_gpu_wrap_model_range(model_map, model_size, norm_offset, norm_bytes, &n_inner);
        if (!obuf || !scbuf || !pbuf || !wbuf || !sbuf || !nbuf) return 0;
        const NSUInteger ooff = ds4_gpu_tensor_offset(out);
        const NSUInteger scoff = ds4_gpu_tensor_offset(scale_scratch);
        const NSUInteger poff = ds4_gpu_tensor_offset(part);
        const NSUInteger woff = ds4_gpu_tensor_offset(weights);
        const NSUInteger soff = selected ? ds4_gpu_tensor_offset(selected) : ooff;
        const bool aligned = ((poff | (NSUInteger)n_inner | (partial_i64 ? 0u : ooff)) & 15u) == 0u &&
                             (!partial_i64 || (ooff & 7u) == 0u) &&
                             ((scoff | woff | (selected ? soff : 0u)) & 3u) == 0u;
        id<MTLComputePipelineState> p_scale = aligned
            ? ds4_gpu_get_pipeline("kernel_muse_moe_reduce_norm_scale") : nil;
        id<MTLComputePipelineState> p_comb = aligned
            ? ds4_gpu_get_pipeline("kernel_muse_moe_reduce_norm_combine") : nil;
        const NSUInteger scale_nth = (NSUInteger)(dim >> 2u);
        if (!p_scale || !p_comb || p_scale.maxTotalThreadsPerThreadgroup < scale_nth) {
            return ds4_gpu_core_moe_reduce_norm_tensor(out, part, weights, selected, partial_i64,
                                                       model_map, model_size, norm_offset,
                                                       n_tokens, n_slots, part_stride, dim, eps);
        }
        const struct {
            uint32_t n_tokens, n_slots, part_stride, dim;
            float eps;
            uint32_t has_selected, partial_i64;
        } args = {
            n_tokens, n_slots, part_stride, dim, eps,
            selected ? 1u : 0u, partial_i64 ? 1u : 0u
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:p_scale];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:scbuf offset:scoff atIndex:1];
        [enc setBuffer:pbuf offset:poff atIndex:2];
        [enc setBuffer:wbuf offset:woff atIndex:3];
        [enc setBuffer:nbuf offset:(NSUInteger)n_inner atIndex:4];
        [enc setBuffer:sbuf offset:soff atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_slots, (NSUInteger)n_tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(scale_nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        if ([enc dispatchType] == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        const NSUInteger cols4 = (NSUInteger)(dim >> 2u);
        const NSUInteger comb_nth = cols4 >= 64u ? 64u : 32u;
        [enc setComputePipelineState:p_comb];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:obuf offset:ooff atIndex:1];
        [enc setBuffer:pbuf offset:poff atIndex:2];
        [enc setBuffer:scbuf offset:scoff atIndex:3];
        [enc setBuffer:nbuf offset:(NSUInteger)n_inner atIndex:4];
        [enc setBuffer:sbuf offset:soff atIndex:5];
        [enc setBuffer:obuf offset:ooff atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((cols4 + comb_nth - 1u) / comb_nth, (NSUInteger)n_tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(comb_nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Muse MoE multi-TG reduce norm");
    }
}

/* layer: own: Muse Spark all-rows 0-ULP fused norm-preserving residual and next RMSNorm */
int ds4_gpu_muse_rms_norm_residual_norm_tensor(
        ds4_gpu_tensor *out,
        ds4_gpu_tensor *norm_out,
        const ds4_gpu_tensor *stream,
        const ds4_gpu_tensor *branch,
        const void *model_map,
        uint64_t model_size,
        uint64_t scale_offset,
        uint64_t alpha_offset,
        uint64_t beta_offset,
        uint64_t norm_offset,
        uint32_t n,
        uint32_t rows,
        float eps,
        float norm_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const bool w10 = ds4_gpu_env_bool("DS4_MUSE_W10") != 0;
    const NSUInteger nth = (n & 3u) == 0u && n > 0u ? ds4_gpu_rms_norm_threads(n) : 0u;
    const bool aligned_t = out && norm_out && stream && branch &&
        ((ds4_gpu_tensor_offset(out) | ds4_gpu_tensor_offset(norm_out) |
          ds4_gpu_tensor_offset(stream) | ds4_gpu_tensor_offset(branch)) & 15u) == 0u;
    const bool want_muse = w10 && rows >= 1u && (n & 3u) == 0u && nth >= 256u && aligned_t &&
        !ds4_gpu_store_bf16_wanted() &&
        !getenv("DS4_CORE_NORM_RESIDUAL_ONE_PASS") &&
        !getenv("DS4_METAL_DISABLE_RESIDUAL_NORM_FUSED");
    if (!want_muse) {
        return ds4_gpu_core_rms_norm_residual_norm_tensor(out, norm_out, stream, branch,
                                                          model_map, model_size, scale_offset,
                                                          alpha_offset, beta_offset, norm_offset,
                                                          n, rows, eps, norm_eps);
    }
    const uint64_t bytes = (uint64_t)rows * n * sizeof(float);
    const uint64_t vec_bytes = (uint64_t)n * sizeof(float);
    if (!(eps > 0.0f) || !model_map ||
        !ds4_gpu_tensor_buffer(out) || ds4_gpu_tensor_bytes(out) < bytes ||
        !ds4_gpu_tensor_buffer(norm_out) || ds4_gpu_tensor_bytes(norm_out) < bytes ||
        !ds4_gpu_tensor_buffer(stream) || ds4_gpu_tensor_bytes(stream) < bytes ||
        !ds4_gpu_tensor_buffer(branch) || ds4_gpu_tensor_bytes(branch) < bytes)
        return 0;
    const bool has_scale = scale_offset != UINT64_MAX;
    if ((has_scale && (scale_offset > model_size || vec_bytes > model_size - scale_offset)) ||
        alpha_offset > model_size || vec_bytes > model_size - alpha_offset ||
        beta_offset > model_size || vec_bytes > model_size - beta_offset ||
        norm_offset > model_size || vec_bytes > model_size - norm_offset)
        return 0;
    @autoreleasepool {
        uint64_t scale_in = 0u, alpha_in = 0u, beta_in = 0u, norm_in = 0u;
        id<MTLBuffer> scale = has_scale
            ? ds4_gpu_wrap_model_range(model_map, model_size, scale_offset, vec_bytes, &scale_in) : nil;
        id<MTLBuffer> alpha = ds4_gpu_wrap_model_range(model_map, model_size, alpha_offset, vec_bytes, &alpha_in);
        id<MTLBuffer> beta = ds4_gpu_wrap_model_range(model_map, model_size, beta_offset, vec_bytes, &beta_in);
        id<MTLBuffer> norm_w = ds4_gpu_wrap_model_range(model_map, model_size, norm_offset, vec_bytes, &norm_in);
        if ((has_scale && !scale) || !alpha || !beta || !norm_w) return 0;
        if (((alpha_in | beta_in | norm_in | (has_scale ? scale_in : 0u)) & 15u) != 0u) {
            return ds4_gpu_core_rms_norm_residual_norm_tensor(out, norm_out, stream, branch,
                                                              model_map, model_size, scale_offset,
                                                              alpha_offset, beta_offset, norm_offset,
                                                              n, rows, eps, norm_eps);
        }
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_muse_rms_norm_residual_norm");
        if (!pipeline || nth > pipeline.maxTotalThreadsPerThreadgroup) {
            return ds4_gpu_core_rms_norm_residual_norm_tensor(out, norm_out, stream, branch,
                                                              model_map, model_size, scale_offset,
                                                              alpha_offset, beta_offset, norm_offset,
                                                              n, rows, eps, norm_eps);
        }
        const struct {
            uint32_t n, has_scale;
            float eps;
            int32_t ne00, ne00_t;
            float norm_eps;
        } args = {
            n, has_scale ? 1u : 0u, eps, (int32_t)n, (int32_t)(n / 4u), norm_eps
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(stream) offset:ds4_gpu_tensor_offset(stream) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(branch) offset:ds4_gpu_tensor_offset(branch) atIndex:3];
        [enc setBuffer:has_scale ? scale : alpha offset:(NSUInteger)(has_scale ? scale_in : alpha_in) atIndex:4];
        [enc setBuffer:alpha offset:(NSUInteger)alpha_in atIndex:5];
        [enc setBuffer:beta offset:(NSUInteger)beta_in atIndex:6];
        [enc setBuffer:norm_w offset:(NSUInteger)norm_in atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(norm_out) offset:ds4_gpu_tensor_offset(norm_out) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Muse fused residual and RMS norm");
    }
}
