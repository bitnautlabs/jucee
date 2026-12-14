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
