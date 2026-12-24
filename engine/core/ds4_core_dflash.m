static bool dflash_gpu_has(const ds4_gpu_tensor *t, uint64_t bytes) {
    return t && ds4_gpu_tensor_buffer(t) && ds4_gpu_tensor_bytes(t) >= bytes;
}

#define DFLASH_SET(enc, t, i) \
    [enc setBuffer:ds4_gpu_tensor_buffer(t) offset:ds4_gpu_tensor_offset(t) atIndex:(i)]

int ds4_gpu_dflash_hc_capture_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *hc,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              rows,
        uint32_t              out_stride,
        uint32_t              out_offset) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const int sbf = ds4_gpu_tensor_is_stream_bf16(hc);
    if (n_embd == 0 || n_hc == 0 || rows == 0 || out_offset + n_embd > out_stride ||
        !dflash_gpu_has(hc, (uint64_t)rows * n_hc * n_embd * (sbf ? 2u : sizeof(float))) ||
        !dflash_gpu_has(out, (uint64_t)rows * out_stride * sizeof(float))) {
        fprintf(stderr, "ds4: DFlash capture received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = ds4_gpu_get_pipeline(sbf ? "kernel_dflash_hc_capture_sbf16"
                                                                    : "kernel_dflash_hc_capture");
        if (!pipe) return 0;
        struct { uint32_t n_embd, n_hc, rows, out_stride, out_offset; } args =
            { n_embd, n_hc, rows, out_stride, out_offset };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        DFLASH_SET(enc, hc, 1);
        DFLASH_SET(enc, out, 2);
        [enc dispatchThreadgroups:MTLSizeMake((n_embd + 255u) / 256u, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "DFlash capture");
    }
}

int ds4_gpu_dflash_conv_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *dyn,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              base_offset,
        uint32_t              n_embd,
        uint32_t              group_size,
        uint32_t              rows,
        uint32_t              site) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_embd == 0 || group_size == 0 || n_embd % group_size || rows == 0 || site > 1 ||
        out == x) {
        return 0;
    }
    const uint32_t groups = n_embd / group_size;
    const uint64_t act = (uint64_t)rows * n_embd * sizeof(float);
    if (!dflash_gpu_has(x, act) || !dflash_gpu_has(out, act) ||
        !dflash_gpu_has(dyn, (uint64_t)rows * 4u * groups * sizeof(float))) {
        fprintf(stderr, "ds4: DFlash convolution received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        uint64_t inner = 0;
        id<MTLBuffer> base = core_gpu_weight_buffer(model_map, model_size, base_offset,
                                                     4ull * n_embd * sizeof(float), &inner,
                                                     "DFlash convolution base");
        id<MTLComputePipelineState> pipe = ds4_gpu_get_pipeline("kernel_dflash_conv");
        if (!base || !pipe) return 0;
        struct { uint32_t n_embd, groups, group_size, rows, site; } args =
            { n_embd, groups, group_size, rows, site };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        DFLASH_SET(enc, x, 1);
        DFLASH_SET(enc, dyn, 2);
        [enc setBuffer:base offset:(NSUInteger)inner atIndex:3];
        DFLASH_SET(enc, out, 4);
        [enc dispatchThreadgroups:MTLSizeMake((n_embd + 255u) / 256u, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "DFlash convolution");
    }
}

int ds4_gpu_dflash_head_norm_rope_tensor(
        ds4_gpu_tensor *x,
        const void     *model_map,
        uint64_t        model_size,
        uint64_t        weight_offset,
        uint32_t        rows,
        uint32_t        n_heads,
        uint32_t        head_dim,
        uint32_t        pos0,
        float           theta,
        float           eps,
        bool            rope) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (rows == 0 || n_heads == 0 || head_dim == 0 || head_dim % 64u || head_dim > 2048u ||
        !dflash_gpu_has(x, (uint64_t)rows * n_heads * head_dim * sizeof(float))) {
        fprintf(stderr, "ds4: DFlash head norm received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        uint64_t inner = 0;
        id<MTLBuffer> w = core_gpu_weight_buffer(model_map, model_size, weight_offset,
                                                  (uint64_t)head_dim * sizeof(float), &inner,
                                                  "DFlash head norm");
        id<MTLComputePipelineState> pipe = ds4_gpu_get_pipeline("kernel_dflash_head_norm_rope");
        if (!w || !pipe) return 0;
        struct { uint32_t rows, n_heads, head_dim, pos0; float theta, eps; uint32_t rope; } args =
            { rows, n_heads, head_dim, pos0, theta, eps, rope ? 1u : 0u };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        DFLASH_SET(enc, x, 1);
        [enc setBuffer:w offset:(NSUInteger)inner atIndex:2];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(head_dim / 2u, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "DFlash head norm");
    }
}

int ds4_gpu_dflash_store_kv_tensor(
        ds4_gpu_tensor       *ring_k,
        ds4_gpu_tensor       *ring_v,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        uint32_t              rows,
        uint32_t              kv_dim,
        uint32_t              pos0,
        uint32_t              cap) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t act = (uint64_t)rows * kv_dim * sizeof(float);
    const uint64_t ring = (uint64_t)cap * kv_dim * sizeof(float);
    if (rows == 0 || kv_dim == 0 || cap == 0 || rows > cap ||
        !dflash_gpu_has(k, act) || !dflash_gpu_has(v, act) ||
        !dflash_gpu_has(ring_k, ring) || !dflash_gpu_has(ring_v, ring)) {
        fprintf(stderr, "ds4: DFlash context store received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = ds4_gpu_get_pipeline("kernel_dflash_store_kv");
        if (!pipe) return 0;
        struct { uint32_t rows, kv_dim, pos0, cap; } args = { rows, kv_dim, pos0, cap };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        DFLASH_SET(enc, k, 1);
        DFLASH_SET(enc, v, 2);
        DFLASH_SET(enc, ring_k, 3);
        DFLASH_SET(enc, ring_v, 4);
        [enc dispatchThreadgroups:MTLSizeMake((kv_dim + 255u) / 256u, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "DFlash context store");
    }
}

int ds4_gpu_dflash_store_kv_bf16_tensor(
        ds4_gpu_tensor       *ring_k,
        ds4_gpu_tensor       *ring_v,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        uint32_t              rows,
        uint32_t              n_kv_heads,
        uint32_t              head_dim,
        uint32_t              pos0,
        uint32_t              cap) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint64_t act = (uint64_t)rows * kv_dim * sizeof(float);
    const uint64_t ring = (uint64_t)cap * kv_dim * sizeof(uint16_t);
    if (rows == 0 || n_kv_heads == 0 || head_dim == 0 || cap == 0 || rows > cap ||
        !dflash_gpu_has(k, act) || !dflash_gpu_has(v, act) ||
        !dflash_gpu_has(ring_k, ring) || !dflash_gpu_has(ring_v, ring)) {
        fprintf(stderr, "ds4: DFlash bf16 context store received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = ds4_gpu_get_pipeline("kernel_dflash_store_kv_bf16");
        if (!pipe) return 0;
        struct { uint32_t rows, n_kv_heads, head_dim, pos0, cap; } args = {
            rows, n_kv_heads, head_dim, pos0, cap
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        DFLASH_SET(enc, k, 1);
        DFLASH_SET(enc, v, 2);
        DFLASH_SET(enc, ring_k, 3);
        DFLASH_SET(enc, ring_v, 4);
        [enc dispatchThreadgroups:MTLSizeMake((kv_dim + 255u) / 256u, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "DFlash bf16 context store");
    }
}

int ds4_gpu_dflash_attention_causal_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *block_k,
        const ds4_gpu_tensor *block_v,
        const ds4_gpu_tensor *ring_k,
        const ds4_gpu_tensor *ring_v,
        uint32_t              rows,
        uint32_t              n_heads,
        uint32_t              n_kv_heads,
        uint32_t              head_dim,
        uint32_t              cap,
        uint32_t              block_pos,
        uint32_t              ctx_lo,
        uint32_t              n_ctx,
        uint32_t              window,
        bool                  causal) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t n_keys = n_ctx + rows;
    const uint64_t kv_dim = (uint64_t)n_kv_heads * head_dim;
    if (rows == 0 || n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads ||
        head_dim % 4u || head_dim > 1024u || n_ctx > cap ||
        (n_ctx && ctx_lo + n_ctx != block_pos) ||
        !dflash_gpu_has(q, (uint64_t)rows * n_heads * head_dim * sizeof(float)) ||
        !dflash_gpu_has(out, (uint64_t)rows * n_heads * head_dim * sizeof(float)) ||
        !dflash_gpu_has(block_k, (uint64_t)rows * kv_dim * sizeof(float)) ||
        !dflash_gpu_has(block_v, (uint64_t)rows * kv_dim * sizeof(float)) ||
        !dflash_gpu_has(ring_k, (uint64_t)cap * kv_dim * sizeof(float)) ||
        !dflash_gpu_has(ring_v, (uint64_t)cap * kv_dim * sizeof(float)) ||
        !dflash_gpu_has(scores, (uint64_t)rows * n_heads * n_keys * sizeof(float))) {
        fprintf(stderr, "ds4: DFlash attention received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        const bool out_fast = ds4_gpu_env_bool("DS4_DFLASH_ATTN_OUT_FAST") != 0;
        id<MTLComputePipelineState> score_pipe = ds4_gpu_get_pipeline("kernel_dflash_attn_scores");
        id<MTLComputePipelineState> out_pipe = ds4_gpu_get_pipeline(
            out_fast ? "kernel_dflash_attn_out_fast" : "kernel_dflash_attn_out");
        if (!score_pipe || !out_pipe) return 0;
        struct {
            uint32_t rows, n_heads, n_kv_heads, head_dim, cap, block_pos, ctx_lo, n_ctx, window;
            float scale;
            uint32_t causal;
        } args = { rows, n_heads, n_kv_heads, head_dim, cap, block_pos, ctx_lo, n_ctx, window,
                   1.0f / sqrtf((float)head_dim), causal ? 1u : 0u };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:score_pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        DFLASH_SET(enc, q, 1);
        DFLASH_SET(enc, ring_k, 2);
        DFLASH_SET(enc, block_k, 3);
        DFLASH_SET(enc, scores, 4);
        [enc dispatchThreads:MTLSizeMake(n_keys, n_heads, rows)
       threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:out_pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        DFLASH_SET(enc, scores, 1);
        DFLASH_SET(enc, ring_v, 2);
        DFLASH_SET(enc, block_v, 3);
        DFLASH_SET(enc, out, 4);
        [enc setThreadgroupMemoryLength:(out_fast ? 288u : 32u) * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "DFlash attention");
    }
}

int ds4_gpu_dflash_attention_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *block_k,
        const ds4_gpu_tensor *block_v,
        const ds4_gpu_tensor *ring_k,
        const ds4_gpu_tensor *ring_v,
        uint32_t              rows,
        uint32_t              n_heads,
        uint32_t              n_kv_heads,
        uint32_t              head_dim,
        uint32_t              cap,
        uint32_t              block_pos,
        uint32_t              ctx_lo,
        uint32_t              n_ctx,
        uint32_t              window) {
    return ds4_gpu_dflash_attention_causal_tensor(out, scores, q, block_k, block_v, ring_k, ring_v,
                                                  rows, n_heads, n_kv_heads, head_dim, cap,
                                                  block_pos, ctx_lo, n_ctx, window, false);
}

static id<MTLBuffer> g_dflash_topk_val_buffer;
static NSUInteger    g_dflash_topk_val_bytes;
static id<MTLBuffer> g_dflash_topk_idx_buffer;
static NSUInteger    g_dflash_topk_idx_bytes;
static id<MTLBuffer> g_dflash_attn_part_buffer;
static NSUInteger    g_dflash_attn_part_bytes;

static void core_dflash_release_scratch(void) {
    g_dflash_topk_val_buffer = nil;
    g_dflash_topk_val_bytes = 0;
    g_dflash_topk_idx_buffer = nil;
    g_dflash_topk_idx_bytes = 0;
    g_dflash_attn_part_buffer = nil;
    g_dflash_attn_part_bytes = 0;
}

int ds4_gpu_dflash_attention_flash_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *block_k,
        const ds4_gpu_tensor *block_v,
        const ds4_gpu_tensor *ring_k,
        const ds4_gpu_tensor *ring_v,
        uint32_t              rows,
        uint32_t              n_heads,
        uint32_t              n_kv_heads,
        uint32_t              head_dim,
        uint32_t              cap,
        uint32_t              block_pos,
        uint32_t              ctx_lo,
        uint32_t              n_ctx,
        uint32_t              window,
        bool                  causal,
        bool                  kv_bf16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t kv_dim = (uint64_t)n_kv_heads * head_dim;
    const uint64_t ring_elem = kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    if (rows == 0 || n_heads == 0 || n_kv_heads == 0 || (n_heads % n_kv_heads) != 0u ||
        (head_dim != 64u && head_dim != 128u) || cap == 0 || n_ctx > cap ||
        (n_ctx && ctx_lo + n_ctx != block_pos) ||
        !dflash_gpu_has(q, (uint64_t)rows * n_heads * head_dim * sizeof(float)) ||
        !dflash_gpu_has(out, (uint64_t)rows * n_heads * head_dim * sizeof(float)) ||
        !dflash_gpu_has(block_k, (uint64_t)rows * kv_dim * sizeof(float)) ||
        !dflash_gpu_has(block_v, (uint64_t)rows * kv_dim * sizeof(float)) ||
        !dflash_gpu_has(ring_k, (uint64_t)cap * kv_dim * ring_elem) ||
        !dflash_gpu_has(ring_v, (uint64_t)cap * kv_dim * ring_elem)) {
        fprintf(stderr, "ds4: DFlash flash attention received invalid buffers\n");
        return 0;
    }
    const uint64_t off_or = ds4_gpu_tensor_offset(out) | ds4_gpu_tensor_offset(q) |
                            ds4_gpu_tensor_offset(block_k) | ds4_gpu_tensor_offset(block_v) |
                            ds4_gpu_tensor_offset(ring_k) | ds4_gpu_tensor_offset(ring_v);
    if ((off_or & 15u) != 0u) {
        fprintf(stderr, "ds4: DFlash flash attention requires 16-byte aligned buffers\n");
        return 0;
    }
    @autoreleasepool {
        const uint32_t n_keys = n_ctx + rows;
        const uint32_t gqa = n_heads / n_kv_heads;
        const bool use_nax = kv_bf16 && ds4_gpu_mpp_available() &&
                             ds4_gpu_env_bool("DS4_DFLASH_ATTN_NAX") != 0 &&
                             rows * gqa >= 16u;
        const char *red_name = head_dim == 64u ? "kernel_dflash_attn_flash_reduce_d64"
                                               : "kernel_dflash_attn_flash_reduce_d128";
        id<MTLComputePipelineState> part_pipe = nil;
        id<MTLComputePipelineState> red_pipe = ds4_gpu_get_pipeline(red_name);
        if (use_nax) {
            part_pipe = ds4_gpu_get_pipeline(head_dim == 64u ? "kernel_dflash_attn_flash_nax_part_d64"
                                                             : "kernel_dflash_attn_flash_nax_part_d128");
        }
        const bool nax_ok = part_pipe != nil;
        const uint32_t bt = (rows <= 4u || ds4_gpu_env_bool("DS4_DFLASH_ATTN_BT4") > 0) ? 4u : 8u;
        if (!nax_ok) {
            const char *part_name = NULL;
            if (kv_bf16) {
                if (head_dim == 64u) part_name = bt == 4u ? "kernel_dflash_attn_flash_part_bf16_d64_b4"
                                                          : "kernel_dflash_attn_flash_part_bf16_d64_b8";
                else part_name = bt == 4u ? "kernel_dflash_attn_flash_part_bf16_d128_b4"
                                          : "kernel_dflash_attn_flash_part_bf16_d128_b8";
            } else {
                if (head_dim == 64u) part_name = bt == 4u ? "kernel_dflash_attn_flash_part_f32_d64_b4"
                                                          : "kernel_dflash_attn_flash_part_f32_d64_b8";
                else part_name = bt == 4u ? "kernel_dflash_attn_flash_part_f32_d128_b4"
                                          : "kernel_dflash_attn_flash_part_f32_d128_b8";
            }
            part_pipe = ds4_gpu_get_pipeline(part_name);
        }
        if (!part_pipe || !red_pipe) return 0;

        const uint32_t grid_x = nax_ok ? (rows * gqa + 63u) / 64u : (rows + bt - 1u) / bt;
        const uint32_t grid_y = nax_ok ? n_kv_heads : n_kv_heads * ((gqa + 7u) / 8u);
        const uint32_t base_tgs = grid_x * grid_y;
        const uint32_t max_splits = 64u;
        uint32_t n_splits = n_keys >= 256u ? (n_keys + 255u) / 256u : 1u;
        if (n_keys >= 512u) {
            uint32_t want = (256u + base_tgs - 1u) / base_tgs;
            const uint32_t by_min = n_keys / 128u;
            if (want > by_min) want = by_min;
            if (want > n_splits) n_splits = want;
        }
        if (n_splits > max_splits) n_splits = max_splits;
        if (n_splits == 0u) n_splits = 1u;

        id<MTLBuffer> part_buf = ds4_gpu_tensor_buffer(out);
        if (n_splits > 1u) {
            const NSUInteger need = (NSUInteger)((uint64_t)rows * n_heads * n_splits *
                                                 (head_dim + 2u) * sizeof(float));
            if (!ds4_gpu_ensure_scratch_buffer(&g_dflash_attn_part_buffer, &g_dflash_attn_part_bytes,
                                               need, "ds4_dflash_attn_part")) {
                return 0;
            }
            part_buf = g_dflash_attn_part_buffer;
        }
        struct {
            uint32_t rows, n_heads, n_kv_heads, head_dim, cap, block_pos, ctx_lo, n_ctx, window;
            float scale_log2;
            uint32_t causal, n_splits;
        } args = {
            rows, n_heads, n_kv_heads, head_dim, cap, block_pos, ctx_lo, n_ctx, window,
            1.4426950408889634074f / sqrtf((float)head_dim), causal ? 1u : 0u, n_splits,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:part_pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        DFLASH_SET(enc, q, 1);
        DFLASH_SET(enc, ring_k, 2);
        DFLASH_SET(enc, ring_v, 3);
        DFLASH_SET(enc, block_k, 4);
        DFLASH_SET(enc, block_v, 5);
        DFLASH_SET(enc, out, 6);
        [enc setBuffer:part_buf offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, n_splits)
            threadsPerThreadgroup:MTLSizeMake(nax_ok ? 128 : 256, 1, 1)];
        if (n_splits > 1u) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:red_pipe];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:part_buf offset:0 atIndex:1];
            DFLASH_SET(enc, out, 2);
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "DFlash flash attention");
    }
}

int ds4_gpu_dflash_topk_tensor(
        ds4_gpu_tensor       *values,
        ds4_gpu_tensor       *indices,
        const ds4_gpu_tensor *x,
        uint32_t              n,
        uint32_t              rows,
        uint32_t              k) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n == 0 || rows == 0 || k == 0 || k > 16u || k > n ||
        !dflash_gpu_has(x, (uint64_t)rows * n * sizeof(float)) ||
        !dflash_gpu_has(values, (uint64_t)rows * k * sizeof(float)) ||
        !dflash_gpu_has(indices, (uint64_t)rows * k * sizeof(int32_t))) {
        fprintf(stderr, "ds4: DFlash top-k received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        if (n >= 4096u && ds4_gpu_env_bool("DS4_DFLASH_TOPK_FAST") != 0) {
            const uint32_t n_splits = 32u;
            const uint32_t chunk = (n + n_splits - 1u) / n_splits;
            const NSUInteger val_bytes = (NSUInteger)((uint64_t)rows * n_splits * k * sizeof(float));
            const NSUInteger idx_bytes = (NSUInteger)((uint64_t)rows * n_splits * k * sizeof(int32_t));
            id<MTLComputePipelineState> split_pipe = ds4_gpu_get_pipeline("kernel_dflash_topk_split");
            id<MTLComputePipelineState> merge_pipe = ds4_gpu_get_pipeline("kernel_dflash_topk_merge");
            if (!split_pipe || !merge_pipe ||
                !ds4_gpu_ensure_scratch_buffer(&g_dflash_topk_val_buffer, &g_dflash_topk_val_bytes,
                                               val_bytes, "ds4_dflash_topk_val") ||
                !ds4_gpu_ensure_scratch_buffer(&g_dflash_topk_idx_buffer, &g_dflash_topk_idx_bytes,
                                               idx_bytes, "ds4_dflash_topk_idx")) {
                return 0;
            }
            struct { uint32_t n, k, n_splits, chunk; } args = { n, k, n_splits, chunk };
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:split_pipe];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            DFLASH_SET(enc, x, 1);
            [enc setBuffer:g_dflash_topk_val_buffer offset:0 atIndex:2];
            [enc setBuffer:g_dflash_topk_idx_buffer offset:0 atIndex:3];
            [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
            [enc setThreadgroupMemoryLength:32u * sizeof(int32_t) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(n_splits, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:merge_pipe];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:g_dflash_topk_val_buffer offset:0 atIndex:1];
            [enc setBuffer:g_dflash_topk_idx_buffer offset:0 atIndex:2];
            DFLASH_SET(enc, values, 3);
            DFLASH_SET(enc, indices, 4);
            [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
            [enc setThreadgroupMemoryLength:32u * sizeof(int32_t) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            return ds4_gpu_finish_command_buffer(cb, owned, "DFlash top-k");
        }
        id<MTLComputePipelineState> pipe = ds4_gpu_get_pipeline("kernel_dflash_topk");
        if (!pipe) return 0;
        struct { uint32_t n, k; } args = { n, k };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipe];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        DFLASH_SET(enc, x, 1);
        DFLASH_SET(enc, values, 2);
        DFLASH_SET(enc, indices, 3);
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc setThreadgroupMemoryLength:32u * sizeof(int32_t) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "DFlash top-k");
    }
}

#undef DFLASH_SET
